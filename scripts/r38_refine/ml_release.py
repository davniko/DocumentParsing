"""Publish one conditional learning target per issued address, with an audit trail.

Supply the SHA-256 of allocation-certificate (or allocation-inspection-audit).
Verify rebuilds the exact bytes from that certificate, including the diagnostic
populations. Each row is checked independently of the writer before publication.
No shipment text or image is copied to this view.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import cv2

from scripts.r38_supervision.store import (
    PARENT,
    ROOT,
    address,
    check,
    code,
    encode,
    read_checked,
    save,
    sha,
)

from . import (
    allocation_audit,
    allocation_release,
    bill_coverage,
    cell_objections,
    certify,
    conditional_questions,
    coverage,
    local_release,
    ml_projection,
    ml_projection_audit,
    rejected_attributes,
    richness,
)
from . import (
    local_certificate_audit as audit,
)

PROTOCOL = "r38_conditional_learning_v1"


def modules():
    return [
        sys.modules[__name__],
        ml_projection_audit,
        *ml_projection.modules(),
        *allocation_audit.modules(),
        *richness.modules(),
    ]


def directory(through, final):
    return ROOT / f"{'ml-release' if final else 'ml-inspection'}-{through:05d}"


def _open(through, digest, final):
    cert = allocation_audit.directory(through, final)
    att = audit._receipt(
        cert,
        digest,
        {
            "through",
            "final",
            "counts",
            "protocol",
            "use",
            "field_supervision_approved",
            "unrestricted_training",
            "transfer_certified",
        },
    )
    path = allocation_release.directory(through, final)
    check(
        type(att["through"]) is int
        and att["through"] == through
        and att["final"] is final
        and att["protocol"] == allocation_audit._PROTOCOL
        and att["use"] == "allocation_scope_integrity_only"
        and att["code"] == code(*allocation_audit.modules())
        and not att["files"]
        and path.name in att["parents"]
        and att["field_supervision_approved"]
        is att["unrestricted_training"]
        is att["transfer_certified"]
        is False,
        "Uncertified allocation projection",
    )
    inputs = allocation_audit._open(through, att["parents"][path.name], final)
    root, src = inputs[:2]
    check(
        path == root and att["parents"] == {root.name: att["parents"][root.name], **src["parents"]},
        "Wrong allocation ancestry",
    )
    return cert, att, inputs


def _delta(extra, diagnosis):
    c = Counter(pages=1)
    if not extra:
        check(diagnosis == {"restricted": "localized_objections"}, "Unidentified ML restriction")
        c["restricted"] = 1
        return c
    c["new_boxes"] = len(extra["boxes"])
    c["independent_boxes"] = len(extra["independent"])
    c["independent_types"] = len(extra["independent_types"])
    if extra["font"] is not None:
        c["font/" + extra["font"]["source"]] += 1
    cols = extra["columns"]
    if "heading" in cols:
        grant = cols["heading"]
        c["isolated_heading_pages"] = 1
        c["isolated_heading_slots"] = len(grant["groups"])
        c["new_cargo_starts"] = 1 + len(grant["strokes"])
        for event in grant["strokes"]:
            if event["source"] == "pdf_and_raster":
                c["isolated_heading_weights"] += 1
            else:
                c["drawn_cargo/hdr_left_divider/isolated_raster"] += 1
    else:
        c["new_cargo_starts"] = len(cols["starts"])
        c["banner_closures"] = int(cols["suffix"] is not None)
        c.update("drawn_cargo/" + a["field"] + "/" + a["source"] for a in cols["drawn"])
    for box in extra["boxes"].values():
        c["new_coordinates"] += len(box["coordinates"])
        c["paired_boxes"] += int(box["evidence"]["placement_paired"])
    c.update("veto/" + v for v in diagnosis["box_veto"].values())
    c["narrow_overlap"] = len(diagnosis["narrow_overlap"])
    c.update(
        "control/" + k + "/" + v["source"] + "/" + str(v["value"])
        for k, v in extra["controls"].items()
    )
    c.update("tint/" + w["source"] + "/" + w["fill_style"] for w in extra["tint"].values())
    c["entry_only"] = len(extra["entry"])
    c.update(
        "entry_pdf"
        for t in extra["entry"].values()
        if t["reason"] == "direct_entry_only_with_reversible_pdf_ink"
    )
    c["ccw_sidebar"] = len(extra["rotation"])
    c.update("ccw_placement" for t in extra["rotation"].values() if "placement" in t["evidence"])
    c["ccw_height"] = sum(t["caption_h_norm"] is not None for t in extra["rotation"].values())
    c["freight_negative"] = int(extra["freight"])
    c["freight/" + diagnosis["freight"]["reason"]] += 1
    for name in ("drawn", "absent"):
        c["binary_" + name] = sum(map(len, extra["borders"][name].values()))
    return c


def _trace(row, parent_row, extra, diagnosis):
    return dict(
        sha256=row["sha256"],
        page_index=row["page_index"],
        parent_target_sha256=parent_row["target"]["sha256"],
        parent_support_sha256=parent_row["trace"]["sha256"],
        observations=extra,
        diagnostics=diagnosis,
        training_approved=False,
    )


def _payload(row, result, trace, final):
    return dict(
        **{x: row[x] for x in certify._ID},
        protocol=PROTOCOL,
        view="conditional_fields",
        **result,
        scope_sha256=sha(encode(trace)),
        training_approved=False,
        field_supervision_approved=final,
        loss_weight=1 if final else None,
        missing_state="[UNLABELED]",
        packet_inheritance_approved=False,
        inventory_approved=False,
        joint_conditioning_approved=False,
        **dict.fromkeys(certify._DENY, False),
    )


class _Publisher:
    def __init__(self, mode, dest, s, final):
        self.mode, self.dest, self.s, self.final = mode, dest, s, final
        self.files = {}
        self.index = {}
        self.shards = defaultdict(bytearray)
        self.counts = defaultdict(Counter)
        self.issued = 0
        self.bills = bill_coverage.Report(s)
        self.measures = coverage.Coverage()
        self.richness = {k: richness.Richness() for k in ("local", "allocation", "ml")}

    def _save(self, name, raw):
        check(name not in self.files, "Duplicate ML shard")
        self.files[name] = save(self.mode, self.dest / name, raw)

    def _flush(self):
        for name, value in self.shards.items():
            self._save(name, bytes(value))
        self.shards.clear()

    def add(self, row, item, m, o, proof, data, record, support, parent):
        k = address(row)
        check(
            k not in self.index
            and (item["scope"] == "held")
            == (parent is None)
            == (support is None)
            == (data is None),
            "Ambiguous ML route",
        )
        target = link = merged = None
        if data is not None:
            extra, diagnosis, frame = ml_projection.evidence(
                self.s, row, m, o, proof, data, support, parent
            )
            result = ml_projection.project(parent, extra)
            ml_projection_audit.check_projection(parent, extra, result, frame)
            rejected_attributes.verify_masks(o, result)
            cell_objections.verify(o, result["targets"], auxiliary=result)
            merged = result["targets"]
            trace = _trace(row, record, extra, diagnosis)
            payload = _payload(row, result, trace, self.final)
            part = self.issued // allocation_release.SHARD
            link = local_release._add(self.shards, part, "evidence", trace)
            target = local_release._add(self.shards, part, "fields", payload)
            delta = _delta(extra, diagnosis)
            for cut in ("all", row["annotation_lane"], row["role"], row["split"], item["scope"]):
                self.counts[cut].update(delta)
            self.measures.add(dict(row, target=target, route=item["scope"]), payload)
            self.richness["local"].add(row, data, {})
            self.richness["allocation"].add(row, parent["targets"], parent["drawn"])
            self.richness["ml"].add(row, merged, payload["drawn"])
            self.issued += 1
            if self.issued % allocation_release.SHARD == 0:
                self._flush()
                print("Verified learning targets", self.issued, flush=True)
        self.index[k] = dict(
            **{n: row[n] for n in certify._ID},
            scope=item["scope"],
            parent_sha256=sha(encode(record)),
            training_approved=False,
            target=target,
            trace=link,
        )
        self.bills.observe(k, self.s.proposals.get(k), row, merged, scope=item["scope"])

    def finish(self, results):
        self._flush()
        stats = self.bills.export()
        audit._equal(
            Counter(r["scope"] for r in self.index.values()),
            results["routes"],
            "Changed learning population",
        )
        issued = stats["breakdown"]["eligible"]["combined"]["tiers"]["issued"]
        audit._equal(issued, results["issued"], "Changed eligible bills")
        check(
            issued["pages"] == self.issued == self.counts["all"]["pages"],
            "Incomplete ML population",
        )
        self._save("index.jsonl", b"".join(encode(self.index[k]) for k in sorted(self.index)))
        self._save("bills.jsonl", encode(stats))
        self._save("coverage.jsonl", encode(self.measures.report()))
        for name, collector in self.richness.items():
            report = collector.report()
            check(report["breakdown"]["all"]["pages"] == self.issued, "Incomplete richness census")
            self._save("richness_" + name + ".jsonl", encode(report))
        check(self.files.keys() == audit._files(self.dest), "Unlisted learning projection file")
        return dict(self.counts)


def run(mode, through, digest, final):
    pins = code(*modules())
    cert, att, inputs = _open(through, digest, final)
    root, src, prior_cert, prior_att, obs, base, meta, local, prior = inputs
    dest = directory(through, final)
    out = _Publisher(mode, dest, obs.inputs.s, final)
    pages = conditional_questions._pages(obs, base, meta, local, prior, final)
    results = allocation_audit._audit(obs, pages, root, src, final, on_page=out.add)
    audit._equal(results, att["counts"], "Stale allocation certificate")
    counts = out.finish(results)
    for path, pin, original in (
        (cert, digest, att),
        (root, att["parents"][root.name], src),
        (prior_cert, src["parents"][prior_cert.name], prior_att),
        (local, prior_att["parents"][local.name], prior),
        (base, prior_att["parents"][base.name], meta),
    ):
        check(
            read_checked(path / "summary.json", pin) == encode(original)
            and audit._files(path) == original["files"].keys(),
            "Changed allocation source",
        )
    check(pins == code(*modules()), "Changed projection code")
    summary = dict(
        protocol=PROTOCOL,
        selection_sha256=PARENT,
        through=through,
        code=pins,
        parents={cert.name: digest},
        files=out.files,
        final=final,
        training_approved=False,
        use="masked_learning_fields" if final else "private_preview",
        joint_conditioning_approved=False,
        unrestricted_training=False,
        transfer_certified=False,
        counts=counts,
        routes=results["routes"],
    )
    receipt = save(mode, dest / "summary.json", encode(summary))
    print(
        json.dumps(
            dict(receipt=receipt, routes=results["routes"], counts=counts["all"]), sort_keys=True
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    parser.add_argument("--final", action="store_true")
    run(**vars(parser.parse_args()))
