"""Attach independent page, cell and table evidence to an immutable R38 audit.

All payloads here are private observations, before any use-specific decision.
Byte offsets address whole UTF-8 records, including the final newline.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import batched

import cv2

from scripts.r38_supervision import acquire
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
    table,
)

from . import (
    attribute_chain,
    attributes,
    audit,
    cardinality,
    cell_objections,
    clear_ends,
    completeness,
    distinct_groups,
    drawn_edges,
    evidence,
    fill_evidence,
    font_family,
    interruption,
    no_caption,
    open_edges,
    ownership,
    page_controls,
    page_scope,
    path_ends,
    principal,
    recovery_join,
    rejected_attributes,
    rejected_cells,
    relocalized,
    replay_physics,
    screen,
    stationery_pdf,
    table_absence,
    verified_chrome,
    verified_columns,
    verified_columns_physical,
    verified_inputs,
    verified_packet,
    verified_rules,
    verified_style,
)

PHYSICAL = "ce276146687460f3bb780f21d2bfca50ceeca013004a8113e760cd6b1468d8a4"
USE = "private_reconciled_observations"


def modules():
    return [
        attribute_chain,
        attributes,
        rejected_attributes,
        rejected_cells,
        cell_objections,
        sys.modules[__name__],
        *audit.modules(),
        cardinality,
        *completeness.modules(),
        *distinct_groups.modules(),
        *relocalized.modules(),
        drawn_edges,
        *fill_evidence.modules(),
        font_family,
        interruption,
        no_caption,
        open_edges,
        ownership,
        page_controls,
        page_scope,
        path_ends,
        *principal.modules(),
        *recovery_join.modules(),
        replay_physics,
        screen,
        stationery_pdf,
        *table_absence.modules(),
        verified_chrome,
        verified_columns,
        verified_columns_physical,
        verified_inputs,
        *verified_packet.modules(),
        verified_rules,
        verified_style,
    ]


def physics(inputs):
    meta = acquire.pinned("physical_replay", PHYSICAL)
    rows = evidence.unique(table(ROOT / "physical_replay", "pages.jsonl", meta["files"]))
    original = inputs.s.plan.original
    check(
        meta["use"] == "physical_comparison_only"
        and rows.keys() == original.keys()
        and all(
            row["proposal_sha256"] == original[k]["proposal_sha256"] for k, row in rows.items()
        ),
        "Detached physical replay",
    )
    inputs.parents.update(physical_replay=PHYSICAL)
    return rows


def _has_prior(s, k, m):
    # A failed retry can itself become a usable comparison, but only after
    # reconciliation has issued a separate receipt for that exact answer.
    return k in s.rejected_cells and bool(s.checks[k]["decisions"] or m["comparison_derivation"])


def _bind_prior(s, k, m, row):
    """Bind the byte-verified observation to both original and effective readings."""
    earlier = row.get("cell_history")
    check((earlier is not None) == _has_prior(s, k, m), "Detached cell clarification evidence")
    if earlier is None:
        return
    review = s.checks[k]
    original = sha(encode(review))
    binding = review["binding"]
    derived = m["comparison_derivation"]
    refs = m["semantic"]["refs"]
    prior = review["previous_attempt"]
    responses = {}
    while prior is not None:
        if prior["call_id"] in s.rejected_cells[k]:
            responses[prior["call_id"]] = prior["response_sha256"]
        prior = prior["previous_attempt"]
    check(
        refs["call_id"] == review["call_id"]
        and earlier["review_sha256"] == refs["review_sha256"]
        and (
            (derived is None and earlier["review_sha256"] == original)
            or (
                derived is not None
                and k in s.rejections
                and derived["original_review_sha256"] == original
                and derived["training_approved"] is False
            )
        )
        and (
            (binding["attempt"] == 3 and earlier["plan_sha256"] == binding["plan_sha256"])
            or (
                binding["attempt"] == 2
                and earlier["plan_sha256"] is None
                and earlier["original_review_sha256"] == original
            )
        )
        and len(earlier["attempts"]) == len(s.rejected_cells[k])
        and {r["call_id"]: r["response_sha256"] for r in earlier["attempts"]} == responses
        and responses.keys() == s.rejected_cells[k].keys()
        and earlier["proposal_sha256"] == row["proposal_sha256"]
        and earlier["training_approved"] is False,
        "Detached cell clarification evidence",
    )


class Witnesses:
    def __init__(self, inputs, recovery):
        self.inputs = inputs
        s = inputs.s
        self.original = physics(inputs)
        self.stations = inputs.stationery()
        self.index = font_family.Index()
        self.links, self.packet_counts = verified_packet.analyze(
            s.plan, s.proposals, s.pairs, docs=s.docs
        )
        self.overlays, self.recovery_counts = recovery_join.join(inputs, recovery)
        check(
            set(s.work) == self.links.keys() and self.overlays.keys() <= self.links.keys(),
            "Missing or extra joins",
        )
        inputs.parents["fonts"] = font_family.FONTS
        inputs.parents[inputs.name.replace("audit-", "recovery-")] = recovery

    def observe(self, item):
        k, m = item
        inputs = self.inputs
        s = inputs.s
        p = s.proposals[k]
        packet = inputs.packets[p["pdf_id"]]
        gate = screen.screen(p, s.members[k], m, packet)
        link = self.links[k]
        scope = page_scope.analyze(p, packet, link)
        row = dict(
            sha256=k[0],
            page_index=k[1],
            pdf_id=p["pdf_id"],
            logical_index=p["page_index"],
            proposal_sha256=p["proposal_sha256"],
            annotation_lane=m["annotation_lane"],
            screen=gate,
            scope=scope,
            packet=link,
            recovery=self.overlays.get(k),
            physical_replay=self.original.get(k),
            attribute_history=None,
            font=self.index.analyze(p, m),
            training_approved=False,
            reuse_approved=False,
            local=None,
        )
        if p["reader_errors"]:
            check(
                "reader_errors" in gate["blocks"] and "reader_errors" in scope["blocks"],
                "Ungated reader failure",
            )
            return row
        page = s.ev.corpus.page(k)
        row["attribute_history"] = rejected_attributes.analyze(
            p, m, page, s.attributes.get(k), s.rejected_attributes.get(k)
        )
        if _has_prior(s, k, m):
            row["cell_history"] = rejected_cells.analyze(
                p,
                m,
                page,
                s.checks[k],
                s.rejected_cells[k],
                reconciliation=s.rejections.get(k),
                attribute=s.attributes.get(k),
            )
            _bind_prior(s, k, m, row)
        image = s.ev.corpus.image(k)
        vector = s.ev.vec.get(k)
        rules = verified_rules.analyze(m, p, page)
        opens = open_edges.analyze(m, p, page, image)
        more = drawn_edges.analyze(m, p, page, image, rules, opens, originals=s.ev)
        ends = clear_ends.analyze(m, p, page, image, rules, opens, more)
        paths = path_ends.analyze(m, p, page, image, rules, opens, more, ends, vector=vector)
        alternate = (
            relocalized.analyze(m, p, page, image, rules, opens, more, vector=vector)
            if relocalized.needs_assets(more)
            else None
        )
        style = verified_style.analyze(m, p, page)
        owners = ownership.analyze(
            m, p, page, self.stations[k], style, history=row.get("cell_history")
        )
        zeros = no_caption.analyze(m, p, page, image, owners, rules=rules, originals=s.ev)
        groups = distinct_groups.evidence(m, p, gate, owners, alternate)
        chrome = verified_chrome.analyze(m, p, page, owners, zeros, groups=groups)
        prior, fill = fill_evidence.evaluate(m, p, page, image, vector=vector, groups=groups)
        assets = dict(image=image, vector=vector) if verified_columns.needs_assets(m, p) else {}
        columns = verified_columns.analyze(m, p, page, rules, owners, **assets)
        controls = page_controls.analyze(m, p, page, rules, opens, packet, columns)
        row["local"] = dict(
            rules=rules,
            opens=opens,
            more=more,
            ends=ends,
            paths=paths,
            style=style,
            owners=owners,
            zeros=zeros,
            chrome=chrome,
            fill=fill,
            original_fill=prior,
            columns=columns,
            controls=controls,
        )
        row["local"]["principal"] = principal.analyze(m, p, page, row["local"])
        required = (
            dict(page=page, image=image, vector=vector) if completeness.needs_assets(row) else {}
        )
        row["inventory"] = completeness.analyze(m, row, p, **required)
        row["absence"] = table_absence.analyze(m, p, row["local"], vector_summary=s.ev.vec.pages[k])
        row["alternate"] = alternate
        return row


def join(row, key, m):
    check(
        address(row)
        == key
        == address(m)
        == address(row["screen"])
        == address(row["packet"])
        == address(row["font"])
        and all(
            m[x] == row[x]
            for x in ("pdf_id", "logical_index", "proposal_sha256", "annotation_lane")
        )
        and row["screen"]["proposal_sha256"]
        == row["proposal_sha256"]
        == row["packet"]["proposal_sha256"]
        == row["font"]["proposal_sha256"]
        and row["scope"]["annotation_lane"]
        == row["annotation_lane"]
        == row["screen"]["annotation_lane"]
        and (row["local"] is None) == (m["semantic"] is None)
        and row["training_approved"]
        is row["reuse_approved"]
        is row["screen"]["training_approved"]
        is row["scope"]["training_approved"]
        is False,
        "Unbound or approved measurement",
    )
    return row


def counts(row):
    c = Counter(
        pages=1, screen=int(not row["screen"]["blocks"]), font=int(row["font"]["family_mask"])
    )
    c["font/" + row["font"]["reason"]] += 1
    c.update("scope/" + x for x in row["scope"]["blocks"])
    if row["local"]:
        c["parsed"] += 1
        c["supported_legal_absence"] += int(row["absence"]["absence_confirmed"])
        if row["alternate"]:
            for name, n in row["alternate"]["counts"].items():
                c["alternate/" + name] += n
        for name, track in row["inventory"]["tables"].items():
            c["supported_tail/" + name] += len(track["candidate_unused"])
        for name, value in row["local"].items():
            for field, n in value["counts"].items():
                c[name + "/" + field] += n
    return c


def filename(i):
    return f"observations/{i:04d}.jsonl"


def run(mode, through, digest, recovery, workers):
    check(workers > 0, "Invalid worker count")
    pins = code(*modules())
    inputs = verified_inputs.Inputs(through, digest)
    witnesses = Witnesses(inputs, recovery)
    out = ROOT / f"observations-{through:05d}"
    totals = defaultdict(Counter)
    files = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, group in enumerate(batched(inputs.measurements(), audit.SHARD)):
            check(tuple(k for k, _ in group) == inputs.blocks[i], "Wrong observation order")
            name = filename(i)
            buf = bytearray()
            for (k, m), row in zip(group, pool.map(witnesses.observe, group), strict=True):
                join(row, k, m)
                counter = counts(row)
                for key in ("all", row["annotation_lane"], row["screen"]["role"]):
                    totals[key].update(counter)
                buf.extend(encode(row))
            files[name] = save(mode, out / name, bytes(buf))
            print(f"Observed {totals['all']['pages']} of {len(inputs.s.work)}", flush=True)
    check(
        len(files) == len(inputs.blocks)
        and totals["all"]["pages"] == len(inputs.s.work)
        and pins == code(*modules()),
        "Observation population or code drift",
    )
    receipt = save(
        mode,
        out / "summary.json",
        encode(
            dict(
                selection_sha256=PARENT,
                use=USE,
                training_approved=False,
                code=pins,
                parents=inputs.parents,
                counts=dict(totals),
                files=files,
                packet=witnesses.packet_counts,
                recovery=witnesses.recovery_counts,
            )
        ),
    )
    print(json.dumps(dict(receipt=receipt, pages=totals["all"]["pages"])))


class Observations:
    def __init__(self, through, digest):
        name = f"observations-{through:05d}"
        self.directory = ROOT / name
        meta = acquire.pinned(name, digest)
        a = f"audit-{through:05d}"
        parent = meta["parents"][a]
        inputs = self.inputs = verified_inputs.Inputs(through, parent)
        self.files = meta["files"]
        check(
            meta["use"] == USE
            and inputs.parents.items() <= meta["parents"].items()
            and meta["parents"]["physical_replay"] == PHYSICAL
            and meta["parents"]["fonts"] == font_family.FONTS
            and meta["parents"]["stationery"] == verified_inputs.STATIONERY
            and len(inputs.s.work) == meta["counts"]["all"]["pages"]
            and set(self.files) == {filename(j) for j in range(len(inputs.blocks))},
            "Incompatible observations",
        )
        self.parents = {name: digest, **meta["parents"]}

    def rows(self):
        for i, group in enumerate(batched(self.inputs.measurements(), audit.SHARD)):
            name = filename(i)
            blob = read_checked(self.directory / name, self.files[name])
            offset = 0
            for (k, m), data in zip(group, blob.splitlines(keepends=True), strict=True):
                row = join(json.loads(data), k, m)
                history = row["attribute_history"]
                sources = self.inputs.s
                _bind_prior(sources, k, m, row)
                check(
                    (history is not None) == (k in sources.rejected_attributes)
                    and (
                        history is None
                        or (
                            history["review_sha256"] == sha(encode(sources.attributes[k]))
                            and {r["call_id"] for r in history["attempts"]}
                            == sources.rejected_attributes[k].keys()
                        )
                    ),
                    "Detached rejected response set",
                )
                yield k, m, row, dict(file=name, offset=offset, length=len(data), sha256=sha(data))
                offset += len(data)
            check(offset == len(blob), "Observation range mismatch")


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    parser.add_argument("--recovery", required=True)
    parser.add_argument("--workers", type=int, required=True)
    run(**vars(parser.parse_args()))
