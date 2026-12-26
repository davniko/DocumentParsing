"""Read the pinned ML artifacts as a consumer, independently of the projection.

Run build or verify --through N --sha256 <ML summary digest> [--final].
Verify authenticates every indexed byte and recomputes this same SHA-256 receipt.
The caller pins the ML summary. This audit checks its physical files and all
payload bytes back through allocation, local and base releases. It joins them
to the original selection, pinned membership and upstream summary hashes.
It counts support and classes in the 40 scalar heads and 88 richness metrics.
The source audit retains responsibility for measurement, visual correctness
and the raw inputs. This receipt never grants additional permissions.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections import Counter, defaultdict
from typing import ClassVar

from scripts.r38_supervision import reader_schema
from scripts.r38_supervision.store import (
    PARENT,
    ROOT,
    address,
    check,
    code,
    encode,
    primary,
    read_checked,
    save,
    sha,
)

from . import masks
from . import ml_postflight_fields as fields

_PROTOCOL = {
    "base": "r38_flow_v7_masked_observations_v2",
    "local": "r38_conditional_cell_observations_v1",
    "allocation": "r38_flow_allocations_v1",
    "ml": "r38_conditional_learning_v1",
}
_IDS = {
    "sha256",
    "page_index",
    "logical_index",
    "pdf_id",
    "split",
    "annotation_lane",
    "split_group_id",
    "isolation_group_id",
    "proposal_sha256",
    "benchmark24_block",
    "prior_reader_block",
}
_LANES = {"development", "known_form"}
_SIZE = 64  # Contractual shard size in allocation and learning views.


def modules():
    return [sys.modules[__name__], masks, reader_schema, fields]


def directory(through, final):
    return ROOT / f"{'ml-postflight' if final else 'ml-postflight-inspection'}-{through:05d}"


def _digest(s):
    return isinstance(s, str) and len(s) == 64 and set(s) <= set("0123456789abcdef")


def _decode(raw):
    obj = json.loads(raw)
    check(type(obj) is dict and encode(obj) == raw, "Noncanonical or duplicate JSON fields")
    return obj


def _inventory(path):
    check(not path.is_symlink() and path.is_dir(), "Missing or indirect publication")
    out = set()
    for f in path.rglob("*"):
        check(not f.is_symlink() and (f.is_file() or f.is_dir()), "Indirect ML artifacts")
        if f.is_file():
            out.add(f.relative_to(path).as_posix())
    return out


class _Archive:
    """Consume each named stream in physical order, including all trailing bytes."""

    def __init__(self, path, receipt):
        self.path, self.receipt = path, receipt
        self.left = set(receipt["files"])
        self.buffers = {}
        self.verify_names()

    def verify_names(self):
        check(
            _inventory(self.path) == self.receipt["files"].keys() | {"summary.json"}
            and "summary.json" not in self.receipt["files"],
            "Unexpected release files",
        )

    def read(self, name):
        check(name in self.left, "Missing or repeated file")
        self.left.remove(name)
        return read_checked(self.path / name, self.receipt["files"][name])

    def rows(self, name):
        for raw in io.BytesIO(self.read(name)):
            yield _decode(raw), sha(raw)

    def pop(self, folder, ref, number=None):
        name = ref["file"]
        parts = name.split("/")
        check(
            len(parts) == 2
            and parts[0] == folder
            and len(parts[1]) == 10
            and parts[1][:4].isascii()
            and parts[1][:4].isdigit()
            and parts[1].endswith(".jsonl"),
            "Foreign shard",
        )
        if number is not None:
            check(name == f"{folder}/{number // _SIZE:04d}.jsonl", "Wrong issued shard")
        if folder not in self.buffers or self.buffers[folder][0] != name:
            if folder in self.buffers:
                check(not self.buffers[folder][1].read(1), "Skipped record")
            self.buffers[folder] = (name, io.BytesIO(self.read(name)))
        stream = self.buffers[folder][1]
        offset = stream.tell()
        raw = stream.readline()
        check(raw, "Missing indexed record")
        fields.equal(ref, dict(file=name, offset=offset, length=len(raw), sha256=sha(raw)))
        return _decode(raw)

    def close(self):
        check(
            not self.left and all(not b.read(1) for _, b in self.buffers.values()),
            "Unindexed record or file",
        )
        self.verify_names()
        for name, pin in self.receipt["files"].items():
            read_checked(self.path / name, pin)


def _open(through, digest, final):
    """Authenticate roster and historical releases without executing producer code."""
    check(type(through) is int and through > 0 and type(final) is bool, "Invalid release bound")
    suffix = f"-{through:05d}"
    stamp = "release" if final else "inspection"
    audit = "certificate" if final else "inspection-audit"
    stage = ("dataset" if final else "preview") + suffix
    cert = ("certificate" if final else "inspection") + suffix
    names = {
        "base": stage,
        "local": "local-" + stamp + suffix,
        "allocation": "allocation-" + stamp + suffix,
        "ml": "ml-" + stamp + suffix,
    }
    lc, ac = "local-" + audit + suffix, "allocation-" + audit + suffix
    pins = {}

    def open_receipt(name, d, *, use=None):
        check(_digest(d), "Missing publication pin")
        r = _decode(read_checked(ROOT / name / "summary.json", d))
        check(
            r["selection_sha256"] == PARENT
            and r["training_approved"] is False
            and (use is None or r["use"] == use)
            and all(_digest(h) for h in r["files"].values()),
            "Unbound source permissions",
        )
        pins[name] = d
        return r

    def view(level, pin, use):
        name = names[level]
        x = open_receipt(name, pin, use=use if final else "private_preview")
        check(
            x["protocol"] == _PROTOCOL[level]
            and type(x["through"]) is int
            and x["through"] == through
            and x["final"] is final,
            "Wrong release",
        )
        if level == "base":
            check(x["unmasked_training_approved"] is False, "Unmasked base supervision")
        else:
            check(
                x["transfer_certified"] is x["unrestricted_training"] is False,
                "Unauthorized release",
            )
        return x

    def certificate(name, pin, level):
        x = open_receipt(name, pin, use=level + "_scope_integrity_only")
        check(
            x["protocol"] == _PROTOCOL[level]
            and x["final"] is final
            and type(x["through"]) is int
            and x["through"] == through
            and x["field_supervision_approved"]
            is x["transfer_certified"]
            is x["unrestricted_training"]
            is False
            and not x["files"],
            "Wrong parent certificate",
        )
        _Archive(ROOT / name, x).close()
        return x

    ml = view("ml", digest, "masked_learning_fields")
    check(
        ml["parents"].keys() == {ac}
        and ml.keys()
        == {
            "code",
            "counts",
            "files",
            "final",
            "joint_conditioning_approved",
            "parents",
            "protocol",
            "routes",
            "selection_sha256",
            "through",
            "training_approved",
            "transfer_certified",
            "unrestricted_training",
            "use",
        }
        and ml["joint_conditioning_approved"] is False
        and all(ml["code"].get(k) == v for k, v in code(masks, reader_schema).items()),
        "Changed ML schema or authority",
    )
    aa = certificate(ac, ml["parents"][ac], "allocation")
    a = view("allocation", aa["parents"][names["allocation"]], "conditional_fields_and_bounds")
    la = certificate(lc, a["parents"][lc], "local")
    local = view("local", la["parents"][names["local"]], "conditional_cells_only")
    b = view("base", local["parents"][stage], "masked_layout_only")
    stamp0 = open_receipt(cert, local["parents"][cert], use="scope_integrity_and_coverage_only")
    original = _Archive(ROOT / cert, stamp0)
    for name in stamp0["files"]:
        original.read(name)
    original.close()
    check(
        a["parents"].keys() == {lc}
        and local["parents"].keys() == {stage, cert}
        and stamp0["parents"] == {stage: pins[stage]}
        and stamp0["final"] is final
        and stamp0["transfer_certified"] is stamp0["unrestricted_training"] is False,
        "Wrong source certificate",
    )
    for att, source, kind, field in (
        (aa, a, "allocation", "fields"),
        (la, local, "local", "local_counts"),
    ):
        name = names[kind]
        fields.equal(att["parents"], {name: pins[name], **source["parents"]})
        fields.equal(att["counts"]["routes"], source["routes"])
        fields.equal(att["counts"][field], source["counts"]["all"])
        fields.equal(ml["routes"], source["routes"])
    fields.equal(aa["counts"]["issued"], la["counts"]["issued"])
    ext = "extraction" + suffix
    extract = open_receipt(ext, b["parents"][ext], use="private_review_only")
    members = open_receipt("membership", extract["parents"]["membership"])
    fields.equal(extract["counts"]["calls"], through)
    if final:
        census = b["census"]
        check(
            census["eligible"] == census["attempted"]
            and census["pairs_required"] == census["pairs_attempted"],
            "Unfinished extraction",
        )
    archives = {
        kind: _Archive(ROOT / names[kind], q)
        for kind, q in (("base", b), ("local", local), ("allocation", a), ("ml", ml))
    }
    return archives, pins, members, aa["counts"]["issued"]


def _primary(members):
    selected = {address(row): row for row in primary()}
    fields.equal(len(selected), members["counts"]["primary_pages"])
    for line in io.BytesIO(
        read_checked(ROOT / "membership" / "pages.jsonl", members["files"]["pages.jsonl"])
    ):
        m = _decode(line)
        s = selected.pop(address(m), None)
        check(s and m["training_approved"] is m["transfer_approved"] is False, "Non-primary source")
        common = {
            "sha256",
            "page_index",
            "split",
            "owner",
            "raster_sha256",
            "role",
            "use",
            "raster_only",
        }
        fields.equal({h: m[h] for h in common}, {h: s[h] for h in common})
        yield m
    check(not selected, "Missing source memberships")


def _joined(row, m, item, a, x, hashes, final):
    """Match issued and withheld rows back to the full selection, including protected cohorts."""
    k = address(row)
    ident = {n: row[n] for n in _IDS}
    names = (_IDS - {"proposal_sha256"}) | {"role", "use", "annotation_holds", "raster_sha256"}
    fields.equal({h: m[h] for h in names}, {h: row[h] for h in names})
    scope = item["scope"]
    check(
        type(k[1]) is type(row["logical_index"]) is int
        and min(k[1], row["logical_index"]) >= 0
        and _digest(k[0])
        and all(type(row[n]) is bool for n in ("prior_reader_block", "benchmark24_block"))
        and scope in {"base", "local", "held"}
        and item["training_approved"] is False
        and (scope == "held")
        == bool(item["remaining"])
        == (item["owner"] is None)
        == (item["target"] is None)
        and (scope == "base")
        == (row["target"] is not None)
        == (row["route"] in {"measurements", "joint"})
        and (item["trace"] is not None) == (row["route"] == "review")
        and (scope != "local" or row["route"] == "review")
        and row["training_approved"] is (row["route"] == "joint")
        and (row["route"] != "joint" or (final and row["joint_gaps"] == []))
        and all(
            row[name] is False
            for name in (
                "clerk_approved",
                "transfer_approved",
                "packet_inheritance_approved",
                "caption_reuse_approved",
                "unmasked_training_approved",
                "unseen_evaluation_approved",
            )
        ),
        "Invalid scope transition",
    )
    fields.equal(
        item,
        dict(
            **ident,
            scope=scope,
            training_approved=False,
            parent_row_sha256=hashes[0],
            parent_route=row["route"],
            role=row["role"],
            use=row["use"],
            **{n: item[n] for n in ("owner", "target", "trace", "remaining")},
        ),
    )
    for d, h in ((a, hashes[1]), (x, hashes[2])):
        fields.equal(
            d,
            dict(
                **ident,
                scope=scope,
                training_approved=False,
                parent_sha256=h,
                trace=d["trace"],
                target=d["target"],
            ),
        )
        check((scope == "held") == (d["trace"] is None) == (d["target"] is None), "Held ML payload")
    if scope != "held":
        check(
            _digest(row["proposal_sha256"])
            and row["split"] in ("train", "expansion")
            and row["use"] == "bill"
            and row["role"] in ("F", "R", "L")
            and row["annotation_lane"] in _LANES
            and all(
                type(row[h]) is str and row[h]
                for h in ("split_group_id", "isolation_group_id", "pdf_id")
            )
            and m["annotation_holds"] == []
            and m["development_eligible"] is (row["annotation_lane"] == "development")
            and m["annotation_eligible"] is True
            and m["shipment_boundaries"] == []
            and (row["annotation_lane"] == "known_form" or m["isolation_boundaries"] == [])
            and row["source_decision"] == "bill_measured"
            and (row["role"] == "F") == (row["logical_index"] == 0)
            and (scope == "local") == bool(row["blocks"]),
            "Restricted or unsupported training population",
        )
    return ident


def _payload(p, ident, level, view, final, support=None):
    expected = dict(
        **ident,
        view=view,
        protocol=_PROTOCOL[level],
        training_approved=view == "joint",
        field_supervision_approved=final,
        loss_weight=1 if final else None,
        missing_state="[UNLABELED]",
        transfer_approved=False,
        unmasked_training_approved=False,
        clerk_approved=False,
        text_reuse_approved=False,
    )
    extra = {"targets"}
    if level != "base":
        expected.update(
            packet_inheritance_approved=False, inventory_approved=False, scope_sha256=support
        )
    if level in {"allocation", "ml"}:
        extra.update(("bounds", "drawn"))
    if level == "ml":
        expected["joint_conditioning_approved"] = False
        extra.update(("border_present", "divider_present"))
    fields.equal({k: v for k, v in p.items() if k not in extra}, expected)
    check(p.keys() == expected.keys() | extra, "Missing ML maps")
    return masks.validate(p["targets"])


def _records(archives, members, final):
    base, local, alloc, ml = (archives[k] for k in ("base", "local", "allocation", "ml"))
    streams = (
        base.rows("manifest.jsonl"),
        local.rows("index.jsonl"),
        alloc.rows("index.jsonl"),
        ml.rows("index.jsonl"),
    )
    last = None
    issued = 0
    for m, (row, rh), (item, lh), (a, ah), (x, _) in zip(_primary(members), *streams, strict=True):
        check(last is None or last < address(row), "Unordered primary roster")
        last = address(row)
        ident = _joined(row, m, item, a, x, (rh, lh, ah), final)
        scope = item["scope"]
        proof = None
        if item["trace"] is not None:
            rec = local.pop("proofs", item["trace"])
            proof = rec["proof"]
            fields.equal(
                rec,
                dict(
                    sha256=last[0],
                    page_index=last[1],
                    training_approved=False,
                    proof=proof,
                    proposal_sha256=row["proposal_sha256"],
                    remaining=item["remaining"],
                ),
            )
        if scope == "held":
            yield row, scope, None
            continue
        if scope == "base":
            fields.equal(row["target"], item["target"])
            p = base.pop(row["route"], item["target"])
            data = _payload(p, ident, "base", row["route"], final)
        else:
            p = local.pop("cells", item["target"])
            data = _payload(p, ident, "local", "conditional_cells", final, sha(encode(proof)))
            check(proof["target_sha256"] == sha(encode(data)), "Local proof not attached")
        check(item["owner"] == archives[scope].path.name, "Detached target owner")
        support = alloc.pop("support", a["trace"], issued)
        parent = alloc.pop("fields", a["target"], issued)
        prior = _payload(
            parent, ident, "allocation", "conditional_allocation", final, a["trace"]["sha256"]
        )
        trace = ml.pop("evidence", x["trace"], issued)
        payload = ml.pop("fields", x["target"], issued)
        new = _payload(payload, ident, "ml", "conditional_fields", final, x["trace"]["sha256"])
        check(
            data["region_order"] == prior["region_order"] == new["region_order"]
            and address(support) == last
            and type(support["page_index"]) is int
            and support["parent_target_sha256"] == sha(encode(data)),
            "Changed parent target",
        )
        fields.equal(
            trace,
            dict(
                sha256=last[0],
                page_index=last[1],
                training_approved=False,
                parent_target_sha256=a["target"]["sha256"],
                parent_support_sha256=a["trace"]["sha256"],
                observations=trace["observations"],
                diagnostics=trace["diagnostics"],
            ),
        )
        issued += 1
        yield row, scope, (data, proof, parent, support, payload, trace)


_SCALARS = {
    f"{kind}/{k}": spec
    for kind, schema in (
        ("control", masks.CONDITION),
        ("page", masks.PAGE),
        ("region", masks.REGION),
        *((name, masks.COLUMN) for name in masks.TABLES),
    )
    for k, spec in schema.items()
}
_METRICS = _SCALARS | {
    f"region/{k}": None
    for k in (
        "typed",
        "box",
        "typed_box",
        "typed_box_print",
        "known_heads",
        "all_borders",
        "all_border_present",
        "complete_binary",
        "complete",
    )
}
_METRICS.update(
    {
        "region/borders": masks.RULES,
        "region/border_present": bool,
        **{"region/border_present_" + s: bool for s in masks.SIDES},
    }
)
for _name in masks.TABLES:
    _METRICS[_name + "/x_start_on_used"] = None
    _METRICS[_name + "/closed_width"] = set(map(str, range(masks.TRACK_COUNT + 1)))
    _METRICS.update({f"{_name}/slot{i}_used": bool for i in range(masks.TRACK_COUNT)})
    _METRICS.update({f"{_name}/internal_{h}": masks.RULES for h in masks.DIVIDERS})


def _classes(rule):
    if rule is bool:
        return ("False", "True")
    return rule if isinstance(rule, set) else ()


def _sheet(d, drawn):
    """Count scalar and within-cell intersections from active, named slots."""
    slots = fields._slots(d)
    c = Counter(pages=1, proposed=len(slots), drawn=sum(map(len, drawn.values())))

    def add(name, v):
        if v is not None:
            c[name] += 1
            if type(v) in (str, bool):
                c[name, str(v)] += 1

    for prefix, t in (("control", d["conditioning"]), ("page", d["page"])):
        for k, v in t["values"].items():
            add(prefix + "/" + k, v)
    for rid, v in slots.items():
        heads = {h for h, x in v.items() if x is not None}
        if not heads:
            continue
        c["cells"] += 1
        for h in heads:
            add("region/" + h, v[h])
        box = set(masks.XY) <= heads
        typed = heads >= fields._TYPES
        c["region/known_heads"] += len(heads)
        c["region/box"] += box
        c["region/typed"] += typed
        c["region/typed_box"] += box and typed
        c["region/typed_box_print"] += (
            box and typed and {"static_chrome_kind", "caption_placement"} <= heads
        )
        c["region/complete"] += heads == masks.REGION.keys()
        fine = 0
        for side in masks.SIDES:
            weight = v["border_" + side]
            if weight is None and side not in drawn.get(rid, {}):
                continue
            add("region/borders", weight)
            fine += weight is not None
            add("region/border_present", weight != "none")
            add("region/border_present_" + side, weight != "none")
        all_sides = fine + len(drawn.get(rid, {})) == 4
        c["region/all_borders"] += fine == 4
        c["region/all_border_present"] += all_sides
        c["region/complete_binary"] += all_sides and len(heads) - fine == len(masks.REGION) - 4
    for table, track in d["tables"].items():
        for i, col in enumerate(track):
            v = col["values"]
            for h, x in v.items():
                add(table + "/" + h, x)
            add(f"{table}/slot{i}_used", v["used"])
            if v["used"] is True:
                add(table + "/x_start_on_used", v["x_start"])
                if i:
                    for h in masks.DIVIDERS:
                        add(table + "/internal_" + h, v[h])
        if c[table + "/used"] == len(track):
            add(table + "/closed_width", str(c[table + "/used", "True"]))
    return c


def _metrics(observed, c, expected):
    check(observed.keys() == expected.keys(), "Changed coverage fields")
    for k, spec in expected.items():
        fields.equal(observed[k]["supported"], c[k])
        if classes := _classes(spec):
            fields.equal(observed[k]["class_histogram"], {name: c[k, name] for name in classes})


class _LaneSupport:
    """Detect class contrasts that disappear when lanes or repeated forms are separated.

    Two groups are the minimum to observe the same class outside the group
    in which it was seen. This is a count diagnostic, never a quality grant.
    Interior divider classes exclude padding and the structural first column.
    """

    _labels: ClassVar = {
        h: tuple(sorted(set(_classes(rule)) - {"[EMPTY]"}))
        for h, rule in _METRICS.items()
        if _classes(rule)
        and (
            h.startswith(("control/", "page/", "region/"))
            or "/internal_" in h
            or h.endswith("/used")
        )
    }

    def __init__(self):
        self.groups = {
            lane + suffix: defaultdict(Counter) for lane in _LANES for suffix in ("", "/F")
        }

    def observe(self, lane, role, group, sheet):
        strata = [self.groups[lane]]
        if role == "F":
            strata.append(self.groups[lane + "/F"])
        for key, n in sheet.items():
            if type(key) is tuple and key[0] in self._labels:
                check(key[1] in self._labels[key[0]] and n > 0, "Invalid lane contrast")
                for counts in strata:
                    counts[key][group] += n

    @staticmethod
    def _summary(histograms):
        seen = sum(bool(x) for x in histograms.values())
        replicated = sum(len(x) > 1 for x in histograms.values())
        if seen < 2:
            status = "single_class" if seen else "unobserved"
        elif replicated < 2:
            status = "contrast_depends_on_single_groups"
        else:
            status = "multiple_classes_replicated"
        return dict(
            status=status,
            classes={
                name: dict(
                    observations=sum(c.values()),
                    groups=len(c),
                    largest_group=max(c.values(), default=0),
                )
                for name, c in histograms.items()
            },
        )

    def report(self, total):
        result = {
            cut: {
                h: self._summary({v: groups[h, v] for v in labels})
                for h, labels in self._labels.items()
            }
            for cut, groups in self.groups.items()
        }
        for h, labels in self._labels.items():
            for v in labels:
                n = sum(result[lane][h]["classes"][v]["observations"] for lane in _LANES)
                fields.equal(n, total[h, v])
        return result


def _reports(level, arc, ml, tallies, issued):
    bills = _decode(arc.read("bills.jsonl"))
    view = bills["breakdown"]["eligible"]["combined"]
    fields.equal(view["tiers"]["issued"], issued)
    coverage = _decode(arc.read("coverage.jsonl"))
    rich = _decode(ml.read("richness_" + level + ".jsonl"))
    check(
        bills["training_approved"]
        is bills["transfer_approved"]
        is coverage["training_approved"]
        is rich["training_approved"]
        is False,
        "Unauthorized report",
    )
    total = tallies["all"]
    for field in ("complete", "typed", "box", "typed_box", "typed_box_print", "known_heads"):
        fields.equal(view["cells"][field], total["region/" + field])
    for name in ("cells", "proposed"):
        fields.equal(view["cells"][name], total[name])
    _metrics(coverage["breakdown"]["all"]["fields"], total, _SCALARS)
    check(rich["breakdown"].keys() == tallies.keys(), "Changed richness populations")
    for cut, out in rich["breakdown"].items():
        c = tallies[cut]
        for k, metric in (
            ("proposed", "proposed"),
            ("active", "cells"),
            ("supplementary_drawn", "drawn"),
        ):
            fields.equal(out[k]["total"], c[metric])
        fields.equal(out["pages"], c["pages"])
        _metrics(out["fields"], c, _METRICS)


def _audit(ar, members, issued, final):
    routes, lanes, binary, roles = Counter(), Counter(), Counter(), Counter()
    contrasts = _LaneSupport()
    cuts = defaultdict(Counter)
    levels = {k: defaultdict(Counter) for k in ("local", "allocation", "ml")}
    exposure = Counter()
    docs = set()
    groups = set()
    for row, scope, values in _records(ar, members, final):
        lane, role = row["annotation_lane"], row["role"]
        routes[scope] += 1
        check(
            lane
            in _LANES
            | {
                "fixed",
                "validation",
                "transfer_reserve",
                "acceptance_reserve",
                "local_only",
                "sparse_review",
            },
            "Unexpected source lane",
        )
        lanes[lane] += 1
        if values is None:
            continue
        try:
            counts, maps = fields.validate(row, *values)
        except ValueError as exc:
            raise ValueError(f"Bad ML evidence at primary ordinal {lanes.total() - 1}") from exc
        binary.update(maps)
        data, _, parent, _, payload, _ = values
        for cut in ("all", role, scope, lane, row["split"]):
            cuts[cut].update(counts)
        for level, d, drawn in (
            ("local", data, {}),
            ("allocation", parent["targets"], parent["drawn"]),
            ("ml", payload["targets"], payload["drawn"]),
        ):
            sheet = _sheet(d, drawn)
            if level == "ml":
                contrasts.observe(lane, role, row["isolation_group_id"], sheet)
            for cut in ("all", role, scope, role + "/" + scope):
                levels[level][cut].update(sheet)
        docs.add(row["pdf_id"])
        groups.add(row["isolation_group_id"])
        roles[role] += 1
        exposure[
            "flagged" if row["prior_reader_block"] or row["benchmark24_block"] else "unflagged"
        ] += 1
    ml = ar["ml"]
    check(roles.total() > 0, "No issued page")
    fields.equal(ml.receipt["routes"], routes)
    fields.equal(ml.receipt["counts"], cuts)
    fields.equal(ar["base"].receipt["census"]["lanes"], lanes)
    fields.equal(ar["base"].receipt["census"]["pages"], lanes.total())
    population = dict(
        pages=roles.total(),
        bill_starts=roles["F"],
        riders=roles["R"],
        terms=roles["L"],
        bills_touched=len(docs),
        isolation_groups=len(groups),
    )
    fields.equal({k: issued[k] for k in population}, population)
    for level, tallies in levels.items():
        _reports(level, ar[level], ml, tallies, issued)
    for a in ar.values():
        a.close()
    c = levels["ml"]["all"]
    fields.equal(
        sum(
            binary["border/" + side + "/" + state]
            for side in masks.SIDES
            for state in ("True", "False")
        ),
        c["region/border_present"],
    )
    fields.equal(
        sum(
            binary[table + "/" + head + "/" + state]
            for table in masks.TABLES
            for head in masks.DIVIDERS
            for state in ("True", "False", "None")
        ),
        roles.total() * len(masks.TABLES) * masks.TRACK_COUNT * len(masks.DIVIDERS),
    )
    states = {
        h: dict(
            masked=roles.total() - c["control/" + h],
            **{v: c["control/" + h, v] for v in _classes(rule)},
        )
        for h, rule in masks.CONDITION.items()
    }
    return dict(
        routes=routes,
        roster=lanes,
        exposure=exposure,
        issued=population,
        binary=binary,
        controls=states,
        class_support_by_lane=contrasts.report(c),
        support={k: v for k, v in c.items() if type(k) is str},
        deltas={k: n for k, n in cuts["all"].items() if not k.startswith(("veto/", "freight/"))},
    )


def run(mode, through, digest, final):
    pins = code(*modules())
    check(mode in ("build", "verify"), "Unknown mode")
    try:
        ar, parents, members, issued = _open(through, digest, final)
        counts = _audit(ar, members, issued, final)
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise ValueError("Malformed ML archive") from error
    for name, h in parents.items():
        read_checked(ROOT / name / "summary.json", h)
    check(pins == code(*modules()), "Changed postflight code")
    dest = directory(through, final)
    check(
        not dest.is_symlink() and (not dest.exists() or _inventory(dest) <= {"summary.json"}),
        "Foreign certificate files",
    )
    report = dict(
        protocol="r38_ml_postflight_v1",
        use="serialized_ml_integrity_only",
        through=through,
        final=final,
        parents=parents,
        code=pins,
        files={},
        selection_sha256=PARENT,
        counts=counts,
        training_approved=False,
        field_supervision_approved=False,
        joint_conditioning_approved=False,
        transfer_certified=False,
        unrestricted_training=False,
    )
    pin = save(mode, dest / "summary.json", encode(report))
    print(
        json.dumps(
            dict(receipt=pin, routes=counts["routes"], controls=counts["controls"]), sort_keys=True
        )
    )
    return pin


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    parser.add_argument("--final", action="store_true")
    run(**vars(parser.parse_args()))
