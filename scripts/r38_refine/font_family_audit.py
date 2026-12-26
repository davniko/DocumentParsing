"""Reproduce the A1 coverage audit offline, using a pinned audit-NNNNN receipt.

Run python -m scripts.r38_refine.font_family_audit --through N --sha256 AUDIT_HASH
from project root. Add --bases only for private review of the full PDFium BaseFont
inventory, including unknown and undecodable names. No OCR text is returned.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from io import BytesIO

from scripts.r38_supervision import store
from scripts.r38_supervision.store import address, check, encode, read_checked, sha

from . import font_family


def inventory(pages):
    """Keep character-weighted and name-only majorities separate."""
    counts = Counter()
    names = defaultdict(Counter)
    majority = Counter()
    for p in pages:
        counts["pages"] += 1
        detail = font_family.votes(p, None)
        name = detail["observed_base_majority"]
        if name:
            majority[name] += 1
            _, family, category = font_family.classify(name)
            counts["observed_base_majority"] += 1
            counts["named_" + category] += 1
            if family:
                counts["named_" + family] += 1
                counts["named_lost_after_clipping"] += detail["mapped_majority"] is None
        if p["declared_family"]:
            counts["literal_majority"] += 1
        if detail["mapped_majority"]:
            counts["mapped_majority"] += 1
            counts["pooled_without_named_majority"] += name is None
            counts["mapped_" + detail["mapped_majority"]] += 1
        seen = set()
        for f, a in zip(p["fonts"], detail["attributions"], strict=True):
            raw = f["native"]["base"] if f["native"] else None
            key = encode(raw)
            names[key].update(
                font_instances=1,
                pages=int(key not in seen),
                in_frame_chars=f["nonspace_chars"],
                clipped_chars=f["clipped_chars"],
            )
            seen.add(key)
            counts["instances_" + a["category"]] += 1
    counts["distinct_observed_majorities"] = len(majority)
    counts["distinct_raw_bases"] = len(names)
    rows = []
    for key, c in sorted(names.items()):
        raw = json.loads(key)
        base, family, category = font_family.classify(raw)
        counts["bases_" + category] += 1
        rows.append(dict(raw=raw, normalized_base=base, family=family, category=category, **c))
    return counts, rows, majority


def _receipt(root, pin, use):
    info = json.loads(read_checked(root / "summary.json", pin))
    check(
        info["training_approved"] is False
        and info["selection_sha256"] == store.PARENT
        and info["use"] == use,
        "Unrelated or approved release",
    )
    return info


def _measurement(root, files, ref):
    if ref is None:
        return None
    name = ref["file"]
    check(
        name in files
        and re.fullmatch(r"measurements/[0-9]+\.jsonl", name)
        and ref["offset"] >= 0
        and ref["length"] > 0,
        "Unbound measurement shard",
    )
    with (root / name).open("rb") as stream:
        stream.seek(ref["offset"])
        raw = stream.read(ref["length"])
    check(len(raw) == ref["length"] and sha(raw) == ref["sha256"], "Detached measurement row")
    return json.loads(raw)


def audit_counts(result, parsed_bill):
    c = Counter(pages=1, parsed_bills=int(parsed_bill))
    c["outcome_" + result["reason"]] = 1
    if parsed_bill:
        prior = result["prior_base_font_family"] is not None
        current = result["family_mask"]
        c.update(
            literal_before_reader=int(result["declared_family"] is not None),
            prior_active=int(prior),
            mapped=int(result["mapped_majority"] is not None),
            visible=int(result["visible_majority"] is not None),
            reader_conflicts=int(result["reader_conflict"]),
            visible_conflicts=int(
                result["reader_conflict"] and result["visible_majority"] is not None
            ),
            capture_tensions=int(result["capture_tension"]),
            active_capture_tensions=int(result["capture_tension"] and current),
            retained=int(prior and current),
            withdrawn=int(prior and not current),
            added=int(not prior and current),
            active=int(current),
        )
        if current:
            c["active_" + result["base_font_family"]] = 1
    else:
        check(result["base_font_family"] is None and not result["family_mask"], "Scope leak")
    return c


def run(through, digest, bases=False):
    check(type(through) is int and through > 0, "Invalid release number")
    pins = store.code(sys.modules[__name__], *font_family.modules())
    index = font_family.Index()
    summary, names, majority = inventory(index.pages.values())
    root = store.ROOT / f"audit-{through:05d}"
    review = store.ROOT / f"extraction-{through:05d}"
    info = _receipt(root, digest, "private_measurements_only")
    parent = info["parents"][review.name]
    original = _receipt(review, parent, "private_review_only")
    check(
        original["parents"]["vectors"] == font_family.VECTORS
        and original["parents"]["membership"] == info["parents"]["membership"]
        and original["counts"]["calls"] == through,
        "Wrong extraction parent",
    )
    rows = store.table(root, "pages.jsonl", info["files"])
    pages = {address(p): p for p in rows}
    check(
        len(rows) == len(pages) and pages.keys() == index.pages.keys(), "Incomplete audit inventory"
    )
    pending = {k for k, p in pages.items() if p["proposal_sha256"] is not None}
    check(len(pending) == original["counts"]["attempted"], "Changed proposal count")
    groups = defaultdict(Counter)
    for raw in BytesIO(
        read_checked(review / "proposals.jsonl", original["files"]["proposals.jsonl"])
    ):
        p = json.loads(raw)
        key = p["source_sha256"], p["source_page_index"]
        ref = pages[key]
        check(
            key in pending
            and ref["training_approved"] is False
            and ref["proposal_sha256"] == p["proposal_sha256"],
            "Duplicate or detached proposal",
        )
        pending.remove(key)
        row = _measurement(root, info["files"], ref["measurement"])
        result = index.analyze(p, row)
        c = audit_counts(result, p["use"] == "bill" and not p["reader_errors"])
        for group in (
            "all",
            "lane/" + ref["annotation_lane"],
            "stratum/" + p["stratum"],
            "role/" + p["role"],
        ):
            groups[group].update(c)
    check(
        not pending and pins == store.code(sys.modules[__name__], *font_family.modules()),
        "Audit inputs changed",
    )
    result = dict(
        training_approved=False,
        code=pins,
        addendum=font_family.ADDENDUM_PIN,
        fonts=font_family.FONTS,
        audit=digest,
        extraction=parent,
        through=through,
        inventory=summary,
        groups=dict(groups),
    )
    if bases:
        result.update(raw_bases=names, observed_majorities=majority)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    parser.add_argument("--bases", action="store_true")
    print(encode(run(**vars(parser.parse_args()))).decode(), end="")
