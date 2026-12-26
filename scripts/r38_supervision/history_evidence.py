"""Private post-reading evidence. Never infer ownership from a string match.

All locations use the selected original SHA, zero-based original page index and
Paddle line index. Half-open offsets are Python Unicode code points in unedited
line text. Historical targets and raw text stay behind their pinned references.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Any

from scripts.r38_supervision.store import check as require
from scripts.r38_supervision.store import sha

Row = dict[str, Any]
# Frozen R37 recovery diagnostic. This is a minimum for proposing identifiers,
# never a validity or ownership test.
MIN_IDENTIFIER = 4
NON_ID = re.compile("[^A-Z0-9]")


def normalize(text: str) -> str:
    return NON_ID.sub("", text.upper())


def identifiers(target: Row) -> list[tuple[str, str, str]]:
    """Keep absent paths distinct from repeated, identical target values."""
    facts = []
    if "billOfLadingNumber" in target:
        facts.append(("bill", "billOfLadingNumber", target["billOfLadingNumber"]))
    for i, unit in enumerate(target.get("containerInformation", [])):
        base = f"containerInformation[{i}]"
        if "equipmentIdentifier" in unit:
            facts.append(("equipment", base + ".equipmentIdentifier", unit["equipmentIdentifier"]))
        for j, value in enumerate(unit.get("sealNumbers", [])):
            facts.append(("seal", f"{base}.sealNumbers[{j}]", value))
    require(all(isinstance(v, str) and v for _, _, v in facts), "Invalid identifier type")
    return [(kind, path, normalize(value)) for kind, path, value in facts]


def native_fingerprint(pages: list[Row]) -> str:
    # Exact R30 Paddle serialization, including blank detections and original order.
    payload = [
        (
            p["index"],
            p["width"],
            p["height"],
            [(r["index"], r["text"], r["box"]) for r in p["regions"]],
        )
        for p in pages
    ]
    return sha(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode())


def snapshot(page: Row) -> Row:
    return {
        "index": page["page_index"],
        "width": page["width"],
        "height": page["height"],
        "regions": [
            {"index": line["index"], "text": line["text"], "box": line["bbox"]}
            for line in page["lines"]
        ],
    }


def verify_native(pages: dict[int, Row], native: Row, proof: Row) -> dict[tuple[int, int], str]:
    require(
        proof["documentId"] == native["documentId"]
        and proof["sourceFingerprint"]
        == native["nativeFingerprint"]
        == native_fingerprint(native["pages"]),
        "R30 native identity or fingerprint mismatch",
    )
    index = {}
    seen = set()
    for p in native["pages"]:
        i = p["index"]
        require(i not in seen, "Repeated historical page")
        seen.add(i)
        if i in pages:
            require(snapshot(pages[i]) == p, "R30 native page does not match selected OCR")
        for r in p["regions"]:
            key = i, r["index"]
            require(key not in index, "Duplicate historical native index")
            index[key] = r["text"]
    require(pages.keys() <= seen, "Selected page missing from R30")
    return index


def span(page: int, index: int, start: int, end: int) -> Row:
    return {"page_index": page, "native_idx": index, "start": start, "end": end}


def proof_occurrences(
    pages: dict[int, Row], native: Row, proof: Row
) -> tuple[list[Row], dict[str, list[tuple[str, Row | None]]], Counter]:
    """Check all proof boundaries. Export whole edits on primary F/R only.

    An excluded occurrence can veto uniqueness. It never supplies a location,
    text or an owner. In particular a multi-line edit is not split at a boundary.
    """
    index = verify_native(pages, native, proof)
    evidence = []
    replacements = defaultdict(list)
    counts = Counter()
    seen = set()
    for n, edit in enumerate(proof["proof"]):
        require(edit["owner"] not in seen and bool(edit["spans"]), "Invalid proof identity")
        seen.add(edit["owner"])
        spans = []
        prior = []
        owners = set()
        for s in edit["spans"]:
            i, j, lo, hi = s["page"], s["region"], s["start"], s["end"]
            require(
                all(type(x) is int and x >= 0 for x in (i, j, lo, hi))
                and (i, j) in index
                and lo < hi <= len(index[i, j])
                and index[i, j][lo:hi] == s["expected"],
                "Unverified R30 native span",
            )
            prior.append(s["expected"])
            if i not in pages:
                counts["unselected_spans"] += 1
            elif pages[i]["role"] == "L":
                counts["legal_spans"] += 1
            else:
                require(pages[i]["role"] in ("F", "R"), "Unauthorized proof page role")
                counts["face_rider_spans"] += 1
                owners.add(tuple(pages[i]["owner"]))
                spans.append(span(i, j, lo, hi))
        occurrence = None
        if len(spans) == len(prior) and len(owners) == 1:
            occurrence = {"edit_index": n, "owner": list(owners.pop()), "spans": spans}
            evidence.append({**occurrence, "proof_owner": edit["owner"]})
            counts["selected_edits"] += 1
        else:
            counts["excluded_edits"] += 1
        replacements[normalize(edit["text"])].append((normalize("".join(prior)), occurrence))
    return evidence, replacements, counts


def gold_proposals(
    target: Row, before: Row, replacements: dict[str, list[tuple[str, Row | None]]]
) -> list[Row]:
    legacy = {path: value for _, path, value in identifiers(before)}
    facts = identifiers(target)
    counts = Counter(v for _, _, v in facts)
    out = []
    for kind, path, value in facts:
        matches = replacements.get(value, [])
        prior = {old for old, _ in matches}
        hits = [loc for _, loc in matches if loc is not None]
        status = "proposal"
        agreement = "not_testable"
        reasons = []
        if len(value) < MIN_IDENTIFIER:
            status = "short_target"
            hits = []
        elif not matches:
            status = "missing_edit"
        elif len(prior) > 1:
            status = "ambiguous_original"
        elif len(next(iter(prior))) < MIN_IDENTIFIER:
            status = "short_original"
        elif not hits:
            status = "outside_scope"
        elif len({tuple(h["owner"]) for h in hits}) != 1:
            status = "ambiguous_start"
        else:
            if path not in legacy:
                agreement = "path_missing"
            elif legacy[path] in prior:
                agreement = "agrees"
            else:
                agreement = "disagrees"
            if agreement != "agrees":
                reasons.append("r27_" + agreement)
        if status != "proposal":
            reasons.append(status)
        if counts[value] > 1:
            reasons.append("duplicate_target_value")
        out.append(
            {
                "kind": kind,
                "path": path,
                "status": status,
                "reasons": reasons,
                "occurrences": hits,
                "proposed_start": hits[0]["owner"][1]
                if status == "proposal" and counts[value] == 1
                else None,
                "r27_same_path": agreement,
                "corroborated_control": status == "proposal" and not reasons,
            }
        )
    return out


def silver_view(page: Row, attached: dict[int, Row] | None) -> str:
    """Inspect the old OCR view, but never project by old line number."""
    if attached is None:
        return "no_attached_ocr"
    old = attached.get(page["page_index"])
    if old is None:
        return "page_not_attached"
    if old == snapshot(page):
        return "native_exact"
    # Some earlier exports trimmed whitespace, removed blanks and sorted lines.
    # Distinguish such evidence from byte-identical native evidence.
    old_pairs = Counter(
        (r["text"].strip(), tuple(r["box"])) for r in old["regions"] if r["text"].strip()
    )
    pairs = Counter(
        (r["text"].strip(), tuple(r["bbox"])) for r in page["lines"] if r["text"].strip()
    )
    if (old["width"], old["height"]) == (page["width"], page["height"]) and old_pairs == pairs:
        return "same_nonblank_text_boxes"
    return "different_view"


def _raw_bounds(text: str, offset: int, needle: str) -> tuple[int, int] | None:
    """Project a normalized identifier back to unmodified Unicode code points."""
    positions = [i for i, ch in enumerate(text) for _ in normalize(ch)]
    start, end = positions[offset], positions[offset + len(needle) - 1] + 1
    # Uppercasing one Unicode character can yield multiple letters.
    return (start, end) if normalize(text[start:end]) == needle else None


def _locate(value: str, lines: list[tuple[Row, Row, str]]) -> Row:
    hits = []
    legal = unmappable = 0
    if value:
        for page, line, normalized in lines:
            start = normalized.find(value)
            while start != -1:
                bounds = _raw_bounds(line["text"], start, value)
                if page["role"] == "L":
                    legal += 1
                elif bounds is None:
                    unmappable += 1
                else:
                    lo, hi = bounds
                    text = line["text"]
                    embedded = (lo > 0 and text[lo - 1].isalnum()) or (
                        hi < len(text) and text[hi].isalnum()
                    )
                    hits.append(
                        {
                            "owner": page["owner"],
                            "spans": [span(page["page_index"], line["index"], lo, hi)],
                            "embedded": embedded,
                            "view": page["view"],
                        }
                    )
                start = normalized.find(value, start + 1)
    return {"occurrences": hits, "legal_hits": legal, "unmappable_hits": unmappable}


def silver_proposals(target: Row, pages: dict[int, Row], starts: list[int]) -> list[Row]:
    """One historical target per file, never one copy per start.

    Retain weak and conflicting hits for review. A provisional link requires a
    unique bill-number anchor in this selection and a compatible local hit.
    """
    require(
        all(p["role"] in ("F", "R", "L") and p["owner"][1] in starts for p in pages.values()),
        "Silver hit outside selected bill scope",
    )
    lines = [
        (p, r, normalize(r["text"]))
        for p in pages.values()
        for r in p["lines"]
        if r["text"].strip()
    ]
    facts = identifiers(target)
    counts = Counter(v for _, _, v in facts)
    out = []
    for kind, path, value in facts:
        evidence = _locate(value, lines)
        hits = evidence["occurrences"]
        owners = {hit["owner"][1] for hit in hits}
        reasons = []
        if len(value) < MIN_IDENTIFIER:
            reasons.append("short_target")
        if counts[value] > 1:
            reasons.append("duplicate_target_value")
        if not hits:
            reasons.append("no_face_rider_hit")
        elif len(owners) > 1:
            reasons.append("ambiguous_start")
        elif not any(not hit["embedded"] and hit["view"] != "different_view" for hit in hits):
            reasons.append("embedded_or_conflicting_view")
        out.append(
            {
                "kind": kind,
                "path": path,
                "reasons": reasons,
                **evidence,
                "proposed_start": next(iter(owners)) if not reasons else None,
            }
        )
    anchor = next((r["proposed_start"] for r in out if r["kind"] == "bill"), None)
    for row in out:
        proposal = row["proposed_start"]
        if proposal is not None:
            if anchor is None:
                row["reasons"].append("no_unambiguous_bill_anchor")
            elif proposal != anchor:
                row["reasons"].append("bill_anchor_conflict")
        if row["reasons"]:
            row["proposed_start"] = None
        row["status"] = "proposal" if not row["reasons"] else "unresolved"
    return out
