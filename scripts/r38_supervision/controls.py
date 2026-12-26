"""Blind-reader checks using R27-corroborated, R30-located identifiers only.

Controls are positive location evidence, never line, field or role assignments.
Call spans only on the private side of validate_response. Neither the spans nor
issues are input to an initial reader or to an automatic retry.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import NamedTuple

from . import history, history_evidence, native, store
from .store import check, encode, sha

# Independent pins from the completed historical and native replays. In
# particular a modified control table plus a rewritten receipt must not pass.
HISTORY_PIN = "3fabf5b0d3961e8981e822e51c2e2e94a56bebabbc9d0ccb06b898995f324d78"
NATIVE_PIN = "9ffeaeffc4b644e798c6efa1c8eb9165342718e79adc2a0d6ac9766bf4ce5577"


class _Location(NamedTuple):
    kind: str
    index: int
    start: int
    end: int


def _raw_hash(page):
    """Reconstruct native.bind's exact payload, ignoring deskew additions only.

    Check the supplied text against the sealed input before slicing it. Using
    page_sha256 alone would trust a stale digest attached to altered line data.
    """
    raw = {
        k: page[k]
        for k in (
            "pdf_id",
            "page_index",
            "n_pages",
            "source_sha256",
            "source_page_index",
            "raster_sha256",
            "page_sha256",
            "ocr_pipeline",
            "clockwise_degrees",
            "raster_only",
            "width_raw",
            "height_raw",
            "effective_dpi",
            "raster_renderer",
            "raster_pdf_rotation",
            "role",
            "use",
            "split",
            "training_approved",
        )
    }
    raw["ocr_lines"] = [
        {
            k: line[k]
            for k in ("native_idx", "text", "box_raw", "polygon_raw", "detection_index", "conf")
        }
        for line in page["ocr_lines"]
    ]
    return sha(encode(raw))


def _locations(db, sources, edits, identifiers):
    """Verify every positive occurrence against its independent edit and owner."""
    catalog = {}
    for row in sources:
        s = row["sha256"]
        check(s not in catalog, "Duplicate history source")
        catalog[s] = row
    proofs = {}
    for edit in edits:
        k = edit["sha256"], edit["edit_index"]
        check(k not in proofs, "Duplicate privacy edit")
        proofs[k] = edit
    fields = set()
    result = defaultdict(list)
    for claim in identifiers:
        if claim.get("corroborated_control") is not True:
            continue
        s = claim["sha256"]
        source = catalog[s]
        start = claim["proposed_start"]
        check(
            claim["version"] == "r34_anonymized"
            and claim["status"] == "proposal"
            and claim["r27_same_path"] == "agrees"
            and claim["reasons"] == []
            and claim["kind"] in ("bill", "equipment", "seal")
            and (s, claim["path"]) not in fields
            and claim["occurrences"]
            and type(start) is int
            and source["starts"] == [start],
            "Ineligible historical control",
        )
        fields.add((s, claim["path"]))
        for occ in claim["occurrences"]:
            proof = proofs[s, occ["edit_index"]]
            check(
                occ["spans"]
                and proof["spans"] == occ["spans"]
                and proof["owner"] == occ["owner"] == [s, start],
                "Unverified control edit",
            )
            for span in occ["spans"]:
                key = s, span["page_index"]
                selected, entry = db.selected[key], db.pages[key]
                check(
                    selected["owner"] == occ["owner"]
                    and selected["use"] == "bill"
                    and selected["role"] in ("F", "R")
                    and selected["artwork"] == "primary"
                    and entry["pdf_id"] == f"{s}.{start}"
                    and all(
                        item["version"] == claim["version"]
                        and item["group_id"] == selected["group_id"]
                        and item["split"] == selected["split"]
                        and item["training_approved"] is False
                        and item["loss_mask"] is False
                        for item in (source, claim, proof)
                    ),
                    "Detached control owner, split or permission",
                )
                result[key].append(
                    _Location(claim["kind"], span["native_idx"], span["start"], span["end"])
                )
    return dict(result), len(fields)


def _mixed_contains(region, loc, text):
    pieces = [s for s in region["mixed_line_splits"] if s["line_id"] == loc.index]
    if len(pieces) != 1:
        return False
    piece = pieces[0]
    bounds = []
    for part in ("clerk", "static"):
        lo, hi = piece[part + "_span"]
        if not (0 <= lo < hi <= len(text) and text[lo:hi] == piece[part + "_text"]):
            return False
        bounds.append((lo, hi))
    (a, b), (c, d) = sorted(bounds)
    return (
        b <= c
        and not (text[:a] + text[b:c] + text[d:]).strip()
        and bounds[0][0] <= loc.start < loc.end <= bounds[0][1]
    )


class Controls:
    """Review-only controls keyed by (original sha256, source_page_index)."""

    def __init__(self):
        db = native.NativeIndex()
        info = store.manifest(history.OUT, [history, history_evidence])
        check(
            sha(encode(info)) == HISTORY_PIN
            and sha((native.OUT / "summary.json").read_bytes()) == NATIVE_PIN
            and info["use"] == "review_after_blind_read_only",
            "Unexpected controls release",
        )
        self._locations, self.n_controls = _locations(
            db, **{k: store.table(history.OUT, k + ".jsonl", info["files"]) for k in history.TABLES}
        )
        expected = sum(
            counts["corroborated"]
            for key, counts in info["counts"].items()
            if key.startswith("gold/")
        )
        check(self.n_controls == expected, "Incomplete control coverage")
        self._pages = db.pages

    def _checked(self, key, page):
        check(
            key == (page["source_sha256"], page["source_page_index"])
            and key in self._pages
            and page["page_index"] == self._pages[key]["logical_index"]
            and page["pdf_id"] == self._pages[key]["pdf_id"],
            "Wrong original or logical page for historical controls",
        )
        locations = self._locations.get(key, ())
        if locations:
            check(_raw_hash(page) == self._pages[key]["record_sha256"], "Changed native page")
        for loc in locations:
            check(
                all(type(i) is int for i in (loc.index, loc.start, loc.end))
                and 0 <= loc.index < len(page["ocr_lines"]),
                "Invalid control address",
            )
            line = page["ocr_lines"][loc.index]
            check(
                line["native_idx"] == loc.index
                and 0 <= loc.start < loc.end <= len(line["text"])
                and line["text"][loc.start : loc.end].strip(),
                "Invalid control span",
            )
            yield loc, line["text"]

    def spans(self, key, page) -> list[dict]:
        """Return all checked occurrences, including repeats and same-line references."""
        return [
            dict(native_idx=x.index, start=x.start, end=x.end, text=text[x.start : x.end])
            for x, text in self._checked(key, page)
        ]

    def issues(self, key, page, parsed) -> list[str]:
        """Independently check the validated assignments. Do not edit the reader's masks."""
        controls = list(self._checked(key, page))
        if not controls:
            return []
        owners = defaultdict(list)
        for region in parsed["regions"]:
            for label in ("static", "clerk", "mixed", "unresolved"):
                for idx in region[label + "_line_ids"]:
                    owners[idx].append((label, region))
        problems = set()
        bill_roles = Counter()
        for loc, text in controls:
            i = loc.index
            if len(owners[i]) != 1:
                problems.add(f"control_owner_count={i}")
                continue
            label, r = owners[i][0]
            if label == "unresolved":
                problems.add(f"control_owner_unresolved={i}")
            elif label == "static" or (label == "mixed" and not _mixed_contains(r, loc, text)):
                problems.add(f"control_outside_clerk={i}")
            if loc.kind == "bill":
                bill_roles[r["semantic_role"]] += 1
        # A bill may recur in a cargo clause, running header or endorsement.
        # Only question the absence of *any* bill-role witness on its cover.
        # Riders need not repeat the cover's dedicated cell.
        if bill_roles and "bl_number" not in bill_roles and page["role"] == "F":
            problems.add("control_bill_without_bl_role")
        return sorted(problems)
