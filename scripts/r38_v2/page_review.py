"""Sheet-only supervision from two independent requests and sealed original evidence.

Both prompts were blind to stage, region coordinates, OCR, masks and prior
answers. They share a model and a raster. Agreement is a necessary check,
never sufficient evidence. Here the object of a claim is the page itself.
A disputed enclosure can neither establish nor disprove a whole-page
network of ruled lines, for instance. Never copy a grid result into a
column slot, a document role into a packet, or a result into another page.

Only conditional V2 records enter the review. The private evidence receipt
binds the two requests, unresized source raster, physical observations and
prior conditioning. It contains no OCR, generated text or personal fields.
"""

from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache
from itertools import pairwise

import cv2
import numpy as np

from scripts.r38_refine import (
    cell_objections,
    defect_scope,
    page_controls,
    page_scope,
    rejected_attributes,
)
from scripts.r38_supervision.store import address, check, encode, read_checked, sha

from . import contract as c
from .claims import Claim
from .review_evidence import DIRECTORY
from .source import eligible

DIGEST = "497dc67eb589f835d1f3d32ef59c14607c4b4265609bf335c722096350cdad9a"
MONEY_DIGEST = "bcbd9a50f1a2f6364c7809fccd1ec04c8cefcae791b9d38a1da3037a0c28fdd5"
_ROLE = "page_role"
_STYLE = "form_style"
_MONEY = "has_freight_table"
_RULES = {_ROLE: "page_review_role", _STYLE: "page_review_style", _MONEY: "page_review_freight"}
_FULL = "full_ruled"
_SEMI = "semi_ruled_horiz"
_OPEN = "borderless_overlay"
_FUNCTION = {
    "primary": "cover_bl",
    "extended": "hybrid_rider",
    "schedule": "continuation_rider",
    "terms": "legal_terms",
}
_STYLE_MAP = {"network": _FULL, "horizontal": _SEMI, "whitespace": _OPEN}
_FIRST = {"grid": True, "panel": False, "none": False}
_SECOND = {"columns": True, "simple": False, "neither": False}
_PRICING = {"rate", "rating", "amount", "currency", "total"}


@lru_cache(maxsize=1)
def _money_panel():
    rows = {}
    seen = set()
    counts = Counter()
    for line in read_checked(DIRECTORY / "money.jsonl", MONEY_DIGEST).splitlines():
        m = json.loads(line)
        key = address(m)
        call = m["challenge"]
        check(
            key not in rows
            and m["training_approved"] is False
            and m["visual"] in _PRICING | {"options", "unclear"}
            and (call is not None) == (m["scope"] == "fresh" and len(m["groups"]) <= 4),
            "Incomplete printed-price inspection",
        )
        if call is not None:
            serial = call["serial"]
            check(
                type(serial) is int
                and serial > 0
                and serial not in seen
                and call["answer"] in _PRICING | {"options", "unclear"},
                "Unbound printed-price challenge",
            )
            seen.add(serial)
        counts[m["scope"]] += 1
        rows[key] = (m, sha(line + b"\n"))
    check(counts == {"fresh": 544, "control": 90} and len(seen) == 49, "Wrong printed-price panel")
    return rows


@lru_cache(maxsize=1)
def _load():
    result = {}
    seen = set()
    for line in read_checked(DIRECTORY / "pages.jsonl", DIGEST).splitlines():
        r = json.loads(line)
        check(address(r) not in result, "Duplicate sheet review")
        check(
            r["parent_sha256"] == "cad250b827cf9fa080d27557c9f747a76cb8420c0fe2ed079473a426185e31db"
            and r["previous"].keys() == c.CONTROL.keys()
            and r["first"]["request_sha256"] != r["second"]["request_sha256"]
            and r["first"]["case"][1:] == r["second"]["case"][1:],
            "Detached review arm",
        )
        for arm in ("first", "second"):
            call = r[arm]
            check(call["status"] == "answered", "Missing sheet judgement")
            history = [call]
            if "initial" in call:
                old = call["initial"]
                check(
                    old["status"] in {"incomplete", "missing_reasoning"}
                    and old["case"] == call["case"]
                    and old["request_sha256"] == call["request_sha256"]
                    and old["serial"] < call["serial"]
                    and old["answer"] is None,
                    "Unbound sheet retry",
                )
                history.append(old)
            for record in history:
                serial = record["serial"]
                check(
                    type(serial) is int and serial > 0 and serial not in seen,
                    "Repeated sheet judgement",
                )
                seen.add(serial)
        result[address(r)] = (r, sha(line + b"\n"))
    check(len(result) == 2349, "Incomplete conditional page panel")
    for key, (m, _) in _money_panel().items():
        page, digest = result[key]
        check(
            digest == m["review_sha256"]
            and m["case"] == page["first"]["case"]
            and m["image"] == page["image"]
            and m["proposal_sha256"] == page["proposal_sha256"]
            and page["previous"][_MONEY] is (True if m["scope"] == "control" else None)
            and (not m["challenge"] or m["challenge"]["serial"] not in seen),
            "Misbound printed-price inspection",
        )
    return result


# Independent page-wide probes on the original deskewed BGR. Measures are
# normalized to the whole sheet. With an A4 image at 200 dpi, these capture
# approximately 21 mm straight segments, ignoring narrow dark page edges
# and permitting two pixels of pinholes. Wider closing bridged character
# gaps in dense legal prose. Reject thick artwork and runs with >5% gaps.
def _strokes(m, axis):
    """Project long straight runs, measured with no proposal masks or semantic IDs."""
    n, extent = m.shape if axis == "h" else m.shape[::-1]
    run = max(1, round(min(n, extent) * 0.1))

    def kernel(v):
        return np.ones((1, v) if axis == "h" else (v, 1), np.uint8)

    d = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel(3))
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, kernel(2 * (run // 2) + 1))
    cuts = []
    for contour in cv2.findContours(d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        u, v, t, s = (y, x, h, w) if axis == "h" else (x, y, w, h)
        if t > max(1, round(0.006 * min(n, extent))) or u < 0.01 * n or u + t > 0.99 * n:
            continue
        band = m[y : y + h, x : x + w]
        if np.count_nonzero(np.any(band, axis=0 if axis == "h" else 1)) < 0.95 * s:
            continue
        cuts.append((float((u + (t - 1) * 0.5) / n), float(v / extent), float((v + s) / extent)))
    return sorted(cuts)


def ruling_profile(image):
    """Replay the published ruling counts for one authenticated image."""
    check(image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3, "Expected BGR image")
    # Black top-hat contrast against local paper, with an absolute ink cutoff.
    # A narrow dark line must have >=36 digital levels of contrast over ~1.7 mm.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    side = min(gray.shape)
    k = 2 * max(1, round(0.004 * side)) + 1
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((k, k), np.uint8))
    m = cv2.bitwise_and(cv2.compare(bh, 36, cv2.CMP_GE), cv2.compare(gray, 210, cv2.CMP_LE))
    h, v = [_strokes(m, axis) for axis in ("h", "v")]
    # Separate actual junctions from a single bold wall: allow ~1 mm
    # endpoint uncertainty; two parallel cuts must be >1% apart.
    tol = 0.004
    hs = [(y, a, b) for y, a, b in h if b - a > 0.15]
    vs = [(x, a, b) for x, a, b in v if b - a > 0.08]
    joins = {
        (x, y)
        for x, t, b in vs
        for y, left, right in hs
        if left - tol <= x <= right + tol and t - tol <= y <= b + tol
    }

    def series(votes):
        ordered = []
        for cut, count in sorted(votes.items()):
            if count >= 2 and (not ordered or cut - ordered[-1] > 0.01):
                ordered.append(cut)
        return ordered

    def span(coords):
        return round(max(coords) - min(coords), 6) if coords else 0.0

    columns = series(Counter(x for x, y in joins))
    rows = series(Counter(y for x, y in joins))
    strong = series(Counter({y: 2 for y, left, right in hs if right - left > 0.35}))
    return dict(
        h=len(h),
        v=len(v),
        lh=round(sum(b - a for _, a, b in h), 6),
        lv=round(sum(b - a for _, a, b in v), 6),
        x=len(columns),
        y=len(rows),
        joins=len(joins),
        dx=span(columns),
        dy=span(rows),
        strong=len(strong),
        ys=span(strong),
    )


def _style_signal(d):
    # A repeated network needs at least a 2-by-2 array of compartments.
    # Require spatial spread as well: an isolated inset grid in the footer
    # cannot characterize a predominantly open sheet.
    if min(d["x"], d["y"]) >= 3 and min(d["dx"], d["dy"]) >= 1 / 3 and d["joins"] >= 9:
        return _FULL
    # At least three long separators over a third of the sheet, with
    # >80% of normalized line length horizontal. A small inset is possible.
    if (
        d["strong"] >= 3
        and d["ys"] > 1 / 3
        and d["lv"] <= 1
        and d["lh"] > 4 * d["lv"]
        and d["dy"] < 1 / 3
    ):
        return _SEMI
    if not d["h"] and not d["v"]:
        return _OPEN
    return None


def _readings(a, b):
    if not a or not b or a["view"] != "complete" or b["coverage"] != "clear":
        return {}
    paired = {
        _ROLE: (a["role"], _FUNCTION.get(b["function"])),
        _STYLE: (a["style"], _STYLE_MAP.get(b["rules"])),
        _MONEY: (_FIRST.get(a["freight"]), _SECOND.get(b["payment"])),
    }
    # Unclear and body-only readings never supply either side of a Boolean.
    return {f: x for f, (x, y) in paired.items() if x is not None and x == y}


def _active(prior):
    return {
        rid
        for rid, slot in zip(
            prior["region_order"], prior["regions"][: len(prior["region_order"])], strict=True
        )
        if any(slot["mask"].values())
    }


def _role(page, role):
    p, m, o = page.proposal, page.measurement, page.observation
    signed = m["semantic"]["page_role"]
    frame = o["local"]["controls"]
    citation = frame["evidence"][_ROLE]
    if (
        (page.key in page.source.context and role != "cover_bl")
        or signed["status"] != "matched_proposal"
        or not (signed["first"] == signed["second"] == frame["controls"][_ROLE] == role)
        or citation["comparison"] != "matched_proposal"
        or citation["source"] != page_controls._SHEETS[p["role"]]
        or not page_scope._cited(p, _ROLE)
        or not page_scope._cited(p, "transport")
        or citation["local_ids"] != p["reader_evidence"][_ROLE]["line_ids"]
    ):
        return None
    # Require surviving citations for both function and transport. No need
    # to recover missing ownership, stationery or placement of other cells.
    prior = page.ml["targets"]
    active = _active(prior)
    # The citation is a witness about this page, not a local grant. An
    # erased location cannot supply a position. A separately matched caption
    # on an otherwise established bill face can still document its function.
    # Require both earlier reads to agree on the individual printed request,
    # and surviving party + routing or cargo evidence elsewhere on the face.
    roles = {slot["values"]["semantic_role"] for slot in prior["regions"]}
    if (
        role == "cover_bl"
        and roles.intersection({"shipper", "consignee", "notify"})
        and roles.intersection(
            {"vessel_voyage", "port_loading", "port_discharge", "cargo_header", "cargo_canvas"}
        )
    ):
        blocked = set()
        for h in (o.get("cell_history"), o.get("attribute_history")):
            if h:
                blocked.update(h["blocked_regions"], h.get("withheld_fields", {}))
        for item in m["semantic"]["regions"]:
            first, second = item["first"], item["second"]
            if (
                item["region_id"] not in blocked
                and second
                and second["instance"] in {"primary", "distinct"}
                and first["semantic_role"] == second["semantic_role"]
                and first["semantic_role"]
                in {
                    "document_title",
                    "bl_number",
                    "vessel_voyage",
                    "port_loading",
                    "port_discharge",
                    "cargo_header",
                }
            ):
                active.add(item["region_id"])
    stable = set()
    unsafe = set(p["diagnostics"]["conflicting_native_ids"])
    for item in m["semantic"]["spans"]:
        n = item["native_idx"]
        if item["first"]["region_id"] in active and item["placement_status"] == "matched_proposal":
            stable.add(n)
        else:
            unsafe.add(n)
    stable -= unsafe
    ids = sorted(stable.intersection(citation["local_ids"]))
    leg = sorted(stable.intersection(p["reader_evidence"]["transport"]["line_ids"]))
    if ids and leg:
        return dict(role_ids=ids, transport_ids=leg, pair_call_id=citation["pair_call_id"])
    return None


def _style(page, targets, style, review, profile):
    p, o = page.proposal, page.observation
    c0 = o["local"]["controls"]
    facts = c0["evidence"][_STYLE]
    signal = _style_signal(profile)
    evidence = dict(profile_sha256=sha(encode(profile)))
    # Long-run detection misses broken, faint or short verticals. The
    # alternate positive probe counts two-axis shared measured walls in
    # surviving cells against *all* proposed regions, including omissions
    # from the conditional view. Neither a majority of survivors alone nor
    # a pile of vertical dividers inside a single panel establishes a grid.
    if (
        style == _FULL
        and signal != _FULL
        and c0["controls"][_STYLE] == _FULL
        and facts["source"] == "majority_shared_grid"
        and profile["v"]
        and profile["strong"] >= 3
        and profile["ys"] > 1 / 3
    ):
        both = sorted(_active(page.ml["targets"]).intersection(facts["both"]))
        if 2 * len(both) > facts["region_count"] == len(p["regions"]):
            signal = _FULL
            evidence["shared_cells"] = both
    if (
        style != signal
        or c0["controls"][_STYLE] not in (None, style)
        or (review and review[_STYLE] not in (None, style))
        or "form_style:borderless_with_measured_rules" in p["review_reasons"]
    ):
        return None
    # Non-detection alone is not a blank-page witness. Challenge with
    # shorter physical strokes and the final border and divider grants.
    if style == _OPEN and (
        not review
        or review[_STYLE] != style
        or facts["strokes"]
        or facts["confirmed_rectangles"]
        or facts["confirmed_dividers"]
        or not facts["no_divider"]
        or any(t["values"][b] is True for t in targets["regions"] for b in c.BORDERS)
        or any(
            t["values"][b] is True
            for table in targets["tables"].values()
            for t in table
            for b in ("header", "body")
        )
    ):
        return None
    # Do not mistake broken rulings on a faint scan for an open layout.
    if style == _SEMI and 2 * len(facts["vertical"]) > facts["region_count"]:
        return None
    return dict(signal=style, **evidence)


def _monetary_row(page, heading, groups, ids):
    """Prove existence independently of whether a track can encode this band.

    An unresolved eight-column row is not a seven-column row. Inspect every
    declared heading. Require both semantic reads to attribute the same fixed
    print to the charges band, the attribute inventory to cite it, and all
    printed groups to lie on one physical row in strictly separated columns.
    A compound outer enclosure must never become an anchor by this route.
    """
    rid = heading["id"]
    review = page.attribute["decisions"]
    region = next(r for r in review["regions"] if r["id"] == rid)
    semantic = page.measurement["semantic"]
    second = next(r["second"] for r in semantic["regions"] if r["region_id"] == rid)
    if (
        heading["static_chrome_kind"] != "freight_col_hdrs"
        or not second
        or second["semantic_role"] != "freight_charges"
        or not second["region_kind"] == heading["region_kind"] == "freight_table"
        or not ids <= set(heading["static_line_ids"])
        or not ids <= set(region["line_ids"])
        or any(
            t["region_id"] == rid
            or not ids.isdisjoint(t["line_ids"])
            or any(not ids.isdisjoint(g) for g in t["groups"] or ())
            for name, t in review["tables"].items()
            if name != "freight"
        )
    ):
        return False
    seen = set()
    for item in semantic["spans"]:
        n = item["native_idx"]
        if n not in ids:
            continue
        a, b = item["first"], item["second"]
        if (
            not b
            or item["placement_status"] != "matched_proposal"
            or not a["kind"] == b["kind"] == "fixed"
            or not a["region_id"] == b["region_id"] == rid
        ):
            return False
        seen.add(n)
    if seen != ids:
        return False
    lines = {r["native_idx"]: r["box_deskewed"] for r in page.native["ocr_lines"]}
    boxes = []
    for group in groups:
        parts = [lines[n] for n in group]
        boxes.append(
            tuple(
                op(z) for z, op in zip(zip(*parts, strict=True), (min, min, max, max), strict=True)
            )
        )
    return all(a[2] < b[0] for a, b in pairwise(boxes)) and max(b[1] for b in boxes) < min(
        b[3] for b in boxes
    )


def _positive(page, t, blocked):
    # A two-label band can encode simple payment alternatives. Require a
    # distinct printed column in addition to those two before treating a
    # previously unknown monetary-grid control as resolved.
    p, o = page.proposal, page.observation
    groups = t["groups"]
    h = [r for r in p["regions"] if r["semantic_role"] == "freight_charges"]
    prior = o["local"]["columns"]["tables"]["freight"]
    if (
        p["role"] == "L"
        or not groups
        or len(groups) < 3
        or not all(groups)
        or t["headings"] is not True
        or not p["reader_evidence"][_MONEY]["line_ids"]
        or len(h) != 1
        or t["region_id"] in blocked
        or t["region_id"] != h[0]["id"]
        or groups != h[0]["table_column_headers"]
    ):
        return None
    ids = {i for g in groups for i in g}
    if (
        len(ids) != sum(map(len, groups))
        or not ids <= set(t["line_ids"])
        or not ids.intersection(p["reader_evidence"][_MONEY]["line_ids"])
        or ids.intersection(p["diagnostics"]["conflicting_native_ids"])
    ):
        return None
    if prior["status"] == "supported_groups":
        slots = [s for s in prior["slots"] if s["used"] is True]
        if (
            prior["header_id"] != h[0]["id"]
            or [s["native_ids"] for s in slots] != groups
            or any(not item["masks"]["used"] for item in slots)
        ):
            return None
        return dict(heading_ids=sorted(ids), measurement="supported_groups")
    if (prior["status"], tuple(prior["reasons"])) in {
        ("unresolved", ("unresolved_source_table",)),
        ("disputed_groups", ("unconfirmed_header",)),
    } and _monetary_row(page, h[0], groups, ids):
        return dict(
            heading_ids=sorted(ids),
            measurement="independent_printed_row",
            heading_groups=len(groups),
        )
    return None


def unsupported_control(page):
    """A prior grant has a payment split but no confirmed printed price lane.

    Only veto a previously granted positive after matching the original
    attribute band. This predicate never creates a negative or removes the
    separate structural observations.
    """
    receipt = _money_panel().get(page.key)
    if not receipt:
        return False
    m, _ = receipt
    if m["scope"] != "control" or m["visual"] != "options":
        return False
    r, digest = _evidence(page)
    t = page.attribute["decisions"]["tables"]["freight"]
    check(
        r["previous"][_MONEY] is True
        and m["review_sha256"] == digest
        and m["proposal_sha256"] == page.manifest["proposal_sha256"]
        and m["region_id"] == t["region_id"]
        and m["groups"] == t["groups"]
        and m["heading_ids"] == sorted(n for g in t["groups"] for n in g),
        "Changed prior printed-price band",
    )
    return True


def _price_confirmation(page, digest, facts):
    """Veto an apparent grid when dedicated pricing evidence is missing.

    Two complete sheet reads also called a generic charges heading plus
    payment alternatives a grid. Require specific printed evidence on the
    cited band. A separate table elsewhere cannot repair this association.
    A local challenge only removes permission, never supplies a negative.
    """
    from . import band_review

    receipt = _money_panel().get(page.key)
    check(receipt is not None, "Missing printed-price inspection")
    m, proof = receipt
    t = page.attribute["decisions"]["tables"]["freight"]
    check(
        m["review_sha256"] == digest
        and m["region_id"] == t["region_id"]
        and m["groups"] == t["groups"]
        and m["heading_ids"] == facts["heading_ids"],
        "Changed printed-price band",
    )
    band = band_review._reviews().get(page.key, {}).get(t["region_id"])
    if band:
        check(
            band["family"] == "freight"
            and band["proposal_sha256"] == page.manifest["proposal_sha256"],
            "Detached local freight band",
        )
        if (
            band["blind"]["role"] != "F"
            or band["blind"]["caveat"] == "rate_unverified"
            or any(
                a["answer"] and a["answer"].get("kind") == "options"
                for a in band["answers"].values()
            )
        ):
            return None
    call = m["challenge"]
    if m["visual"] not in _PRICING or (call and call["answer"] not in _PRICING):
        return None
    return dict(facts, price_review_sha256=proof, printed=m["visual"])


def _negative(page, targets, t, decision):
    # An explicit pair of full-page negative surveys plus both pre-existing
    # inventory answers. A mixed panel, old unresolved freight kind, missing
    # item, original heading or a truncated source can conceal a paid grid.
    p, o = page.proposal, page.observation
    prior = o["local"]["columns"]["tables"]["freight"]
    if (
        any(s["values"]["used"] is True for s in targets["tables"]["freight"])
        or decision["missing"] != []
        or t["headings"] is not False
        or t["groups"] != []
        or t["region_id"] is not None
        or not t["line_ids"]
        or prior["status"] not in ("proposed_empty", "supported_empty")
        or p["freight_columns"] != []
        or any(
            r["semantic_role"] == "freight_charges" and r["table_column_headers"]
            for r in p["regions"]
        )
        or any(
            slot["values"]["region_kind"] in ("freight_table", "freight_unspecified")
            or slot["values"]["static_chrome_kind"] == "freight_col_hdrs"
            for slot in targets["regions"]
        )
    ):
        return None
    return dict(survey_ids=sorted(t["line_ids"]))


def _freight(page, targets, present, decision, history):
    if not decision or decision[_MONEY] is not present:
        return None
    t = decision["tables"]["freight"]
    blocked, tracks = rejected_attributes.conflicts(page.observation)
    prior = targets["tables"]["freight"][0]["values"]["used"]
    if (
        t["present"] is not present
        or page.observation["local"]["controls"]["controls"][_MONEY] not in (None, present)
        or (prior is not None and prior is not present)
        or "freight" in tracks
        or (history and "freight" in history["blocked_tracks"])
    ):
        return None
    if present:
        # A local monetary panel or checklist at the proposed heading anchor
        # contradicts the grid identity. Unknown is never positive evidence.
        if t["region_id"] in targets["region_order"]:
            slot = targets["regions"][targets["region_order"].index(t["region_id"])]
            if slot["values"]["region_kind"] in ("freight_panel", "freight_list"):
                return None
        blocked = set(blocked)
        if history:
            blocked.update(history["blocked_regions"], history["withheld_fields"])
        return _positive(page, t, blocked)
    return _negative(page, targets, t, decision)


def _binding(page, targets, r):
    m, p, o = page.measurement, page.proposal, page.observation
    row = page.manifest
    refs = m["semantic"]["refs"]
    check(
        eligible(row)
        and page.ml is not None
        and "restricted" not in page.ml_trace["diagnostics"]
        and type(page.ml["loss_weight"]) is int
        and page.ml["loss_weight"] == 1
        and type(r["page_index"]) is int
        and address(r)
        == address(row)
        == address(p["native_ref"])
        == address(refs)
        == address(m)
        == address(o)
        == page.key
        and all(page.ml[k] == row[k] for k in c.INDEX_FIELDS)
        and page.ml["field_supervision_approved"] is True
        and all(page.ml[k] is False for k in c.DENIED)
        and r["manifest_sha256"] == sha(encode(row))
        and r["proposal_sha256"]
        == row["proposal_sha256"]
        == p["proposal_sha256"]
        == m["proposal_sha256"]
        == o["proposal_sha256"]
        and r["raster_sha256"] == row["raster_sha256"] == p["raster_sha256"]
        and r["image"] == m["rules"]["deskewed_bgr_sha256"]
        and r["native_record_sha256"] == row["native_record_sha256"] == refs["native_record_sha256"]
        and p["role"] == row["role"]
        and p["page_index"] == row["logical_index"]
        and targets["region_order"] == page.ml["targets"]["region_order"]
        and r["training_approved"]
        is p["training_approved"]
        is m["training_approved"]
        is o["training_approved"]
        is False,
        "Detached whole-sheet judgement",
    )


def _decisions(page, targets, r, digest):
    _binding(page, targets, r)
    p, m, o = page.proposal, page.measurement, page.observation
    a, b = r["first"], r["second"]
    agreed = _readings(a["answer"], b["answer"])
    bad = defect_scope._UNSAFE | {"packet_exposed", "non_ocean_ocr_cue", "pair_read_failed"}
    if (
        not agreed
        or p["stratum"] in {"exposed", "sparse_review"}
        or p["raster_only"]
        or p["reader_errors"]
        or p["transport"] != "ocean"
        or p["page_role"] not in page_scope._ROLES[p["role"]]
        or o["scope"]["page_role"] != p["page_role"]
        or o["scope"]["blocks"]
        or o["local"]["controls"]["blocks"]
        or not bad.isdisjoint(page.manifest["warnings"])
        or not bad.isdisjoint(o["scope"]["warnings"])
        or {"cropped", "obscured", "multiple_pages"}.intersection(p["visual_defects"])
        or m["targeted"]
        or m["comparison_derivation"]
    ):
        return
    history = cell_objections.conflicts(o)
    if history and (history["page_role_conflict"] or history["withhold_page_role"]):
        return
    attr = page.attribute
    decision = attr["decisions"] if attr else None
    if attr:
        check(
            address(attr["binding"]) == page.key
            and attr["binding"]["proposal_sha256"] == p["proposal_sha256"]
            and attr["training_approved"] is False
            and attr["call_id"] == page.manifest["attribute_call_id"],
            "Unbound historical control review",
        )
    alt = o["alternate"]
    invalid = set(alt["invalidations"]["conditioning"]) if alt and alt["changes"] else set()
    for field, value in agreed.items():
        citation = p["reader_evidence"][field]
        if (
            field in invalid
            or r["previous"][field] is not None
            or p[field] != value
            or type(p[field]) is not type(value)
            or p["masks"]["controls"][field] != "proposed"
            or not citation
            or not citation["observation"].strip()
            or (field != _ROLE and attr and not decision)
        ):
            continue
        if field == _ROLE:
            facts = _role(page, value)
            basis = "retained_sheet_citations"
        elif field == _STYLE:
            facts = _style(page, targets, value, decision, r["profile"])
            basis = "independent_whole_sheet_rulings"
        else:
            facts = _freight(page, targets, value, decision, history)
            if value and facts is not None:
                facts = _price_confirmation(page, digest, facts)
            basis = "printed_charges_headings" if value else "complete_negative_surveys"
        if facts is not None:
            yield Claim(
                ("control", field),
                value,
                _RULES[field],
                dict(
                    review_sha256=digest, calls=[a["serial"], b["serial"]], basis=basis, facts=facts
                ),
            )


def _evidence(page):
    check(
        page.ml is not None and "restricted" not in page.ml_trace["diagnostics"],
        "No page control authority",
    )
    found = _load().get(page.key)
    check(found is not None, "Missing whole-sheet review")
    return found


def claims(page, targets):
    """Add only previously unobserved, separately established conditioning heads."""
    if page.ml is None or "restricted" in page.ml_trace["diagnostics"]:
        return
    row, digest = _evidence(page)
    current = targets["conditioning"]
    for field, v in row["previous"].items():
        check(
            current["values"][field] == v
            and type(current["values"][field]) is type(v)
            and current["mask"][field] is (v is not None),
            "Lost pre-review page control",
        )
    yield from _decisions(page, targets, row, digest)


def verify(page, targets, event):
    """Authenticate and replay a single claim on readback. Never promotes a page."""
    row, digest = _evidence(page)
    check(event["provider"] == "page_review", "Detached control provider")
    path = tuple(event["path"])
    valid = {item.path: item for item in _decisions(page, targets, row, digest)}
    check(path in valid and event["before"] is None, "Unsubstantiated control")
    expected = valid[path]
    field = path[1]
    check(
        event["rule"] == expected.rule
        and encode(event["witness"]) == encode(expected.witness)
        and targets["conditioning"]["mask"][field] is True
        and encode(targets["conditioning"]["values"][field])
        == encode(event["after"])
        == encode(expected.value),
        "Incorrect control value or source",
    )
