"""Local A5 evidence for page controls and the aspect and border-weight heads.

Run on one authenticated audit row with its current rule, open-side, packet
and column results. Masks describe evidence on these represented cells only.
They cannot clear page blockers, certify a bill or authorize inheritance.

The existing pixels.measure_page default counts each region-side once, even
at shared walls. It uses the unique mode among non-dashed strokes and returns
'none' only for all-open pages. Keep that estimand. Count only PDF-and-raster
weight proofs and uniform-paper openings, and require a unique winner even
if *every* unresolved side votes for the strongest competing stroke. A
plurality of measurable sides alone can give the wrong answer.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from scripts.r38_supervision import controls
from scripts.r38_supervision.store import address, check

from . import verified_rules

FIELDS = (
    "page_role",
    "form_style",
    "has_freight_table",
    "carrier_tier",
    "doc_type",
    "negotiability",
    "capture_profile",
    "aspect_ratio",
    "default_border_weight",
)
_STROKES = ("hairline", "thin", "medium")
_VERTICAL = ("left", "right")
_DIVIDERS = ("hdr_left_divider", "body_left_divider")
_DRAWN = ("pdf_and_raster", "paired_raster")
_SHEETS = {"F": "cited_face", "R": "cited_rider", "L": "cited_terms"}
_TABLES = {"cargo", "freight", "container"}


def _bind(m, p, page, rules, opens, packet, columns):
    verified_rules._bind(m, p, page)
    ref = p["native_ref"]
    key = address(m)
    i = p["page_index"]
    check(
        p["raster_only"] is False
        and address(ref) == key
        and controls._raw_hash(page) == ref["record_sha256"]
        and p["pdf_id"] == packet["pdf_id"]
        and p["use"] == packet["use"]
        and p["split"] == packet["split"]
        and packet["training_approved"] is False
        and type(i) is int
        and 0 <= i < len(packet["pages"]) == page["n_pages"] == p["n_pages"]
        and all(
            evidence["proposal_sha256"] == p["proposal_sha256"]
            and evidence["training_approved"] is evidence["reuse_approved"] is False
            for evidence in (rules, opens, columns)
        )
        and opens["deskewed_bgr_sha256"] == m["rules"]["deskewed_bgr_sha256"]
        and columns["tables"].keys() == _TABLES
        and all(
            [slot["k"] for slot in t["slots"]] == list(range(7)) for t in columns["tables"].values()
        )
        and p["aspect_ratio"] == page["aspect_ratio"] == page["width_raw"] / page["height_raw"],
        "Detached page evidence",
    )
    member = packet["pages"][i]
    check(
        (member["source_sha256"], member["source_page_index"]) == key
        and member["proposal_sha256"] == p["proposal_sha256"]
        and member["artwork"] == "primary"
        and member["page_index"] == i
        and member["role"] == p["role"] in _SHEETS
        and member["stage_status"] == p["stage_status"]
        and member["local_role"] == p["page_role"]
        and (p["regions"] is None)
        == (rules["regions"] is None)
        == (opens["regions"] is None)
        == (m["semantic"] is None),
        "Detached page occurrence",
    )
    if not p["regions"]:
        check(
            all(t["status"] == "reader_failed" for t in columns["tables"].values()),
            "Columns on failed read",
        )
        return member
    semantic = m["semantic"]
    check(
        semantic["training_approved"] is semantic["reuse_approved"] is False
        and address(semantic["refs"]) == key
        and semantic["refs"]["native_record_sha256"] == ref["record_sha256"]
        and semantic["refs"]["proposal_sha256"] == p["proposal_sha256"]
        and semantic["page_role"]["first"] == p["page_role"]
        and rules["tables"].keys() == _TABLES
        and [r["region_id"] for r in semantic["regions"]] == [r["id"] for r in p["regions"]]
        and member["local_line_ids"]
        == (p["reader_evidence"]["page_role"] or {"line_ids": []})["line_ids"],
        "Detached semantic evidence",
    )
    return member


def _mode(votes):
    unknown = votes["unresolved"]
    if votes.total() and votes.total() == votes["none"]:
        return "none"
    winner, rival, _ = sorted(_STROKES, key=votes.__getitem__, reverse=True)
    return winner if votes[winner] > votes[rival] + unknown else None


def _adjacent(walls):
    """Count cells with opposed, exactly aligned shared strokes and positive common span."""
    participants = set()
    for leading, trailing in walls.values():
        for a, x, y in leading:
            for b, u, v in trailing:
                if a != b and min(v, y) > max(x, u):
                    participants.update((a, b))
    return sorted(participants)


def _physical(m, p, rules, opens):
    votes = Counter()
    observed = Counter()
    walls = [defaultdict(lambda: ([], [])) for _ in range(2)]
    vertical_open = 0
    no_vertical_signal = True
    strokes = []
    for i, (region, proof, opening) in enumerate(
        zip(p["regions"], rules["regions"], opens["regions"], strict=True)
    ):
        rid = region["id"]
        check(rid == proof["id"] == opening["id"], "Misordered page sides")
        for side in verified_rules._SIDES:
            raw = region["borders"][side]
            observed["unresolved" if raw is None else raw] += 1
            edge, gap = proof["edges"][side], opening["edges"][side]
            source = f"proposal/regions/{i}/edge_details/{side}"
            band = m["rules"]["regions"][i]["edges"][side]
            fixed = edge["status"] in _DRAWN
            uniform = gap["status"] == "uniform_paper"
            check(
                edge["proof"]["source"] == gap["proof"]["source"] == source
                and edge["weight_mask"] is (edge["status"] == "pdf_and_raster")
                and gap["weight_mask"] is uniform
                and edge["weight"] == (raw if edge["weight_mask"] else None)
                and gap["weight"] == ("none" if uniform else None)
                and (not uniform or (raw == "none" and gap["proof"]["uniform_bgr"] is True))
                and (
                    not fixed
                    or (
                        raw in _STROKES
                        and edge["coordinate_mask"] is True
                        and edge["center_px"] == region["edge_details"][side]["canonical_px"]
                        and band["status"] == "dark_band"
                    )
                ),
                "Unbound physical page vote",
            )
            votes[edge["weight"] or gap["weight"] or "unresolved"] += 1
            if fixed:
                axis = 0 if side in _VERTICAL else 1
                wall = walls[axis][edge["center_px"]]
                wall[int(side in ("right", "bottom"))].append((rid, *band["span_px"]))
            if fixed or band["pdf_status"] == "corroborated":
                strokes.append([rid, side])
            if side in _VERTICAL:
                vertical_open += uniform
                no_vertical_signal &= (
                    raw == "none" and band["status"] == "weak_or_open" and not band["paths"]
                )
    check(dict(observed) == p["pixel_audit"]["border_weights"], "Changed source weight tally")
    vertical, horizontal = map(_adjacent, walls)
    return votes, dict(
        vertical=vertical,
        horizontal=horizontal,
        both=sorted(set(vertical).intersection(horizontal)),
        region_count=len(p["regions"]),
        uniform_vertical=vertical_open,
        no_vertical_signal=no_vertical_signal,
        strokes=strokes,
    )


def _style(p, rules, columns, physical, weight):
    """Corroborate the requested profile. Never infer a different style on disagreement."""
    style = p["form_style"]
    n = physical["region_count"]
    grid = len(physical["both"]) * 2 > n
    dividers = [
        [name, t["k"], section]
        for name, table in rules["tables"].items()
        for t in table["tracks"] or ()
        for section in ("header", "body")
        if t[section]["status"] in _DRAWN
    ]
    rectangles = [
        r["index"]
        for r in rules["rectangles"]
        if all(e["weight_mask"] for e in r["edges"].values())
    ]
    # A proposed empty track doesn't assert semantic absence. Any unresolved
    # proposed divider vetoes a claim of open vertical structure.
    no_divider = (
        not dividers
        and not p["pixel_audit"]["internal_header_rules"]
        and all(
            p[name + "_columns"] is not None
            and all(
                col[k] == table["slots"][col["k"]][k] == "none"
                for col in p[name + "_columns"]
                for k in _DIVIDERS
                if col["k"] > 0
            )
            for name, table in columns["tables"].items()
        )
    )
    physical.update(
        confirmed_dividers=dividers, confirmed_rectangles=rectangles, no_divider=no_divider
    )
    conflict = style == "borderless_overlay" and bool(
        "form_style:borderless_with_measured_rules" in p["review_reasons"]
        or physical["strokes"]
        or dividers
        or rectangles
    )
    if conflict or p["masks"]["controls"]["form_style"] != "proposed":
        return None, conflict
    if style == "full_ruled" and grid:
        return "majority_shared_grid", False
    if no_divider and not rules["rectangles"]:
        if style == "borderless_overlay" and weight == "none":
            return "uniform_open_boundaries", False
        # A local rule or isolated ruled table is insufficient for a global
        # profile. Require strict majorities on both independent observations.
        if (
            style == "semi_ruled_horiz"
            and physical["no_vertical_signal"]
            and physical["uniform_vertical"] > n
            and len(physical["horizontal"]) * 2 > n
        ):
            return "majority_horizontal_and_open_vertical", False
    return None, False


def _titles(m, p, page):
    """Whole declared titles only. A generic bill, copy mark or issuer cannot decide type."""
    explicit = {
        "SEA WAYBILL": ("SWB", None),
        "SEA WAY BILL": ("SWB", None),
        "NON-NEGOTIABLE SEA WAYBILL": ("SWB", "non_negotiable"),
        "NON NEGOTIABLE SEA WAYBILL": ("SWB", "non_negotiable"),
        "HOUSE BILL OF LADING": ("HBL", None),
        "MASTER BILL OF LADING": ("MBL", None),
        "MULTIMODAL TRANSPORT DOCUMENT": ("MTD", None),
    }
    if p["role"] != "F" or p["page_index"] or p["transport"] != "ocean":
        return {}
    semantic = m["semantic"]
    supported = {
        r["region_id"]
        for r in semantic["regions"]
        if r["second"]
        and r["first"]["semantic_role"] == r["second"]["semantic_role"] == "document_title"
        and r["second"]["instance"] in {"primary", "distinct", "repeat"}
    }
    if not supported:
        return {}
    for r in m["targeted"]["regions"] if m["targeted"] else ():
        if r["semantic_role"]["status"] not in {"not_requested", "compatible"} or (
            r["focus"] and r["focus"]["relation"] not in {"alone", "distinct", "repeat"}
        ):
            supported.discard(r["region_id"])
    disputed_lines = (
        {
            r["native_idx"]
            for r in m["targeted"]["spans"]
            if r["ownership"]["candidate"] != "fixed" or r["placement"]["status"] != "compatible"
        }
        if m["targeted"]
        else set()
    )
    titles = {}
    for line in m["typography"]["lines"]:
        i = line["native_idx"]
        if (
            i in disputed_lines
            or line["id"] not in supported
            or line["pdf_status"] != "exact_sequence"
            or not line["runs"]
        ):
            continue
        spans = [s for s in semantic["spans"] if s["native_idx"] == i]
        if not spans or not all(
            s["first"]["mask"] == "proposed"
            and not s["proof_indices"]
            and all(
                a and a["kind"] == "fixed" and a["region_id"] == line["id"]
                for a in (s["first"], s["second"])
            )
            for s in spans
        ):
            continue
        text = " ".join(page["ocr_lines"][i]["text"].upper().split())
        if text in explicit:
            titles[i] = explicit[text]
    return titles


def _freight(p, columns, member):
    table = columns["tables"]["freight"]
    groups = table["slots"]
    if p["masks"]["controls"]["has_freight_table"] != "proposed":
        return None
    if table["status"] == "supported_groups" and p["has_freight_table"] is True:
        (header,) = [r for r in p["regions"] if r["id"] == table["header_id"]]
        used = [s for s in groups if s["used"] is True]
        check(
            header["semantic_role"] == "freight_charges"
            and used
            and [s["native_ids"] for s in used] == header["table_column_headers"]
            and [s["k"] for s in used] == list(range(len(used))),
            "Detached freight headers",
        )
        return "verified_freight_headers"
    if (
        table["status"] == "supported_empty"
        and p["has_freight_table"] is False
        and member["page_role"] == "legal_terms"
        and all(s["used"] is False for s in groups)
    ):
        return "verified_empty_legal_back"
    return None


def analyze(m, p, page, rules, opens, packet, columns):
    """Use one page only. The caller separately controls permission and packet eligibility."""
    member = _bind(m, p, page, rules, opens, packet, columns)
    values = dict.fromkeys(FIELDS)
    proofs = {}
    blocks = []

    def observe(name, value, source, withheld, **facts):
        if source:
            check(value is not None, "Missing control observation")
            values[name] = value
        proofs[name] = dict(source=source, reasons=[] if source else [withheld], **facts)

    if p["reader_errors"]:
        blocks.append("reader_errors")
        for name in FIELDS:
            observe(name, None, None, "reader_errors")
    else:
        role = m["semantic"]["page_role"]
        cited = (
            member["role_support"] == _SHEETS[p["role"]]
            and member["page_role"] == p["page_role"]
            and member["local_line_ids"]
            and role["status"] in {"candidate", "matched_proposal"}
            and p["masks"]["controls"]["page_role"] == "proposed"
        )
        observe(
            "page_role",
            p["page_role"],
            member["role_support"] if cited else None,
            "unconfirmed_page_role",
            local_ids=member["local_line_ids"],
            pair_call_id=member["pair_call_id"],
            comparison=role["status"],
        )
        observe("aspect_ratio", page["aspect_ratio"], "native_width_over_height", None)
        votes, facts = _physical(m, p, rules, opens)
        weight = _mode(votes)
        observe(
            "default_border_weight",
            weight,
            "completion_invariant_side_mode" if weight else None,
            "unresolved_side_mode",
            votes=dict(votes),
            original=p["default_border_weight"],
            differs=weight != p["default_border_weight"] if weight else None,
        )
        source, conflict = _style(p, rules, columns, facts, weight)
        if conflict:
            blocks.append("borderless_conflict")
        observe(
            "form_style",
            p["form_style"],
            source,
            "borderless_conflict" if conflict else "unconfirmed_profile",
            **facts,
        )
        observe(
            "has_freight_table",
            p["has_freight_table"],
            _freight(p, columns, member),
            "unconfirmed_freight",
            table_status=columns["tables"]["freight"]["status"],
        )
        titles = _titles(m, p, page) if cited else {}
        for index, name in enumerate(("doc_type", "negotiability")):
            value = p[name]
            claim = p["reader_evidence"][name]
            ids = [
                i
                for i, label in titles.items()
                if claim and i in claim["line_ids"] and label[index] == value
            ]
            ok = (
                ids
                and value is not None
                and p["masks"]["controls"][name] == "proposed"
                and all(x[index] in (None, value) for x in titles.values())
            )
            observe(
                name,
                value,
                "cited_literal_pdf_title" if ok else None,
                "no_unambiguous_title_witness",
                line_ids=ids,
            )
        observe("carrier_tier", None, None, "no_verified_issuer_classification")
        observe("capture_profile", None, None, "no_verified_acquisition_method")
    masks = {k: v is not None for k, v in values.items()}
    return dict(
        proposal_sha256=p["proposal_sha256"],
        controls=values,
        masks=masks,
        evidence=proofs,
        counts={k: int(v) for k, v in masks.items()},
        blocks=blocks,
        training_approved=False,
        reuse_approved=False,
    )
