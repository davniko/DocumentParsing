"""Independent field checks on the final, post-alternate V7 targets.

certify authenticates the parent files, validates the masks and checks geometry.
Here the observation, proposal and blind response are primary inputs. The
manifest's secondary proofs must explain the exact changes from those inputs.
No detector, image access, projection or merging code runs in this check. A
correct receipt is not a claim that the original physical reading was true.
"""

from __future__ import annotations

import sys
from collections import Counter

from scripts.r38_supervision import pixels
from scripts.r38_supervision.store import address, check, encode, sha

from . import attributes, masks, page_controls

_KIND = "static_chrome_kind"
_PLACE = "caption_placement"
_ZERO = ("caption_h_norm", "n_static_lines_bucket")
_ID = ("carrier_tier", "doc_type")
_STYLE = "form_style"
_FREIGHT = "has_freight_table"
_KINDS = {
    "field_stationery": "caption_only",
    "paired_issuer_header": "brand_chrome",
    "issuer_header": "brand_chrome",
    "fixed_legal_lines": "legal_prose",
    "rotated_legal_text": "rotated_legal",
}
_PLACES = {
    "pdf_sidebar_advance": "rotated_sidebar",
    "legal_rows_both_halves": "full_cell_prose",
    "separate_pdf_runs": "inline_left",
    "mixed_ltr_native_order": "inline_left",
    "separate_native_lines": "inline_left",
    "upper_left_footprint": "top_left",
    "paired_upper_left_centers": "top_left",
    "upper_center_quantized": "top_center",
}


def modules():
    return [sys.modules[__name__], attributes, masks, pixels, page_controls]


def _claim(token, name, expected):
    check(
        token["values"][name] == expected
        and token["mask"][name] is (expected is not None)
        and (type(expected) is not bool or token["values"][name] is expected),
        "Unsupported or omitted " + name,
    )


def _bound(p, m, o, row, a, info):
    q = a["decisions"] if a is not None else None
    check(
        address(p["native_ref"]) == address(m) == address(o) == address(row)
        and p["proposal_sha256"]
        == m["proposal_sha256"]
        == o["proposal_sha256"]
        == row["proposal_sha256"]
        == info["proposal_sha256"]
        and row["attribute_call_id"] == (a["call_id"] if a else None)
        and info["review_sha256"] == (sha(encode(a)) if a else None)
        and info["training_approved"] is info["reuse_approved"] is False,
        "Unbound attribute proof",
    )
    fields = {
        "proposal_sha256",
        "review_sha256",
        "counts",
        "identity",
        "training_approved",
        "reuse_approved",
    }
    if a is not None:
        check(
            address(a["binding"]) == address(row)
            and a["binding"]["proposal_sha256"] == p["proposal_sha256"]
            and a["training_approved"] is False
            and bool(a["errors"]) == (q is None)
            and (q is not None or "failed_attribute_review" in row["warnings"]),
            "Wrong attribute response",
        )
    if q is not None:
        fields.update(("style", "chrome", "tables", "visible_inventory"))
        check(
            not q["missing"]
            and (q["missing"] == [] or "attribute_uncertain_inventory" in row["warnings"])
            and [r["id"] for r in p["regions"]] == [c["id"] for c in q["regions"]]
            and {r["id"] for r in p["regions"]} == info["chrome"].keys()
            and all(c["basis"] not in attributes._PROBLEMS for c in q["regions"])
            and q["tables"].keys() == info["tables"]["tables"].keys() == set(masks.TABLES)
            and q[_FREIGHT] is q["tables"]["freight"]["present"]
            and all(len(t["groups"] or ()) <= masks.TRACK_COUNT for t in q["tables"].values())
            and not info["style"]["blocks"],
            "Blocked or detached attribute inventory",
        )
        digest = sha(encode(q))
        tables, visible = info["tables"], info["visible_inventory"]
        check(
            tables["proposal_sha256"] == visible["proposal_sha256"] == p["proposal_sha256"]
            and tables["decision_sha256"] == digest
            and tables["training_approved"]
            is tables["reuse_approved"]
            is visible["training_approved"]
            is visible["reuse_approved"]
            is visible["transfer_approved"]
            is False
            and address(visible) == address(row)
            and visible["annotation_lane"] == row["annotation_lane"]
            and visible["scope"] == "visible_legal_groups_only",
            "Detached table or legal inventory proof",
        )
        proof = visible["proof"]
        check(
            visible["closed"] is (proof is not None)
            and (visible["status"] == "closed_visible_legal") is visible["closed"]
            and visible["count"] == (len(p["regions"]) if proof else None),
            "Unsupported legal inventory count",
        )
        if proof is not None:
            check(
                p["role"] == "L"
                and q["missing"] == []
                and proof["attribute_decision_sha256"] == digest
                and proof["cell_review_sha256"] == m["semantic"]["refs"]["review_sha256"]
                and proof["primitive_sha256"] == p["primitive_sha256"]
                and proof["deskewed_bgr_sha256"] == m["rules"]["deskewed_bgr_sha256"]
                and sorted(b["region_id"] for b in proof["groups"]) == sorted(info["chrome"])
                and proof["all_suppressed_white"] is True
                and proof["residual_pixels"] == 0
                and sum(r["changed_pixels"] for r in proof["groups"]) == proof["changed_pixels"],
                "Unproven legal group closure",
            )
    check(info.keys() == fields, "Missing or unexpected corroboration evidence")
    return q


def _alternate(p, o, row, regions, page):
    """Derive affected families from moved sides, independently of the invalidation list."""
    if row["alternate_sha256"] is None:
        check(
            not (o["alternate"] and o["alternate"]["changes"])
            or "conflicting_alternate" in row["warnings"],
            "Unaccounted alternate frame",
        )
        return set(), set()
    alt = o["alternate"]
    check(
        alt["proposal_sha256"] == p["proposal_sha256"]
        and alt["training_approved"] is alt["reuse_approved"] is False
        and alt["scope"] == "conditional_physical_alternate"
        and alt["observation_sha256"]
        == row["alternate_sha256"]
        == sha(encode({k: v for k, v in alt.items() if k != "observation_sha256"}))
        and alt["changes"],
        "Unbound alternate erasures",
    )
    touched = {r["region_id"] for r in alt["changes"]}
    roles = {r["semantic_role"] for r in p["regions"] if r["id"] in touched} - {None}
    tracks = {name for name, pair in pixels._TABLES.items() if roles.intersection(pair)}
    inv = alt["invalidations"]
    check(
        touched == inv["regions"].keys() == alt["fill_recheck"]["regions"].keys()
        and all(set(x) == {_KIND, _PLACE} for x in inv["regions"].values())
        and set(inv["tables"]) == tracks
        and set(inv["conditioning"]) == ({_STYLE, _FREIGHT} if "freight" in tracks else {_STYLE})
        and inv["unless_fill_reconfirmed"] == ["fill_style"]
        and set(inv["if_zero_caption"]) == set(_ZERO),
        "Incomplete alternate erasures",
    )
    for move in alt["changes"]:
        rid = move["region_id"]
        edge = move["edge"]
        _claim(regions[rid], masks.XY[masks.SIDES.index(move["side"])], edge["coordinate_norm"])
        _claim(regions[rid], "border_" + move["side"], edge["weight"])
    local = o["local"]
    for i, reg in enumerate(p["regions"]):
        rid = reg["id"]
        if rid not in touched:
            continue
        slot = regions[rid]
        check_fill = alt["fill_recheck"]["regions"][rid]
        prior = local["fill"]["regions"][i]["fill_style"]
        kept = check_fill["mask"] and check_fill["fill_style"] == prior
        _claim(slot, "fill_style", prior if kept else None)
        zero = local["zeros"]["regions"][i]
        caption = zero if zero["source"] else local["owners"]["captions"][i]
        if caption["n_static_lines_bucket"] == "0":
            for key in _ZERO:
                _claim(slot, key, None)
        else:
            check(slot["values"]["n_static_lines_bucket"] != "0", "Injected zero after movement")
    votes = Counter(
        slot["values"]["border_" + s] or "unresolved"
        for slot in regions.values()
        for s in masks.SIDES
    )
    _claim(page, "default_border_weight", page_controls._mode(votes))
    return touched, tracks


def _identity(p, o, q, ident):
    check(ident["training_approved"] is ident["reuse_approved"] is False, "Privileged identity")
    prior = o["local"]["principal"]
    for key in _ID:
        val = ident[key]
        proof = ident["proof"][key]
        ids = proof["line_ids"]
        conflict = key in ident["conflicts"]
        check(
            conflict or not q or p[key] is None or q[key] in (None, p[key]),
            "Lost identity dispute",
        )
        if val is None:
            check(
                not ids and proof["source"] is None and (conflict or prior[key] is None),
                "Lost identity proof",
            )
            continue
        check(
            not conflict
            and val == p[key]
            and ids
            and p["role"] == "F"
            and p["page_index"] == 0
            and set(ids) <= set(p["reader_evidence"][key]["line_ids"])
            and p["masks"]["controls"][key] == "proposed",
            "Uncited identity",
        )
        if proof["source"] == "single_read_corroborated":
            source = prior["proof"][key]
            check(
                val == prior[key]
                and all(source[k] == proof[k] for k in ("source", "line_ids", "basis")),
                "Unsupported principal identity",
            )
            if "paired_ids" in proof:
                check(
                    q is not None
                    and proof["paired_ids"]
                    and set(proof["paired_ids"]) <= set(ids).intersection(q["carrier_ids"]),
                    "Missing carrier citation",
                )
        else:
            check(
                key == "doc_type"
                and q is not None
                and proof["source"] == "paired_corroborated"
                and p["transport"] == "ocean"
                and q["missing"] == []
                and q[key] == val
                and proof["basis"] == q["doc_basis"]
                and set(ids) <= set(q["doc_ids"]),
                "Unsupported paired identity",
            )


def _style(p, o, q, style):
    v = style[_STYLE]
    proof = style["proof"]
    src = proof["source"]
    check(
        proof["form_cells"] == sorted(q["form_cells"])
        and proof["region_count"] == len(p["regions"])
        and proof["prior"] == o["local"]["controls"]["evidence"][_STYLE]["source"]
        and (_STYLE in style["conflicts"])
        == (p[_STYLE] is not None and q[_STYLE] not in (None, p[_STYLE]))
        and (src is None) == (v is None),
        "Inconsistent style evidence",
    )
    if v is None:
        return
    check(
        v == p[_STYLE] == q[_STYLE]
        and proof["comparison"] == "agree"
        and proof["form_cells"]
        and not (o["alternate"] and o["alternate"]["changes"]),
        "Unsupported paired form style",
    )
    facts = o["local"]["controls"]["evidence"][_STYLE]
    if v == "full_ruled":
        grid = src == "cited_majority_shared_grid"
        check(
            (grid and proof["prior"] == "majority_shared_grid")
            or (
                src == "cited_majority_three_sides_and_shared_grid"
                and len(proof["three_or_more_sides"]) * 2 > len(p["regions"])
            ),
            "Missing grid witness",
        )
        check(
            set(proof["form_cells"]).intersection(
                facts["both"] if grid else proof["three_or_more_sides"]
            ),
            "Uncited grid",
        )
    elif v == "borderless_overlay":
        check(
            src == "all_clear_cuts_majority_uniform_both_axes"
            and proof["clear_by_axis"] == [2 * len(p["regions"])] * 2
            and min(proof["uniform_by_axis"]) > len(p["regions"]),
            "Unproven open profile",
        )
    else:
        check(
            v == "semi_ruled_horiz"
            and src == "shared_pdf_separator_and_all_vertical_paper"
            and proof["separator"]["region_id"] in proof["form_cells"]
            and proof["separator"]["opposed"],
            "Uncited separator",
        )


def _chrome(i, r, c, proof):
    w = proof["proof"]
    check(w["region_index"] == i and w["cited_ids"] == c["line_ids"], "Detached region citations")
    disputed = {
        key for key in (_KIND, _PLACE) if r[key] is not None and c[key] not in (None, r[key])
    }
    if (c["basis"] == "dynamic" and r[_KIND] not in (None, "none")) or (
        c["basis"] in ("fixed", "mixed", "issuer", "graphic") and r[_KIND] == "none"
    ):
        disputed.add(_KIND)
    check(disputed == set(proof["conflicts"]), "Missing chrome dispute")
    kind, place = proof[_KIND], proof[_PLACE]
    check(
        (kind is None) == (w["kind_basis"] is None) == (not w["label_ids"])
        and (place is None) == (w["placement_basis"] is None),
        "Detached chrome proof",
    )
    if kind is not None:
        ids = set(r["static_line_ids"] + r["mixed_line_ids"]).intersection(c["line_ids"])
        basis = w["kind_basis"]
        check(
            kind == c[_KIND] == r[_KIND]
            and c["basis"] in ("fixed", "mixed", "issuer")
            and sorted(ids) == w["label_ids"]
            and (
                kind in ("cargo_col_hdrs", "freight_col_hdrs")
                if basis == "aligned_heading_groups"
                else _KINDS.get(basis) == kind
            ),
            "Unsupported chrome kind",
        )
    if place is not None:
        check(
            kind is not None
            and place == c[_PLACE] == r[_PLACE] == _PLACES.get(w["placement_basis"]),
            "Unsupported caption placement",
        )


def _table(name, p, q, prior, w):
    """Tie additions to the exact ordered headings, physical slots or absence proof."""
    t = q["tables"][name]
    proof = w["proof"]
    status = w["status"]
    groups = t["groups"]
    check(
        proof["prior_status"] == prior["status"]
        and proof["review_id"] == t["region_id"]
        and proof["review_groups"] == groups
        and proof["review_citations"] == t["line_ids"]
        and (status == "conflict") is w["block_track"] is bool(w["conflicts"])
        and w["block_presence"] is (name == "freight" and "presence_disagreement" in w["conflicts"])
        and len(w["slots"]) == masks.TRACK_COUNT,
        "Detached table corroboration",
    )
    if name == "freight" and p[_FREIGHT] is not None and t["present"] not in (None, p[_FREIGHT]):
        check(w["block_presence"], "Missing freight dispute")
    anchors = [r for r in p["regions"] if r["semantic_role"] == attributes._ANCHOR[name]]
    check(proof["header_ids"] == [r["id"] for r in anchors], "Detached table anchor")
    for h in anchors:
        if h["table_column_headers"] and (
            t["headings"] is False
            or t["present"] is False
            or (groups and h["table_columns_resolved"] and groups != h["table_column_headers"])
        ):
            check(w["block_track"], "Changed header retained")
    tracks = []
    tail = None
    if status in {"conflict", "withheld"}:
        check(w["present"] is w["headings"] is None, "Activated abstention")
    else:
        check(
            w["present"] is t["present"] and w["headings"] is t["headings"],
            "Unconfirmed table status",
        )
        source = proof["source"]
        intact = q["missing"] == [] and all(r["basis"] is not None for r in q["regions"])
        if status == "supported_groups":
            check(
                t["present"] is t["headings"] is True and groups and len(anchors) == 1,
                "Missing grouped header",
            )
            h = anchors[0]
            ids = {i for g in groups for i in g}
            c = next(r for r in q["regions"] if r["id"] == h["id"])
            check(
                h["id"] == t["region_id"]
                and h["table_columns_resolved"]
                and groups == h["table_column_headers"]
                and ids <= set(t["line_ids"]).intersection(c["line_ids"])
                and c[_KIND]
                == h[_KIND]
                == ("freight_col_hdrs" if name == "freight" else "cargo_col_hdrs")
                and c["basis"] in ("fixed", "mixed"),
                "Unconfirmed ordered header",
            )
            if source == "local.columns":
                check(
                    prior["status"] == "supported_groups" and prior["header_id"] == h["id"],
                    "Missing prior header",
                )
                tracks = [s for s in prior["slots"] if s["used"]]
            else:
                check(
                    source == "independent_gap_probe"
                    and prior["reasons"] == ["no_second_reading"]
                    and len(proof["spans_px"]) == len(groups),
                    "Missing independent gap proof",
                )
                tracks = proof["tracks"]
                for i, track in enumerate(tracks):
                    start = track["x_start"]
                    check(
                        (start is None) == (track["basis"] is None)
                        and start in (None, p[name + "_columns"][i]["x_start"])
                        and (
                            track["hdr_left_divider"] == track["body_left_divider"] == "none"
                            and track["basis"] == "first_text_anchor"
                            if not i
                            else track["hdr_left_divider"] == track["segments"]["header"]["weight"]
                            and track["body_left_divider"] == track["segments"]["body"]["weight"]
                        ),
                        "Unbound gap measurement",
                    )
            check(
                [s["native_ids"] for s in tracks] == groups
                and all(s["used"] is True for s in tracks),
                "Misindexed group evidence",
            )
            closed = (
                intact
                and ids == set(h["static_line_ids"])
                and not h["unresolved_line_ids"]
                and all(s["x_start"] is not None for s in tracks)
            )
            check(proof["closed_count"] is closed, "Unsupported unused suffix")
            tail = False if closed else None
        else:
            check(
                intact and p[name + "_columns"] == [] and t["headings"] is False,
                "Unproven empty header set",
            )
            if status == "supported_body_only":
                check(
                    t["present"] is True
                    and source == "cited_body_without_header"
                    and t["region_id"] == proof["body_id"],
                    "Unconfirmed table body",
                )
            else:
                check(
                    status == "supported_absent"
                    and t["present"] is False
                    and (
                        (
                            source == "fixed_legal_inventory"
                            and (p["role"] == "L" or prior["status"] == "supported_empty")
                        )
                        or (name, source)
                        in {
                            ("freight", "dual_absence_context"),
                            ("container", "reviewed_goods_body"),
                        }
                    ),
                    "Unconfirmed table absence",
                )
            if source != "fixed_legal_inventory":
                ids = proof["joint_ids"]
                rid = proof["body_id"] if t["present"] else proof["context_id"]
                cited = next(c["line_ids"] for c in q["regions"] if c["id"] == rid)
                check(
                    ids and set(ids) <= set(t["line_ids"]).intersection(cited),
                    "Missing body or absence citations",
                )
                if name == "freight":
                    check(
                        p[_FREIGHT] is t["present"]
                        and set(ids) <= set(p["reader_evidence"][_FREIGHT]["line_ids"]),
                        "Unconfirmed freight context",
                    )
            tail = False
    for i, slot in enumerate(w["slots"]):
        check(type(slot["k"]) is int and slot["k"] == i, "Misindexed column")
        if i < len(tracks):
            check(
                tracks[i]["k"] == i
                and slot["used"] is True
                and all(slot[k] == tracks[i][k] for k in masks.COLUMN),
                "Detached measured column",
            )
        else:
            check(
                slot["used"] is tail and all(slot[f] is None for f in ("x_start", *masks.DIVIDERS)),
                "Unproven suffix",
            )


def _columns(name, o, w, erased, output, counts):
    local = o["local"]["columns"]["tables"][name]
    suffix = o["inventory"]["tables"][name]["candidate_unused"]
    absent = o["absence"]["absence_confirmed"]
    dispute = w is not None and w["block_track"]
    slots = []
    for i, base in enumerate(local["slots"]):
        added = w["slots"][i] if w else None
        fields = {}
        for key in masks.COLUMN:
            before = base[key]
            if absent or i in suffix or base["used"] is False:
                before = False if key == "used" else "[UNUSED]" if key in masks.DIVIDERS else None
            extra = added[key] if added else None
            if added and added["used"] is False and key in masks.DIVIDERS:
                extra = "[UNUSED]"
            if extra is not None and before not in (None, extra):
                dispute = True
            fields[key] = (before, extra if before is None else before)
        slots.append(fields)
    if dispute:
        counts["disputed/" + name + "_track"] += 1
    for fields, slot in zip(slots, output, strict=True):
        for key, (old, value) in fields.items():
            result = None if dispute else value
            if (old is None) != (result is None):
                counts[("added/" if old is None else "withheld/") + name + "/" + key] += 1
            _claim(slot, key, None if erased else result)
    return not dispute and any(s["used"][1] is True for s in slots)


def _scalar(key, old, candidate, direct, veto, counts):
    choices = {x for x in (old, candidate, direct) if x is not None}
    if veto or len(choices) > 1:
        counts["disputed/" + key] += 1
        if old is not None:
            counts["withheld/" + key] += 1
        return None
    if old is None and candidate is not None:
        counts["added/" + key] += 1
    return old if old is not None else candidate


def validate(p, m, o, row, d, a):
    """Check one eligible payload after certify.validate_record and geometry."""
    try:
        _validate(p, m, o, row, d, a)
    except (KeyError, IndexError, TypeError, AttributeError, StopIteration) as error:
        raise ValueError("Malformed corroboration proof") from error


def _validate(p, m, o, row, d, a):
    info = row["attribute_evidence"]
    q = _bound(p, m, o, row, a, info)
    ident = info["identity"]
    _identity(p, o, q, ident)
    if q is not None:
        _style(p, o, q, info["style"])
    regions = dict(zip(d["region_order"], d["regions"][: len(d["region_order"])], strict=True))
    check(regions.keys() == {r["id"] for r in p["regions"]}, "Missing region")
    touched, erased = _alternate(p, o, row, regions, d["page"])
    local = o["local"]
    counts = Counter()
    active = {}
    tables = info["tables"]["tables"] if q else {}
    for name in masks.TABLES:
        w = tables.get(name)
        if q:
            _table(name, p, q, local["columns"]["tables"][name], w)
        active[name] = _columns(name, o, w, name in erased, d["tables"][name], counts)
    for key in (*_ID, _STYLE, _FREIGHT):
        old = local["controls"]["controls"][key]
        direct = q[key] if q else None
        if key in _ID or (q and key == _STYLE):
            w = ident if key in _ID else info["style"]
            candidate, veto = w[key], key in w["conflicts"]
        elif q:
            candidate, veto = tables["freight"]["present"], tables["freight"]["block_presence"]
        else:
            candidate, veto = None, False
        value = _scalar(key, old, candidate, direct, veto, counts)
        if key == _FREIGHT and value is False and active["freight"]:
            value = _scalar(key, value, None, None, True, counts)
        invalidate = (key == _STYLE and touched) or (key == _FREIGHT and "freight" in erased)
        _claim(d["conditioning"], key, None if invalidate else value)
    for i, r in enumerate(p["regions"]):
        rid = r["id"]
        prior = local["chrome"]["regions"][i]
        check(prior["id"] == rid, "Detached prior chrome")
        if q:
            c = q["regions"][i]
            w = info["chrome"][rid]
            _chrome(i, r, c, w)
        for key in (_KIND, _PLACE):
            value = prior[key]
            if q:
                value = _scalar(key, value, w[key], c[key], key in w["conflicts"], counts)
            _claim(regions[rid], key, None if rid in touched else value)
    check(
        dict(counts) == info["counts"]
        and all("attribute_" + k in row["warnings"] for k in counts if k.startswith("disputed/")),
        "Unreported attribute changes",
    )
