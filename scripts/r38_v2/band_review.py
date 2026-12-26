"""Local title-band evidence, independent of regional type and table extent.

The released component erasure still applies. These narrower observations
describe printed heading positions only. Require agreement with both the
blind crop reader and an independent visual inventory. Earlier answers
can veto, never break a tie or justify a body, count, blank or control.
"""

from functools import lru_cache
from weakref import ref

from scripts.r38_refine import (
    allocation_captions,
    attribute_chrome,
    attribute_tables,
    defect_scope,
    header_bands,
    local_isolation,
    masks,
    ml_columns,
    ml_headings,
    recheck,
    secondary_cells,
    track_scope,
    typography,
    verified_chrome,
    verified_columns,
)
from scripts.r38_supervision import extents
from scripts.r38_supervision.store import address, check, encode, sha

from . import cargo, freight_review, review_evidence, tables_header, tables_physical
from .claims import Claim

DIGEST = "ffa6f28be9a2588ced677321caf222169dd437ad6d52994dc944eb0688536222"


@lru_cache(maxsize=1)
def _reviews():
    return review_evidence._load("bands", DIGEST)


def _compatible(row, h, targets):
    """No new grant may contradict independently active region or control fields."""
    slot = targets["regions"][targets["region_order"].index(row["rid"])]["values"]
    return (
        all(
            slot[k] in (None, h[k])
            for k in ("region_kind", "semantic_role", "static_chrome_kind", "orientation")
        )
        and slot["print_present"] is not False
        and (
            row["family"] != "freight"
            or targets["conditioning"]["values"]["has_freight_table"] is not False
        )
    )


def _scope(page):
    p, m, o = page.proposal, page.measurement, page.observation
    proof = page.local_trace["proof"]
    if (
        page.local_index["scope"] != "local"
        or page.manifest["role"] not in ("F", "R")
        or p["stratum"] in ("sparse_review", "exposed")
        or p["transport"] != "ocean"
        or p["reader_errors"]
        or m["targeted"]
        or m.get("comparison_derivation")
        or o["scope"]["blocks"]
        or o["scope"]["page_role"] != p["page_role"]
        or set(o["scope"]["warnings"]) - {"lane_known_form", "packet_sequence_only"}
        or defect_scope._UNSAFE.intersection(page.manifest["warnings"])
        or m["semantic"]["page_role"]["status"] != "matched_proposal"
        or proof.get("alternate_sha256")
        or proof.get("wall", {}).get("resolved")
        or (o.get("alternate") and o["alternate"]["changes"])
        or {"function", "maritime"} & proof.keys()
        or any(not r or r["errors"] or not r["decisions"] for r in (page.cell, page.attribute))
        or page.attribute["decisions"]["missing"] != []
    ):
        return None
    check(
        page.key == address(page.manifest) == address(page.ml)
        and page.ml["field_supervision_approved"] is True
        and page.ml["training_approved"] is False
        and p["role"] == page.native["role"] == page.manifest["role"],
        "Unauthorized heading band source",
    )
    allocation_captions._issued(
        p, m, o, page.manifest, page.local["targets"], proof, page.native, page.attribute
    )
    return header_bands._bound(
        p, m, o, page.manifest, page.native, page.cell, page.attribute, proof["tables"]
    )


def _anchor(page, row):
    """Only actor granularity or dependent-body holds are separable.

    Compounding does not contradict a single explicitly grouped printed
    line. If the original cell reader marked a compound, require an older
    pre-band question, its sole dissent to be instance and the revised
    attribute reader to report a fixed, complete band. For the reverse
    direction require a confirmed primary and only grouped, static print.
    """
    p, m, o = page.proposal, page.measurement, page.observation
    d = page.attribute["decisions"]
    f, rid = row["family"], row["rid"]
    hs, bs = attribute_tables._anchors(p, f)
    if len(hs) != 1 or len(bs) != int(f == "cargo"):
        return None
    h = hs[0]
    b = bs[0] if bs else None
    check(h["id"] == rid and (b["id"] if b else None) == row["body"], "Detached heading actors")
    pair = {z["id"] for z in hs + bs}
    proof = page.local_trace["proof"]
    tr = proof["tables"]["tracks"][f]
    src = o["local"]["columns"]["tables"][f]
    check(
        tr["measurement_sha256"] == sha(encode(src)) and f in proof["erased_tracks"],
        "Stale heading mask or measurement",
    )
    t = d["tables"][f]
    cells = {a["id"]: a for a in d["regions"]}
    direct = cells[rid]
    u = next(z for z in m["semantic"]["regions"] if z["region_id"] == rid)
    reasons = proof["cells"]["reasons"].get(rid, [])
    diag = page.ml_trace["diagnostics"]
    if (
        t["headings"] is not True
        or t["present"] is not True
        or not attribute_tables._matches(h, t)
        or not 1 < len(t["groups"]) < masks.TRACK_COUNT
        or set(tr["region_ids"]) != pair
        or tr["repetitions"]
        or tr["source_reasons"]
        or tr["source_warnings"]
        or tr["diagnostics"]
        or f in p["pixel_audit"]["internal_header_rules"]
        or rid in diag["type_veto"]
        or u["canonical_mask"] != "proposed"
        or u["fields"]["orientation"] != "matched_proposal"
        or h["orientation"] != "horizontal"
        or not cargo._history(o, page.cell, page.attribute, pair)
        or any(
            z["id"] in m["allocation"]["allocation_px"]
            or o["screen"]["boxes"][z["id"]] != z["box_norm_canonical"]
            or not header_bands._aligned(p, m, z["semantic_role"], z["id"])
            for z in hs + bs
        )
    ):
        return None
    compound = any(cells[j]["basis"] == "compound" for j in pair)
    if (
        tr["attribute_conflicts"] != (["defective_anchor"] if compound else [])
        or tr["blocked"] != compound
    ):
        return None
    entries = set(h["clerk_line_ids"])
    if entries and (
        f != "freight"
        or "band4" not in row["answers"]
        or direct["basis"] not in ("mixed", "compound")
    ):
        return None
    if not entries and direct["basis"] == "mixed":
        return None
    if direct["basis"] in ("fixed", "mixed"):
        if direct["static_chrome_kind"] != h["static_chrome_kind"]:
            return None
    elif direct["basis"] != "compound" or direct["static_chrome_kind"] is not None:
        return None
    if u["second"]["instance"] == "primary":
        if (
            u["status"] != "matched_proposal"
            or u["unresolved"]
            or u["reasons"]
            or src["status"] != "supported_groups"
            or set(src["reasons"]) - {"unconfirmed_body"}
            or set(reasons) - {"compound", "dependent_role"}
            or rid in diag["box_veto"]
        ):
            return None
        track_scope._positive(f, p, m, src)
    elif not (
        u["second"]["instance"] == "compound"
        and direct["basis"] in ("fixed", "mixed")
        and u["status"] == "unresolved"
        and u["unresolved"]
        and u["reasons"] == ["instance:compound"]
        and src["status"] == "disputed_groups"
        and src["reasons"] == ["unconfirmed_header"]
        and reasons in ([], header_bands._ORIGINAL)
        and diag["box_veto"].get(rid) in (None, "placement_or_instance_dispute")
        and recheck.recorded_units(page.cell["binding"]) is None
        and recheck.recorded_units(page.attribute["binding"]) == recheck.UNITS
    ):
        return None
    if f == "freight":
        prior = review_evidence._load("freight", freight_review.DIGEST).get(page.key, {}).get(rid)
        if prior and freight_review._design(prior) != "grid":
            return None
    actors, links, owners = track_scope._links(p, m, d)
    groups = t["groups"]
    grouped = {i for g in groups for i in g}
    static = set(h["static_line_ids"])
    owned = static | entries
    if (
        actors[f] != pair
        or any(links[j] - {j} for j in pair)
        or any(v & pair for k, v in actors.items() if k != f)
        or h["unresolved_line_ids"]
        or h["mixed_line_ids"]
        or not grouped <= static
        or owned != set(direct["line_ids"])
        or owned != {i for i, k in owners.items() if k == rid}
        or (
            static - grouped
            and not (f == "cargo" and len(static - grouped) == 1 and direct["basis"] == "fixed")
        )
        or not grouped <= set(t["line_ids"])
        or any(owners.get(j) not in pair for j in t["line_ids"])
        or any(owned.intersection(z["line_ids"]) for j, z in cells.items() if j != rid)
        or any(
            owned.intersection(z["line_ids"])
            for k, z in d["tables"].items()
            if k != f and z["present"]
        )
        or owned.intersection(p["diagnostics"]["conflicting_native_ids"])
        or any(
            v["pdf_status"] == "text_disagrees" and v["native_idx"] in owned
            for v in m["typography"]["lines"]
        )
        or not secondary_cells._observed(m, o, h, owned)
    ):
        return None
    return h, b, direct, grouped


def _inside(rect, bounds):
    x, y, u, v = bounds
    left, top, right, bottom = rect
    return x <= left < right <= u and y <= top < bottom <= v


def _entry(page, body, i, atoms, top):
    """An earlier full-height crop included entered body IDs.

    Such a line may only explain a historic objection. It can never
    corroborate a printed heading or supply a positive label.
    """
    if not body or i not in body["clerk_line_ids"] or not atoms.get(i):
        return False
    m = page.measurement
    box = page.native["ocr_lines"][i]["box_deskewed"]
    if box[1] < top or not _inside(box, verified_columns._bounds(m, page.native, body)):
        return False
    for j in atoms[i]:
        a = page.observation["local"]["owners"]["spans"][j]
        s = m["semantic"]["spans"][a["semantic_index"]]
        if (
            a["region_id"] != body["id"]
            or a["kind"] != "entry"
            or not a["layout_supported"]
            or a["reasons"]
            or s["ownership_status"] != "matched_proposal"
            or s["placement_status"] != "matched_proposal"
        ):
            return False
    return True


def _votes(row, h, grouped, entry):
    groups = h["table_column_headers"]
    banner = sorted(set(h["static_line_ids"]) - grouped)
    blind = row["blind"]
    if (
        blind["caveat"]
        or blind["width"] != len(groups)
        or blind["role"] != {"cargo": "C", "freight": "F"}[row["family"]]
    ):
        return False
    entries = set(h["clerk_line_ids"])
    if entries and (
        "band4" not in row["answers"]
        or row["family"] != "freight"
        or banner
        or not all(entry(i) for i in entries)
    ):
        return False
    exact = False
    for task, receipt in row["answers"].items():
        a = receipt["answer"]
        if not a or a["complete"] is not True:
            return False
        if task == "band4":
            # The full actor is visible to both additional readers. Require
            # an explicit monetary grid and an exact partition of ALL its
            # entered lines, independently confirmed below the heading row.
            if not (
                entries
                and a["kind"] == "grid"
                and not a["spans"]
                and a["columns"] == groups
                and len(a["entries"]) == len(entries)
                and set(a["entries"]) == entries
            ):
                return False
            exact = True
            continue
        if len(a["tables"]) != 1:
            return False
        table = a["tables"][0]
        if table["fused"] is not False or table["spans"] != banner:
            return False
        columns = table["columns"]
        if columns == groups:
            exact = True
            continue
        ids = [i for g in columns for i in g]
        extra = set(ids) - grouped
        if not (
            task == "band2"
            and (
                (row["family"] == "cargo" and "band3" in row["answers"])
                or (row["family"] == "freight" and extra <= entries)
            )
            and extra
            and len(ids) == len(set(ids))
            and [[i for i in g if i not in extra] for g in columns] == groups
            and all(entry(i) for i in extra)
        ):
            return False
    return exact


def _physical(page, row, h, direct, grouped, atoms):
    p, m, o = page.proposal, page.measurement, page.observation
    native = page.native
    d = page.attribute["decisions"]
    f = row["family"]
    static = set(h["static_line_ids"])
    owned = static | set(h["clerk_line_ids"])
    owners = o["local"]["owners"]
    bbox, polys, centers = extents._geometry(native)
    bounds = verified_columns._bounds(m, native, h)
    x, y, u, v = bounds
    for boxes in (bbox, polys):
        if any(not _inside(boxes[i], bounds) for i in owned) or any(
            x < boxes[i, 2] and boxes[i, 0] < u and y < boxes[i, 3] and boxes[i, 1] < v
            for i in atoms.keys() - owned
        ):
            return None
    if direct["basis"] in ("compound", "mixed"):
        # The separate table inventory must still name this exact fixed row.
        # Full entered lines have already passed the independent lower-entry
        # and ownership tests. Never split the box of a mixed OCR line.
        uncertain = {r["native_idx"] for r in m["variation"]["flags"]}
        uncertain.update(r["native_idx"] for r in m["variation"]["evidence"] if r["counters"])
        spans = [owners["spans"][j] for i in sorted(static) for j in atoms[i]]
        if any(
            a["kind"] != "fixed"
            or a["reasons"]
            or not a["layout_supported"]
            or m["semantic"]["spans"][a["semantic_index"]]["ownership_status"] != "matched_proposal"
            for a in spans
        ):
            return None
        parts = attribute_chrome._parts(
            m, spans, typography._ownership(native["ocr_lines"], p["regions"]), uncertain
        )
        if (
            not parts
            or parts.keys() != static
            or not verified_chrome._columns(m, h, polys, sorted(static))
        ):
            return None
    elif not ml_headings._fixed(p, m, o, native, d, h, direct, grouped, atoms, polys):
        return None
    excluded = set(page.local_trace["proof"]["erased"]) - {h["id"]}
    if set(local_isolation.isolate(p, m, o, native, excluded)["blocked_regions"]) != excluded:
        return None
    scan = verified_columns.Inspection(m, p, native, page.image, page.source.vec.get(page.key))
    if static - grouped and not (
        ml_columns._banner(h, direct, d["tables"][f], owners["spans"], native, scan.gray)
        or tables_header._padded_title(h, direct, grouped, owners["spans"], native, scan, bounds)
    ):
        return None
    spans, _, reasons, _ = verified_columns._groups(
        m, p, native, owners, atoms, centers, f, h, scan
    )
    if reasons:
        return None
    return scan, bounds, spans


def _positive(page, row, atoms):
    pair = _anchor(page, row)
    if not pair:
        return []
    h, b, direct, grouped = pair
    p = page.proposal
    f = row["family"]
    bottom = max(page.native["ocr_lines"][i]["box_deskewed"][3] for i in grouped)
    if not _votes(row, h, grouped, lambda i: _entry(page, b if b else h, i, atoms, bottom)):
        return []
    physical = _physical(page, row, h, direct, grouped, atoms)
    if not physical:
        return []
    scan, bounds, spans = physical
    if b:
        # A crop may cover a convincing printed row on a rider with a
        # narrower, offset body. It cannot authorize that table's track.
        left, top, right, _ = verified_columns._bounds(page.measurement, page.native, b)
        if not (left <= spans[0][0] and spans[-1][2] <= right and bottom <= top):
            return []
    src = page.observation["local"]["columns"]["tables"][f]
    rules = page.observation["local"]["rules"]["tables"][f]["tracks"]
    slots = p[f + "_columns"]
    raw = p["pixel_audit"]["table_evidence"][f]
    check(len(raw) + 1 == len(slots) == len(spans) == len(rules), "Changed header interval count")
    if src["status"] == "supported_groups":
        check([s["box_px"] for s in src["slots"] if s["used"]] == spans, "Detached heading spans")
    w = dict(**review_evidence.receipt(row), header_id=h["id"], groups=h["table_column_headers"])
    prefix = ("table", f)
    changes = [
        Claim((*prefix, str(j), "used"), True, "positive_header_band", w) for j in range(len(spans))
    ]
    x = spans[0][0] / page.native["deskew_wh"][0]
    check(x == slots[0]["x_start"], "Detached band first text")
    changes.append(Claim((*prefix, "0", "x_start"), x, "band_text_anchor", w))
    for j, item in enumerate(raw, 1):
        # Re-evaluate without allowing the body to support the coordinate.
        check(item["k"] == j == slots[j]["k"], "Detached title column")
        slot = verified_columns._track(j, spans, p, f, rules[j], scan, None, {})
        gap = [spans[j - 1][2], spans[j][0]]
        stroke = ml_headings._stroke(slot, item["header"], gap, bounds, scan)
        if not stroke or not tables_physical.matches(
            scan.gray, gap, stroke["band_px"], stroke["span_px"], bounds
        ):
            continue
        if src["status"] == "supported_groups":
            check(src["slots"][j]["x_start"] == slot["x_start"], "Changed measured title divider")
        witness = dict(
            **w,
            gap_px=gap,
            bounds_px=bounds,
            band_px=stroke["band_px"],
            span_px=stroke["span_px"],
            center_px=stroke["measured_px"],
            source=stroke["source"],
        )
        for field, value in (("x_start", slot["x_start"]), ("header", True)):
            changes.append(Claim((*prefix, str(j), field), value, "band_stroke", witness))
    return changes


def _bound(page, row):
    check(
        page.key == address(row)
        and page.manifest["raster_sha256"] == row["raster_sha256"]
        and page.manifest["proposal_sha256"] == row["proposal_sha256"],
        "Detached heading panel",
    )
    return next(z for z in page.proposal["regions"] if z["id"] == row["rid"])


def claims(page, targets):
    rows = _reviews().get(page.key)
    if not rows:
        return
    atoms = _scope(page)
    if not atoms:
        return
    for row in rows.values():
        slots = targets["tables"][row["family"]]
        check(
            sha(encode(slots)) == row["track_sha256"]
            and all(
                not any(s["mask"].values()) and all(v is None for v in s["values"].values())
                for s in slots
            ),
            "Heading panel requires an untouched masked track",
        )
        if _compatible(row, _bound(page, row), targets):
            yield from _positive(page, row, atoms)


@lru_cache(maxsize=1)
def _replay(page_ref):
    # A full readback recomputes evidence once per page, never once per
    # column. The producer does not populate this cache.
    page = page_ref()
    rows = _reviews()[page.key]
    atoms = _scope(page)
    check(bool(atoms), "Invalid heading page")
    return {c.path: c for r in rows.values() for c in _positive(page, r, atoms)}


def verify(page, targets, event):
    path = tuple(event["path"])
    replay = _replay(ref(page))
    c = replay.get(path)
    check(
        c is not None
        and event["provider"] == "band_review"
        and event["rule"] == c.rule
        and event["before"] is None
        and encode(event["after"]) == encode(c.value)
        and encode(event["witness"]) == encode(c.witness),
        "Unverified heading event",
    )
    _, f, _, _ = path
    row = _reviews()[page.key][c.witness["header_id"]]
    h = _bound(page, row)
    slots = targets["tables"][f]
    check(
        f == row["family"]
        and _compatible(row, h, targets)
        and len(slots) == masks.TRACK_COUNT
        and all(
            s["mask"][k] is bool(expected)
            and s["values"][k] == (expected.value if expected else None)
            for i, s in enumerate(slots)
            for k in ("used", "x_start", "header", "body")
            for expected in [replay.get(("table", f, str(i), k))]
        ),
        "Contradictory heading supervision",
    )
