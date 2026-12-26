"""Independently evidenced control additions on issued conditional cells only.

Call on authenticated, replayed inputs and the pristine target dictionary,
before changing any coordinates. No output here certifies an inventory,
revives an erased cell, overrides a claim, or grants a permission. In
particular, assigning a predominant printed grid cannot label an unseen edge.
No classification of an issuer by familiarity or a generic bill by title.
"""

from __future__ import annotations

import sys
from collections import defaultdict

from scripts.r38_supervision import controls
from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    attribute_identity,
    attribute_tables,
    attribute_targets,
    layout_targets,
    local_controls,
    masks,
    observations,
    page_controls,
    page_scope,
    principal,
    track_scope,
    verified_columns,
    verified_rules,
)


def modules():
    return [
        sys.modules[__name__],
        controls,
        *local_controls.modules(),
        attribute_targets,
        observations,
        layout_targets,
    ]


def _bound(p, m, o, row, data, proof, review, page):
    """Do not treat a held manifest row or an alternate frame as an issued page."""
    observations.join(o, address(row), m)
    binding = p["split_binding"]
    check(
        address(p["native_ref"])
        == address(binding)
        == address(row)
        == (p["source_sha256"], p["source_page_index"])
        == (page["source_sha256"], page["source_page_index"])
        and row["use"] == p["use"] == page["use"] == "bill"
        and row["source_decision"] == "bill_measured"
        and row["split"] == p["split"] == page["split"] in ("train", "expansion")
        and row["annotation_lane"] == o["annotation_lane"] in ("development", "known_form")
        and row["logical_index"] == p["page_index"] == page["page_index"]
        and row["pdf_id"] == p["pdf_id"] == page["pdf_id"]
        and row["role"] == p["role"] == page["role"]
        and row["proposal_sha256"] == p["proposal_sha256"] == o["proposal_sha256"]
        and row["native_record_sha256"] == p["native_ref"]["record_sha256"]
        and row["raster_sha256"] == page["raster_sha256"] == p["raster_sha256"]
        and all(
            row[name] == binding[name]
            for name in ("split_group_id", "isolation_group_id", "split", "use", "role")
        )
        and p["stratum"] != "exposed"
        and not row["annotation_holds"]
        and not p["reader_errors"]
        and p["raster_only"] is False
        and all(
            row[f] is False
            for f in (
                "training_approved",
                "clerk_approved",
                "transfer_approved",
                "packet_inheritance_approved",
                "caption_reuse_approved",
                "unmasked_training_approved",
                "unseen_evaluation_approved",
            )
        )
        and row["attribute_call_id"] == (review["call_id"] if review else None),
        "Restricted or detached control source",
    )
    masks.validate(data)
    if proof is not None:
        check(
            row["route"] == "review"
            and row["blocks"]
            and not row["target"]
            and sha(encode(data)) == proof["target_sha256"]
            and proof["controls"]["proposal_sha256"] == p["proposal_sha256"],
            "Unissued or altered local view",
        )
        erased, tracks = set(proof["erased"]), set(proof["erased_tracks"])
        role = data["conditioning"]["values"]["page_role"]
        check(
            local_controls.expected(data, proof["controls"], erased, tracks, role)
            == data["conditioning"]["values"],
            "Detached local exclusions",
        )
        if proof["alternate_sha256"] or proof["masked_role"] or proof.get("function"):
            return None
    else:
        check(
            row["route"] in {"measurements", "joint"}
            and not row["blocks"]
            and row["target"]
            and not layout_targets.eligibility(p, m, o)[0],
            "Unissued base page",
        )
        erased, tracks = set(), set()
    role = data["conditioning"]["values"]["page_role"]
    local = o["local"]
    frame = local["controls"]
    if (
        role is None
        or role != p["page_role"]
        or role != o["scope"]["page_role"]
        or role != frame["controls"]["page_role"]
        or o["scope"]["blocks"]
        or frame["blocks"]
        or m["targeted"]
        or row["alternate_sha256"]
        or (o["alternate"] and o["alternate"]["changes"])
        or p["transport"] != "ocean"
        or not all(page_scope._cited(p, name) for name in ("page_role", "transport"))
    ):
        return None
    decision, blocks, _ = attribute_targets.decide(p, o, review)
    if blocks or (review and (not decision or decision["missing"] != [])):
        return None
    rows = {name: data["regions"][i] for i, name in enumerate(data["region_order"])}
    check(
        set(rows) == {r["id"] for r in p["regions"]}
        and erased <= rows.keys()
        and tracks <= data["tables"].keys()
        and all(not any(t["mask"].values()) for name in tracks for t in data["tables"][name])
        and all(not any(rows[r]["mask"].values()) for r in erased),
        "Lost isolation proof",
    )
    unsafe, stable, clean = local_controls._dependencies(p, m, o, rows, erased, None)
    if (
        not (attribute_identity._ids(p, "page_role") | attribute_identity._ids(p, "transport"))
        <= stable
    ):
        return None
    track_scope._bind(p, m, o)
    check(
        controls._raw_hash(page) == row["native_record_sha256"], "Detached native control evidence"
    )
    return rows, unsafe, stable, clean, tracks, decision


def _shared(groups):
    """Count separate physical cuts with opposed cells over an overlapping span."""
    return [
        center
        for center, sides in sorted(groups.items())
        if page_controls._adjacent({center: sides})
    ]


def _grid(p, m, o, page, rows, unsafe, decision):
    """Require predominantly two-axis cell structure plus an actual shared grid.

    The majority is over the entire proposed page including erasures. Two
    distinct shared lines per axis rule out a single central partition or
    cross. Neither one framed title nor a lone divider is a grid.
    """
    local = o["local"]
    rules = verified_rules.analyze(m, p, page)
    check(rules == local["rules"], "Changed physical grid observation")
    walls = [defaultdict(lambda: ([], [])) for _ in range(2)]
    both = []
    for i, r in enumerate(p["regions"]):
        rid = r["id"]
        if rid in unsafe:
            continue
        axes = set()
        for j, side in enumerate(masks.SIDES):
            primary = rules["regions"][i]["edges"][side]
            more = local["more"]["regions"][i]
            check(more["id"] == rid, "Misplaced rule supplement")
            extra = more["edges"][side]
            if primary["status"] in page_controls._DRAWN:
                if "shared_wall" in primary["proof"]:
                    peer = verified_rules._facing(p["regions"], i, j)
                    if peer is None or p["regions"][peer]["id"] in unsafe:
                        continue
                edge = primary
            elif extra["coordinate_mask"]:
                check(
                    extra["status"] in ("pdf_and_raster", "cross_section")
                    and r["edge_details"][side]["status"] == "observed",
                    "Invalid observed edge",
                )
                edge = extra
            else:
                continue
            value = rows[rid]["values"][masks.XY[j]]
            if value is None:
                continue
            check(layout_targets.side([edge], value)[0] is not None, "Missing rule coordinate")
            center = edge["center_px"]
            check(center == r["edge_details"][side]["canonical_px"], "Displaced grid edge")
            axis = j % 2
            span = m["rules"]["regions"][i]["edges"][side]["span_px"]
            walls[axis][center][j // 2].append((rid, *span))
            axes.add(axis)
        if len(axes) == 2:
            both.append(rid)
    if 2 * len(both) <= len(rows) or (decision and set(decision["form_cells"]).isdisjoint(both)):
        return None
    x, y = map(_shared, walls)
    if len(x) < 2 or len(y) < 2:
        return None
    return dict(cells=both, denominator=len(rows), shared_x_px=x, shared_y_px=y)


def _waybill(p, m, o, page, rows, unsafe, clean):
    """A plain waybill is insufficient. Verify the mode on this same face."""
    if (
        p["role"] != "F"
        or p["page_index"] != 0
        or p["page_role"] != "cover_bl"
        or p["negotiability"] != "non_negotiable"
        or m["typography"]["pdf_source"] != "pdf"
        or not all(page_scope._cited(p, name) for name in ("negotiability", "doc_type"))
    ):
        return None
    titles = [r for r in p["regions"] if r["semantic_role"] == "document_title"]
    if len(titles) != 1:
        return None
    r = titles[0]
    rid = r["id"]
    cited = attribute_identity._ids(p, "doc_type")
    if (
        rid in unsafe
        or len(r["static_line_ids"]) != 1
        or r["mixed_line_ids"]
        or r["clerk_line_ids"]
        or r["unresolved_line_ids"]
        or rows[rid]["values"]["semantic_role"] != "document_title"
        or rows[rid]["values"]["region_kind"] != "brand_header"
        or r["orientation"] != "horizontal"
        or not cited <= clean
    ):
        return None
    i = r["static_line_ids"][0]
    lines = page["ocr_lines"]
    nonneg = attribute_identity._ids(p, "negotiability")
    if (
        i not in cited & nonneg
        or not nonneg <= clean
        or principal._norm(lines[i]["text"]) not in attribute_identity._WAYBILLS
    ):
        return None
    if not principal._witness(m, p, o["local"]["owners"], lines, r, i, "fixed"):
        return None
    # Keep the entire-title veto separate from the mode proof. Optional or
    # incompatible title clauses must not be resolved by a vessel field.
    for line in lines:
        if line["native_idx"] == i:
            continue
        text = principal._norm(line["text"])
        if (
            text in attribute_identity._TITLES
            or text in attribute_identity._BILLS
            or text in attribute_identity._WAYBILLS
            or text.startswith(
                ("COMBINED TRANSPORT", "MULTIMODAL TRANSPORT", "INTERMODAL TRANSPORT")
            )
            or (
                line["native_idx"] in cited
                and {"COMBINED", "MULTIMODAL", "INTERMODAL", "HOUSE", "MASTER"} & set(text.split())
            )
        ):
            return None
    context = attribute_identity._ids(p, "transport")
    route = {}
    spans = defaultdict(list)
    for s in m["semantic"]["spans"]:
        spans[s["native_idx"]].append(s)

    def corroborated(indices, kind, rid):
        for idx in indices:
            if len(spans[idx]) != 1:
                return False
            span = spans[idx][0]
            if not all(
                who and who["kind"] == kind and who["region_id"] == rid
                for who in (span["first"], span["second"])
            ):
                return False
        return True

    for cell in p["regions"]:
        key = cell["id"]
        name = cell["semantic_role"]
        if name not in {"port_loading", "port_discharge", "vessel_only", "vessel_voyage"}:
            continue
        headings = set(cell["static_line_ids"]) & context & clean
        entries = set(cell["clerk_line_ids"]) & clean
        if (
            key in unsafe
            or not headings
            or not entries
            or cell["mixed_line_ids"]
            or cell["unresolved_line_ids"]
            or rows[key]["values"]["semantic_role"] != name
            or rows[key]["values"]["region_kind"] != "route_box"
            or not corroborated(headings, "fixed", key)
            or not corroborated(entries, "entry", key)
        ):
            return None
        if name in route:
            return None
        route[name] = dict(region=key, headings=sorted(headings), entries=sorted(entries))
    if (
        len(route) != 3
        or not {"port_loading", "port_discharge"} <= route.keys()
        or not ({"vessel_only", "vessel_voyage"} & route.keys())
    ):
        return None
    return dict(region=rid, title_line=i, route=route)


def _signed(p, m, o, page, rows, unsafe, clean, decision):
    """Match one full declaration of the *carrier*, never the signing agent.

    The registry crosswalk and size criterion are in principal.py. The
    execution box must explicitly name that legal principal on one visible
    PDF run. The same operator must also have separately cited, paired
    stationery in its logo box. Neither alone is sufficient. No cross-bill
    transfer, substring match, identity output or use as a negative list.
    """
    field = "carrier_tier"
    if (
        p["role"] != "F"
        or p["page_index"] != 0
        or p["page_role"] != "cover_bl"
        or p["doc_type"] == "HBL"
        or not page_scope._cited(p, field)
        or m["typography"]["pdf_source"] != "pdf"
        or (
            decision
            and (decision["doc_type"] == "HBL" or not set(decision["carrier_ids"]) <= clean)
        )
    ):
        return None
    ids = attribute_identity._ids(p, field)
    if not ids <= clean:
        return None
    lines = page["ocr_lines"]
    words = {i: principal._norm(s["text"]) for i, s in enumerate(lines)}
    claims = {
        i: t.removeprefix("SIGNED FOR THE CARRIER ")
        for i, t in words.items()
        if t.startswith("SIGNED FOR THE CARRIER ")
    }
    if len(claims) != 1:
        return None
    i, legal = next(iter(claims.items()))
    if i not in ids or legal not in principal._OPERATORS:
        return None
    alias = principal._norm(principal._OPERATORS[legal])
    logos = [j for j, t in words.items() if t == alias and j in ids]
    if len(logos) != 1:
        return None
    j = logos[0]
    for k, t in words.items():
        if k not in (i, j) and (
            t.startswith(
                (
                    "CARRIER:",
                    "CARRIER :",
                    "CARRIER -",
                    "CARRIER IS ",
                    "SIGNED FOR THE CARRIER",
                    "AS CARRIER",
                )
            )
            or t.endswith((" AS CARRIER", " AS CARRIER."))
            or t in principal._OPERATORS
            or principal._TITLES.get(t) == "HBL"
        ):
            return None
        if k in ids and {"AGENT", "AGENTS", "BEHALF", "VESSEL", "NVOCC", "FORWARDER"} & {
            w.strip(".,:;()") for w in t.split()
        }:
            return None
    typed = {z["native_idx"]: z for z in m["typography"]["lines"]}
    signer = typed[i]
    extent = [0, len(lines[i]["text"])]
    if not (
        signer["axis_status"] == "pdf_direction"
        and signer["pdf_direction"] == "horizontal"
        and signer["pdf_status"] == "exact_sequence"
        and len(signer["runs"]) == 1
        and signer["runs"][0]["span"] == extent
        and len(signer["pieces"]) == 1
        and signer["pieces"][0]["kind"] == "fixed"
        and signer["pieces"][0]["span"] == extent
        and signer["pieces"][0]["pdf_box_status"] == "observed"
    ):
        return None
    owners = o["local"]["owners"]["spans"]
    result = {}
    for idx, role, box, kinds in (
        (i, "signature", "execution_box", {"fixed", "issuer"}),
        (j, "brand_logo", "brand_header", {"issuer"}),
    ):
        regions = [r for r in p["regions"] if r["semantic_role"] == role]
        atoms = [a for a in owners if a["native_idx"] == idx]
        if len(regions) != 1 or len(atoms) != 1:
            return None
        cell = regions[0]
        rid = cell["id"]
        values = rows[rid]["values"]
        atom = atoms[0]
        span = m["semantic"]["spans"][atom["semantic_index"]]
        other = span["second"]
        if not (
            rid not in unsafe
            and idx in cell["static_line_ids"]
            and values["semantic_role"] == role
            and values["region_kind"] == box
            and values["orientation"] == "horizontal"
            and span["first"]["kind"] == "fixed"
            and span["first"]["mask"] == "proposed"
            and span["placement_status"] == "matched_proposal"
            and span["status"] in principal._SUPPORTED
            and other
            and atom["layout_supported"]
            and other["kind"] == atom["kind"] in kinds
            and atom["native_idx"] == span["native_idx"] == idx
            and atom["start"] == span["start"] == 0
            and atom["end"] == span["end"] == len(lines[idx]["text"])
            and typed[idx]["id"]
            == atom["region_id"]
            == span["first"]["region_id"]
            == other["region_id"]
            == rid
            and not atom["proof_indices"]
            and not span["proof_indices"]
            and not atom["reasons"]
        ):
            return None
        if decision:
            prior = next(c for c in decision["regions"] if c["id"] == rid)
            if prior["basis"] not in (
                {"issuer", "graphic"} if idx == j else {"issuer", "mixed", "fixed"}
            ):
                return None
        result[role] = dict(region=rid, native_idx=idx, span_index=atom["semantic_index"])
    return dict(result, registry="declared_principal_unctad_2026_ii4")


def _freight(p, m, o, page, rows, unsafe, stable, clean, data, decision):
    """A printed multi-column header suffices without interpreting totals.

    Keep the stricter column projection intact. Extra citations can support
    another control only on their own evidence. Reject any moved, erased,
    conflicted or unrelated reference and require *every* header citation.
    """
    source = o["local"]["columns"]["tables"]["freight"]
    rid = source["header_id"]
    if (
        source["status"] != "supported_groups"
        or rid in unsafe
        or "freight" in p["pixel_audit"]["internal_header_rules"]
    ):
        return None
    r = rows[rid]["values"]
    if (
        r["semantic_role"] != "freight_charges"
        or r["region_kind"] != "freight_table"
        or r["static_chrome_kind"] not in (None, "freight_col_hdrs")
    ):
        return None
    track_scope._positive("freight", p, m, source)
    active = [c for c in source["slots"] if c["used"] is True]
    header = {i for c in active for i in c["native_ids"]}
    cited = attribute_identity._ids(p, "has_freight_table")
    if len(active) < 2 or not header <= cited <= stable or not header <= clean:
        return None
    kept = [s for s in data["tables"]["freight"] if s["values"]["used"] is True]
    if kept != masks.table(source)[: len(active)]:
        return None
    # An additional value in the totals or body neither proves nor refutes a
    # measured set of printed header labels. Never use disputed entry atoms.
    ignored = cited - header
    for s in m["semantic"]["spans"]:
        if s["native_idx"] in ignored:
            name = rows[s["first"]["region_id"]]["values"]["semantic_role"]
            if (
                s["first"]["kind"] not in {"entry", "unresolved"}
                or name not in {"freight_charges", "freight_totals"}
                or (s["native_idx"] not in clean and name != "freight_totals")
            ):
                return None
    owners = o["local"]["owners"]
    atoms = verified_columns._atoms(m, owners, page)
    if not all(
        atoms.get(i) and verified_columns._stationery(atoms[i], owners, m, rid) for i in header
    ):
        return None
    if decision:
        headers, bodies = attribute_tables._anchors(p, "freight")
        if not set(
            decision["tables"]["freight"]["line_ids"]
        ) <= clean or attribute_tables._conflicts(
            p,
            "freight",
            headers,
            bodies,
            decision["tables"],
            {r["id"]: r for r in decision["regions"]},
            source,
        ):
            return None
    return dict(
        region=rid,
        header_lines=sorted(header),
        slots=[s["k"] for s in active],
        ignored_auxiliary_ids=sorted(ignored),
    )


def analyze(p, m, o, row, data, proof, review, page):
    """Produce positive corroboration only, preserving every input and mask."""
    context = _bound(p, m, o, row, data, proof, review, page)
    if not context:
        return {}
    rows, unsafe, stable, clean, tracks, decision = context
    out = {}

    def possible(name, value):
        return (
            data["conditioning"]["values"][name] is None
            and p[name] == value
            and p["masks"]["controls"][name] == "proposed"
            and p["reader_evidence"][name] is not None
            and bool(p["reader_evidence"][name]["observation"].strip())
            and o["local"]["controls"]["controls"][name] in (None, value)
            and (not decision or decision[name] in (None, value))
        )

    def propose(name, reason, evidence):
        if evidence:
            out[name] = dict(value=p[name], reason=reason, evidence=evidence)

    if (
        possible("form_style", "full_ruled")
        and not tracks
        and not p["pixel_audit"]["internal_header_rules"]
        and attribute_identity._ids(p, "form_style") <= clean
        and (not decision or unsafe.isdisjoint(decision["form_cells"]))
    ):
        propose(
            "form_style",
            "majority_two_axis_shared_grid",
            _grid(p, m, o, page, rows, unsafe, decision),
        )
    if possible("doc_type", "SWB") and (not decision or set(decision["doc_ids"]) <= clean):
        propose(
            "doc_type",
            "printed_waybill_with_ocean_route",
            _waybill(p, m, o, page, rows, unsafe, clean),
        )
    if possible("has_freight_table", True) and "freight" not in tracks:
        propose(
            "has_freight_table",
            "verified_printed_charge_columns",
            _freight(p, m, o, page, rows, unsafe, stable, clean, data, decision),
        )
    if possible("carrier_tier", "large_carrier"):
        propose(
            "carrier_tier",
            "printed_signature_principal_and_paired_brand",
            _signed(p, m, o, page, rows, unsafe, clean, decision),
        )
    return out
