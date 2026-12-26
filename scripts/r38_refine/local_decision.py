"""Audit held pages for individually supported cells in the original frame.

No page or packet approval is possible here. A page veto is never converted
to a clean page by discarding a component. Every remaining positive must
have its own observation and be independent of the discarded component.
"""

from __future__ import annotations

import sys

from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    absence_context,
    anchor_roles,
    attribute_style,
    attribute_targets,
    cargo_components,
    cell_objections,
    cell_scope,
    certify,
    component_scope,
    dataset,
    defect_scope,
    first_sheet,
    header_bands,
    joint_allocation,
    later_components,
    later_sheet,
    layout_targets,
    local_controls,
    local_isolation,
    local_targets,
    maritime,
    masks,
    page_resolution,
    page_scope,
    rejected_attributes,
    screen,
    secondary_cells,
    track_scope,
)

_ROLES = {
    "page_role_evidence",
    "page_scope_unresolved",
    "mis_staged_page",
    "entered_cargo_on_terms",
}
_GEOMETRY = {"polygon_center_outside", "substantial_overlap_pairs"}
_CELL = {
    rejected_attributes.BLOCK,
    cell_objections.BLOCK,
    "instance_compound",
    "attribute_compound",
    "unresolved_semantic_repetition",
    "unresolved_type_cap",
}
_TABLE = {
    "multiple_table_anchors",
    "column_overflow",
    "cargo_structure_unresolved",
    *("attribute_" + t + "_overflow" for t in masks.TABLES),
}
_PRECISE = dict(F={"cover_bl"}, R={"continuation_rider", "hybrid_rider"}, L={"legal_terms"})


def modules():
    return [
        sys.modules[__name__],
        absence_context,
        cargo_components,
        *certify.modules(),
        component_scope,
        *defect_scope.modules(),
        *header_bands.modules(),
        *local_targets.modules(),
        *local_isolation.modules(),
        *track_scope.modules(),
        *first_sheet.modules(),
        *later_components.modules(),
        *later_sheet.modules(),
        *maritime.modules(),
    ]


def function(p, o, proof):
    role = o["scope"]["page_role"]
    retired = set()
    if proof:
        retired = set(proof["remove_blocks"])
        stage = p["role"]
        check(
            stage in {"F", "R", "L"}
            and proof["stage"] == stage
            and address(proof) == address(o)
            and proof["proposal_sha256"] == p["proposal_sha256"]
            and proof["annotation_lane"] == o["annotation_lane"]
            and retired <= _ROLES
            and all(
                proof[k] is False
                for k in (
                    "training_approved",
                    "transfer_approved",
                    "reuse_approved",
                    "identity_certified",
                    "loss_mask",
                )
            ),
            "Detached page function proof",
        )
        if stage == "F":
            check(
                proof["function"] == "numbered_first"
                and proof["resolved_role"] is None
                and proof["remove_blocks"] == ["page_role_evidence"]
                and proof["conflicts"] == ["cover_bl", "hybrid_rider"]
                and role == p["page_role"] == "cover_bl"
                and proof["page_index"] == p["page_index"] == 0,
                "A first position cannot choose the disputed cover role",
            )
            role = None
        elif proof["function"] is None:
            check(
                stage == "L"
                and retired == {"entered_cargo_on_terms"}
                and proof["resolved_role"] is None,
                "Alarm-only proof cannot assign a stage",
            )
        else:
            role = proof["resolved_role"]
            check(
                (stage == "L" and proof["function"] == "terms" and role == "legal_terms")
                or (
                    proof["function"] == "later_sheet"
                    and role is None
                    and "entered_cargo_on_terms" not in retired
                )
                or (
                    stage == "R"
                    and proof["function"] == "continuation"
                    and "entered_cargo_on_terms" not in retired
                    and (role is None or role in _PRECISE["R"])
                ),
                "Unsupported page role correction",
            )
    return role, retired


def _propagate(lost, tracks, actors, neighbors):
    """Fixed point for every incoming/outgoing claim and every track dependency."""
    while True:
        before = len(lost), len(tracks)
        for rid in sorted(lost):
            lost.update(neighbors[rid])
        for name, ids in actors.items():
            if name in tracks or not lost.isdisjoint(ids):
                tracks.add(name)
                lost.update(ids)
        if before == (len(lost), len(tracks)):
            return


def _context_only(p, name, claim, evidence, actors):
    """Absence needs context citations, which do not make a cited cell a table.

    Permit a one-way veto only on an otherwise empty, unmeasured track.
    Any first, second, focus or attribute anchor, positive claim or conflict
    keeps the ordinary two-way dependencies, including body-only claims.
    """
    return (
        claim["present"] is False
        and claim["headings"] is False
        and claim["groups"] == []
        and claim["region_id"] is None
        and bool(claim["line_ids"])
        and not actors
        and not evidence["region_ids"]
        and evidence["observation_status"] == "proposed_empty"
        and not evidence["measured_fields"]
        and not evidence["attribute_conflicts"]
        and not evidence["source_reasons"]
        and not evidence["source_warnings"]
        and p[name + "_columns"] == []
        and p["masks"][name + "_columns"] == ["unused"] * masks.TRACK_COUNT
        and name not in p["pixel_audit"]["internal_header_rules"]
        and (name != "freight" or p["has_freight_table"] is not True)
    )


def isolate(p, m, o, page, cells, tables, decision, joint):
    actors, neighbors, owners = track_scope._links(p, m, decision)
    context = {}
    if decision:
        for name, t in decision["tables"].items():
            cited = {owners[i] for i in t["line_ids"]}
            if _context_only(p, name, t, tables["tracks"][name], actors[name]):
                context[name] = cited
            else:
                actors[name].update(cited)
    lost = set(cells["blocked_regions"]) | set(tables["blocked_regions"])
    tracks = set(tables["blocked_tracks"])
    # A peer reference in either direction and a disputed ownership
    # assignment are dependencies, not counterexamples for the survivor.
    _propagate(lost, tracks, actors, neighbors)
    steps = []
    if not joint or lost:
        while True:
            result = local_isolation.isolate(p, m, o, page, lost)
            check(
                result["proposal_sha256"] == p["proposal_sha256"]
                and result["training_approved"] is result["reuse_approved"] is False
                and lost <= set(result["blocked_regions"]) == result["reasons"].keys(),
                "Invalid isolation proof",
            )
            steps.append(result)
            lost.update(result["blocked_regions"])
            previous = len(lost)
            _propagate(lost, tracks, actors, neighbors)
            if previous == len(lost):
                break
    # These tracks have no members and therefore no outgoing dependencies.
    # Apply their incoming veto once, after all physical and semantic losses.
    tracks.update(name for name, refs in context.items() if not lost.isdisjoint(refs))
    ids = {i for i, rid in owners.items() if rid in lost}
    hide = set(tables["withheld_conditioning"])
    if ids:
        hide.update(track_scope._controls(p, o, decision, tracks, ids))
    if o.get("cell_history") and o["cell_history"]["withhold_page_role"]:
        hide.add("page_role")
    # A resolved role can rely on page-wide citations beyond the initial
    # reader. Mask that condition when any part of the proof was erased.
    return lost, tracks, "page_role" in hide, steps


def _joint(s, k, m, p, o, page, issues):
    if issues & _GEOMETRY != {"substantial_overlap_pairs"}:
        return None
    hit = joint_allocation.analyze_lazy(
        m,
        p,
        page,
        assets=lambda: (s.ev.corpus.image(k), s.ev.vec.get(k)),
        observation=o,
    )
    check(
        hit["training_approved"] is hit["reuse_approved"] is False
        and hit["proposal_sha256"] == p["proposal_sha256"]
        and hit["resolved"] is (hit["alternate"] is not None),
        "Detached joint decision",
    )
    if hit["resolved"]:
        alt = hit["alternate"]
        check(
            alt["mechanism"] == "joint_drawn_wall"
            and alt["changes"]
            and alt["geometry"]["before"] == m["allocation"]["after"]
            and all(not alt["geometry"]["after"][k] for k in _GEOMETRY),
            "Unresolved joint geometry",
        )
    return hit


def _verify_source(inputs, k, p, m, o, row):
    s = inputs.s
    packet = inputs.packets[p["pdf_id"]]
    check(
        row["route"] == "review"
        and row["target"] is None
        and row["blocks"]
        and all(row[x] == v for x, v in dataset.source_info(inputs, k).items())
        and row["stage2_screen"] == o["screen"]["blocks"]
        and row["attribute_call_id"] == (s.attributes[k]["call_id"] if k in s.attributes else None)
        and o["screen"] == screen.screen(p, s.members[k], m, packet)
        and o["scope"] == page_scope.analyze(p, packet, o["packet"]),
        "Changed source or structural evidence",
    )


def _separate(inputs, index, k, p, m, o, row, review, decision, cells, issues, pending):
    """Separate fully supported rectangles only. Do not retry the whole-page gate."""
    open_issues = pending - set(cells["blockers"])
    if open_issues - _TABLE or not defect_scope.applies(p, m, o, row, cells):
        return None
    tables = track_scope.analyze(p, m, o, attribute=review)
    if open_issues - set(tables["local_only_reasons"]):
        return None
    page = inputs.s.ev.corpus.page(k)
    pair = defect_scope.prepare(p, m, o, row, page, decision, cells)
    if not pair:
        return None
    data, scoped = pair
    closure = isolate(
        p, m, o, page, scoped, dict(tables, blocked_tracks=sorted(masks.TABLES)), decision, False
    )
    lost, tracks, _, _ = closure
    if lost == set(data["region_order"]):
        return None
    replay = (index, page) if p["split"] == "train" and p["role"] == "F" else None
    certify._anchors(replay, p, m, o, row)
    data = defect_scope.project(data, lost, tracks)
    trace = defect_scope.finish(
        p,
        m,
        o,
        page,
        inputs.packets[p["pdf_id"]],
        decision,
        review,
        data,
        scoped,
        tables,
        issues,
        closure,
    )
    return data, trace


class Processor:
    def __init__(self, inputs):
        self.inputs = inputs
        self.roles = page_resolution.prepare(inputs)
        self.index = anchor_roles.Index(inputs.s.plan, inputs.s.proposals)

    def evaluate(self, k, m, o, row):
        s = self.inputs.s
        p = s.proposals[k]
        _verify_source(self.inputs, k, p, m, o, row)
        issues, _ = layout_targets.eligibility(p, m, o)
        issues.update(row["blocks"])
        proof = {}
        if p["stratum"] == "exposed":
            issues.add("exposed")
        if (
            not o["local"]
            or o["annotation_lane"] not in {"known_form", "development"}
            or "exposed" in issues
        ):
            return None, sorted(issues), proof
        review = s.attributes.get(k)
        decision, extra, notes = attribute_targets.decide(p, o, review)
        issues.update(extra)
        proof.update(attribute_warnings=sorted(notes))
        cells = component_scope.isolate(p, m, o, cell_scope.analyze(p, m, o, decision))
        issues.update(cells["blockers"])
        proof.update(cells=cells)
        if p["role"] == "F" and issues & _ROLES == {"page_role_evidence"}:
            position = first_sheet.resolve(self.inputs, k, m, o, cells=cells)
            if position:
                proof["function"] = position
        elif p["role"] != "F" and issues & _ROLES:
            proof["function"] = page_resolution.resolve(self.inputs, k, m, o, index=self.roles)
            if proof["function"] is None:
                proof["function"] = later_sheet.resolve(self.inputs, k, m, o, index=self.roles)
        role, retired = function(p, o, proof.get("function"))
        if role is None and not (
            proof.get("function")
            and proof["function"]["function"] in {"continuation", "later_sheet", "numbered_first"}
        ):
            issues.add("page_scope_unresolved")
        elif role is not None and role not in _PRECISE[p["role"]]:
            issues.add("uncorroborated_page_stage")
        if p["role"] == "F" and {"scope_or_transport", "page_scope_unresolved"} <= issues:
            leg = maritime.analyze(
                p,
                m,
                o,
                row,
                s.ev.corpus.page(k),
                self.inputs.packets[p["pdf_id"]],
                s.checks.get(k),
                inputs=self.inputs,
            )
            if leg:
                check(role is None and not retired, "Conflicting maritime scope")
                proof["maritime"] = leg
                retired.update(leg["remove_blocks"])
        permitted = retired | _GEOMETRY | (_CELL & set(cells["local_only_reasons"]))
        pending = issues - permitted
        if cells["blockers"] and retired and pending - set(cells["blockers"]) <= _TABLE:
            scoped = later_components.select(s, p, m, o, row, proof, decision)
            if scoped is not cells:
                pending -= set(cells["blockers"])
                proof["cells"] = cells = scoped
        if cells["blockers"] and not retired and role in _PRECISE[p["role"]]:
            separate = _separate(
                self.inputs, self.index, k, p, m, o, row, review, decision, cells, issues, pending
            )
            if separate:
                data, receipt = separate
                proof.update(receipt)
                return data, [], proof
        if pending - _TABLE or cells["blockers"]:
            return None, sorted(issues - retired), proof
        tables = track_scope.analyze(p, m, o, attribute=review)
        proof.update(tables=tables)
        pending -= set(tables["local_only_reasons"]) & _TABLE
        if pending:
            return None, sorted(issues - retired), proof
        page = s.ev.corpus.page(k)
        replay = (self.index, page) if p["split"] == "train" and p["role"] == "F" else None
        certify._anchors(replay, p, m, o, row)
        if decision:
            style = attribute_style.analyze(p, m, o, decision, page)
            if style["blocks"]:
                return None, sorted((issues - retired) | set(style["blocks"])), proof
        later = "later_components" in cells
        wall = None if later else _joint(s, k, m, p, o, page, issues)
        joint = bool(wall and wall["resolved"])
        if wall:
            proof["wall"] = wall
        if joint and (
            p["form_style"] == "borderless_overlay"
            or (decision and decision["form_style"] == "borderless_overlay")
        ):
            return None, ["borderless_conflict"], proof
        alt = wall["alternate"] if joint else o["alternate"]
        revised = alt if alt and alt["changes"] else None
        data = local_targets.assemble(p, m, o, row, decision, page, role, alternate=revised)
        if data is None:
            return None, ["conflicting_alternate"], proof
        # A jointly measured wall supersedes the overlap on both endpoints.
        # With another exclusion, retain the conservative original-frame
        # dependency veto as well.
        physical = dict(o, alternate=revised) if joint else o
        lost, tracks, hide, steps = isolate(p, m, physical, page, cells, tables, decision, joint)
        if "maritime" in proof:
            if not maritime.survives(proof["maritime"], lost):
                return None, sorted(issues | {"erased_maritime_evidence"}), proof
            hide = True
        if proof.get("function") and lost:
            hide = True
        lost = secondary_cells.after(p, m, o, page, proof, lost, review)
        if not later:
            lost = header_bands.after(p, m, o, row, page, proof, lost, review, s)
        lost = absence_context.after(p, m, o, row, page, proof, lost, review, s, steps)
        lost = cargo_components.after(p, m, o, row, page, proof, lost, review, s)
        cells = proof["cells"]
        if cells.get("page_objections"):
            tracks.update(masks.TABLES)
            hide = True
        boxes = revised["geometry"]["alternate_boxes"] if revised else o["screen"]["boxes"]
        if not joint:
            check(
                all(
                    {a, b} <= lost for a, b in m["allocation"]["after"]["substantial_overlap_pairs"]
                ),
                "Leaking overlap endpoints",
            )
        if lost:
            check(steps, "Missing isolation proof")
        if revised:
            tracks.update(revised["invalidations"]["tables"])
        data = local_targets.restrict(data, excluded=lost, tracks=tracks, mask_role=hide)
        if later:
            data["page"] = local_targets.blank(masks.PAGE)
        header_bands.apply(cells, data)
        cargo_components.restrict(cells, data)
        controls = local_controls.analyze(
            p,
            m,
            o,
            page,
            self.inputs.packets[p["pdf_id"]],
            data,
            decision,
            excluded=lost,
            tracks=tracks,
            alternate=revised,
        )
        local_controls.apply(data, controls)
        track_scope.validate(
            p,
            m,
            o,
            tables,
            data,
            attribute=review,
            secondary=(page, proof) if "secondary" in proof else None,
        )
        stats = local_targets.validate(
            data,
            boxes,
            cells,
            excluded=lost,
            tracks=tracks,
            role=None if hide else role,
            controls=controls,
        )
        proof.update(
            controls=controls,
            issues=sorted(issues),
            retired=sorted(issues & retired),
            physical=steps,
            alternate_sha256=revised["observation_sha256"] if revised else None,
            erased=sorted(lost),
            erased_tracks=sorted(tracks),
            masked_role=hide,
            counts=dict(stats),
            target_sha256=sha(encode(data)),
        )
        component_scope.validate(cells, data)
        later_components.validate(cells, data, lost)
        if not stats["cells"]:
            return None, ["no_surviving_region_head"], proof
        return data, [], proof
