"""Ambiguous subtype, proven same-bill later sheet, independent non-anchor cells."""

from copy import deepcopy
from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts.r38_refine import (
    component_scope,
    local_decision,
    local_isolation,
    local_targets,
    masks,
    resolution,
)
from scripts.r38_refine import (
    later_components as later,
)
from scripts.r38_refine import (
    local_certificate_audit as audit,
)
from scripts.r38_supervision.store import address, encode, sha


@pytest.fixture
def case(monkeypatch):
    # The first box is a page counter. The cargo box is a compound and
    # must stay erased under either interpretation of the rider subtype.
    address_data = dict(sha256="a" * 64, page_index=1)
    key = address(address_data)
    binding = dict(**address_data, proposal_sha256="b" * 64, annotation_lane="known_form")
    cell = dict(call_id=21, errors=[], decisions={"regions": [{}, {}]})
    page = dict(ocr_lines=[dict(native_idx=i, text="abcd") for i in range(2)])
    base = NS(
        index={"R01": 0, "R02": 1},
        own=[[0], [1]],
        ids=np.asarray((0, 1)),
        owners=np.asarray((0, 1)),
        boxes=np.asarray(((15, 14, 30, 18), (20, 38, 50, 45))),
        centers=np.asarray(((23, 16), (35, 40))),
        rects=np.asarray(((10, 10, 40, 20), (10, 32, 90, 90))),
        extent=np.asarray((100,) * 4),
    )
    base.poly = base.boxes.copy()
    sem = dict(
        page_role=dict(first="hybrid_rider", second="continuation_rider", status="disputed"),
        refs=dict(**address_data, call_id=21, review_sha256=sha(encode(cell))),
        regions=[],
        spans=[],
    )
    m = dict(
        **address_data,
        semantic=sem,
        targeted=None,
        comparison_derivation=None,
        allocation=dict(allocation_px={}),
        rules=dict(rectangles=[]),
        variation=dict(evidence=[]),
        typography=dict(lines=[]),
    )
    o = dict(
        **binding,
        alternate=None,
        scope=dict(blocks=["page_role_evidence"], warnings=["lane_known_form"], page_role=None),
        screen=dict(
            boxes={k: list(base.rects[i] / base.extent) for k, i in base.index.items()},
            cardinality=dict(unresolved_instances=[]),
        ),
        local=dict(
            owners=dict(spans=[], captions=[]), fill=dict(regions=[]), chrome=dict(regions=[])
        ),
    )
    p = dict(
        role="R",
        page_role="hybrid_rider",
        page_index=1,
        reader_errors=[],
        stratum="known_form",
        transport="ocean",
        proposal_sha256=binding["proposal_sha256"],
        regions=[],
        review_reasons=["R01:caption_h_norm:unknown"],
        diagnostics=dict(nonblank_count=2, conflicting_native_ids=[]),
    )
    for i, rid in enumerate(base.index):
        labels = dict(
            semantic_role="cargo_canvas" if i else "page_number",
            region_kind="cargo_canvas" if i else "ref_box",
            orientation="horizontal",
        )
        p["regions"].append(
            dict(
                id=rid,
                **labels,
                table_columns_resolved=True,
                table_column_headers=[],
                caption_h_norm=None,
                ownership_confidence_mask={str(i): "proposed"},
                clerk_line_ids=[i],
                mixed_line_ids=[],
                static_line_ids=[],
                unresolved_line_ids=[],
                edge_details={s: {} for s in masks.SIDES},
            )
        )
        sem["regions"].append(
            dict(
                region_id=rid,
                first=labels,
                second=dict(labels, instance="compound" if i else "primary", peer=None),
                fields=dict.fromkeys(labels, "matched_proposal"),
                reasons=["instance:compound"]
                if i
                else ["unresolved_canonical_slot", "variable:counter"],
                first_same_role=[],
                second_same_role=[],
                canonical_mask="unresolved",
            )
        )
        raw = dict(native_idx=i, start=0, end=4)
        loc = dict(region_id=rid, start=0, end=4)
        sem["spans"].append(
            dict(
                **raw,
                first=dict(loc, kind="entry", mask="proposed"),
                second=dict(loc, kind="counter"),
                ownership_status="candidate",
                placement_status="matched_proposal",
            )
        )
        o["local"]["owners"]["spans"].append(
            dict(
                **raw,
                region_id=rid,
                kind="counter",
                semantic_index=i,
                reasons=[],
                layout_supported=True,
            )
        )
        o["local"]["owners"]["captions"].append(dict(region_id=rid))
        for field in ("fill", "chrome"):
            o["local"][field]["regions"].append(dict(proof=None))
    row = dict(
        **binding,
        role="R",
        route="review",
        source_decision="bill_measured",
        annotation_holds=[],
        review_call_id=21,
        warnings=[],
        training_approved=False,
        transfer_approved=False,
    )
    fn = dict(
        **binding,
        stage="R",
        function="continuation",
        evidence=dict(identity_support="bill_field_match"),
        local_role="hybrid_rider",
        pair_role="continuation_rider",
        cell_role="continuation_rider",
        remove_blocks=["page_role_evidence"],
        pair_call_id=14,
        training_approved=False,
        transfer_approved=False,
        identity_certified=False,
        reuse_approved=False,
        loss_mask=False,
    )
    cells = dict(
        blockers=["compound_table_anchor", "unlocalized_or_core_compound"],
        local_only_reasons=["instance_compound"],
        blocked_regions=["R02"],
        reasons={"R02": ["compound"]},
        disputed_roles=[],
        disputed_kinds=[],
        unknown_slots=[],
        training_approved=False,
        reuse_approved=False,
    )
    s = NS(
        checks={key: cell},
        attributes={},
        ev=NS(corpus=NS(page=lambda _: page), history=NS(spans=lambda *_: [])),
    )
    args = (s, p, m, o, row, dict(function=fn, cells=cells), None)
    # The real snapshot replay exercises the upstream readers and physical
    # alignment. Keep exact partition, links and containment checks live here.
    monkeypatch.setattr(local_isolation, "_bind", lambda *a: base)
    monkeypatch.setattr(local_isolation, "isolate", lambda *a: dict(blocked_regions=sorted(a[-1])))
    monkeypatch.setattr(resolution, "analyze", lambda *a: sem)
    monkeypatch.setattr(later.attribute_style, "analyze", lambda *a: dict(blocks=[]))
    _refresh(args)
    return args, base


def _refresh(args):
    _, _, m, o, row, _, _ = args
    row["measurement"] = dict(sha256=sha(encode(m)))
    row["observation"] = dict(sha256=sha(encode(o)))


def _readback(args, cells):
    s, p, m, o, row, proof, decision = args
    audit._later_observations(
        p, m, o, s.ev.corpus.page(address(row)), proof["cells"], cells, proof["function"], decision
    )


def _data():
    d = dict(
        region_order=["R01", "R02"],
        page=local_targets.blank(masks.PAGE),
        conditioning=local_targets.blank(masks.CONDITION),
        regions=[local_targets.blank(masks.REGION) for _ in range(masks.REGION_COUNT)],
        tables={
            name: [local_targets.blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)]
            for name in masks.TABLES
        },
    )
    d["regions"][0] = masks.token(
        dict(d["regions"][0]["values"], semantic_role="page_number", region_kind="ref_box"),
        masks.REGION,
    )
    return masks.validate(d)


def test_disputed_later_role_cannot_block_a_separately_proven_cell(case):
    args, _ = case
    _, p, m, o, _, proof, _ = args
    prior = deepcopy(proof)
    assert component_scope.isolate(p, m, o, proof["cells"]) is proof["cells"]
    cells = later.select(*args)
    assert proof == prior
    assert cells["page_objections"] == prior["cells"]["blockers"]
    assert cells["independent_primaries"] == ["R01"] and cells["blocked_regions"] == ["R02"]
    assert cells["later_components"]["R01"]["native_ids"] == [0]
    assert not cells["training_approved"] and not cells["reuse_approved"]
    _readback(args, cells)
    data = _data()
    component_scope.validate(cells, data)
    later.validate(cells, data, {"R02"})
    assert later in local_decision.modules()


@pytest.mark.parametrize(
    "field", ["region_kind", "semantic_role", "orientation", "caption_placement"]
)
def test_prior_dispute_applies_before_later_sheet_isolation(case, field):
    args, _ = case
    _, _, _, o, _, proof, _ = args
    original = later.select(*args)
    assert original["independent_primaries"] == ["R01"]
    o["cell_history"] = dict(withheld_fields={"R01": [field]})
    _refresh(args)
    cells = later.select(*args)
    if field in local_targets.TYPES:
        assert cells is proof["cells"]
        with pytest.raises(ValueError, match="Unsettled later-sheet objection"):
            _readback(args, original)
    else:
        assert cells == original
        _readback(args, cells)


def test_legal_staging_does_not_assign_a_role(case):
    args, _ = case
    _, p, m, _, row, pr, _ = args
    p["role"] = row["role"] = pr["function"]["stage"] = "L"
    pr["function"]["function"] = "later_sheet"
    m["semantic"]["page_role"]["second"] = pr["function"]["cell_role"] = "legal_terms"
    _refresh(args)
    c = later.select(*args)
    assert c["independent_primaries"] == ["R01"]
    _readback(args, c)


@pytest.mark.parametrize(
    "event", ["confirmed", "partial", "wrong_unit", "other_owner", "chrome", "style", "counter"]
)
def test_supplemental_attribute_cannot_rescue_an_uncertain_cell(case, monkeypatch, event):
    args, _ = case
    s, p, m, o, row, proof, _ = args
    sem = m["semantic"]
    display = dict(static_chrome_kind="none", caption_placement="none")
    p["regions"][0].update(display)
    claim = dict(**display, id="R01", basis="entry_only", line_ids=[0])
    direct = dict(missing=[], tables={}, regions=[claim, dict(id="R02", line_ids=[1])])
    if event != "counter":
        sem["spans"][0]["second"]["kind"] = "entry"
        sem["spans"][0]["ownership_status"] = "matched_proposal"
        sem["regions"][0]["reasons"] = ["unresolved_canonical_slot"]
        o["local"]["owners"]["spans"][0]["kind"] = "entry"
    if event == "partial":
        claim["line_ids"] = []
    elif event == "wrong_unit":
        claim["basis"] = "compound"
    elif event == "other_owner":
        direct["regions"][1]["line_ids"].append(0)
    elif event == "chrome":
        claim["caption_placement"] = "top_center"
    elif event == "style":
        monkeypatch.setattr(
            later.attribute_style, "analyze", lambda *a: dict(blocks=["borderless_conflict"])
        )
    args = (*args[:-1], direct)
    s.attributes[address(row)] = dict(decisions=direct)
    _refresh(args)
    c = later.select(*args)
    if event == "confirmed":
        assert c["independent_primaries"] == ["R01"]
        _readback(args, c)
        claim["line_ids"] = []
        with pytest.raises(ValueError, match="attribute citation"):
            _readback(args, c)
    else:
        assert c is proof["cells"]


@pytest.mark.parametrize(
    ("kinds", "basis", "ok"),
    [
        (["fixed", "issuer"], "fixed", True),
        (["issuer"], "issuer", True),
        (["entry", "fixed"], "mixed", True),
        (["entry", "counter"], "entry_only", False),
        (["fixed", "entry"], "entry_only", False),
        (["fixed", "issuer"], "mixed", False),
    ],
)
def test_direct_scope_requires_complete_matching_units(kinds, basis, ok):
    r = dict(id="R01", static_chrome_kind="caption_only", caption_placement="inline_left")
    atoms = [dict(native_idx=i, kind=k) for i, k in enumerate(kinds)]
    claim = dict(**r, basis=basis, line_ids=list(range(len(kinds))))
    assert later._direct(r, atoms, claim) is ok


@pytest.mark.parametrize(
    "event",
    [
        "no_proof",
        "no_issue",
        "cover",
        "foreign_stage",
        "role_unknown",
        "role_conflict",
        "cargo_alarm",
        "linked_identity",
        "packet",
        "damaged",
        "contact_sheet",
        "first",
        "focus",
        "reconciled",
        "exposed",
        "fragment",
        "artifact",
        "mixed_issue",
        "missing_review",
        "attribute_missing",
        "attribute_failed",
        "peer",
        "foreign_peer",
        "non_primary",
        "assignment",
        "foreign_assignment",
        "duplicate",
        "anchors",
        "kind",
        "orientation",
        "role",
        "prior_objection",
        "incoming",
        "unknown",
        "style_missing",
        "moved",
        "foreign_box",
        "foreign_polygon",
        "foreign_center",
        "overlap",
        "ambiguous_compartment",
        "unsafe_ocr",
        "pdf_disagreement",
        "ink_conflict",
        "unconfirmed_atom",
        "unresolved",
        "split",
        "foreign_kind",
        "uncertain",
        "vector",
        "correlated_fill",
        "alternate",
        "no_survivor",
        "table",
    ],
)
def test_unrelated_or_unsupported_evidence_stays_on_hold(case, monkeypatch, event):
    args, base = case
    s, p, m, o, row, pr, _ = args
    c, f = pr["cells"], pr["function"]
    u = m["semantic"]
    q, r = u["regions"][0], p["regions"][0]
    a = u["spans"][0]
    ocr = o["local"]["owners"]["spans"][0]
    if event == "no_proof":
        pr["function"] = None
    elif event == "no_issue":
        c["blockers"] = []
    elif event == "cover":
        p["role"] = "F"
    elif event == "foreign_stage":
        f["pair_role"] = "cover_bl"
    elif event == "role_unknown":
        f["cell_role"] = None
    elif event == "role_conflict":
        f["pair_role"] = "legal_terms"
    elif event == "cargo_alarm":
        o["scope"]["blocks"].append("entered_cargo_on_terms")
    elif event == "linked_identity":
        f["evidence"]["identity_support"] = "entered_reference"
    elif event == "packet":
        o["scope"]["warnings"].append("conflicting_membership")
    elif event == "damaged":
        row["warnings"].append("visual:obscured")
    elif event == "contact_sheet":
        p["transport"] = "air"
    elif event == "first":
        p["page_index"] = 0
    elif event == "focus":
        m["targeted"] = {"focus": True}
    elif event == "reconciled":
        m["comparison_derivation"] = {}
    elif event == "exposed":
        p["stratum"] = "exposed"
    elif event in ("fragment", "artifact"):
        c["blockers"].append("instance_" + event)
    elif event == "mixed_issue":
        c["blockers"].append("foreign")
    elif event == "missing_review":
        s.checks = {}
    elif event in {"attribute_missing", "attribute_failed", "table"}:
        s.attributes[address(row)] = {}
        d = {"missing": [{}]}
        if event == "attribute_failed":
            d = None
        if event == "table":
            t = dict(groups=[], line_ids=[0], region_id=None)
            d = dict(missing=[], tables={"freight": t}, regions=[])
        args = (*args[:-1], d)
    elif event == "peer":
        q["second"]["peer"] = "R02"
    elif event == "foreign_peer":
        u["regions"][1]["second"]["peer"] = "R01"
    elif event == "non_primary":
        q["second"]["instance"] = "distinct"
    elif event == "assignment":
        a["second"]["region_id"] = "R02"
    elif event == "foreign_assignment":
        u["spans"][1]["second"]["region_id"] = "R01"
    elif event == "duplicate":
        q["first_same_role"] = ["R02"]
    elif event == "anchors":
        q["second"]["semantic_role"] = r["semantic_role"] = "cargo_canvas"
    elif event == "kind":
        q["second"]["region_kind"] = None
    elif event == "orientation":
        q["fields"]["orientation"] = "unresolved"
    elif event == "role":
        q["fields"]["semantic_role"] = "disputed"
    elif event == "prior_objection":
        c["blocked_regions"].append("R01")
    elif event == "incoming":
        o["local"]["owners"]["captions"][0]["incoming_disputes"] = [1]
    elif event == "unknown":
        c["unknown_slots"].append("R01")
    elif event == "style_missing":
        p["review_reasons"].append("R01:fill_style:unknown")
    elif event == "moved":
        m["allocation"]["allocation_px"]["R01"] = [10, 10, 40, 20]
    elif event == "foreign_box":
        base.boxes[1, 1] = 16
    elif event == "foreign_polygon":
        base.poly[1, 1] = 16
    elif event == "foreign_center":
        base.centers[1, 1] = 16
    elif event == "overlap":
        o["screen"]["boxes"]["R02"][1] = 0.18
    elif event == "ambiguous_compartment":
        m["rules"]["rectangles"].append(
            dict(native_centers=[0], all_pdf_corroborated=True, box_px=[5, 5, 50, 25])
        )
    elif event == "unsafe_ocr":
        p["diagnostics"]["conflicting_native_ids"] = [0]
    elif event == "pdf_disagreement":
        m["typography"]["lines"].append(dict(native_idx=0, pdf_status="text_disagrees"))
    elif event == "ink_conflict":
        m["variation"]["evidence"].append(
            dict(native_idx=0, peer_group_counts={"ocr_disagreement": 1})
        )
    elif event == "unconfirmed_atom":
        ocr["layout_supported"] = False
    elif event == "unresolved":
        ocr["reasons"] = ["unclear"]
    elif event == "split":
        a["placement_status"] = "candidate"
    elif event == "foreign_kind":
        a["second"]["kind"] = ocr["kind"] = "issuer"
    elif event == "uncertain":
        r["ownership_confidence_mask"]["0"] = "unresolved"
    elif event == "vector":
        r["edge_details"]["left"]["vector_conflict"] = True
    elif event == "correlated_fill":
        o["local"]["fill"]["regions"][0]["proof"] = {"distinct_group": {}}
    elif event == "alternate":
        o["alternate"] = {"changes": [{}]}
    elif event == "no_survivor":
        monkeypatch.setattr(
            local_isolation, "isolate", lambda *a: dict(blocked_regions=["R01", "R02"])
        )
    else:
        raise AssertionError
    _refresh(args)
    assert later.select(*args) is c


@pytest.mark.parametrize(
    ("a", "b", "split", "expected"),
    [
        ("fixed", "issuer", False, True),
        ("entry", "counter", False, True),
        ("entry", "status", False, True),
        ("entry", "notice", False, True),
        ("entry", "entry", False, True),
        ("fixed", "fixed", True, True),
        ("fixed", "entry", False, False),
        ("counter", "entry", False, False),
        ("entry", "fixed", True, False),
        ("entry", "issuer", False, False),
        ("fixed", "status", False, False),
        ("fixed", "unresolved", False, False),
    ],
)
def test_finer_taxonomy_never_converts_fixed_to_entered(case, a, b, split, expected):
    args, _ = case
    _, _, m, o, *_ = args
    span = m["semantic"]["spans"][0]
    span["first"]["kind"] = a
    span["second"]["kind"] = b
    if split:
        span["second"]["end"] += 1
    span["ownership_status"] = "matched_proposal" if a == b and not split else "candidate"
    atom = o["local"]["owners"]["spans"][0]
    atom["kind"] = b
    assert later._confirmed(atom, span) is expected


@pytest.mark.parametrize(
    "event",
    [
        "measurement",
        "observation",
        "cell",
        "hold",
        "source",
        "consent",
        "role",
        "history",
        "missing",
    ],
)
def test_detached_evidence_fails_closed(case, monkeypatch, event):
    args, _ = case
    _, _, _, o, row, proof, _ = args
    if event in {"measurement", "observation"}:
        row[event]["sha256"] = "stale"
    elif event == "cell":
        row["review_call_id"] += 1
    elif event == "hold":
        row["annotation_holds"] = ["held"]
    elif event == "source":
        proof["function"]["sha256"] = "changed"
    elif event == "consent":
        proof["function"]["training_approved"] = True
    elif event == "role":
        proof["function"]["stage"] = "F"
    elif event == "history":
        monkeypatch.setattr(resolution, "analyze", lambda *a: {})
    elif event == "missing":
        o["local"]["owners"]["spans"].pop(0)
        _refresh(args)
    else:
        raise AssertionError
    with pytest.raises(ValueError):
        later.select(*args)


@pytest.mark.parametrize(
    "event",
    [
        "foreign_ink",
        "changed_kind",
        "changed_ids",
        "different_owner",
        "overlap",
        "unmasked",
        "table",
        "font",
        "added_region",
    ],
)
def test_independent_readback_detects_overgrant(case, event):
    args, base = case
    _, _, m, o, *_ = args
    c = later.select(*args)
    d = _data()
    if event == "foreign_ink":
        base.poly[1, 1] = 15
    elif event == "changed_kind":
        m["semantic"]["regions"][0]["second"]["region_kind"] = None
    elif event == "changed_ids":
        c["later_components"]["R01"]["native_ids"] = [1]
    elif event == "different_owner":
        o["local"]["owners"]["spans"][0]["kind"] = "fixed"
    elif event == "overlap":
        o["screen"]["boxes"]["R02"][1] = 0.18
    elif event == "unmasked":
        d["conditioning"]["mask"]["page_role"] = True
    elif event == "table":
        d["tables"]["cargo"][0]["mask"]["used"] = True
    elif event == "font":
        d["page"]["mask"]["base_font_family"] = True
    elif event == "added_region":
        d["region_order"].append("R03")
    else:
        raise AssertionError
    with pytest.raises(ValueError):
        _readback(args, c)
        later.validate(c, d, {"R02"})


def _direct_objection(case):
    args, _ = case
    s, p, m, o, row, proof, _ = args
    # Both cell readers called the disputed cargo area primary. Only the
    # separate attribute reader reported the compound.
    sem = m["semantic"]
    sem["regions"][1]["second"]["instance"] = "primary"
    sem["regions"][1]["reasons"] = []
    sem["regions"][0]["reasons"] = ["unresolved_canonical_slot"]
    sem["spans"][0]["second"]["kind"] = "entry"
    sem["spans"][0]["ownership_status"] = "matched_proposal"
    o["local"]["owners"]["spans"][0]["kind"] = "entry"
    proof["cells"]["local_only_reasons"] = ["attribute_compound"]
    display = dict(static_chrome_kind="none", caption_placement="none")
    p["regions"][0].update(display)
    direct = dict(
        missing=[],
        tables={},
        regions=[
            dict(**display, id="R01", basis="entry_only", line_ids=[0]),
            dict(id="R02", basis="compound", line_ids=[1]),
        ],
    )
    row["attribute_call_id"] = 55
    s.attributes[address(row)] = dict(decisions=direct, call_id=55)
    args = (*args[:-1], direct)
    _refresh(args)
    return args


def test_direct_objection_retains_only_the_unrelated_confirmed_cell(case):
    args = _direct_objection(case)
    before = deepcopy(args[1:])
    cells = later.select(*args)
    assert before == args[1:]
    assert cells["independent_primaries"] == ["R01"]
    assert cells["blocked_regions"] == ["R02"]
    assert cells["reasons"] == {"R02": ["compound"]}
    assert cells["page_objections"] == args[5]["cells"]["blockers"]
    _readback(args, cells)
    data = _data()
    later.validate(cells, data, {"R02"})
    component_scope.validate(cells, data)
    with pytest.raises(ValueError):
        later.validate(cells, data, set())
    data["conditioning"]["mask"]["page_role"] = True
    with pytest.raises(ValueError):
        later.validate(cells, data, {"R02"})


@pytest.mark.parametrize(
    "event",
    [
        "no_call",
        "no_answer",
        "uncertain_inventory",
        "missing",
        "wrong_page",
        "different_role",
        "foreign",
        "partial",
        "blind",
        "alternate",
        "wrong_lane",
        "competing",
    ],
)
def test_direct_objection_cannot_override_the_other_gates(case, event):
    args = _direct_objection(case)
    s, p, _, o, row, proof, decision = args
    if event == "no_call":
        s.attributes.clear()
    elif event == "no_answer":
        args = (*args[:-1], None)
    elif event == "uncertain_inventory":
        decision["missing"] = None
    elif event == "missing":
        decision["missing"].append({"line_ids": [0]})
    elif event == "wrong_page":
        proof["function"] = None
    elif event == "different_role":
        proof["function"]["cell_role"] = "cover_bl"
    elif event == "foreign":
        decision["regions"][1]["line_ids"].append(0)
    elif event == "partial":
        decision["regions"][0]["line_ids"] = []
    elif event == "blind":
        s.checks.clear()
    elif event == "alternate":
        o["alternate"] = dict(changes=["R01"])
    elif event == "wrong_lane":
        p["stratum"] = "exposed"
    elif event == "competing":
        row["warnings"].append("different_bill_citation")
    _refresh(args)
    assert later.select(*args) is proof["cells"]


@pytest.mark.parametrize("fault", ["call", "substitution", "wrong_id", "unblocked", "wrong_basis"])
def test_direct_compound_must_remain_bound_to_the_excluded_region(case, fault):
    args = _direct_objection(case)
    s, _, _, _, row, proof, decision = args
    cells = later.select(*args)
    if fault == "call":
        row["attribute_call_id"] += 1
    elif fault == "substitution":
        s.attributes[address(row)]["decisions"] = {}
    elif fault == "wrong_id":
        decision["regions"][1]["id"] = "R01"
    elif fault == "unblocked":
        proof["cells"]["blocked_regions"] = []
    else:
        decision["regions"][1]["basis"] = "fixed"
    with pytest.raises(ValueError, match="Detached direct"):
        later.select(*args)
    if fault not in {"call", "substitution"}:
        with pytest.raises(ValueError, match="Unbound direct"):
            _readback(args, cells)
