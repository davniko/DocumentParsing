"""Adversarial tests for whole-sheet V2 controls, independent of protected data."""

from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.r38_supervision.store import encode, sha
from scripts.r38_v2 import band_review
from scripts.r38_v2 import contract as c
from scripts.r38_v2 import page_review as pr


def paper(style):
    im = np.full((640, 480, 3), 255, np.uint8)
    if style in (pr._FULL, pr._SEMI):
        for y in (70, 190, 420, 590):
            cv2.line(im, (30, y), (440, y), (40, 40, 40))
    if style == pr._FULL:
        for x in (30, 175, 350, 440):
            cv2.line(im, (x, 70), (x, 590), (65, 65, 65))
    return im


@pytest.mark.parametrize("style", [pr._FULL, pr._SEMI, pr._OPEN])
def test_ruling_probe_has_distinct_physical_variants(style):
    im = paper(style)
    for y in (125, 300, 460):
        cv2.putText(
            im, "sample printed words", (90, y), cv2.FONT_HERSHEY_SIMPLEX, 0.61, (0, 0, 0), 1
        )
    prof = pr.ruling_profile(im)
    assert pr._style_signal(prof) == style
    assert pr.ruling_profile(im.copy()) == prof


def test_single_underline_and_minor_grid_do_not_prove_a_global_style():
    im = paper(pr._OPEN)
    cv2.line(im, (50, 100), (340, 100), (43, 43, 43))
    assert pr._style_signal(pr.ruling_profile(im)) is None
    for y in (500, 540, 580):
        cv2.line(im, (30, y), (170, y), (0, 0, 0))
    for x in (30, 100, 170):
        cv2.line(im, (x, 500), (x, 580), (0, 0, 0))
    assert pr._style_signal(pr.ruling_profile(im)) is None
    with pytest.raises(ValueError, match="BGR"):
        pr.ruling_profile(im[:, :, 0])


def readings():
    return (
        dict(view="complete", role="cover_bl", style=pr._FULL, freight="grid"),
        dict(coverage="clear", function="primary", rules="network", payment="columns"),
    )


@pytest.mark.parametrize(
    "left,right",
    [("unclear", "neither"), ("body_only", "body"), ("grid", "simple"), ("none", "uncertain")],
)
def test_unknowns_and_opposition_never_enable_a_negative(left, right):
    a, b = readings()
    result = pr._readings(dict(a, freight=left), dict(b, payment=right))
    assert result == dict(page_role="cover_bl", form_style=pr._FULL)
    assert pr._readings(dict(a, view="partial"), b) == {}
    assert pr._readings(a, dict(b, coverage="limited")) == {}
    assert pr._readings(a, None) == {}


@pytest.fixture
def sheet(monkeypatch):
    address = dict(sha256="doc", page_index=3)
    ref = dict(address, proposal_sha256="p", native_record_sha256="ocr")
    entry = dict(
        ref,
        annotation_lane="development",
        split="train",
        use="bill",
        role="F",
        logical_index=0,
        annotation_holds=[],
        measurement={},
        warnings=[],
        raster_sha256="image",
        attribute_call_id=99,
        pdf_id="bill",
        isolation_group_id="g",
        split_group_id="s",
        prior_reader_block=False,
        benchmark24_block=False,
    )
    controls = dict(page_role="cover_bl", form_style=pr._FULL, has_freight_table=True)
    evidence = {
        f: dict(line_ids=[u], observation="seen")
        for f, u in (
            ("page_role", 0),
            ("transport", 1),
            ("form_style", 2),
            ("has_freight_table", 3),
        )
    }
    header = dict(id="R02", semantic_role="freight_charges", table_column_headers=[[3], [4], [5]])
    p = dict(
        controls,
        **address,
        proposal_sha256="p",
        native_ref=address,
        raster_sha256="image",
        role="F",
        training_approved=False,
        reader_errors=[],
        raster_only=False,
        visual_defects=[],
        transport="ocean",
        stratum="development",
        review_reasons=[],
        reader_evidence=evidence,
        masks=dict(controls=dict.fromkeys(evidence, "proposed")),
        diagnostics=dict(conflicting_native_ids=[]),
        freight_columns=[{}, {}],
        regions=[dict(id="R01", semantic_role="document_title"), header],
    )
    p["page_index"] = 0
    semantic = dict(
        refs=ref,
        page_role=dict(first="cover_bl", second="cover_bl", status="matched_proposal"),
        regions=[],
        spans=[
            dict(native_idx=n, first=dict(region_id="R01"), placement_status="matched_proposal")
            for n in (0, 1)
        ],
    )
    m = dict(
        ref,
        training_approved=False,
        rules=dict(deskewed_bgr_sha256="pixels"),
        semantic=semantic,
        targeted=False,
        comparison_derivation=None,
    )
    facts = dict(
        vertical=[],
        both=[],
        strokes=[],
        confirmed_rectangles=[],
        confirmed_dividers=[],
        no_divider=True,
        region_count=2,
        source=None,
    )
    proof = dict(
        page_role=dict(
            source="cited_face", comparison="matched_proposal", local_ids=[0], pair_call_id=None
        ),
        form_style=facts,
    )
    physical = dict(
        status="supported_groups",
        header_id="R02",
        slots=[dict(used=True, masks=dict(used=True), native_ids=[n]) for n in (3, 4, 5)],
    )
    local = dict(
        controls=dict(controls=controls.copy(), evidence=proof, blocks=[]),
        columns=dict(tables=dict(freight=physical)),
    )
    o = dict(
        ref,
        training_approved=False,
        scope=dict(page_role="cover_bl", blocks=[], warnings=[]),
        local=local,
        alternate=None,
    )
    decision = dict(
        controls,
        missing=[],
        tables=dict(
            freight=dict(
                present=True,
                region_id="R02",
                groups=[[3], [4], [5]],
                headings=True,
                line_ids=[3, 4, 5],
            )
        ),
    )
    attr = dict(binding=ref, training_approved=False, decisions=decision, call_id=99)
    active = dict(values=dict(semantic_role="document_title"), mask=dict(semantic_role=True))
    prior = dict(region_order=["R01", "R02"], regions=[active, deepcopy(active)])
    ml = dict(
        entry,
        **dict.fromkeys(c.DENIED, False),
        loss_weight=1,
        field_supervision_approved=True,
        targets=prior,
    )
    page = SimpleNamespace(
        key=("doc", 3),
        source=SimpleNamespace(context={}),
        proposal=p,
        measurement=m,
        observation=o,
        attribute=attr,
        manifest=entry,
        ml=ml,
        ml_trace=dict(diagnostics={}),
    )
    regions = [dict(values=dict.fromkeys(c.REGION)) for _ in range(2)]
    t = dict(
        region_order=["R01", "R02"],
        regions=regions,
        tables=dict(freight=[dict(values=dict.fromkeys(c.COLUMN)) for _ in range(7)]),
        conditioning=dict(values=dict.fromkeys(c.CONTROL), mask=dict.fromkeys(c.CONTROL, False)),
    )
    a, b = readings()
    r = dict(
        ref,
        manifest_sha256=sha(encode(entry)),
        raster_sha256="image",
        image="pixels",
        previous=dict.fromkeys(c.CONTROL),
        training_approved=False,
        first=dict(serial=1, answer=a),
        second=dict(serial=2, answer=b),
        profile=pr.ruling_profile(paper(pr._FULL)),
    )
    monkeypatch.setattr(pr, "_load", lambda: {page.key: (r, sha(encode(r)))})

    def money():
        local = page.attribute["decisions"]["tables"]["freight"]
        item = dict(
            scope="fresh",
            visual="rate",
            challenge=dict(answer="rate"),
            region_id=local["region_id"],
            heading_ids=sorted(n for g in local["groups"] for n in g),
            groups=deepcopy(local["groups"]),
            review_sha256=sha(encode(r)),
            proposal_sha256="p",
        )
        return {page.key: (item, "price_hash")}

    monkeypatch.setattr(pr, "_money_panel", money)
    monkeypatch.setattr(band_review, "_reviews", lambda: {})
    return page, t, r


def votes(page, t):
    return {item.path[1]: item.value for item in pr.claims(page, t)}


def test_missing_or_unproven_pricing_never_implies_absence(sheet, monkeypatch):
    page, t, _ = sheet
    panel = pr._money_panel()
    m, _ = panel[page.key]
    monkeypatch.setattr(pr, "_money_panel", lambda: panel)
    for visual, answer in [("options", "rate"), ("unclear", "rate"), ("rate", "options")]:
        m.update(visual=visual, challenge=dict(answer=answer))
        assert votes(page, t) == dict(page_role="cover_bl", form_style=pr._FULL)
    m.update(visual="currency", challenge=None)
    assert votes(page, t)[pr._MONEY] is True
    m["heading_ids"].pop()
    with pytest.raises(ValueError, match="Changed printed-price band"):
        votes(page, t)
    panel.clear()
    with pytest.raises(ValueError, match="Missing printed-price"):
        votes(page, t)


def test_conflicting_regional_evidence_vetoes_pricing(sheet, monkeypatch):
    page, t, _ = sheet
    b = dict(family="freight", proposal_sha256="p", blind=dict(role="F", caveat=None), answers={})
    monkeypatch.setattr(band_review, "_reviews", lambda: {page.key: {"R02": b}})
    assert votes(page, t)[pr._MONEY] is True
    for role, caveat in [("P", None), ("F", "rate_unverified")]:
        b["blind"].update(role=role, caveat=caveat)
        assert pr._MONEY not in votes(page, t)
    b["blind"].update(role="F", caveat=None)
    b["answers"]["band4"] = dict(answer=dict(kind="options"))
    assert pr._MONEY not in votes(page, t)
    b["proposal_sha256"] = "other"
    with pytest.raises(ValueError, match="Detached local freight band"):
        votes(page, t)


def test_legacy_withholding_requires_option_only_review_of_same_grant(sheet, monkeypatch):
    page, _, r = sheet
    r["previous"][pr._MONEY] = True
    panel = pr._money_panel()
    m, _ = panel[page.key]
    monkeypatch.setattr(pr, "_money_panel", lambda: panel)
    m.update(scope="control", challenge=None)
    for visual in ["rate", "unclear"]:
        m.update(visual=visual)
        assert not pr.unsupported_control(page)
    m.update(visual="options")
    assert pr.unsupported_control(page)
    page.attribute["decisions"]["tables"]["freight"]["groups"].pop()
    with pytest.raises(ValueError, match="Changed prior printed-price"):
        pr.unsupported_control(page)
    m.update(scope="fresh")
    assert not pr.unsupported_control(page)
    panel.clear()
    assert not pr.unsupported_control(page)


def test_controls_only_and_tamper_evident_replay(sheet):
    page, t, _ = sheet
    orig = deepcopy(t)
    items = list(pr.claims(page, t))
    assert {q.path[1]: q.value for q in items} == dict(
        page_role="cover_bl", form_style=pr._FULL, has_freight_table=True
    )
    assert t == orig
    for item in items:
        assert item.path[0] == "control"
        t["conditioning"]["values"][item.path[1]] = item.value
        t["conditioning"]["mask"][item.path[1]] = True
        event = dict(
            path=list(item.path),
            provider="page_review",
            rule=item.rule,
            before=None,
            after=item.value,
            witness=item.witness,
        )
        pr.verify(page, t, event)
        with pytest.raises(ValueError, match="Incorrect"):
            pr.verify(page, t, dict(event, witness={}))
        if item.value is True:
            with pytest.raises(ValueError, match="Incorrect"):
                pr.verify(page, t, dict(event, after=1))
    assert t["tables"] == orig["tables"] and t["regions"] == orig["regions"]


def test_limited_local_scope_and_unauthorized_page_cannot_supply_controls(sheet):
    page, t, _ = sheet
    page.ml_trace["diagnostics"]["restricted"] = []
    assert not votes(page, t)
    with pytest.raises(ValueError, match="authority"):
        pr.verify(page, t, {})
    page.ml = None
    assert not votes(page, t)


def test_control_is_never_replaced_or_silently_removed(sheet):
    page, t, r = sheet
    r["previous"]["has_freight_table"] = False
    with pytest.raises(ValueError, match="Lost"):
        votes(page, t)
    t["conditioning"]["values"]["has_freight_table"] = False
    t["conditioning"]["mask"]["has_freight_table"] = True
    assert pr._MONEY not in votes(page, t)


def test_strict_identity_and_disqualification(sheet):
    page, t, r = sheet
    r["image"] = "other"
    with pytest.raises(ValueError, match="Detached"):
        votes(page, t)
    r["image"] = "pixels"
    page.manifest["split"] = "val"
    r["manifest_sha256"] = sha(encode(page.manifest))
    page.ml["split"] = "val"
    with pytest.raises(ValueError, match="Detached"):
        votes(page, t)


@pytest.mark.parametrize("cause", ["air", "crop", "bad_role", "derived", "packet", "alt"])
def test_scoped_vetoes(sheet, cause):
    page, t, _ = sheet
    if cause == "air":
        page.proposal["transport"] = "air"
    elif cause == "crop":
        page.proposal["visual_defects"] = ["obscured"]
    elif cause == "bad_role":
        page.proposal["page_role"] = "continuation_rider"
    elif cause == "derived":
        page.measurement["comparison_derivation"] = {"from": "prior"}
    elif cause == "packet":
        page.observation["scope"]["warnings"] = ["different_bill_citation"]
    else:
        page.observation["alternate"] = dict(
            changes=["R01"], invalidations=dict(conditioning=list(c.CONTROL))
        )
    assert not votes(page, t)


def test_regional_context_never_supplies_role_and_cannot_mask_disagreement(sheet):
    page, t, _ = sheet
    page.source.context[page.key] = {"source_role": "cover_bl"}
    assert votes(page, t)[pr._ROLE] == "cover_bl"
    page.measurement["semantic"]["page_role"]["status"] = "disputed"
    assert pr._ROLE not in votes(page, t)
    assert pr._MONEY in votes(page, t)


def test_matched_title_on_erased_cell_requires_other_independent_cover_anchors(sheet):
    page, t, _ = sheet
    prior = page.ml["targets"]
    prior["regions"][0] = dict(mask={}, values=dict(semantic_role=None))
    assert pr._ROLE not in votes(page, t)
    semantic = page.measurement["semantic"]
    title = dict(
        region_id="R01",
        first=dict(semantic_role="document_title"),
        second=dict(semantic_role="document_title", instance="primary"),
    )
    semantic["regions"] = [title]
    prior["regions"][1]["values"]["semantic_role"] = "shipper"
    assert pr._ROLE not in votes(page, t)
    prior["region_order"].append("R03")
    t["region_order"].append("R03")
    prior["regions"].append(
        dict(mask=dict(semantic_role=True), values=dict(semantic_role="port_discharge"))
    )
    assert votes(page, t)[pr._ROLE] == "cover_bl"
    assert not prior["regions"][0]["mask"]
    title["second"]["instance"] = "compound"
    assert pr._ROLE not in votes(page, t)
    title["second"]["instance"] = "primary"
    page.proposal["diagnostics"]["conflicting_native_ids"] = [1]
    assert pr._ROLE not in votes(page, t)


def test_measured_shared_wall_majority_counts_inactive_slots_in_denominator(sheet):
    page, t, r = sheet
    frame = page.observation["local"]["controls"]
    physical = frame["evidence"][pr._STYLE]
    physical.update(source="majority_shared_grid", both=["R01", "R02"])
    im = paper(pr._SEMI)
    cv2.line(im, (170, 70), (170, 590), (40, 40, 40))
    r["profile"] = pr.ruling_profile(im)
    assert pr._style_signal(r["profile"]) == pr._SEMI
    assert votes(page, t)[pr._STYLE] == pr._FULL
    page.ml["targets"]["regions"][0]["mask"] = {}
    assert pr._STYLE not in votes(page, t)


def test_open_sheet_needs_full_negative_checks_on_every_divider_and_border(sheet):
    page, t, _ = sheet
    profile = pr.ruling_profile(paper(pr._OPEN))
    frame = page.observation["local"]["controls"]
    frame["controls"][pr._STYLE] = None
    review = {pr._STYLE: pr._OPEN}
    assert pr._style(page, t, pr._OPEN, None, profile) is None
    assert pr._style(page, t, pr._OPEN, review, profile)
    t["regions"][0]["values"][c.BORDERS[0]] = True
    assert pr._style(page, t, pr._OPEN, review, profile) is None
    t["regions"][0]["values"][c.BORDERS[0]] = None
    t["tables"]["freight"][1]["values"]["body"] = True
    assert pr._style(page, t, pr._OPEN, review, profile) is None


def test_single_heading_blocked_and_conflicting_grid_cannot_supply_presence(sheet):
    page, t, _ = sheet
    f = page.attribute["decisions"]["tables"]["freight"]
    assert pr._MONEY in votes(page, t)
    f["groups"] = [[3]]
    assert pr._MONEY not in votes(page, t)
    f["groups"] = [[3], [4], [5]]
    t["regions"][1]["values"]["region_kind"] = "freight_panel"
    assert pr._MONEY not in votes(page, t)
    t["regions"][1]["values"]["region_kind"] = None
    page.observation["attribute_history"] = dict(
        proposal_sha256="p",
        training_approved=False,
        blocked_tracks=["freight"],
        blocked_regions=[],
        attempts=[dict(blocked_tracks=["freight"])],
    )
    assert pr._MONEY not in votes(page, t)


def test_explicit_grid_absence_requires_both_surveys_and_all_negative_checks(sheet):
    page, t, r = sheet
    frame = page.observation["local"]
    frame["controls"]["controls"][pr._MONEY] = None
    frame["columns"]["tables"]["freight"]["status"] = "proposed_empty"
    page.proposal.update(has_freight_table=False, freight_columns=[])
    page.proposal["regions"][1]["table_column_headers"] = []
    decision = page.attribute["decisions"]
    decision.update(has_freight_table=False)
    f = decision["tables"]["freight"]
    f.update(present=False, region_id=None, headings=False, groups=[])
    r["first"]["answer"]["freight"] = "panel"
    r["second"]["answer"]["payment"] = "neither"
    assert votes(page, t)[pr._MONEY] is False
    f["headings"] = None
    assert pr._MONEY not in votes(page, t)
    f["headings"] = False
    t["regions"][0]["values"]["region_kind"] = "freight_unspecified"
    assert pr._MONEY not in votes(page, t)
    t["regions"][0]["values"]["region_kind"] = "freight_panel"
    t["tables"]["freight"][-1]["values"]["used"] = True
    assert pr._MONEY not in votes(page, t)
    t["tables"]["freight"][-1]["values"]["used"] = None
    decision["missing"] = [{}]
    assert pr._MONEY not in votes(page, t)


@pytest.mark.parametrize("count", [2, 3, 8])
def test_separated_printed_heading_row_measures_presence_without_a_track(sheet, count):
    page, t, _ = sheet
    rid = "R02"
    ids = list(range(3, 3 + count))
    groups = [[n] for n in ids]
    heading = page.proposal["regions"][1]
    heading.update(
        table_column_headers=groups,
        static_chrome_kind="freight_col_hdrs",
        region_kind="freight_table",
        static_line_ids=ids,
    )
    old = page.observation["local"]["columns"]["tables"]["freight"]
    old.update(status="unresolved", reasons=["unresolved_source_table"], header_id=None, slots=[])
    d = page.attribute["decisions"]
    d.update(regions=[dict(id=rid, line_ids=ids, basis="compound")])
    d["tables"]["freight"].update(groups=groups, line_ids=ids)
    semantic = page.measurement["semantic"]
    semantic["regions"] = [
        dict(
            region_id=rid, second=dict(semantic_role="freight_charges", region_kind="freight_table")
        )
    ]
    for n in ids:
        atom = dict(kind="fixed", region_id=rid)
        semantic["spans"].append(
            dict(
                native_idx=n,
                first=atom.copy(),
                second=atom.copy(),
                placement_status="matched_proposal",
            )
        )
    page.native = dict(
        ocr_lines=[dict(native_idx=n, box_deskewed=[n * 14, 10, n * 14 + 12, 21]) for n in ids]
    )
    prior = deepcopy(t)
    items = [x for x in pr.claims(page, t) if x.path[-1] == pr._MONEY]
    assert t == prior
    if count == 2:
        assert not items
        return
    assert len(items) == 1 and items[0].value is True
    assert items[0].witness["facts"] == dict(
        heading_ids=ids,
        measurement="independent_printed_row",
        heading_groups=count,
        price_review_sha256="price_hash",
        printed="rate",
    )
    old.update(status="disputed_groups", reasons=["unconfirmed_header"])
    assert votes(page, t)[pr._MONEY] is True
    semantic["spans"][-1]["second"]["kind"] = "entry"
    assert pr._MONEY not in votes(page, t)
    semantic["spans"][-1]["second"]["kind"] = "fixed"
    d["tables"]["cargo"] = dict(region_id="R03", groups=[[ids[0]]], line_ids=[])
    assert pr._MONEY not in votes(page, t)
    del d["tables"]["cargo"]
    final = page.native["ocr_lines"][-1]["box_deskewed"]
    final[1:4:2] = [22, 33]
    assert pr._MONEY not in votes(page, t)
    final[1:4:2] = [10, 21]
    final[0] -= 4
    assert pr._MONEY not in votes(page, t)


def test_receipt_requires_blind_distinct_calls_and_genuine_retry_chain(monkeypatch):
    first = dict(case="P0078", status="answered", serial=6, request_sha256="a")
    second = dict(case="Q0078", status="answered", serial=7, request_sha256="b")
    row = dict(
        sha256="doc",
        page_index=3,
        first=first,
        second=second,
        parent_sha256="cad250b827cf9fa080d27557c9f747a76cb8420c0fe2ed079473a426185e31db",
        previous=dict.fromkeys(c.CONTROL),
    )
    monkeypatch.setattr(pr, "read_checked", lambda *a: encode(row))
    first["initial"] = dict(first, serial=1, status="incomplete", answer=None)
    with pytest.raises(ValueError, match="Incomplete conditional page"):
        pr._load.__wrapped__()
    first["initial"]["request_sha256"] = "wrong"
    with pytest.raises(ValueError, match="retry"):
        pr._load.__wrapped__()
    del first["initial"]
    first["serial"] = 7
    with pytest.raises(ValueError, match="Repeated"):
        pr._load.__wrapped__()
    second["request_sha256"] = "a"
    with pytest.raises(ValueError, match="Detached review"):
        pr._load.__wrapped__()
