"""Refined V2 local box permissions and freight purposes through Flow V7 rendering."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from document_ocr.synthesis.flow_v7 import (
    FlowV7Config,
    GeneratedBlankForm,
    GeneratedRegion,
    GeneratedTableTrack,
    RoleConditionedFlowV7DiT,
    RoleSetBlueprintSampler,
    blank_form_to_vector_page,
    blueprints_to_conditioning_tensors,
    collate_flow_v7_pages,
    compute_flow_v7_loss,
    evaluate,
    parse_v2_page,
    render_bridge,
    sample_flow_v7_heun,
    schema,
)
from document_ocr.synthesis.flow_v7.dataset import XY_KEYS
from scripts.r38_v2 import contract


def _token(keys, **seen):
    assert set(seen) <= keys.keys()
    return dict(values={k: seen.get(k) for k in keys}, mask={k: k in seen for k in keys})


def _row(kind="freight_panel"):
    regions = [
        _token(
            contract.REGION,
            semantic_role="freight_charges",
            region_kind=kind,
            x1=0.1,
            y1=0.2,
            x2=0.9,
            y2=0.4,
        ),
        _token(
            contract.REGION,
            semantic_role="shipper",
            region_kind="party_box",
            kind_family="field_box",
        ),
    ]
    return dict(
        sha256="0" * 64,
        page_index=0,
        logical_index=0,
        annotation_lane="development",
        pdf_id="fake",
        split_group_id="s",
        isolation_group_id="g",
        scope="allocations",
        targets=dict(
            region_order=["R01", "R02"],
            regions=regions,
            bounds={},
            tables={
                name: [_token(contract.COLUMN) for _ in range(schema.TABLE_SLOTS)]
                for name in schema.TABLES
            },
            page=_token(contract.PAGE),
            conditioning=_token(contract.CONTROL),
        ),
    )


@pytest.mark.parametrize("conditional", [False, True])
def test_mixed_allocations_keep_context_no_new_targets(conditional):
    assert schema.MONETARY_GRID == {
        "freight_table": True,
        "freight_panel": False,
        "freight_list": False,
        "freight_unspecified": None,
    }
    rows = [_row(kind) for kind in schema.MONETARY_GRID]
    for row in rows:
        contract.validate(row["targets"], row["scope"])
    pages = [parse_v2_page(row) for row in rows]
    assert [p.regions[0].region_kind for p in pages] == list(schema.MONETARY_GRID)
    assert all(
        p.n_fully_boxed == 1 and p.has_freight_ctrl_id == 0 and not p.disjoint_pairs for p in pages
    )
    batch = collate_flow_v7_pages(pages, fill_hidden_with_nan=True)
    assert batch.active_mask.all() and batch.box_mask[:, 0].all()
    assert not batch.box_mask[:, 1].any() and torch.isnan(batch.box_x1[:, 1]).all()
    assert not batch.border_mask.any() and not batch.table_used_mask.any()
    cfg = FlowV7Config(
        mode="full_v2", d_model=32, n_heads=4, n_layers=1, use_region_kind_cond=conditional
    )
    model = RoleConditionedFlowV7DiT(cfg)
    assert model.kind_emb.num_embeddings == (schema.NUM_KIND_TOKENS if conditional else 12)
    batch.box_x1.requires_grad_()
    loss, _ = compute_flow_v7_loss(
        model,
        batch,
        t=torch.full((4,), 0.5),
        z_box=torch.zeros_like(batch.box_x1),
        z_aspect=torch.zeros_like(batch.aspect_x1),
        z_cap_h=torch.zeros_like(batch.caption_h_x1),
        z_table_x=torch.zeros_like(batch.table_x1),
        training=False,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.count_nonzero(batch.box_x1.grad[:, 1]) == 0
    assert (model.kind_emb.weight.grad is not None) == conditional


@pytest.mark.parametrize(
    "spurious", ["page", "border", "table", "bounds", "partial", "unplaced", "untyped"]
)
def test_mixed_scope_rejects_unlicensed_targets(spurious):
    row = _row()
    t = row["targets"]
    cell = t["regions"][0]
    if spurious == "page":
        t["conditioning"] = _token(contract.CONTROL, has_freight_table=False)
    elif spurious == "border":
        cell["mask"]["border_top"] = True
        cell["values"]["border_top"] = False
    elif spurious == "table":
        t["tables"]["freight"][0] = _token(contract.COLUMN, used=False)
    elif spurious == "bounds":
        t["bounds"] = {"R02": {"x1": 0.1}}
    elif spurious == "untyped":
        cell["mask"]["region_kind"] = False
    else:
        for name in XY_KEYS if spurious == "unplaced" else ["x1"]:
            cell["mask"][name] = False
    with pytest.raises(ValueError, match="allocations"):
        parse_v2_page(row)


def _page(*kinds, fr=0, semi=False):
    p = parse_v2_page(_row())
    fields = tuple(
        replace(p.regions[1], role_id=schema.ROLE_TO_ID[role])
        for role in (
            "shipper",
            "consignee",
            "notify",
            "port_loading",
            "port_discharge",
            "cargo_header",
            "cargo_canvas",
            "bl_number",
            "freight_totals",
            "vessel_voyage",
        )
    )
    charges = tuple(replace(p.regions[0], kind_id=schema.KIND_TO_ID[k]) for k in kinds)
    return replace(
        p,
        scope="conditional",
        regions=fields + charges,
        has_freight_ctrl_id=fr,
        form_style_id=schema.FORM_STYLE_TO_ID["semi_ruled_horiz" if semi else "full_ruled"],
    )


def _sample(page, arch):
    return RoleSetBlueprintSampler([page]).sample_one(
        arch, rng=np.random.default_rng(42), blueprint_id="one"
    )


@pytest.mark.parametrize("kind", ["freight_panel", "freight_list", "freight_unspecified"])
def test_non_grid_survives_no_grid_and_never_grants_page_control(kind):
    p = _page(kind)
    assert RoleSetBlueprintSampler([p]).pool_sizes["cover_full_ruled_freight"] == 0
    bp = _sample(p, "cover_full_ruled_no_freight")
    assert bp.has_freight_table is False and bp.roles.count("freight_charges") == 1
    assert bp.region_kinds[bp.roles.index("freight_charges")] == kind
    semi = _sample(_page(kind, semi=True), "cover_semi_ruled")
    assert semi.has_freight_table is None
    bp = _sample(_page(kind, fr=2), "cover_full_ruled_freight")
    expected = 1 if kind == "freight_unspecified" else 2
    assert bp.has_freight_table and bp.roles.count("freight_charges") == expected
    assert kind in bp.region_kinds
    if kind != "freight_unspecified":
        assert "freight_table" in bp.region_kinds


def test_repeated_freight_roles_keep_kind_alignment_through_shuffling_sampling_and_padding():
    bp = _sample(_page("freight_panel", "freight_table"), "cover_full_ruled_freight")
    assert not bp.used_canonical_prior
    shorter = replace(bp, roles=("shipper",), region_kinds=())
    tensors = blueprints_to_conditioning_tensors([bp, shorter])
    assert tensors["active_mask"][1].sum() == 1 and tensors["kind_ids"][1].sum() == 0
    model = RoleConditionedFlowV7DiT(FlowV7Config(d_model=32, n_heads=4, n_layers=1))
    form = sample_flow_v7_heun(model, **tensors, steps=1)[0]
    assert tuple(r.region_kind for r in form.regions) == bp.region_kinds
    assert {r.region_kind for r in form.regions if r.semantic_role == "freight_charges"} == {
        "freight_table",
        "freight_panel",
    }
    with pytest.raises(ValueError, match="Mismatched"):
        blueprints_to_conditioning_tensors([replace(bp, region_kinds=("freight_list",))])
    with pytest.raises(ValueError, match="Unknown region kind"):
        blueprints_to_conditioning_tensors([replace(shorter, region_kinds=("bogus",))])


@pytest.mark.parametrize("conditional", [False, True])
def test_same_noise_kind_intervention_only_changes_model_when_enabled(conditional):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(177)
        model = RoleConditionedFlowV7DiT(
            FlowV7Config(
                mode="full_v2", d_model=32, n_heads=4, n_layers=1, use_region_kind_cond=conditional
            )
        )
    bp = _sample(_page("freight_list", semi=True), "cover_semi_ruled")
    i = bp.roles.index("freight_charges")
    predictions = set()
    for kind in (None, *schema.MONETARY_GRID):
        kinds = list(bp.region_kinds)
        kinds[i] = kind
        cond = blueprints_to_conditioning_tensors([replace(bp, region_kinds=tuple(kinds))])
        form = sample_flow_v7_heun(model, **cond, seed=70, steps=2)[0]
        assert form.regions[i].region_kind == kind and form.has_freight_table is None
        predictions.add((form.regions[i].box, form.regions[i].border_probs, form.freight_track))
    assert len(predictions) == (5 if conditional else 1)


def _form(kind=None, control=None, columns=3):
    region = GeneratedRegion(
        "R01",
        "freight_charges",
        (0.1, 0.2, 0.9, 0.42),
        (True,) * 4,
        (0.99,) * 4,
        "caption_only",
        "above",
        "1",
        "horizontal",
        0.012,
        kind,
    )
    starts = tuple(0.1 + 0.8 * i / columns for i in range(columns))
    track = GeneratedTableTrack("freight", starts, (True,) * (columns - 1), (True,) * (columns - 1))
    return GeneratedBlankForm(
        "demo",
        0.72,
        "cover_bl",
        None,
        control,
        (region,),
        GeneratedTableTrack("cargo", (), (), ()),
        track,
        True,
        0,
        0.0,
        0,
    )


@pytest.mark.parametrize("kind", ["freight_panel", "freight_list", "freight_unspecified", None])
@pytest.mark.parametrize("control", [None, False])
def test_unsupported_track_never_draws_even_if_model_predicts_starts(kind, control):
    form = _form(kind, control)
    page, report = blank_form_to_vector_page(form, include_clerk_entries=True)
    assert (
        not page.rules and not report.freight_columns_usable and not report.freight_grid_requested
    )
    assert report.blank_geometry_valid and report.clerk_geometry_valid
    assert report.fillable_regions_populated == 1
    assert len(page.text_lines) == (4 if kind == "freight_list" else 2)
    if kind == "freight_list":
        assert all("PREPAID" in line.text or "COLLECT" in line.text for line in page.text_lines[1:])


@pytest.mark.parametrize("role", ["freight_payable", "freight_charges"])
@pytest.mark.parametrize("scenario", range(3))
def test_payment_choices_on_blank_and_populated_lists(role, scenario):
    form = _form("freight_list")
    form = replace(form, regions=(replace(form.regions[0], semantic_role=role),))
    blank, _ = blank_form_to_vector_page(form, clerk_scenario_idx=scenario)
    page, report = blank_form_to_vector_page(
        form, include_clerk_entries=True, clerk_scenario_idx=scenario
    )
    assert not blank.rules and not page.rules and not report.freight_grid_requested
    assert report.blank_geometry_valid and report.clerk_geometry_valid
    assert report.truncated_cells == report.cells_too_small == 0
    assert len(blank.text_lines) == 1 and page.text_lines[0] == blank.text_lines[0]
    assert "PREPAID / COLLECT" in blank.text_lines[0].text
    assert report.slot_capacities[0].semantic_role == role
    shipment = render_bridge._SYNTHETIC_SHIPMENTS[scenario]
    entries = [line.text for line in page.text_lines[1:]]
    if role == "freight_payable":
        assert entries.pop(0) == shipment["freight_payable"]
    for line, row in zip(entries, shipment["freight_rows"], strict=True):
        assert line == row[0] + (" PREPAID" if row[3] else " COLLECT")
    panel = replace(form, regions=(replace(form.regions[0], region_kind="freight_panel"),))
    panel_page, _ = blank_form_to_vector_page(
        panel, include_clerk_entries=True, clerk_scenario_idx=scenario
    )
    assert [line.text for line in panel_page.text_lines[1:]] == [shipment["freight_payable"]]
    assert "PREPAID / COLLECT" not in panel_page.text_lines[0].text


def test_compact_payment_list_preserves_whole_choices_or_reports_truncation():
    shipment = render_bridge._SYNTHETIC_SHIPMENTS[0]
    inline, cut = render_bridge._payment_lines(shipment, payable=True, max_lines=1, max_chars=120)
    assert not cut and len(inline) == 1 and inline[0].count(" / ") == 3
    pair, cut = render_bridge._payment_lines(shipment, payable=True, max_lines=2, max_chars=60)
    assert not cut and len(pair) == 2 and " / ".join(pair) == inline[0]
    short, cut = render_bridge._payment_lines(shipment, payable=True, max_lines=1, max_chars=32)
    assert cut and short == [shipment["freight_payable"]]
    narrow, cut = render_bridge._payment_lines(shipment, payable=False, max_lines=8, max_chars=4)
    assert cut and not narrow
    wrapped, cut = render_bridge._payment_lines(shipment, payable=False, max_lines=12, max_chars=12)
    assert not cut and all(len(line) <= 12 for line in wrapped)
    assert " ".join(wrapped).endswith("DESTINATION THC COLLECT")


@pytest.mark.parametrize("directions", [("", ""), ("1", "2")])
def test_invalid_payment_direction_cannot_be_invented(directions):
    with pytest.raises(ValueError, match="exactly one direction"):
        render_bridge._payment_lines(
            {"freight_rows": [("fee", "", "", *directions)]},
            payable=False,
            max_lines=1,
            max_chars=40,
        )


@pytest.mark.parametrize(
    "kind,control", [("freight_table", None), ("freight_unspecified", True), (None, True)]
)
@pytest.mark.parametrize("columns", range(2, 8))
def test_grid_requires_explicit_request_or_local_grid(kind, control, columns):
    form = _form(kind, control, columns)
    page, report = blank_form_to_vector_page(form, include_clerk_entries=True)
    assert report.freight_grid_requested and report.freight_columns_usable
    assert report.blank_geometry_valid and report.clerk_geometry_valid
    assert len(page.rules) == columns
    assert sum(line.text == "FREIGHT & CHARGES" for line in page.text_lines) <= 1
    if columns >= 6:
        assert sum(line.text == "USD" for line in page.text_lines) == 3


def test_missing_or_unassigned_track_remains_unusable():
    for form in [
        _form("freight_panel", True),
        _form("freight_table", None, 0),
        _form(None, True, 1),
    ]:
        page, report = blank_form_to_vector_page(form, include_clerk_entries=True)
        assert (
            not page.rules and report.freight_grid_requested and not report.freight_columns_usable
        )
    with pytest.raises(ValueError, match="Inconsistent"):
        blank_form_to_vector_page(_form("freight_table", False))


def test_grid_rules_belong_to_local_grid_only():
    form = _form("freight_table", True)
    panel = replace(
        form.regions[0], region_id="R02", region_kind="freight_panel", box=(0.1, 0.55, 0.9, 0.85)
    )
    track = replace(form.freight_track, header_dividers=(True, False), body_dividers=(False, True))
    form = replace(form, regions=(panel, *form.regions), freight_track=track)
    page, report = blank_form_to_vector_page(form, include_clerk_entries=True)
    assert report.freight_columns_usable and report.fillable_regions_populated == 2
    assert len(page.rules) == 3 and all(rule.y2 <= 0.42 for rule in page.rules)
    assert page.rules[1].y2 == page.rules[2].y1


def test_same_noise_grid_intervention_withholds_local_grid(monkeypatch):
    sampler = RoleSetBlueprintSampler([_page("freight_table")])
    seen = []

    def record(model, **kw):
        seen.append((kw["kind_ids"], kw["has_freight_ctrl_ids"], kw["init_noise"]))
        return [_form()]

    monkeypatch.setattr(evaluate, "sample_flow_v7_heun", record)
    evaluate._evaluate_gate2_control_obedience(None, sampler, device=torch.device("cpu"), n_pairs=2)
    grid = schema.KIND_TO_ID["freight_table"]
    assert torch.any(seen[0][0] == grid)
    assert torch.equal(seen[-2][0], seen[-1][0]) and not torch.any(seen[-1][0] == grid)
    assert torch.all(seen[-2][1] == 2) and torch.all(seen[-1][1] == 1)
    assert seen[-2][2] is seen[-1][2]
