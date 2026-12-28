"""Protect real payment rows, requested freight grids and per-draw attribution."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from document_ocr.synthesis.flow_v8 import packets, topo_lm
from document_ocr.synthesis.flow_v8.packets import (
    FlowV8PacketGenerator,
    PacketRequest,
    audit_cover_hard_invariants,
    carrier_identity_from_r35_scenario,
)
from document_ocr.synthesis.flow_v8.renderer import (
    RenderPageBlueprint,
    RenderRegionSpec,
    build_unified_table_column_plan,
)


def _region(role, box, kind="field_box"):
    return RenderRegionSpec(role, role, kind, box, (True,) * 4)


def _cover(*, grid=True, vessel="vessel_only"):
    return RenderPageBlueprint(
        page_id="cover",
        page_role="cover_bl",
        form_style="full_ruled",
        has_freight_grid=grid,
        aspect_ratio=0.707,
        frame=(0.04, 0.04, 0.96, 0.96),
        regions=(
            _region("shipper", (0.04, 0.04, 0.50, 0.13), "party_box"),
            _region("consignee", (0.04, 0.13, 0.50, 0.21), "party_box"),
            _region("notify", (0.04, 0.21, 0.50, 0.29), "party_box"),
            _region("bl_number", (0.50, 0.04, 0.96, 0.11)),
            _region("freight_payable", (0.50, 0.25, 0.72, 0.28)),
            _region("num_originals", (0.72, 0.25, 0.96, 0.28)),
            _region(vessel, (0.04, 0.29, 0.26, 0.35)),
            _region("port_loading", (0.26, 0.29, 0.50, 0.35)),
            _region("port_discharge", (0.50, 0.29, 0.96, 0.35)),
            _region("cargo_header", (0.04, 0.35, 0.96, 0.39), "table_header"),
            _region("cargo_canvas", (0.04, 0.39, 0.96, 0.75), "cargo_table"),
            _region(
                "freight_charges",
                (0.04, 0.75, 0.96, 0.96),
                "freight_table" if grid else "freight_panel",
            ),
        ),
        overlays=(),
        cargo_plan=build_unified_table_column_plan(
            "cargo", 0.04, 0.96, [0.20, 0.32, 0.68, 0.78, 0.85]
        ),
        freight_plan=build_unified_table_column_plan("freight", 0.04, 0.96, [0.24, 0.55, 0.78])
        if grid
        else None,
    )


def _move(bp, role, box):
    return replace(
        bp, regions=tuple(replace(r, box=box) if r.role == role else r for r in bp.regions)
    )


def _beside_notify():
    bp = _cover()
    bp = replace(
        bp,
        regions=tuple(r for r in bp.regions if r.role not in ("freight_payable", "num_originals")),
    )
    bp = _move(bp, "port_loading", (0.50, 0.21, 0.96, 0.25))
    return _move(bp, "port_discharge", (0.50, 0.25, 0.96, 0.29))


@pytest.mark.parametrize("role", ["port_loading", "port_discharge", "vessel_only", "vessel_voyage"])
@pytest.mark.parametrize("reverse", [True, False])
def test_route_beside_notify_has_an_independent_interior(role, reverse):
    bp = _beside_notify()
    if role.startswith("vessel"):
        bp = replace(
            bp,
            regions=tuple(
                replace(r, role=role)
                if r.role == "port_loading"
                else replace(r, role="port_loading")
                if r.role == "vessel_only"
                else r
                for r in bp.regions
            ),
        )
    if reverse:
        bp = replace(bp, regions=tuple(reversed(bp.regions)))
    _, top, right, bottom = next(r.box for r in bp.regions if r.role == role)
    for left in (0.5, 0.52, 0.5 - packets.NORMALIZED_SIZE_TOLERANCE / 2):
        assert not audit_cover_hard_invariants(_move(bp, role, (left, top, right, bottom)))
    # Even slivers smaller than the general .004 overlap allowance are invalid.
    for left in (0.499, 0.36):
        errors = audit_cover_hard_invariants(_move(bp, role, (left, top, right, bottom)))
        pair = (role, "notify") if reverse else ("notify", role)
        assert errors == ["overlap:" + ":".join(pair)]
    assert audit_cover_hard_invariants(bp, requested_freight_grid=False) == [
        "freight_grid_unrequested"
    ]


def test_route_cannot_extend_into_notify_from_below():
    # The old test only looked to the right of Notify and missed this intrusion.
    bp = _move(_beside_notify(), "vessel_only", (0.04, 0.289, 0.26, 0.35))
    assert audit_cover_hard_invariants(bp) == ["overlap:notify:vessel_only"]


@pytest.mark.parametrize("vessel", ["vessel_only", "vessel_voyage"])
def test_payment_pair_precedes_route_even_without_freight_table(vessel):
    bp = _cover(vessel=vessel, grid=False)
    assert not audit_cover_hard_invariants(bp, requested_freight_grid=False)
    assert not audit_cover_hard_invariants(_move(bp, "num_originals", (0.73, 0.26, 0.96, 0.29)))
    # The pair cannot excuse any independent defects.
    assert audit_cover_hard_invariants(_move(bp, "notify", (0.04, 0.21, 0.22, 0.29)))[0].startswith(
        "cramped_party:"
    )
    assert audit_cover_hard_invariants(_move(bp, "cargo_header", (0.44, 0.35, 0.96, 0.39))) == [
        "cargo_tracks_outside_header"
    ]
    assert audit_cover_hard_invariants(_move(bp, "bl_number", (0.50, 0.23, 0.96, 0.25)))[
        0
    ].startswith("displaced_or_cramped_bl:")


@pytest.mark.parametrize(
    ("role", "box"),
    [
        ("num_originals", (0.50, 0.22, 0.72, 0.25)),  # stacked
        ("num_originals", (0.72, 0.23, 0.96, 0.28)),  # unaligned top
        ("num_originals", (0.72, 0.25, 0.96, 0.26)),  # unaligned bottom
        ("num_originals", (0.731, 0.25, 0.96, 0.28)),  # separated
        ("num_originals", (0.719, 0.25, 0.96, 0.28)),  # slight overlap
        ("num_originals", (0.72, 0.25, 0.729, 0.28)),  # too narrow
        ("vessel_only", (0.04, 0.23, 0.26, 0.25)),  # route too high
        ("port_discharge", (0.50, 0.29, 0.96, 0.351)),  # crosses into header
    ],
)
def test_unrelated_upper_fields_stay_blocked(role, box):
    errs = audit_cover_hard_invariants(_move(_cover(), role, box))
    assert any(e.startswith("footer_above_cargo:") for e in errs)


@pytest.mark.parametrize(
    "role",
    [
        "vessel_only",
        "port_loading",
        "port_discharge",
        "num_originals",
        "freight_payable",
        "cargo_header",
    ],
)
def test_unique_complete_route_required(role):
    bp = _cover()
    omit = replace(bp, regions=tuple(r for r in bp.regions if r.role != role))
    duplicate = replace(
        bp,
        regions=(
            *bp.regions,
            _region("vessel_voyage" if role == "vessel_only" else role, (0.5, 0.97, 0.72, 0.99)),
        ),
    )
    for bad in (omit, duplicate):
        assert any(e.startswith("footer_above_cargo:") for e in audit_cover_hard_invariants(bad))


@pytest.mark.parametrize("physical", [True, False])
def test_grid_request_flag_and_columns_must_agree(physical):
    yes, no = _cover(), _cover(grid=False)
    assert not audit_cover_hard_invariants(
        yes, physical_contract=physical, requested_freight_grid=True
    )
    assert audit_cover_hard_invariants(
        no, physical_contract=physical, requested_freight_grid=True
    ) == ["freight_grid_missing"]
    assert audit_cover_hard_invariants(
        yes, physical_contract=physical, requested_freight_grid=False
    ) == ["freight_grid_unrequested"]
    for bp in (yes, no):
        bad = replace(bp, has_freight_grid=not bp.has_freight_grid)
        assert audit_cover_hard_invariants(bad, physical_contract=physical) == [
            "freight_grid_flag_mismatch"
        ]
    bad = replace(yes, freight_plan=replace(yes.freight_plan, columns=yes.freight_plan.columns[:1]))
    assert "freight_grid_missing_columns" in audit_cover_hard_invariants(
        bad, physical_contract=physical
    )


def _request(**kwargs):
    return PacketRequest(
        packet_id="test",
        carrier=carrier_identity_from_r35_scenario({}, {}, {}, seed=51),
        seed=51,
        **kwargs,
    )


def _generator(pages):
    g = FlowV8PacketGenerator.__new__(FlowV8PacketGenerator)
    g.use_physical_contract = True
    g.exhaustion_counts = Counter()
    g.topo_lm = object()
    g.sample_page_blueprints = Mock(side_effect=[[bp] for bp in pages])
    return g


def _topo(*, missing=False):
    roles = tuple(r.role for r in _cover().regions if not (missing and r.role == "notify"))
    return SimpleNamespace(
        leaf_roles=roles,
        cargo_cols=6,
        freight_cols=4,
        has_freight_grid=True,
        density_bucket="medium",
    )


def test_lm_inner_outer_and_physical_retries_report_actual_winner(monkeypatch):
    attempted = iter((_topo(missing=True), _topo(), _topo()))

    def sample(model, *, observe_draw, **kwargs):
        topo = next(attempted)
        observe_draw(1, None, ["parse_error:invalid"])
        observe_draw(2, topo, [])
        return SimpleNamespace(topology=topo)

    monkeypatch.setattr(packets, "sample_topology_lm", sample)
    g = _generator([_cover(grid=False), _cover()])
    results, trace = g.assemble_packets_with_trace([_request()], fail_on_exhaustion=True)
    assert results[0].cover.has_freight_grid
    row = json.loads(json.dumps(trace.records[0].to_dict()))
    assert row["selected_round"] == 1
    assert row["effective_freight_grid"] is row["requested_freight_grid"] is True
    assert (row["effective_cargo_cols"], row["effective_freight_cols"]) == (6, 4)
    bad, good = row["cover_attempts"]
    assert bad["hard_reject_reasons"] == ["freight_grid_missing"]
    assert bad["effective_freight_cols"] == 0 and bad["effective_freight_grid"] is False
    assert good["freight_originals_above_route"] is True
    assert [(d["sample"], d["decode_attempt"], d["seed"]) for d in bad["topology_draws"]] == [
        (1, 1, 51),
        (1, 2, 51),
        (2, 1, 7970),
        (2, 2, 7970),
    ]
    summary = trace.summary()
    assert summary["topology_draws"] == 6
    assert summary["topology_draw_reject_reasons"] == {
        "parse_error:invalid": 3,
        "missing_required:notify": 1,
    }
    assert summary["attempts_freight_originals_above_route"] == 2
    assert summary["selected_freight_originals_above_route"] == 1
    assert summary["requested_freight_grids"] == summary["fulfilled_freight_grids"] == 1
    assert summary["selected_cargo_columns"] == {"6": 1}
    assert summary["selected_freight_columns"] == {"4": 1}
    assert summary["selected_freight_grid_mismatches"] == 0


def _compositional(*proposals):
    draws = iter(proposals)

    def sample(*, observe_draw, **kwargs):
        topo = next(draws)
        observe_draw(1, None, ["assembly:missing_owner"])
        observe_draw(2, topo, [])
        return topo

    return SimpleNamespace(sample=sample, last_sample_exhausted_density=False)


def test_compositional_exhaustion_never_publishes_invalid_grid():
    g = _generator([_cover(grid=False)] * 9)
    g.comp_gen = _compositional(_topo(missing=True), *[_topo()] * 9)
    results, trace = g.assemble_packets_with_trace([_request(topology_mode="mode_b_compositional")])
    assert results == [None]
    row = trace.records[0].to_dict()
    assert row["disposition"] == "rejected_coherence" and row["selected_round"] is None
    assert row["effective_freight_grid"] is None and row["effective_cargo_cols"] is None
    assert trace.summary()["attempt_hard_reject_reasons"] == {"freight_grid_missing": 9}
    assert trace.summary()["topology_draws"] == 20
    assert trace.summary()["topology_draw_reject_reasons"] == {
        "assembly:missing_owner": 10,
        "missing_required:notify": 1,
    }
    assert trace.summary()["selected_freight_originals_above_route"] == 0
    assert trace.summary()["requested_freight_grids"] == 1
    assert trace.summary()["fulfilled_freight_grids"] == 0
    assert trace.summary()["selected_cargo_columns"] == {}
    assert trace.summary()["selected_freight_columns"] == {}
    assert trace.summary()["selected_freight_grid_mismatches"] == 0


def test_unrequested_payment_panel_counts_as_zero_even_after_clerk_rejection():
    g = _generator([_cover(grid=False)])
    topo = _topo()
    topo.has_freight_grid = False
    topo.freight_cols = 0
    g.comp_gen = _compositional(topo)
    req = _request(topology_mode="mode_b_compositional", has_freight_grid=False)
    results, trace = g.assemble_packets_with_trace([req], fail_on_exhaustion=True)
    assert results[0].cover.freight_plan is None
    trace.records[0].disposition = "rejected_clerk"
    summary = trace.summary()
    assert summary["requested_freight_grids"] == summary["fulfilled_freight_grids"] == 0
    assert summary["selected_freight_columns"] == {"0": 1}
    assert summary["selected_freight_grid_mismatches"] == 0


def test_topology_decoder_reports_parse_grammar_and_success(monkeypatch):
    # Exercise the actual inner generation loop with one forced end token per draw.
    model = torch.nn.Embedding(2, topo_lm.EOS_ID + 1)
    model.cfg = SimpleNamespace(max_seq_len=2)
    monkeypatch.setattr(topo_lm, "build_conditioning_prefix", lambda *args: [0])
    fsm = Mock()
    fsm.allowed_next_tokens.return_value = [topo_lm.EOS_ID]
    monkeypatch.setattr(topo_lm, "CanonicalTreeSyntaxFSM", Mock(return_value=fsm))
    topo = _topo()
    monkeypatch.setattr(
        topo_lm, "decode_tokens_to_topology", Mock(side_effect=[ValueError("broken"), topo, topo])
    )
    monkeypatch.setattr(
        topo_lm, "validate_generated_topology", Mock(side_effect=[(False, ["invalid"]), (True, [])])
    )
    rows = []
    result = topo_lm.sample_topology_lm(
        model,
        page_role="cover_bl",
        form_style="full_ruled",
        has_freight_grid=True,
        observe_draw=lambda *args: rows.append(args),
        seed=17,
    )
    assert result.topology is topo and result.attempts_used == 3
    assert rows == [(1, None, ["parse_error:broken"]), (2, topo, ["invalid"]), (3, topo, [])]
