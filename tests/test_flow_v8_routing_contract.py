"""Regression cases for packet selection, artifact provenance and emergency riders."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from document_ocr.synthesis.flow_v8 import packets, repro
from document_ocr.synthesis.flow_v8.packets import (
    CoverGenerationExhaustedError,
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


def _region(name, kind, box):
    return RenderRegionSpec(name, name, kind, box, (True,) * 4)


def _cover():
    regions = (
        _region("shipper", "party_box", (0.04, 0.04, 0.50, 0.14)),
        _region("bl_number", "field_box", (0.50, 0.04, 0.96, 0.10)),
        _region("booking_ref", "field_box", (0.50, 0.10, 0.96, 0.14)),
        _region("consignee", "party_box", (0.04, 0.14, 0.50, 0.24)),
        _region("delivery_agent", "party_box", (0.50, 0.14, 0.96, 0.24)),
        _region("notify", "party_box", (0.04, 0.24, 0.50, 0.34)),
        _region("vessel_voyage", "field_box", (0.04, 0.34, 0.50, 0.38)),
        _region("port_loading", "field_box", (0.50, 0.34, 0.96, 0.38)),
        _region("port_discharge", "field_box", (0.04, 0.38, 0.50, 0.42)),
        _region("place_delivery", "field_box", (0.50, 0.38, 0.96, 0.42)),
        _region("cargo_header", "table_header", (0.04, 0.42, 0.96, 0.46)),
        _region("cargo_canvas", "cargo_table", (0.04, 0.46, 0.96, 0.83)),
        _region("freight_payable", "field_box", (0.04, 0.83, 0.50, 0.88)),
        _region("num_originals", "field_box", (0.50, 0.83, 0.96, 0.88)),
        _region("issue_place_date", "field_box", (0.04, 0.88, 0.50, 0.96)),
        _region("signature", "field_box", (0.50, 0.88, 0.96, 0.96)),
    )
    return RenderPageBlueprint(
        page_id="cover",
        page_role="cover_bl",
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=0.707,
        frame=(0.04, 0.04, 0.96, 0.96),
        regions=regions,
        overlays=(),
        cargo_plan=build_unified_table_column_plan("cargo", 0.04, 0.96, [0.22, 0.34, 0.74, 0.87]),
        freight_plan=None,
    )


def _move(bp, role, box):
    return replace(
        bp, regions=tuple(replace(r, box=box) if r.role == role else r for r in bp.regions)
    )


def test_cover_thresholds_owner_and_track_intersections():
    bp = _cover()
    assert not audit_cover_hard_invariants(bp)
    # A float32 cut slightly below the minimum, followed by a true undersize.
    assert not audit_cover_hard_invariants(_move(bp, "shipper", (0.04, 0.04, 0.50, 0.08399999)))
    assert audit_cover_hard_invariants(_move(bp, "shipper", (0.04, 0.04, 0.50, 0.0839)))
    assert audit_cover_hard_invariants(_move(bp, "shipper", (0.04, 0.04, 0.50, float("nan"))))
    assert not audit_cover_hard_invariants(_move(bp, "consignee", (0.04, 0.136, 0.50, 0.24)))
    assert audit_cover_hard_invariants(_move(bp, "consignee", (0.04, 0.135, 0.50, 0.24))) == [
        "overlap:shipper:consignee"
    ]
    secondary = replace(
        _region("cargo_canvas", "cargo_table", (0.5, 0.24, 0.96, 0.29)), region_id="aux"
    )
    assert not audit_cover_hard_invariants(replace(bp, regions=(secondary, *bp.regions)))
    # An offset is fine if a title can still be placed in every column.
    assert not audit_cover_hard_invariants(_move(bp, "cargo_header", (0.05, 0.42, 0.96, 0.46)))
    bad = _move(bp, "cargo_header", (0.48, 0.42, 0.96, 0.46))
    assert audit_cover_hard_invariants(bad) == ["cargo_tracks_outside_header"]
    assert audit_cover_hard_invariants(_move(bp, "cargo_canvas", (0.48, 0.46, 0.96, 0.83))) == [
        "cargo_tracks_outside_canvas"
    ]
    again = replace(
        _region("cargo_header", "table_header", (0.04, 0.97, 0.96, 0.995)), region_id="second"
    )
    assert not audit_cover_hard_invariants(replace(bad, regions=(*bad.regions, again)))
    fp = build_unified_table_column_plan("freight", 0.50, 0.96, [0.24, 0.55, 0.78])
    panel = _region("freight_charges", "freight_panel", (0.50, 0.24, 0.96, 0.34))
    fr = replace(bp, regions=(*bp.regions, panel), freight_plan=fp, has_freight_grid=True)
    assert audit_cover_hard_invariants(fr) == ["freight_grid_missing_owner"]
    fr = replace(fr, regions=(*bp.regions, replace(panel, region_kind="freight_table")))
    assert not audit_cover_hard_invariants(fr)


def _request(name="a"):
    return PacketRequest(
        packet_id=name,
        carrier=carrier_identity_from_r35_scenario({}, {}, {}, seed=51),
        density_bucket="dense",
        has_freight_grid=False,
        seed=51,
    )


def _generator(monkeypatch, outputs, topologies):
    # Exercise the actual outer topology checks and packet selector, replacing only inference.
    g = FlowV8PacketGenerator.__new__(FlowV8PacketGenerator)
    g.topo_lm = object()
    g.exhaustion_counts = Counter()
    g.use_physical_contract = True
    monkeypatch.setattr(packets, "sample_topology_lm", Mock(side_effect=topologies))
    g.sample_page_blueprints = Mock(side_effect=outputs)
    return g


def _topo(*, missing=False):
    roles = tuple(r.role for r in _cover().regions if not (missing and r.role == "notify"))
    return SimpleNamespace(topology=SimpleNamespace(leaf_roles=roles, density_bucket="dense"))


def test_recover_after_all_error_wave_and_report_actual_winner(monkeypatch):
    bad = _move(_cover(), "cargo_header", (0.48, 0.42, 0.96, 0.46))
    g = _generator(
        monkeypatch,
        [[bad], [_cover()]],
        [_topo(missing=True), _topo(), RuntimeError("decoded pool exhausted"), _topo()],
    )
    accepted, trace = g.assemble_packets_with_trace([_request()], fail_on_exhaustion=True)
    assert accepted[0].cover == _cover()
    rec = trace.records[0]
    assert (rec.topo_attempts, rec.coherence_attempts, rec.selected_round) == (4, 3, 2)
    assert (rec.requested_density, rec.effective_density) == ("dense", "sparse")
    assert not rec.hard_reject_reasons
    draws = rec.to_dict()["cover_attempts"]
    assert draws[0]["topology_samples"] == 2
    assert draws[0]["hard_reject_reasons"] == ["cargo_tracks_outside_header"]
    assert "decoded pool exhausted" in draws[1]["error"]
    assert draws[1]["flow_seed"] is None
    assert draws[2]["conditioning_density"] == "dense"
    assert draws[2]["flow_seed"] == 51 + 2 * 31337
    assert draws[2]["topology_seed"] == 51 + 2 * 104729
    assert trace.summary()["density_relaxed_packets"] == 1
    assert trace.summary()["attempt_topology_errors"] == 1
    assert trace.summary()["attempt_hard_reject_reasons"] == {"cargo_tracks_outside_header": 1}


@pytest.mark.parametrize("role", ["rider", "legal"])
def test_failed_secondary_does_not_drop_neighbors_or_leak_pages(monkeypatch, role):
    # Discard both the cover and the earlier rider when the requested sheet fails.
    bad = replace(
        _request(), n_riders=2 if role == "rider" else 1, n_legal_pages=int(role == "legal")
    )
    g = _generator(monkeypatch, [[_cover()]], [_topo(), _topo(), RuntimeError("bad page"), _topo()])
    result, trace = g.assemble_packets_with_trace([bad, _request("b")])
    assert result[0] is None and result[1].packet_id == "b"
    assert g.sample_page_blueprints.call_args.args[1] == ["b_p0"]
    rec = trace.records[0]
    assert rec.disposition == "rejected_topology"
    assert role in rec.detail and "bad page" in rec.detail
    assert rec.effective_density is None and rec.selected_round is None
    assert trace.summary()["density_relaxed_packets"] == 1


def test_exhaustion_fails_explicitly_and_retains_attempts(monkeypatch):
    bad = _move(_cover(), "shipper", (0.04, 0.04, 0.50, 0.07))
    g = _generator(monkeypatch, [[bad]] * 9, [_topo() for _ in range(9)])
    with pytest.raises(CoverGenerationExhaustedError):
        g.assemble_packets_batch([_request()])
    rec = g.last_disposition_trace.records[0]
    assert rec.disposition == "rejected_coherence" and rec.coherence_attempts == 9
    assert rec.selected_round is None
    assert all(c.hard_reject_reasons for c in rec.cover_attempts)
    g = _generator(monkeypatch, [], [RuntimeError("bad initial")])
    assert g.assemble_packets_with_trace([_request()])[0] == [None]
    assert "bad initial" in g.last_disposition_trace.records[0].detail


def test_failed_redraw_does_not_discard_best_soft_candidate(monkeypatch):
    soft = _move(_cover(), "shipper", (0.04, 0.04, 0.50, 0.085))
    g = _generator(monkeypatch, [[soft]], [_topo(), *[RuntimeError("bad retry") for _ in range(3)]])
    result, trace = g.assemble_packets_with_trace([_request()], fail_on_exhaustion=True)
    assert result[0].cover == soft
    rec = trace.records[0]
    assert rec.selected_round == 0 and rec.coherence_attempts == 4
    assert rec.soft_warnings == ["tight_party:shipper"]


def test_bundle_verification_and_custom_paths(tmp_path: Path, monkeypatch):
    topo = tmp_path / "t.pt"
    flow = tmp_path / "f.pt"
    topo.write_bytes(b"synthetic topology")
    flow.write_bytes(b"synthetic geometry")
    for name in ("train_pages.jsonl", "val_pages.jsonl"):
        (tmp_path / name).write_bytes(b"{}\n")
    args = dict(topo_lm_path=topo, flow_dit_path=flow, dataset_dir=tmp_path)
    custom = repro.resolve_pinned_flow_bundle(**args)
    assert custom.bundle_version == "custom"
    custom.verify()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        repro.resolve_pinned_flow_bundle(bundle_version="v8.3", **args)
    monkeypatch.setitem(
        repro._RELEASE_SHA256,
        "v8.3",
        (custom.topo_lm_sha256, custom.flow_dit_sha256, custom.dataset_manifest_sha256),
    )
    named = repro.resolve_pinned_flow_bundle(bundle_version="v8.3", **args)
    named.verify()
    with pytest.raises(ValueError, match="Cannot combine"):
        FlowV8PacketGenerator(bundle=named, **args)
    with pytest.raises(ValueError, match="partial"):
        FlowV8PacketGenerator(dataset_dir=tmp_path)
    topo.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="topology"):
        FlowV8PacketGenerator(bundle=named)
    with pytest.raises(ValueError, match="changed since pinning"):
        FlowV8PacketGenerator(bundle=custom)


def _shipment(seed):
    from document_ocr.synthesis.direct_layout.r35_scenario_sampler import (
        load_carrier_phrase_bank,
        sample_r35_document_spec,
    )
    from document_ocr.synthesis.flow_v8.packets import MultiPagePacketBlueprint

    cover = _cover()
    _, scen, meta = sample_r35_document_spec(seed=seed, phrase_bank=load_carrier_phrase_bank())
    target = scen["target"]
    options = dict(
        scen["render_options"],
        party_id_on_rider=True,
        marks_on_rider=True,
        desc_on_rider_only=True,
        net_wt_on_rider=True,
        cross_page_ctr_repeat=True,
        delivery_agent_on_rider=True,
    )
    packet = MultiPagePacketBlueprint(
        packet_id="route",
        carrier=carrier_identity_from_r35_scenario(target, options, meta, seed=seed),
        cover=cover,
        form_style=cover.form_style,
        aspect_ratio=cover.aspect_ratio,
        has_freight_grid=False,
        topology_mode="mode_a_lm",
    )
    rider = replace(
        cover,
        page_id="extra",
        page_role="continuation_rider",
        regions=(
            _region("cargo_header", "table_header", (0.04, 0.12, 0.96, 0.16)),
            _region("cargo_canvas", "cargo_table", (0.04, 0.16, 0.96, 0.91)),
        ),
    )
    return (
        packet,
        rider,
        dict(
            target=target,
            render_options=options,
            render_meta=meta,
            document_id=packet.packet_id,
            seed=seed,
            validate=True,
        ),
    )


@pytest.mark.parametrize("seed", [990035, 990001])
def test_callback_cannot_steer_optional_shipments(seed):
    from document_ocr.synthesis.flow_v8.clerk import clerk_fill_r35_packet

    packet, rider, kw = _shipment(seed)
    unused = Mock(return_value=rider)
    plain = clerk_fill_r35_packet(packet, **kw)
    backup = clerk_fill_r35_packet(packet, extra_rider_factory=unused, **kw)
    unused.assert_not_called()
    assert plain == backup
    assert plain.conservation.conservation_ok and plain.pages_rendered == 1
    assert not plain.clerk_meta["marks_on_rider"]

    # Explicit continuation permits the same optional disclosures.
    planned = replace(packet, riders=(rider,), populate_planned_riders=True)
    continued = clerk_fill_r35_packet(planned, **kw)
    assert continued.target == plain.target
    assert continued.conservation.conservation_ok and continued.pages_rendered == 2
    assert continued.clerk_meta["marks_on_rider"]
    assert any(m.page_index == 1 for m in continued.conservation.mentions)
    if kw["target"].get("containerInformation"):
        assert continued.clerk_meta["equipment_disclosure_mode"] == "preview_plus_full_rider"


def test_physical_spill_still_gets_emergency_rider():
    from document_ocr.synthesis.flow_v8.clerk import clerk_fill_r35_packet

    # A ten-container inventory cannot fit the allocated canvas.
    packet, rider, kw = _shipment(990103)
    assert len(kw["target"]["containerInformation"]) == 10
    planned = clerk_fill_r35_packet(packet, **kw)
    assert not planned.conservation.conservation_ok
    extra = Mock(return_value=rider)
    rescued = clerk_fill_r35_packet(packet, extra_rider_factory=extra, **kw)
    assert rescued.conservation.conservation_ok and rescued.overflow_riders_added > 0
    assert extra.call_count == rescued.overflow_riders_added
    assert rescued.target == planned.target
    assert rescued.clerk_meta["equipment_disclosure_mode"] in {"rider_only", "genuine_split"}
    assert rescued.document_spec.pages[0].text_lines
    assert any(
        m.page_index > 0 and m.fact_path.startswith("containerInformation")
        for m in rescued.conservation.mentions
    )


def test_form_is_stable_when_the_description_changes():
    from copy import deepcopy

    from document_ocr.synthesis.flow_v8.clerk import clerk_fill_r35_packet
    from document_ocr.synthesis.flow_v8.print_receipt import intent_digest, print_receipt
    from document_ocr.synthesis.flow_v8.stationery import sample_default_stationery_profile

    packet, _, kw = _shipment(990035)
    profile = sample_default_stationery_profile(
        kw["seed"],
        carrier=packet.carrier,
        form_style=packet.form_style,
        is_sea_waybill=kw["target"]["documentType"] == "SEA_WAYBILL",
    )
    declaration = "Particulars of the cargo furnished by the shipper."
    static = replace(profile, middle_particulars_clause=declaration)
    forms = []
    filled = []
    for goods in ("BLUE TILES", "BLUE TILES IN BOXES AND CRATES " * 4):
        args = deepcopy(kw)
        args["target"]["goodsItemDetails"][0]["description"] = goods.strip()
        args["render_options"]["goods_description_lines"] = [goods.strip()]
        b = clerk_fill_r35_packet(packet, stationery_profile=static, **args)
        blank = b.blank_document_spec.pages[0]
        forms.append(blank)
        filled.append(b.document_spec.pages[0])
        assert b.clerk_meta["particulars_placement"] == "cover"
        assert (
            " ".join(line.text for line in blank.text_lines).lower().count(declaration.lower()) == 1
        )
        assert not any("TILES" in line.text.upper() for line in blank.text_lines)
        receipt = print_receipt(b, intent_digest(b.document_id, b.target))
        assert receipt["locations"]["parties.shipper.name"][0]["page"] == 0
        with pytest.raises(ValueError, match="changed the shipment"):
            print_receipt(b, intent_digest("different", b.target))
        bad_mention = replace(b.conservation.mentions[0], page_index=-1)
        broken = replace(b, conservation=replace(b.conservation, mentions=(bad_mention,)))
        with pytest.raises(ValueError, match="missing print location"):
            print_receipt(broken, receipt["intent_sha256"])
    assert forms[0] == forms[1]
    assert filled[0] != filled[1]
