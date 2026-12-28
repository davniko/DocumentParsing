"""Instrument, profile identity, source and bank receipt regression tests."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from document_ocr.synthesis.direct_layout.r35_scenario_sampler import (
    sample_r35_document_spec,
)
from document_ocr.synthesis.flow_v8 import stationery_bank as writer
from document_ocr.synthesis.flow_v8.clerk import (
    _document_title_for_r35,
    _select_caption,
    clerk_fill_r35_packet,
)
from document_ocr.synthesis.flow_v8.packets import (
    MultiPagePacketBlueprint,
    carrier_identity_from_r35_scenario,
)
from document_ocr.synthesis.flow_v8.renderer import (
    RenderPageBlueprint,
    RenderRegionSpec,
    build_unified_table_column_plan,
)
from document_ocr.synthesis.flow_v8.schema import CarrierIdentity
from document_ocr.synthesis.flow_v8.stationery import (
    AdminRefStyle,
    CarrierStationeryProfile,
    format_non_formulaic_admin_lines,
    load_stationery_bank,
    sample_default_stationery_profile,
    sample_from_stationery_bank,
    stationery_for_document,
)


def _carrier() -> CarrierIdentity:
    return carrier_identity_from_r35_scenario(
        {"transport": {"carrierName": "TEST LINE"}}, {}, {}, seed=1
    )


def _profile(*, swb: bool = False) -> CarrierStationeryProfile:
    profile = sample_default_stationery_profile(
        12, carrier=_carrier(), form_style="full_ruled", is_sea_waybill=swb
    )
    return replace(
        profile,
        profile_id="test-swb" if swb else "test-bl",
        carrier_tier="regional",
        title_subtitle=None if swb else "Original - For Combined Transport",
        use_numbered_boxes=True,
        role_captions={
            **profile.role_captions,
            "bl_number": "1. SEA WAYBILL NO." if swb else "1. MBL NO.",
            "num_originals": "Number of Original Bills of Lading",
        },
        short_role_captions={
            "bl_number": "1. SWB NO." if swb else "1. B/L NO.",
            "num_originals": "No. of Orig. B/L",
        },
        preserve_exact_casing=True,
    )


@pytest.mark.parametrize("compact", [True, False])
def test_repeat_keeps_the_issuer_and_instrument_without_repeating_the_number(compact: bool) -> None:
    swb = stationery_for_document(_profile(swb=True), {"documentType": "SEA_WAYBILL"})
    used: set[str] = set()
    for seed in range(10):
        for occurrence in (0, 1, 2):
            cap = _select_caption(
                "bl_number",
                random.Random(seed),
                role_seen_count=occurrence,
                used_captions=used,
                stationery=swb,
                compact=compact,
                use_numbered=True,
            )
            assert cap == ("1. " if not occurrence else "") + (
                "SWB NO." if compact else "SEA WAYBILL NO."
            )
    assert "B/L" not in str(swb.caption_for_role("num_originals", compact=compact))
    assert _select_caption("bl_number", random.Random(1), stationery=swb) == "SEA WAYBILL NO."


def test_new_editions_are_derived_without_mutating_the_carrier() -> None:
    profile = _profile()
    target = {
        "documentType": "BILL_OF_LADING",
        "numberOfOriginals": 0,
        "negotiability": "negotiable",
    }
    neutral = stationery_for_document(profile, target)
    assert neutral.title_subtitle is None
    assert profile.title_subtitle
    assert not any("surrender" in s.lower() for s in neutral.cover_legal_clauses)
    assert any("surrender" in s.lower() for s in profile.cover_legal_clauses)
    for i in range(32):
        assert (
            "original" not in _document_title_for_r35(target, "cover_bl", random.Random(i)).lower()
        )
    mtd = stationery_for_document(
        replace(
            profile,
            multimodal_asterisk_footnote="* When this Bill of Lading covers inland carriage.",
        ),
        {"documentType": "MULTIMODAL_TRANSPORT_DOCUMENT"},
    )
    assert mtd.caption_for_role("bl_number") == "1. DOCUMENT NO."
    assert mtd.caption_for_role("bl_number", compact=True) == "1. DOCUMENT NO."
    assert mtd.multimodal_asterisk_footnote == "* When this Document covers inland carriage."
    with pytest.raises(ValueError, match="document type"):
        stationery_for_document(profile, {"documentType": "SEA_WAYBILL"})


def test_matching_is_per_named_issuer_and_instrument() -> None:
    profiles = tuple(
        replace(_profile(swb=swb), carrier_tier=tier, profile_id=f"{tier}-{i}-{swb}")
        for swb in (True, False)
        for tier in ("regional", "nvocc")
        for i in range(8)
    )
    carrier = _carrier()
    assigned: dict[bool, CarrierStationeryProfile] = {}
    for swb in (True, False):
        for seed in range(25):
            alt = replace(carrier, carrier_name=f"   {carrier.carrier_name.lower()}    ")
            chosen = sample_from_stationery_bank(
                profiles if seed % 2 else profiles[::-1],
                seed,
                carrier=carrier if seed % 2 else alt,
                form_style="open" if seed % 3 else "full_ruled",
                is_sea_waybill=swb,
            )
            assert chosen.is_sea_waybill == swb
            assert chosen == assigned.setdefault(swb, chosen)
    assert assigned[True].carrier_tier == assigned[False].carrier_tier
    with pytest.raises(ValueError, match="unbranded"):
        sample_from_stationery_bank(
            profiles,
            13,
            carrier=replace(carrier, is_unbranded=True),
            form_style="open",
            is_sea_waybill=True,
        )


@pytest.mark.parametrize(
    "text",
    [
        "One original shall be surrendered before release.",
        "Where required one original must be surrendered.",
        "Delivery upon presentation of this Sea Waybill.",
        "The consignee must present the original document at destination.",
        "Goods released only against surrender of the signed original.",
        "PAYEE: EXAMPLE COMPANY LLC",
        "Number of Originals: 3",
        "4 ORIGINALS ISSUED",
        "Originals issued: TWO",
        "1. B/L NO. 2. B/L NO.",
        "NAME AND ADDRESS: SAMPLE CONSIGNEE",
    ],
)
def test_unsafe_issued_form_text_rejected(text: str) -> None:
    assert writer.validate_stationery_text(text, is_sea_waybill=True, field_name="caption")


@pytest.mark.parametrize(
    "text",
    [
        "The original is not required for release.",
        "Delivery without surrender of an original is permitted.",
        "Delivery upon proof of identity without surrender of any original.",
        "Surrender of this document is not required.",
        "Particulars furnished by Shipper: contents unknown to the carrier.",
        "Number of Originals",
    ],
)
def test_neutral_or_negative_instructions_survive(text: str) -> None:
    assert not writer.validate_stationery_text(text, is_sea_waybill=True, field_name="notice")


def test_prompt_slices_are_conditioned_on_form_type() -> None:
    idioms = {
        "num_originals": (
            "B/L NUMBER",
            "Number of Original FBL's",
            "NUMBER OF NEGOTIABLE B/L ISSUED",
        ),
        "export_refs": ("EXPORT REFERENCES", "ORIGIN", "SHIPPER'S REF. PORT OF DISCHARGE"),
    }
    counts: Counter[tuple[bool, bool]] = Counter()
    for i in range(500):
        spec = writer.build_profile_task_spec(i, base_seed=55, real_train_idioms=idioms)
        directive = spec["payload"]
        swb = directive["is_sea_waybill"]
        counts[swb, directive["use_numbered_boxes"]] += 1
        assert directive["style_inspiration_examples"]["export_refs"] == ["EXPORT REFERENCES"]
        if swb:
            assert "num_originals" not in directive["style_inspiration_examples"]
            assert "B/L" not in directive["roles_guide"]["num_originals"]
        else:
            assert "num_originals" in directive["style_inspiration_examples"]
    assert counts == {(True, True): 8, (True, False): 82, (False, True): 37, (False, False): 373}


def test_mining_and_reprocessing_are_bound_to_source_bytes(tmp_path: Path) -> None:
    source = tmp_path / "real-train.jsonl"
    source.write_text("{}\n")
    with pytest.raises(ValueError, match="digest"):
        writer.mine_clean_real_train_idioms(source)
    with pytest.raises(ValueError, match="digest"):
        writer.reprocess_arm2plus_stationery_bank(source, tmp_path / "new.jsonl")
    with pytest.raises(ValueError, match="new"):
        writer.reprocess_arm2plus_stationery_bank(source, source)
    assert source.read_text() == "{}\n"


def test_reject_duplicate_ids_invalid_flags_and_unbound_release(tmp_path: Path) -> None:
    path = tmp_path / "bank.jsonl"
    obj = _profile().to_dict()
    line = json.dumps(obj) + "\n"
    path.write_text(line + line)
    with pytest.raises(ValueError, match="Duplicate"):
        load_stationery_bank(path)
    path.write_text(json.dumps({**obj, "is_sea_waybill": "false"}))
    with pytest.raises(ValueError, match="boolean"):
        load_stationery_bank(path)
    obj["provenance"] = writer.STATIONERY_BANK_SCHEMA_VERSION
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="manifest"):
        load_stationery_bank(path)
    manifest = {
        "n_profiles": 1,
        "schema_version": obj["provenance"],
        "bank_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest))
    assert len(load_stationery_bank(path)) == 1
    path.write_text(json.dumps({**obj, "profile_id": "edited"}))
    with pytest.raises(ValueError, match="checksum"):
        load_stationery_bank(path)


@pytest.mark.parametrize(("bottom", "linked"), [(0.977, True), (0.993, False)])
def test_footer_links_or_removes_its_marker_on_both_layers(bottom: float, linked: bool) -> None:
    seed = 930025
    _, scenario, metadata = sample_r35_document_spec(seed=seed)
    target = {**scenario["target"], "documentType": "BILL_OF_LADING"}
    carrier = carrier_identity_from_r35_scenario(
        target, scenario["render_options"], metadata, seed=seed
    )
    regions = tuple(
        RenderRegionSpec(role, role, kind, (0.04, top, 0.96, bot), (True, True, True, True))
        for role, kind, top, bot in [
            ("place_delivery", "text_cell", 0.04, 0.17),
            ("cargo_header", "table_header", 0.17, 0.24),
            ("cargo_canvas", "table_body", 0.24, bottom),
        ]
    )
    cover = RenderPageBlueprint(
        page_id="cover",
        page_role="cover_bl",
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=0.707,
        frame=(0.04, 0.04, 0.96, bottom),
        regions=regions,
        overlays=(),
        cargo_plan=build_unified_table_column_plan("cargo", 0.04, 0.96, [0.22, 0.34, 0.74, 0.87]),
        freight_plan=None,
    )
    packet = MultiPagePacketBlueprint(
        packet_id="test",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=0.707,
        topology_mode="mode_a_lm",
        cover=cover,
        riders=(),
    )
    base = _profile()
    profile = replace(
        base,
        role_captions={**base.role_captions, "place_delivery": "Place of Delivery*"},
        multimodal_asterisk_footnote="* Applies to combined transport.",
    )
    bundle = clerk_fill_r35_packet(
        packet,
        target,
        scenario["render_options"],
        metadata,
        document_id="test",
        seed=seed,
        validate=True,
        stationery_profile=profile,
    )
    for spec in (bundle.blank_document_spec, bundle.document_spec):
        lines = spec.pages[0].text_lines
        assert (
            any("*" in line.text for line in lines if line.region_id == "place_delivery") == linked
        )
        assert any("*" in line.text for line in lines if line.region_id == "FTR_FORM_REV") == linked


def _authored_payload() -> dict[str, Any]:
    roles = {role: role.replace("_", " ").title() for role in writer.CORE_CAPTION_ROLES}
    roles.update(
        num_originals="Number of Originals",
        other_ref_box="Carrier References",
        export_refs="Export References",
        other_route_box="Domestic Routing",
        scac_code="SCAC",
        bl_number="Document No.",
    )
    return {
        "caption_casing": "title",
        "use_numbered_boxes": False,
        "title_subtitle": None,
        "multimodal_asterisk_footnote": None,
        "admin_ref_style": "none",
        "role_captions": roles,
        "short_role_captions": {**roles, "movement_or_service_type": "Movement"},
        "cargo_column_titles": {
            k: k.replace("_", " ").title() for k in writer.CARGO_COLUMN_FUNCTIONS
        },
        "freight_column_titles": {
            k: k.replace("_", " ").title() for k in writer.FREIGHT_COLUMN_FUNCTIONS
        },
        "middle_particulars_clause": None,
        "cargo_footer_clauses": ["The packages are described by the Merchant."],
        "cover_legal_clauses": [
            "Received without checking the contents.",
            "The Carrier has signed this document.",
        ],
        "extra_cover_clauses": [
            "Claims will be examined.",
            "The Merchant will pay freight.",
            "Delivery requires identification.",
            "The Carrier may substitute the vessel.",
        ],
        "micro_legal_notices": ["Subject to tariff.", "Terms apply."],
    }


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("admin_ref_style", "unlisted"),
        ("caption_casing", "invented"),
        ("use_numbered_boxes", "false"),
        ("freight_column_titles", {"rate": "Rate"}),
    ],
)
def test_malformed_author_fields_are_not_defaulted(field: str, bad: Any) -> None:
    obj = _authored_payload()
    obj[field] = bad
    profile, errors = writer.validate_and_parse_stationery_profile(
        obj, profile_id="x", carrier_tier="regional", is_sea_waybill=True, provenance="test"
    )
    assert profile is None and errors


def test_cache_provenance_and_offline_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the actual HTTP request construction through an in-process transport."""
    attempts = []

    def mock(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        attempts.append(body["provider"])
        return httpx.Response(
            200,
            json={
                "usage": {"prompt_tokens": 120, "completion_tokens": 110, "cost": 0.001},
                "choices": [{"message": {"content": json.dumps(_authored_payload())}}],
            },
        )

    # Intercept the client before any API credentials or network calls.
    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client_class(transport=httpx.MockTransport(mock), **kw),
    )
    monkeypatch.setattr(writer, "_load_openrouter_api_key", lambda root: "temporary-test-key")
    monkeypatch.setattr(writer, "mine_clean_real_train_idioms", lambda source: {})
    monkeypatch.setattr(writer, "_IDIOM_SHA256", writer._content_digest({}))
    spec = writer.build_profile_task_spec(0, base_seed=7, real_train_idioms={})
    spec.update(
        expected_numbered_boxes=False,
        expected_multimodal_asterisks=False,
        expected_quoted_qualifiers=False,
    )
    spec["payload"].update(
        target_casing="title",
        target_n_cargo_footer_clauses=1,
        want_middle_particulars=False,
        admin_ref_style="none",
    )
    monkeypatch.setattr(writer, "build_profile_task_spec", lambda *a, **kw: spec)
    bank = tmp_path / "new.jsonl"

    def build() -> writer.StationeryBankBuildResult:
        return writer.build_arm2plus_stationery_bank(
            out_path=bank,
            n_profiles=1,
            base_seed=7,
            real_train_path=tmp_path / "train.jsonl",
            repo_root=tmp_path,
        )

    assert build().n_generated_new == 1
    assert build().n_cached == 1
    assert len(load_stationery_bank(bank)) == 1
    spec["payload"]["target_casing"] = "upper"
    with pytest.raises(ValueError, match="prompt provenance"):
        build()
    assert attempts == [{"data_collection": "deny", "zdr": True}]


def test_administrative_slot_is_not_a_carrier_contact_or_wrong_owner() -> None:
    carrier = replace(_carrier(), hq_line2="TEST OFFICE TELEPHONE")
    base = _profile()
    styles: tuple[AdminRefStyle, ...] = ("office_tel", "agent_code", "tariff_item")
    for style in styles:
        stock = replace(
            base,
            admin_ref_style=style,
            role_captions={
                **base.role_captions,
                "other_ref_box": "Shipper's Reference",
                "export_refs": "Export References",
                "service_contract": "Service Contract No.",
            },
        )
        for i in range(10):

            def lines(role: str, stock: CarrierStationeryProfile = stock, i: int = i) -> list[str]:
                return format_non_formulaic_admin_lines(
                    stock, carrier=carrier, rng=random.Random(i), slot_role=role
                )

            assert lines("other_ref_box") == []
            assert lines("service_contract")[0].startswith("CONTRACT NO.")
            assert lines("export_refs")
            assert not any(
                carrier.hq_line2 in line or "FMC ORG." in line for line in lines("export_refs")
            )


def test_compact_reference_preserves_its_owner() -> None:
    payload = _authored_payload()
    payload["short_role_captions"]["other_ref_box"] = "CARRIER REFS"
    _, errors = writer.validate_and_parse_stationery_profile(
        payload,
        profile_id="x",
        carrier_tier="regional",
        is_sea_waybill=False,
        provenance=writer.STATIONERY_BANK_SCHEMA_VERSION,
    )
    assert any("intact reference" in e for e in errors)


@pytest.mark.parametrize(
    "text",
    [
        "FREIGHT PREPAID",
        "Freight Collect",
        "The goods are received on board for carriage under the terms of this bill.",
    ],
)
def test_blank_notices_cannot_predeclare_the_shipment(text: str) -> None:
    assert any(
        "shipment assertion" in err
        for err in writer.validate_stationery_text(
            text, is_sea_waybill=False, field_name="cargo_footer[0]"
        )
    )


def test_payment_column_and_conditional_carriage_terms_are_valid() -> None:
    assert not writer.validate_stationery_text(
        "FREIGHT PREPAID", is_sea_waybill=False, field_name="fc.prepaid"
    )
    assert not writer.validate_stationery_text(
        "Where goods are loaded on board, the loading port determines the charge.",
        is_sea_waybill=True,
        field_name="cover_legal[1]",
    )
