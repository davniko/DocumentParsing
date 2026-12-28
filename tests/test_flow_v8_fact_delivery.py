"""Sampler and vector regressions for declared packaging, references and DG evidence."""

from __future__ import annotations

import json
import random
import re
from copy import deepcopy
from dataclasses import replace
from typing import Any

import pytest

from document_ocr.label_schemas.bill_of_lading_r35 import PackagesR35
from document_ocr.synthesis.direct_layout import r35_scenario_sampler as sampler
from document_ocr.synthesis.direct_layout.html_realizer import _format_pkg_surface
from document_ocr.synthesis.direct_layout.package_policy import (
    attach_reviewed_package_declarations,
    package_declaration,
)
from document_ocr.synthesis.flow_v8.clerk import (
    _accepts_reference_entry,
    _collect_required_r35_facts,
    _format_flash_point,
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
from document_ocr.synthesis.flow_v8.stationery import sample_default_stationery_profile


def _scenario(seed: int):
    _, scenario, meta = sampler.sample_r35_document_spec(
        seed=seed, phrase_bank=sampler.load_carrier_phrase_bank()
    )
    return scenario["target"], scenario["render_options"], meta


def test_known_modifier_omissions_and_predeclared_nesting() -> None:
    target, _, _ = _scenario(990596)
    goods = target["goodsItemDetails"][0]
    assert "STEEL DRUMS" in goods["description"].upper()
    assert goods["numberAndTypeOfPackages"] == [
        dict(packageQuantity=78, packageFamily="DRUM", packageMaterial="STEEL")
    ]
    target, _, _ = _scenario(981497)
    goods = target["goodsItemDetails"][0]
    assert "PLYWOOD CASES" in goods["description"].upper()
    assert goods["numberAndTypeOfPackages"] == [
        dict(packageQuantity=9, packageFamily="CASE", packageMaterial="PLYWOOD"),
        dict(packageQuantity=36, packageFamily="BAG"),
    ]
    target, opts, _ = _scenario(981684)
    goods = target["goodsItemDetails"][0]
    assert "CARTONS ON WOODEN PALLETS" in goods["description"].upper()
    assert goods["numberAndTypeOfPackages"] == [
        dict(packageQuantity=13, packageFamily="PALLET", packageMaterial="WOOD"),
        dict(packageFamily="CARTON"),
    ]
    assert opts["alloc_pkg_index"] == 0
    assert sum(p["packageQuantity"] for p in goods["splitGoodsPlacement"]) == 13


def test_curated_package_source_checks() -> None:
    bank = deepcopy(sampler.load_carrier_phrase_bank())
    rows = bank["commodities"]
    assert sum("inner" in c["declared_package"] for c in rows) == 4
    carton = next(c for c in rows if "STEEL FASTENERS" in c["description"])
    assert package_declaration(carton)["package_material"] == "CARDBOARD"
    drum = next(c for c in rows if "STEEL DRUMS" in c["description"])
    with pytest.raises(ValueError, match="conflicts"):
        package_declaration({**drum, "package_material": "PLASTIC"})
    with pytest.raises(ValueError, match="Conflicting"):
        package_declaration({**drum, "declared_package": {"package_family": "DRUM"}})
    with pytest.raises(ValueError, match="Review package"):
        attach_reviewed_package_declarations({"commodities": rows[:-1]})


@pytest.mark.parametrize(
    "change",
    [
        {"inner": {"package_family": "BOX"}},
        {"inner": {"package_family": "MISSING"}},
        {"inner": {"package_family": "BAG", "count": 20}},
        {"package_qualifiers": ["RIGID"]},
        {"package_material": "WOOD"},
        {"quantity": 10},
    ],
)
def test_inconsistent_or_unreviewed_declarations_fail(change: dict[str, Any]) -> None:
    custom = {"description": "A CUSTOM CARGO IN BOXES", "package_family": "BOX"}
    with pytest.raises(ValueError, match="declared_package"):
        package_declaration(custom)
    declaration = {"package_family": "BOX", **change}
    with pytest.raises(ValueError):
        package_declaration({**custom, "declared_package": declaration})


@pytest.mark.parametrize(
    ("seed", "family", "noun"),
    [(990188, "BUCKET", "BUCKETS"), (992330, "INTERMEDIATE_BULK_CONTAINER", "IBCS")],
)
def test_dg_package_codes_are_schema_families(seed: int, family: str, noun: str) -> None:
    target, _, meta = _scenario(seed)
    goods = target["goodsItemDetails"][0]
    assert goods["dangerousGoods"]
    assert meta["linguistic_context"]["ukgt_phrase"] == goods["description"]
    package = goods["numberAndTypeOfPackages"][0]
    assert PackagesR35.model_validate_json(json.dumps(package)).packageFamily == family
    assert _format_pkg_surface(package, random.Random(seed))[0].endswith(noun)


@pytest.mark.parametrize(
    ("value", "unit", "printed"),
    [(-12.5, "fahrenheit", "-12.5 DEG F"), (0.0, "celsius", "0.0 DEG C")],
)
def test_flash_point_is_a_separate_signed_measure(value: float, unit: str, printed: str) -> None:
    temperature = {"value": value, "unit": unit}
    dg = {"flashPoint": {"temperature": temperature}}
    target = {"goodsItemDetails": [{"dangerousGoods": [{"unNumber": "1234"}, dg]}]}
    required = dict(_collect_required_r35_facts(target))
    path = "goodsItemDetails[0].dangerousGoods[1].flashPoint.temperature"
    assert required[f"{path}.value"] == str(value)
    assert required[f"{path}.unit"] == unit
    assert _format_flash_point(temperature) == f"FLASH POINT: {printed}"
    with pytest.raises(ValueError):
        _format_flash_point({"value": float("inf"), "unit": "celsius"})
    with pytest.raises(KeyError):
        _format_flash_point({"value": 20, "unit": "kelvin"})


def _page(rider: bool) -> RenderPageBlueprint:
    def cell(
        key: str, role: str, box: tuple[float, float, float, float], kind: str = "field_box"
    ) -> RenderRegionSpec:
        return RenderRegionSpec(key, role, kind, box, (True, True, True, True))

    cells = (
        ()
        if rider
        else (
            cell("code", "scac_code", (0.04, 0.06, 0.40, 0.16)),
            cell("country", "other_ref_box", (0.40, 0.06, 0.96, 0.16)),
            cell("refs", "other_ref_box", (0.04, 0.16, 0.96, 0.244)),
            # Room for a caption, but no usable entry line. This must spill
            # with a document-appropriate label on the attached schedule.
            replace(
                cell("orig", "num_originals", (0.86, 0.244, 0.96, 0.26), "execution_box"),
                caption_h_norm=0.008,
            ),
        )
    )
    return RenderPageBlueprint(
        page_id="rider" if rider else "cover",
        page_role="continuation_rider" if rider else "cover_bl",
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=0.707,
        frame=(0.04, 0.06, 0.96, 0.94),
        regions=(*cells, cell("cargo", "cargo_canvas", (0.04, 0.26, 0.96, 0.94), "cargo_table")),
        overlays=(),
        cargo_plan=build_unified_table_column_plan("cargo", 0.04, 0.96, [0.22, 0.34, 0.74, 0.87]),
        freight_plan=None,
    )


@pytest.mark.parametrize(
    ("doc_type", "label"),
    [("SEA_WAYBILL", "WAYBILL NO."), ("MULTIMODAL_TRANSPORT_DOCUMENT", "DOCUMENT NO.")],
)
def test_physical_placement_uses_qualified_numbers_and_correct_occurrence(
    doc_type: str, label: str
) -> None:
    seed = 991633
    target, opts, meta = _scenario(seed)
    target["documentType"] = doc_type
    target["transport"]["carrierCode"] = "ABCD"
    target["bookingNumber"] = "BK200004"
    target["billOfLadingNumber"] = "TEST1456789"
    target["numberOfOriginals"] = 0
    carrier = carrier_identity_from_r35_scenario(target, opts, meta, seed=seed)
    packet = MultiPagePacketBlueprint(
        packet_id="test_facts",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=0.707,
        topology_mode="mode_a_lm",
        cover=_page(False),
        riders=(_page(True),),
        populate_planned_riders=True,
    )
    base = sample_default_stationery_profile(
        seed, carrier=carrier, form_style="full_ruled", is_sea_waybill=doc_type == "SEA_WAYBILL"
    )
    profile = replace(
        base,
        region_captions_by_id={
            "country": "POINT AND COUNTRY OF ORIGIN",
            "refs": "EXPORT REFERENCES",
            "code": "CARRIER CODE",
        },
    )
    assert not _accepts_reference_entry(profile, packet.cover.regions[1])
    assert _accepts_reference_entry(profile, packet.cover.regions[2])
    ambiguous = replace(base, short_role_captions={"other_ref_box": "ORIGIN"})
    assert not _accepts_reference_entry(ambiguous, packet.cover.regions[2])
    result = clerk_fill_r35_packet(
        packet,
        target,
        opts,
        meta,
        document_id="test_facts",
        seed=seed,
        validate=True,
        stationery_profile=profile,
        extra_rider_factory=lambda _packet, _seed: _page(True),
    )
    assert result.conservation.conservation_ok, result.conservation.missing_facts
    cover = result.document_spec.pages[0].text_lines
    assert all("ORIGIN" in ln.text.upper() for ln in cover if ln.region_id == "country")
    assert any("SCAC: ABCD" in ln.text.upper() for ln in cover if ln.region_id == "code")
    assert any("BK200004" in ln.text for ln in cover if ln.region_id == "refs")
    text = " ".join(
        ln.text.upper() for page in result.document_spec.pages for ln in page.text_lines
    )
    assert f"{label}: TEST1456789" in text
    assert not re.search(r"\bB/L NO\.\s*:?\s*TEST1456789", text)
    assert "NO. OF ORIGINAL B/L" not in text
    assert "NUMBER OF ORIGINALS:" in text
    assert any(
        m.fact_path == "numberOfOriginals" and m.overflowed for m in result.conservation.mentions
    )
    assert "FLASH POINT: 39.6 DEG C" in text
    mentions = {m.fact_path for m in result.conservation.mentions}
    for key in ("unit", "value"):
        assert f"goodsItemDetails[0].dangerousGoods[0].flashPoint.temperature.{key}" in mentions


def test_explicit_inner_axes_do_not_migrate_to_pallet_or_disappear() -> None:
    for seed, outer_material, inner in (
        (217, None, {"packageFamily": "BAG", "packageMaterial": "PLASTIC"}),
        (369, "WOOD", {"packageFamily": "BAG", "packageQualifiers": ["MULTI_WALL"]}),
        (2561, None, {"packageFamily": "BAG"}),
    ):
        target, opts, _ = _scenario(seed)
        goods = target["goodsItemDetails"][0]
        outer, actual_inner = goods["numberAndTypeOfPackages"]
        assert actual_inner == inner
        assert outer["packageFamily"] == "PALLET"
        assert outer.get("packageMaterial") == outer_material
        assert opts["alloc_pkg_index"] == 0
        assert (
            sum(p["packageQuantity"] for p in goods["splitGoodsPlacement"])
            == outer["packageQuantity"]
        )


def test_source_product_material_is_distinct_from_package_and_open_noun() -> None:
    target, _, _ = _scenario(426)
    goods = target["goodsItemDetails"][0]
    assert "STEEL FASTENERS" in goods["description"].upper()
    assert goods["numberAndTypeOfPackages"][0]["packageMaterial"] == "CARDBOARD"
    target, _, _ = _scenario(759)
    p = target["goodsItemDetails"][0]["numberAndTypeOfPackages"][0]
    assert p["packageFamily"] == "OTHER_PACKAGE_TYPE"
    assert p["typeOfPackages"] == "PAILS"
    assert _format_pkg_surface(p, random.Random(759))[0].endswith("PAILS")


@pytest.mark.parametrize("seed", [1743953, 1744514, 1745245])
def test_changed_dg_units_also_change_the_demand_profile(seed: int) -> None:
    target, _, _ = _scenario(seed)
    goods = target["goodsItemDetails"][0]
    pkg = goods["numberAndTypeOfPackages"][0]
    assert pkg["packageFamily"] == "INTERMEDIATE_BULK_CONTAINER"
    count = pkg["packageQuantity"]
    assert goods["grossWeight"]["unit"] == "kilogram"
    assert 850 * count <= goods["grossWeight"]["value"] <= 1150 * count
    if "volume" in goods:
        assert count <= goods["volume"]["value"] <= 1.25 * count
    if "splitGoodsPlacement" in goods:
        assert sum(r["packageQuantity"] for r in goods["splitGoodsPlacement"]) == count
    for ctr in target.get("containerInformation", []):
        assert ctr.get("typeCategory") not in {"PRESSURIZED_TANK", "DRY_BULK"}


def test_explicit_solid_dg_does_not_inherit_liquid_package_from_acid_name() -> None:
    target, _, _ = _scenario(980392)
    goods = target["goodsItemDetails"][0]
    description = goods["description"].upper()
    assert "ACID" in description and "SOLID" in description
    assert goods["numberAndTypeOfPackages"][0]["packageFamily"] == "CRATE"
