"""Measured cover typography, edition identity and physical placement."""

from __future__ import annotations

from dataclasses import replace

import pytest

from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec
from document_ocr.synthesis.flow_v8.clerk import clerk_fill_r35_packet
from document_ocr.synthesis.flow_v8.packets import (
    MultiPagePacketBlueprint,
    carrier_identity_from_r35_scenario,
)
from document_ocr.synthesis.flow_v8.printed_type import (
    PRINT_PROTOCOL,
    cover_print_for_edition,
)
from document_ocr.synthesis.flow_v8.renderer import (
    RenderPageBlueprint,
    RenderRegionSpec,
    build_unified_table_column_plan,
)
from document_ocr.synthesis.flow_v8.stationery import sample_default_stationery_profile
from document_ocr.synthesis.vector_pdf.schema import _position_text_line


def test_binding_is_stable_and_rejects_bad_inputs():
    with pytest.raises(ValueError, match="profile_id"):
        cover_print_for_edition(" ", "title")
    with pytest.raises(ValueError, match="casing"):
        cover_print_for_edition("x", "unknown")
    bound = {cover_print_for_edition(str(i), "upper") for i in range(512)}
    assert len(bound) == 5
    assert {p.size_pt for p in bound} == {5, 6, 6.95, 7, 8.01}
    assert {cover_print_for_edition(str(i), "title") for i in range(4096)} == {
        cover_print_for_edition(str(i), "sentence") for i in range(4096)
    }


@pytest.fixture(scope="module")
def edition():
    seed = 930025
    _, scenario, metadata = sample_r35_document_spec(seed=seed)
    target = {**scenario["target"], "documentType": "BILL_OF_LADING"}
    options = scenario["render_options"]
    carrier = carrier_identity_from_r35_scenario(target, options, metadata, seed=seed)
    regions = tuple(
        RenderRegionSpec(role, role, kind, box, (True,) * 4)
        for role, kind, box in [
            ("port_loading", "text_cell", (0.04, 0.04, 0.50, 0.13)),
            ("port_discharge", "text_cell", (0.50, 0.04, 0.96, 0.13)),
            ("place_delivery", "text_cell", (0.04, 0.13, 0.96, 0.20)),
            ("cargo_header", "table_header", (0.04, 0.20, 0.96, 0.26)),
            ("cargo_canvas", "table_body", (0.04, 0.26, 0.96, 0.97)),
        ]
    )
    cover = RenderPageBlueprint(
        page_id="cover",
        page_role="cover_bl",
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=0.707,
        frame=(0.04, 0.04, 0.96, 0.97),
        regions=regions,
        overlays=(),
        freight_plan=None,
        cargo_plan=build_unified_table_column_plan("cargo", 0.04, 0.96, [0.22, 0.34, 0.74, 0.87]),
    )
    packet = MultiPagePacketBlueprint(
        packet_id="test",
        carrier=carrier,
        form_style=cover.form_style,
        has_freight_grid=False,
        aspect_ratio=cover.aspect_ratio,
        topology_mode="mode_a_lm",
        cover=cover,
    )
    base = sample_default_stationery_profile(
        seed, carrier=carrier, form_style=cover.form_style, is_sea_waybill=False
    )
    profile = replace(
        base,
        role_captions={
            **base.role_captions,
            "port_loading": "PORT OF LOADING",
            "port_discharge": "PORT OF DISCHARGE",
            "place_delivery": "PLACE OF DELIVERY",
        },
        caption_casing="upper",
    )
    return (
        packet,
        profile,
        dict(
            target=target,
            render_options=options,
            render_meta=metadata,
            document_id="test",
            seed=seed,
        ),
    )


def test_protocol_requires_an_explicit_profile(edition):
    packet, profile, args = edition
    with pytest.raises(ValueError, match="explicit"):
        clerk_fill_r35_packet(packet, **args, measured_print=True)
    ref = clerk_fill_r35_packet(packet, **args, stationery_profile=profile)
    assert "measured_print" not in ref.clerk_meta


@pytest.mark.parametrize("scale", [5, 6, 6.95, 7, 8.01])
def test_actual_rendered_caption_registration_and_type(edition, scale):
    packet, profile, args = edition
    key = next(
        str(i) for i in range(512) if cover_print_for_edition(str(i), "upper").size_pt == scale
    )
    style = cover_print_for_edition(key, "upper")
    bundle = clerk_fill_r35_packet(
        packet, **args, stationery_profile=replace(profile, profile_id=key), measured_print=True
    )
    assert bundle.conservation.conservation_ok
    report = bundle.clerk_meta["measured_print"]
    assert report["protocol"] == PRINT_PROTOCOL
    assert report["size_pt"] == scale
    page = bundle.blank_document_spec.pages[0]
    w, h = page.page_width_pt, page.page_height_pt
    for cell in packet.cover.regions[:3]:
        row = report["cover_captions"][cell.region_id]
        assert row["scope"] == "above"
        (line,) = [item for item in page.text_lines if item.region_id == cell.region_id]
        assert line.font_size_pt == row["font_pt"] == scale
        assert line in bundle.document_spec.pages[0].text_lines
        _, _, x, _, width, *_ = _position_text_line(line, line.text, w, h)
        if cell.role in style.centered:
            assert row["align"] == "center"
            assert x + width / 2 == pytest.approx((cell.box[0] + cell.box[2]) * w / 2, abs=0.01)
        else:
            assert row["align"] == "left"
            assert x == pytest.approx(cell.box[0] * w + style.left_pt, abs=0.01)


def test_explicit_inline_and_narrow_reference_fitting(edition):
    packet, profile, args = edition
    key = next(str(i) for i in range(512) if cover_print_for_edition(str(i), "upper").size_pt == 7)
    left, right, delivery, *other = packet.cover.regions
    regions = (
        replace(left, caption_placement="beside"),
        right,
        replace(delivery, box=(0.04, 0.13, 0.87, 0.20)),
        RenderRegionSpec(
            "ref", "other_ref_box", "text_cell", (0.87, 0.13, 0.94, 0.16), (True,) * 4
        ),
        *other,
    )
    edition_profile = replace(
        profile,
        profile_id=key,
        region_captions_by_id={"ref": "REFERENCE NO."},
    )
    kwargs = dict(
        packet=replace(packet, cover=replace(packet.cover, regions=regions)),
        **args,
        stationery_profile=edition_profile,
        measured_print=True,
    )
    b = clerk_fill_r35_packet(**kwargs)
    rows = b.clerk_meta["measured_print"]["cover_captions"]
    assert rows[left.region_id]["scope"] == "inline"
    assert rows[left.region_id]["align"] == "left"
    assert rows[right.region_id]["align"] == "center"
    assert 4.6 <= rows["ref"]["font_pt"] < 7
    assert b.blank_document_spec == clerk_fill_r35_packet(**kwargs).blank_document_spec
