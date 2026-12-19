"""Unit tests for the Flow-Conditioned Offline Jinja2 Template Compiler."""

from __future__ import annotations

import collections
import random

import pytest

from document_ocr.synthesis.direct_layout.engines import (
    DEFAULT_TEMPLATE_POOL_DIR,
    compile_blueprint_to_brief,
    is_coherent_flow_blueprint,
    load_jinja_template_pool,
    render_blueprint_ascii_wireframe,
    score_template_blueprint_affinity,
    select_diverse_flow_blueprints,
    select_jinja_template,
    summarize_flow_blueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    FINE_SLOT_NAMES,
    MACRO_ZONE_NAMES,
    AuxLayoutSlots,
    CargoColumnSubGrid,
    LayoutCondition,
    MacroLayoutBlueprint,
    MacroZoneBox,
    RowSharingHints,
)


def _bx(x1: float, y1: float, x2: float, y2: float, fh: float = 0.011) -> MacroZoneBox:
    return MacroZoneBox(present=True, x1=x1, y1=y1, x2=x2, y2=y2, font_height_norm=fh, line_pitch_norm=fh * 1.35)


def _make_bp(
    bp_id: str,
    *,
    form_style: str = "ruled_grid",
    carrier_tier: str = "major_liner",
    header_x: tuple[float, float] = (0.48, 0.96),
    gutter_x: float = 0.48,
    seam_y: float = 0.41,
    footer_y: float = 0.80,
    route_rows: int = 2,
    da_box: tuple[float, float, float, float] | None = (0.50, 0.22, 0.96, 0.30),
    freight_x: tuple[float, float] = (0.03, 0.50),
    sig_above_freight: bool = False,
    teleport_pod_top: bool = False,
) -> MacroLayoutBlueprint:
    fine = {name: MacroZoneBox(present=False) for name in FINE_SLOT_NAMES}
    r_y1 = seam_y - 0.08
    if route_rows == 1:
        route_slots = {
            "pre_carriage": _bx(0.03, r_y1, 0.17, r_y1 + 0.03),
            "place_of_receipt": _bx(0.18, r_y1, 0.33, r_y1 + 0.03),
            "vessel_voyage": _bx(0.34, r_y1, 0.50, r_y1 + 0.03),
            "port_of_loading": _bx(0.51, r_y1, 0.66, r_y1 + 0.03),
            "port_of_discharge": _bx(0.67, r_y1, 0.81, r_y1 + 0.03),
            "place_of_delivery": _bx(0.82, r_y1, 0.96, r_y1 + 0.03),
        }
    else:
        r_y2 = seam_y - 0.045
        r_y3 = seam_y - 0.02 if route_rows == 3 else r_y2
        route_slots = {
            "pre_carriage": _bx(0.03, r_y1, 0.25, r_y1 + 0.03),
            "place_of_receipt": _bx(0.26, r_y1, 0.48, r_y1 + 0.03),
            "vessel_voyage": _bx(0.03, r_y2, 0.48, r_y2 + 0.03),
            "port_of_loading": _bx(0.50, r_y1 if route_rows == 2 else r_y2, 0.72, (r_y1 if route_rows == 2 else r_y2) + 0.03),
            "port_of_discharge": _bx(0.50, 0.10 if teleport_pod_top else r_y3, 0.72, 0.15 if teleport_pod_top else r_y3 + 0.03),
            "place_of_delivery": _bx(0.73, r_y3, 0.96, r_y3 + 0.03),
        }
    fine.update(
        {
            "header_banner": _bx(header_x[0], 0.02, header_x[1], 0.08, fh=0.016),
            "bl_number": _bx(0.60, 0.085, 0.96, 0.135, fh=0.015),
            "booking_export_ref": _bx(0.50, 0.14, 0.96, 0.18),
            "shipper": _bx(0.03, 0.05, gutter_x - 0.01, 0.14),
            "consignee": _bx(0.03, 0.145, gutter_x - 0.01, 0.23),
            "notify": _bx(0.03, 0.235, gutter_x - 0.01, 0.31),
            **route_slots,
            "cargo_header": _bx(0.03, seam_y, 0.96, seam_y + 0.03),
            "cargo_body": _bx(0.03, seam_y + 0.032, 0.96, footer_y),
            "freight_terms": _bx(freight_x[0], footer_y + (0.08 if sig_above_freight else 0.02), freight_x[1], footer_y + (0.14 if sig_above_freight else 0.12)),
            "place_of_issue": _bx(0.52, footer_y + 0.02, 0.74, footer_y + 0.07),
            "issue_sob_date": _bx(0.75, footer_y + 0.02, 0.96, footer_y + 0.07),
            "signature_stamp": _bx(0.52, footer_y + (0.01 if sig_above_freight else 0.08), 0.96, footer_y + (0.07 if sig_above_freight else 0.15)),
        }
    )
    if da_box is not None:
        fine["delivery_agent"] = _bx(*da_box)

    zones = {name: MacroZoneBox(present=False) for name in MACRO_ZONE_NAMES}
    zones.update(
        {
            "header_banner": fine["header_banner"],
            "bl_number": fine["bl_number"],
            "shipper": fine["shipper"],
            "consignee": fine["consignee"],
            "notify": fine["notify"],
            "delivery_agent": fine["delivery_agent"],
            "route_vessel": _bx(0.03, r_y1, 0.96, seam_y - 0.005),
            "cargo_header": fine["cargo_header"],
            "cargo_body": fine["cargo_body"],
            "footer_issue": _bx(0.03, footer_y + 0.01, 0.96, 0.96),
        }
    )
    return MacroLayoutBlueprint(
        blueprint_id=bp_id,
        source_document_id=bp_id,
        label_source="generated_dit_flow",
        page_aspect_ratio=0.707,
        condition=LayoutCondition(
            page_bucket="1_page",
            form_style=form_style,  # type: ignore[arg-type]
            carrier_tier=carrier_tier,  # type: ignore[arg-type]
            container_bucket="1_ctr",
            negotiability="non_negotiable",
            corridor="uae",
        ),
        zones=zones,
        fine_slots=fine,
        cargo_columns=CargoColumnSubGrid(
            marks_x1=0.03,
            marks_x2=0.26,
            pkgs_x1=0.26,
            pkgs_x2=0.36,
            desc_x1=0.36,
            desc_x2=0.72,
            weight_x1=0.72,
            weight_x2=0.85,
            volume_x1=0.85,
            volume_x2=0.96,
            has_vertical_rules=(form_style == "ruled_grid"),
        ),
        aux_slots=AuxLayoutSlots(
            delivery_agent_placement="right_upper" if da_box is not None else "absent",
            bl_placement="top_right",
            notify_placement="left_stack",
        ),
        row_hints=RowSharingHints(gutter_x=gutter_x, seam_y=seam_y, footer_y=footer_y),
    )


def test_coherence_filter_accepts_clean_and_rejects_teleported_route_slot() -> None:
    good = _make_bp("bp_good")
    ok, reason = is_coherent_flow_blueprint(good)
    assert ok, f"Expected coherent blueprint to pass, got {reason}"

    bad = _make_bp("bp_bad_pod", teleport_pod_top=True)
    ok_bad, reason_bad = is_coherent_flow_blueprint(bad)
    assert not ok_bad
    assert "route_slot_teleported_top" in reason_bad


def test_compile_blueprint_to_brief_preserves_geometry_and_wireframe() -> None:
    bp = _make_bp(
        "bp_full_open",
        form_style="open_text",
        carrier_tier="forwarder_hbl",
        header_x=(0.03, 0.96),
        gutter_x=0.58,
        seam_y=0.45,
        footer_y=0.82,
        route_rows=1,
        da_box=(0.03, 0.83, 0.45, 0.94),
        freight_x=(0.03, 0.96),
        sig_above_freight=False,
    )
    compiled = compile_blueprint_to_brief(bp, template_id="f01_for_full_top_open_r1_foote")
    assert compiled.form_style == "open_text"
    assert compiled.da_zone == "footer_left"
    assert compiled.summary.header_pos == "full_top"
    assert compiled.summary.route_rows == 1
    assert sum(compiled.summary.cargo_col_pcts) == 100
    assert "58/42%" in compiled.brief
    assert "FULL-WIDTH TOP LETTERHEAD BAR" in compiled.brief
    assert "FULL-WIDTH STACKED FREIGHT TABLE BAND" in compiled.brief
    assert "SH" in compiled.ascii_wireframe and "CB" in compiled.ascii_wireframe

    wf = render_blueprint_ascii_wireframe(bp)
    assert len(wf.splitlines()) == 16


def test_select_diverse_flow_blueprints_balances_styles_and_booking_modes() -> None:
    pool = []
    styles = ("ruled_grid", "semi_ruled", "open_text")
    tiers = ("major_liner", "regional_liner", "forwarder_hbl")
    hdrs = ((0.03, 0.96), (0.03, 0.46), (0.48, 0.96))
    for i in range(60):
        st = styles[i % 3]
        tier = tiers[(i // 3) % 3]
        hx = hdrs[(i // 9) % 3]
        gx = 0.40 + 0.04 * (i % 6)
        pool.append(
            _make_bp(
                f"bp_{i:02d}",
                form_style=st,
                carrier_tier=tier,
                header_x=hx,
                gutter_x=gx,
                route_rows=1 + (i % 3),
                sig_above_freight=(i % 7 == 0),
                freight_x=(0.03, 0.95) if (i % 4 == 0) else (0.03, 0.48),
            )
        )
    # Include 3 incoherent blueprints that must be skipped silently by filter
    pool.append(_make_bp("bp_bad1", teleport_pod_top=True))
    pool.append(_make_bp("bp_bad2", teleport_pod_top=True))

    selected = select_diverse_flow_blueprints(pool, target_count=18)
    assert len(selected) == 18
    st_counts = collections.Counter(sm.form_style for _bp, sm in selected)
    assert st_counts["open_text"] >= 3
    assert st_counts["semi_ruled"] >= 5
    assert st_counts["ruled_grid"] >= 6
    bkg_modes = {sm.booking_order_mode for _bp, sm in selected}
    assert {"dynamic_flag", "booking_left", "bl_left", "booking_above"} <= bkg_modes


def test_blueprint_affinity_keeps_validated_pool_balanced_without_collapse() -> None:
    pool = load_jinja_template_pool(DEFAULT_TEMPLATE_POOL_DIR)
    assert len(pool) >= 20
    bps = [
        _make_bp(f"sel_{i}", form_style=("ruled_grid", "semi_ruled", "open_text")[i % 3], gutter_x=0.42 + 0.04 * (i % 5))
        for i in range(15)
    ]
    # Affinity multiplier must always stay cleanly bounded
    sm0 = summarize_flow_blueprint(bps[0])
    fake_meta = {"form_style": "ruled_grid", "flow_summary": sm0.to_meta_dict()}
    aff_same = score_template_blueprint_affinity(bps[0], fake_meta, bp_summary=sm0)
    aff_diff = score_template_blueprint_affinity(bps[2], fake_meta)
    assert 0.70 <= aff_diff < aff_same <= 2.00

    # Drawing 20x pool size samples must cover 100% of templates in the validated pool with healthy spread
    n_draws = max(1500, len(pool) * 20)
    rng = random.Random(2026)
    counts: collections.Counter[str] = collections.Counter()
    for k in range(n_draws):
        bp_k = bps[k % len(bps)]
        chosen = select_jinja_template(
            form_style=bp_k.condition.form_style,
            rng=rng,
            pool_dir=DEFAULT_TEMPLATE_POOL_DIR,
            page0=bp_k,
        )
        counts[chosen.template_id] += 1
    assert len(counts) == len(pool), f"Expected all {len(pool)} templates sampled, got {len(counts)}"
    assert min(counts.values()) >= 5
