"""Direct OCR-region synthetic B/L template generation and validation pilots.

Uses PEP 562 lazy attribute loading so stdlib-only submodules (such as
``post_ocr_align``) remain importable from lightweight OCR environments that do
not install ``regex`` or ``torch``.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "OcrLayoutBlueprint": ("document_ocr.synthesis.direct_layout.blueprint", "OcrLayoutBlueprint"),
    "OcrPageSpec": ("document_ocr.synthesis.direct_layout.blueprint", "OcrPageSpec"),
    "OcrTableColumnSpec": ("document_ocr.synthesis.direct_layout.blueprint", "OcrTableColumnSpec"),
    "OcrZoneSpec": ("document_ocr.synthesis.direct_layout.blueprint", "OcrZoneSpec"),
    "realize_blueprint": ("document_ocr.synthesis.direct_layout.blueprint", "realize_blueprint"),
    "BoilerplateBank": ("document_ocr.synthesis.direct_layout.boilerplate_bank", "BoilerplateBank"),
    "mine_anonymized_boilerplate_bank": (
        "document_ocr.synthesis.direct_layout.boilerplate_bank",
        "mine_anonymized_boilerplate_bank",
    ),
    "THEMES": ("document_ocr.synthesis.direct_layout.html_realizer", "THEMES"),
    "HtmlTheme": ("document_ocr.synthesis.direct_layout.html_realizer", "HtmlTheme"),
    "compile_flow_document_to_html": (
        "document_ocr.synthesis.direct_layout.html_realizer",
        "compile_flow_document_to_html",
    ),
    "load_carrier_phrase_bank": (
        "document_ocr.synthesis.direct_layout.html_realizer",
        "load_carrier_phrase_bank",
    ),
    "select_theme": ("document_ocr.synthesis.direct_layout.html_realizer", "select_theme"),
    "verify_page0_slots_non_overlapping": (
        "document_ocr.synthesis.direct_layout.html_realizer",
        "verify_page0_slots_non_overlapping",
    ),
    "DonorTemplateEntry": ("document_ocr.synthesis.direct_layout.hybrid_pool", "DonorTemplateEntry"),
    "HybridTemplatePool": ("document_ocr.synthesis.direct_layout.hybrid_pool", "HybridTemplatePool"),
    "PaddleOcrBoxNoisePolicy": (
        "document_ocr.synthesis.direct_layout.ocr_noise",
        "PaddleOcrBoxNoisePolicy",
    ),
    "apply_paddle_ocr_box_noise": (
        "document_ocr.synthesis.direct_layout.ocr_noise",
        "apply_paddle_ocr_box_noise",
    ),
    "ParametricBlueprintConfig": (
        "document_ocr.synthesis.direct_layout.parametric_grammar",
        "ParametricBlueprintConfig",
    ),
    "generate_parametric_sample": (
        "document_ocr.synthesis.direct_layout.parametric_grammar",
        "generate_parametric_sample",
    ),
    "PostOcrAlignmentReport": (
        "document_ocr.synthesis.direct_layout.post_ocr_align",
        "PostOcrAlignmentReport",
    ),
    "align_r35_target_to_ocr": (
        "document_ocr.synthesis.direct_layout.post_ocr_align",
        "align_r35_target_to_ocr",
    ),
    "audit_r35_verbatim_and_contradictions": (
        "document_ocr.synthesis.direct_layout.post_ocr_align",
        "audit_r35_verbatim_and_contradictions",
    ),
    "compute_unseen_layout_coverage": (
        "document_ocr.synthesis.direct_layout.pretrain_validation",
        "compute_unseen_layout_coverage",
    ),
    "run_forensic_purity_audit": (
        "document_ocr.synthesis.direct_layout.pretrain_validation",
        "run_forensic_purity_audit",
    ),
    "run_tstr_unseen_transfer_benchmark": (
        "document_ocr.synthesis.direct_layout.pretrain_validation",
        "run_tstr_unseen_transfer_benchmark",
    ),
    "QuadrantGeometry": ("document_ocr.synthesis.direct_layout.quadrant_mix", "QuadrantGeometry"),
    "QuadrantMixConfig": ("document_ocr.synthesis.direct_layout.quadrant_mix", "QuadrantMixConfig"),
    "find_clean_quadrant": ("document_ocr.synthesis.direct_layout.quadrant_mix", "find_clean_quadrant"),
    "generate_quadrant_mix_sample": (
        "document_ocr.synthesis.direct_layout.quadrant_mix",
        "generate_quadrant_mix_sample",
    ),
    "compute_iso6346_check_digit": (
        "document_ocr.synthesis.direct_layout.r35_scenario_sampler",
        "compute_iso6346_check_digit",
    ),
    "sample_r35_document_spec": (
        "document_ocr.synthesis.direct_layout.r35_scenario_sampler",
        "sample_r35_document_spec",
    ),
    "render_descendant_pair_sheet": (
        "document_ocr.synthesis.direct_layout.visualizer",
        "render_descendant_pair_sheet",
    ),
    "render_page_image": ("document_ocr.synthesis.direct_layout.visualizer", "render_page_image"),
    "ZoneMixConfig": ("document_ocr.synthesis.direct_layout.zone_mix", "ZoneMixConfig"),
    "find_clean_seam": ("document_ocr.synthesis.direct_layout.zone_mix", "find_clean_seam"),
    "generate_zone_mix_sample": (
        "document_ocr.synthesis.direct_layout.zone_mix",
        "generate_zone_mix_sample",
    ),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value
