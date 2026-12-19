"""Modular 5-Engine Flow-v5 Document Realization Package (`engines/`).

Decouples physical document rendering into 5 genuinely distinct structural paradigms sharing
one verified semantic content bundle (`Page0ContentBundle`):
  1. `flow_boxed_liner`        — Continuous Flow-v5 absolute-slot UNLK liner forms
  2. `flowing_html_table`      — Native flowing HTML `<table>` / CSS Grid ERP liner exports
  3. `preprinted_form_overlay` — Two-layer pre-printed form + drifted monospace ERP overlay
  4. `open_boutique_bulk`      — Borderless / hairline forwarder, NVOCC & bulk charter layouts
  5. `multipage_rider_tc`      — Stage-2b Flow-v5 multi-page container riders & duplex T&C sheets
"""

from __future__ import annotations

import random

from pathlib import Path

from document_ocr.synthesis.direct_layout.engines.bundle import (
    BUILTIN_STRUCTURAL_ENGINE_NAMES,
    STRUCTURAL_ENGINE_NAMES,
    Page0ContentBundle,
    StructuralEngineName,
    select_structural_engine,
)
from document_ocr.synthesis.direct_layout.engines.flow_template_compiler import (
    FlowBlueprintSummary,
    FlowCompiledBrief,
    compile_blueprint_to_brief,
    is_coherent_flow_blueprint,
    render_blueprint_ascii_wireframe,
    score_template_blueprint_affinity,
    select_diverse_flow_blueprints,
    summarize_flow_blueprint,
)
from document_ocr.synthesis.direct_layout.engines.flowing_html_table import (
    render_flowing_html_table_page0,
)
from document_ocr.synthesis.direct_layout.engines.jinja_template_engine import (
    DEFAULT_TEMPLATE_POOL_DIR,
    JinjaTemplateEntry,
    clear_jinja_template_pool_cache,
    load_jinja_template_pool,
    render_jinja_pool_page0,
    render_jinja_template_source,
    select_jinja_template,
)
from document_ocr.synthesis.direct_layout.engines.multipage_rider_tc import (
    ContinuationRenderContext,
    render_continuation_page_html,
)
from document_ocr.synthesis.direct_layout.engines.open_boutique_bulk import (
    render_open_boutique_page0,
)
from document_ocr.synthesis.direct_layout.engines.physical_effects import (
    PhysicalSheetFrame,
    build_diagonal_watermark_html,
    build_scanner_artifact_strip_html,
    build_tiled_diagonal_watermark_html,
    sample_physical_sheet_frame,
)
from document_ocr.synthesis.direct_layout.engines.preprinted_form_overlay import (
    render_preprinted_overlay_page0,
)


def render_structural_page0(
    engine: StructuralEngineName,
    bundle: Page0ContentBundle,
    rng: random.Random,
    *,
    jinja_template_id: str = "",
    jinja_pool_dir: Path | None = None,
) -> tuple[str, str, str]:
    """Dispatch Page-0 rendering to the chosen decoupled structural engine.

    Returns `(page0_div_html, engine_scoped_css, template_id)` (empty `template_id` for built-ins).
    Raises loudly for `flow_boxed_liner` (handled directly by Flow slot layout) or unknown engines.
    """
    if engine == "flowing_html_table":
        html_out, css = render_flowing_html_table_page0(bundle, rng)
        return html_out, css, ""
    if engine == "preprinted_form_overlay":
        html_out, css = render_preprinted_overlay_page0(bundle, rng)
        return html_out, css, ""
    if engine == "open_boutique_bulk":
        html_out, css = render_open_boutique_page0(bundle, rng)
        return html_out, css, ""
    if engine == "jinja_pool":
        return render_jinja_pool_page0(
            bundle,
            rng,
            explicit_template_id=jinja_template_id,
            pool_dir=jinja_pool_dir,
        )
    raise ValueError(f"Unsupported alternative Page-0 structural engine: {engine!r}")


__all__ = [
    "BUILTIN_STRUCTURAL_ENGINE_NAMES",
    "ContinuationRenderContext",
    "DEFAULT_TEMPLATE_POOL_DIR",
    "FlowBlueprintSummary",
    "FlowCompiledBrief",
    "JinjaTemplateEntry",
    "Page0ContentBundle",
    "PhysicalSheetFrame",
    "STRUCTURAL_ENGINE_NAMES",
    "StructuralEngineName",
    "build_diagonal_watermark_html",
    "build_scanner_artifact_strip_html",
    "build_tiled_diagonal_watermark_html",
    "clear_jinja_template_pool_cache",
    "compile_blueprint_to_brief",
    "is_coherent_flow_blueprint",
    "load_jinja_template_pool",
    "render_blueprint_ascii_wireframe",
    "render_continuation_page_html",
    "render_flowing_html_table_page0",
    "render_jinja_pool_page0",
    "render_jinja_template_source",
    "render_open_boutique_page0",
    "render_preprinted_overlay_page0",
    "render_structural_page0",
    "sample_physical_sheet_frame",
    "score_template_blueprint_affinity",
    "select_diverse_flow_blueprints",
    "select_jinja_template",
    "select_structural_engine",
    "summarize_flow_blueprint",
]
