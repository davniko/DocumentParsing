"""Direct OCR-region synthetic B/L template generation and validation pilots."""

from __future__ import annotations

from document_ocr.synthesis.direct_layout.blueprint import (
    OcrLayoutBlueprint,
    OcrPageSpec,
    OcrTableColumnSpec,
    OcrZoneSpec,
    realize_blueprint,
)
from document_ocr.synthesis.direct_layout.boilerplate_bank import (
    BoilerplateBank,
    mine_anonymized_boilerplate_bank,
)
from document_ocr.synthesis.direct_layout.hybrid_pool import (
    DonorTemplateEntry,
    HybridTemplatePool,
)
from document_ocr.synthesis.direct_layout.ocr_noise import (
    PaddleOcrBoxNoisePolicy,
    apply_paddle_ocr_box_noise,
)
from document_ocr.synthesis.direct_layout.parametric_grammar import (
    ParametricBlueprintConfig,
    generate_parametric_sample,
)
from document_ocr.synthesis.direct_layout.pretrain_validation import (
    compute_unseen_layout_coverage,
    run_forensic_purity_audit,
    run_tstr_unseen_transfer_benchmark,
)
from document_ocr.synthesis.direct_layout.quadrant_mix import (
    QuadrantGeometry,
    QuadrantMixConfig,
    find_clean_quadrant,
    generate_quadrant_mix_sample,
)
from document_ocr.synthesis.direct_layout.visualizer import (
    render_descendant_pair_sheet,
    render_page_image,
)
from document_ocr.synthesis.direct_layout.zone_mix import (
    ZoneMixConfig,
    find_clean_seam,
    generate_zone_mix_sample,
)

__all__ = [
    "BoilerplateBank",
    "DonorTemplateEntry",
    "HybridTemplatePool",
    "OcrLayoutBlueprint",
    "OcrPageSpec",
    "OcrTableColumnSpec",
    "OcrZoneSpec",
    "PaddleOcrBoxNoisePolicy",
    "ParametricBlueprintConfig",
    "QuadrantGeometry",
    "QuadrantMixConfig",
    "ZoneMixConfig",
    "apply_paddle_ocr_box_noise",
    "compute_unseen_layout_coverage",
    "find_clean_quadrant",
    "find_clean_seam",
    "generate_parametric_sample",
    "generate_quadrant_mix_sample",
    "generate_zone_mix_sample",
    "mine_anonymized_boilerplate_bank",
    "realize_blueprint",
    "render_descendant_pair_sheet",
    "render_page_image",
    "run_forensic_purity_audit",
    "run_tstr_unseen_transfer_benchmark",
]
