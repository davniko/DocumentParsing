"""Track 3: Learned Conditional Macro-Layout Generator & Micro-Zone Realizer.

Submodules:
  - `schema`: Typed `MacroLayoutBlueprint` (10 semantic macro zones + per-zone typography +
    5-column cargo sub-grid + placement/logo/stamp slots + conditioning + baseline hints) and
    deterministic zero-overlap projection.
  - `extractor`: Pure-NumPy/PIL visual ruled-line form-cell detector, optional PaddleX
    `PP-DocLayout` box importer, and gold/silver macro-layout extractor.
  - `model`: PyTorch Conditional Macro-Layout CVAE (imported explicitly when PyTorch is needed so
    CPU-only synthesis and schema tests remain zero-torch).
  - `flow_model`: PyTorch Optimal-Transport Conditional Flow Matching (`MacroLayoutFlow`, imported
    explicitly when PyTorch is needed).
  - `realizer`: Dual-Topology (`quadrant_split` + `unified_upper`) real-OCR block realizer
    enforcing Gate-0 grounding and Gate-B forensic purity.
  - `continuation_schema`: Stage 2 14-slot `ContinuationPageBlueprint`, `PageSequencePrior`,
    and deterministic zero-overlap continuation projection.
  - `continuation_extractor`: 14-slot visual-cell-aware continuation-page extractor & 8-archetype
    classifier (`p2..p5`).
  - `continuation_flow`: PyTorch Stage 2b `ContinuationPageDiTFlow` and end-to-end Two-Stage
    multi-page sampler (imported explicitly when PyTorch is needed).
  - `continuation_realizer`: Compositional multi-page realizer combining Donor C continuations
    and verified zero-GT distractor pages (`legal_terms`, `freight_schedule`, `sparse_overflow`).
"""

from __future__ import annotations

from document_ocr.synthesis.direct_layout.macro_layout.continuation_extractor import (
    classify_continuation_archetype,
    extract_continuation_blueprint,
    extract_dataset_continuation_blueprints,
    extract_document_continuation_blueprints,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_realizer import (
    ContinuationDistractorPool,
    ZeroGtDistractorPage,
    realize_multipage_batch,
    realize_multipage_blueprint,
    warp_continuation_page_to_blueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    CONT_CONDITION_DIM,
    CONT_DIT_FLOW_DIM,
    CONT_GLOBAL_DIM,
    CONT_SLOT_NAMES,
    CONT_SLOT_TOKEN_DIM,
    DISTRACTOR_ARCHETYPES,
    NUM_CONT_SLOTS,
    RIDER_ARCHETYPE_CHOICES,
    ContinuationPageBlueprint,
    ContinuationPageCondition,
    Page0StyleSummary,
    PageSequencePrior,
    PrevPageSummary,
    RiderArchetype,
    compute_cont_slot_overlap_area,
    project_continuation_blueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.extractor import (
    PaddleXLayoutBox,
    VisualFormStructure,
    build_doc_to_raster_id_map,
    detect_ruled_form_cells,
    extract_dataset_blueprints,
    extract_macro_blueprint,
    load_paddlex_layout_boxes,
    load_ppocr_records_by_ids,
)
from document_ocr.synthesis.direct_layout.macro_layout.realizer import (
    RealizationConfig,
    realize_blueprint_batch,
    realize_macro_blueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    CONDITION_DIM,
    DIT_FLOW_DIM,
    FINE_SLOT_NAMES,
    FINE_SLOT_TOKEN_DIM,
    FLOW_VECTOR_DIM,
    GLOBAL_TOKEN_DIM,
    LAYOUT_VECTOR_DIM,
    MACRO_ZONE_NAMES,
    NUM_FINE_SLOTS,
    AuxLayoutSlots,
    CargoColumnSubGrid,
    LayoutCondition,
    MacroLayoutBlueprint,
    MacroZoneBox,
    RowSharingHints,
    UpperTopology,
    blueprint_summary_dict,
    compute_fine_slot_overlap_area,
    compute_zone_overlap_area,
    derive_coarse_zones_from_fine_slots,
    project_blueprint,
    project_fine_slots,
)

__all__ = [
    "CONDITION_DIM",
    "CONT_CONDITION_DIM",
    "CONT_DIT_FLOW_DIM",
    "CONT_GLOBAL_DIM",
    "CONT_SLOT_NAMES",
    "CONT_SLOT_TOKEN_DIM",
    "DISTRACTOR_ARCHETYPES",
    "DIT_FLOW_DIM",
    "FINE_SLOT_NAMES",
    "FINE_SLOT_TOKEN_DIM",
    "FLOW_VECTOR_DIM",
    "GLOBAL_TOKEN_DIM",
    "LAYOUT_VECTOR_DIM",
    "MACRO_ZONE_NAMES",
    "NUM_CONT_SLOTS",
    "NUM_FINE_SLOTS",
    "RIDER_ARCHETYPE_CHOICES",
    "AuxLayoutSlots",
    "CargoColumnSubGrid",
    "ContinuationDistractorPool",
    "ContinuationPageBlueprint",
    "ContinuationPageCondition",
    "LayoutCondition",
    "MacroLayoutBlueprint",
    "MacroZoneBox",
    "PaddleXLayoutBox",
    "Page0StyleSummary",
    "PageSequencePrior",
    "PrevPageSummary",
    "RealizationConfig",
    "RiderArchetype",
    "RowSharingHints",
    "UpperTopology",
    "VisualFormStructure",
    "ZeroGtDistractorPage",
    "blueprint_summary_dict",
    "build_doc_to_raster_id_map",
    "classify_continuation_archetype",
    "compute_cont_slot_overlap_area",
    "compute_fine_slot_overlap_area",
    "compute_zone_overlap_area",
    "derive_coarse_zones_from_fine_slots",
    "detect_ruled_form_cells",
    "extract_continuation_blueprint",
    "extract_dataset_blueprints",
    "extract_dataset_continuation_blueprints",
    "extract_document_continuation_blueprints",
    "extract_macro_blueprint",
    "load_paddlex_layout_boxes",
    "load_ppocr_records_by_ids",
    "project_blueprint",
    "project_continuation_blueprint",
    "project_fine_slots",
    "realize_blueprint_batch",
    "realize_macro_blueprint",
    "realize_multipage_batch",
    "realize_multipage_blueprint",
    "warp_continuation_page_to_blueprint",
]
