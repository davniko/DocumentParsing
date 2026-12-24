"""Flow v6: Demand-Conditioned Hierarchical Structural Layout & Document Flow.

Replaces fixed 21-slot macro boxes + corridor conditioning with:
  - Stage 6A: Demand-conditioned presentation & pagination planner (zero `corridor`).
  - Stage 6B: Variable-element masked AdaLN-Zero DiT Flow (`FlowV6DiT`) supporting
    fresh sampling, masked inpainting, and inversion-free FlowEdit on one checkpoint.
  - Stage 6C: Thin obedient HTML/CSS renderer + forward DOM-to-OCR supervision.
"""

from __future__ import annotations

from document_ocr.synthesis.flow_v6.schema import (
    BORDER_STYLES,
    CARRIER_TIERS,
    COLUMN_ROLES,
    DEMAND_DIM,
    DOCUMENT_TYPES,
    ELEMENT_CONT_DIM,
    FORM_STYLES,
    GLOBAL_FRAME_DIM,
    MAX_ELEMENTS_PER_PAGE,
    MAX_ROW_BANDS,
    MAX_TRACK_GROUPS,
    NEGOTIABILITY_VALUES,
    NODE_TYPES,
    PAGE_FUNCTION_NAMES,
    STYLE_CONTEXT_DIM,
    FlowV6DocumentRecord,
    FlowV6Element,
    FlowV6PageRecord,
    PageGlobalFrame,
    StyleContext,
)

__all__ = [
    "BORDER_STYLES",
    "CARRIER_TIERS",
    "COLUMN_ROLES",
    "DEMAND_DIM",
    "DOCUMENT_TYPES",
    "ELEMENT_CONT_DIM",
    "FORM_STYLES",
    "GLOBAL_FRAME_DIM",
    "MAX_ELEMENTS_PER_PAGE",
    "MAX_ROW_BANDS",
    "MAX_TRACK_GROUPS",
    "NEGOTIABILITY_VALUES",
    "NODE_TYPES",
    "PAGE_FUNCTION_NAMES",
    "STYLE_CONTEXT_DIM",
    "FlowV6DocumentRecord",
    "FlowV6Element",
    "FlowV6PageRecord",
    "PageGlobalFrame",
    "StyleContext",
]
