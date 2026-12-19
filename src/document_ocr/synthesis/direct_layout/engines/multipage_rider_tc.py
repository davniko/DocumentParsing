"""Engine 5: Stage-2b Flow-v5 Multi-Page Riders, Manifests & Duplex T&C (`multipage_rider_tc`).

Re-exports the Stage-2b Flow-faithful continuation renderer cleanly inside the modular
`engines/` package so all 4 Page-0 structural engines share one unified multi-page composer.
"""

from __future__ import annotations

from document_ocr.synthesis.direct_layout.flow_continuation_renderer import (
    ContinuationRenderContext,
    render_continuation_page_html,
)

__all__ = [
    "ContinuationRenderContext",
    "render_continuation_page_html",
]
