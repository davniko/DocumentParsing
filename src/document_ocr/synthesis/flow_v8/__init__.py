"""Flow V8 (Guillotine-R38): Factorized Recursive-Guillotine Bill of Lading layout synthesis.

Uses PEP 562 lazy attribute loading (matching ``direct_layout/__init__.py``) so pure-stdlib
submodules such as ``evidence_gate`` remain importable inside lightweight PaddleOCR processes
without pulling in ``torch`` or ``regex``.

Public Stage 0-3 building blocks:
- `schema`: Immutable typed data contracts, provenance masks, and renderer plans.
- `tree_codec`: Lossless same-axis canonicalization, mathematically reversible centered log-ratio
  codecs, cross-band vertical spine alignment, and unbounded-traversal Guillotine decoding.
- `table_codec`: Mathematically reversible table column-width codecs (separating first-column
  text inset from interior cuts) plus interval hinge and censored-count likelihood primitives.
- `compiler`: Read-only exact-address `(source_sha256, source_page_index)` multi-page compiler.
- `renderer`: Calibrated blank+writer Vector PDF renderer with single-padding capacity, zero
  silent atomic-ID slicing, unified `TableColumnPlan`, and coherent `CarrierIdentity`.
- `evaluate`: Group-stratified paired 18-D AUC, Directed Contact F1, paired CRN control toggles,
  and local PP-OCRv6 digital + simulated-photocopy survival benchmarking.
- `packets`: Coherent multi-page packet assembly sharing identity, form style, and paper ratio.
- `clerk`: Overflow-aware R35 Clerk writer with strict fact-to-mention conservation traces.
- `evidence_gate`: Pure-stdlib post-OCR Gate-0 semantic & physical evidence auditor.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ClerkedPacketBundle": ("document_ocr.synthesis.flow_v8.clerk", "ClerkedPacketBundle"),
    "FactConservationReport": ("document_ocr.synthesis.flow_v8.clerk", "FactConservationReport"),
    "FactMention": ("document_ocr.synthesis.flow_v8.clerk", "FactMention"),
    "clerk_fill_r35_packet": ("document_ocr.synthesis.flow_v8.clerk", "clerk_fill_r35_packet"),
    "audit_r35_post_ocr_evidence": (
        "document_ocr.synthesis.flow_v8.evidence_gate",
        "audit_r35_post_ocr_evidence",
    ),
    "FlowV8PacketGenerator": ("document_ocr.synthesis.flow_v8.packets", "FlowV8PacketGenerator"),
    "MultiPagePacketBlueprint": (
        "document_ocr.synthesis.flow_v8.packets",
        "MultiPagePacketBlueprint",
    ),
    "PacketRequest": ("document_ocr.synthesis.flow_v8.packets", "PacketRequest"),
    "build_packet_request_from_r35": (
        "document_ocr.synthesis.flow_v8.packets",
        "build_packet_request_from_r35",
    ),
    "carrier_identity_from_r35_scenario": (
        "document_ocr.synthesis.flow_v8.packets",
        "carrier_identity_from_r35_scenario",
    ),
    "FLOW_V8_PROTOCOL": ("document_ocr.synthesis.flow_v8.schema", "FLOW_V8_PROTOCOL"),
    "OVERLAY_ELIGIBLE_ROLES": ("document_ocr.synthesis.flow_v8.schema", "OVERLAY_ELIGIBLE_ROLES"),
    "CarrierIdentity": ("document_ocr.synthesis.flow_v8.schema", "CarrierIdentity"),
    "CompiledPageRecord": ("document_ocr.synthesis.flow_v8.schema", "CompiledPageRecord"),
    "GuillotineNode": ("document_ocr.synthesis.flow_v8.schema", "GuillotineNode"),
    "OverlayItem": ("document_ocr.synthesis.flow_v8.schema", "OverlayItem"),
    "RegionEvidence": ("document_ocr.synthesis.flow_v8.schema", "RegionEvidence"),
    "TableColumnPlan": ("document_ocr.synthesis.flow_v8.schema", "TableColumnPlan"),
    "TableColumnSpec": ("document_ocr.synthesis.flow_v8.schema", "TableColumnSpec"),
    "TableGapInterval": ("document_ocr.synthesis.flow_v8.schema", "TableGapInterval"),
    "TableTrackEvidence": ("document_ocr.synthesis.flow_v8.schema", "TableTrackEvidence"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    mod = importlib.import_module(module_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
