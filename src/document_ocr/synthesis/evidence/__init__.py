"""R35 evidence decisions. Model-visible spans use page-local Paddle region indices."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from document_ocr.spatial_inputs.paddle import RegionSpan

Verdict = Literal["supported", "contradicted", "unresolved"]


@dataclass(frozen=True)
class Finding:
    """A comparison with an independently recovered value, relation or absence."""

    path: str
    verdict: Verdict
    reason: str
    spans: tuple[RegionSpan, ...] = ()

    def __post_init__(self) -> None:
        if not self.path.strip() or not self.reason.strip():
            raise ValueError("An evidence decision requires a target path and reason")
        if self.verdict not in ("supported", "contradicted", "unresolved"):
            raise ValueError("Unknown evidence verdict")
        if not isinstance(self.spans, tuple) or not all(
            isinstance(span, RegionSpan) for span in self.spans
        ):
            raise TypeError("Evidence must be an ordered tuple of RegionSpan objects")


def single_item_link_error(target: Mapping[str, Any]) -> str | None:
    """Check R35 single-item link completeness independently of printed row counts.

    Multiple goods items can cover different equipment. Parent existence and unique
    equipment IDs are also checked separately by the target schema.
    """
    goods: list[dict[str, Any]] = target.get("goodsItemDetails") or []
    if len(goods) != 1:
        return None
    ids = {c["equipmentIdentifier"] for c in target.get("containerInformation") or ()}
    links = [r["equipmentIdentifier"] for r in goods[0].get("splitGoodsPlacement") or ()]
    linked = set(links)
    if linked - ids:
        return "unknown_parent"
    if len(links) != len(linked):
        return "duplicate_link"
    if ids - linked:
        return "missing_link"
    return None
