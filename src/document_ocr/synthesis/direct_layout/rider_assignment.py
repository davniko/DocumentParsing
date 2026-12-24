"""Reconcile proposed rider functions with the actual equipment before printing.

Indexes here are zero-based in the input continuation list. The public manifest
records original page numbers (cover = 0), even after retirement and reordering.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection

    from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
        RiderArchetype,
    )

_MANIFEST = frozenset({"tabular_ctr_cargo", "container_list"})
_NARRATIVE = frozenset({"goods_desc_cont", "mixed_continuation", "party_cargo_cont"})
_EQUIPMENT = _MANIFEST | _NARRATIVE
_OTHER = frozenset({"legal_terms", "freight_schedule", "sparse_overflow"})


@dataclass(frozen=True, slots=True)
class RiderPlan:
    roles: tuple[RiderArchetype, ...]
    equipment_count: int
    keep_on_cover: bool
    repeat_cover: bool
    retained: tuple[int, ...]
    retired: tuple[tuple[int, str], ...]

    @classmethod
    def resolve(
        cls,
        roles: tuple[RiderArchetype, ...],
        equipment_count: int,
        *,
        keep_3_5_on_cover: bool,
        repeat_cover: bool,
    ) -> RiderPlan:
        """Retire only manifests for which no distinct row can be assigned.

        A narrative can carry descriptions, marks or remarks without equipment.
        No repeated rows are introduced to satisfy a proposed page count.
        """
        if equipment_count < 0:
            raise ValueError("Negative equipment count")
        keep = keep_3_5_on_cover and 3 <= equipment_count <= 5
        available = 0 if keep and not repeat_cover else equipment_count
        retained = []
        retired = []
        for i, role in enumerate(roles):
            if role not in _EQUIPMENT and role not in _OTHER:
                raise ValueError(f"Unknown continuation role {role!r}")
            if role in _MANIFEST:
                if not available:
                    if not equipment_count:
                        reason = "no_equipment"
                    elif keep and not repeat_cover:
                        reason = "reserved_on_cover"
                    else:
                        reason = "insufficient_equipment"
                    retired.append((i, reason))
                    continue
                available -= 1
            retained.append(i)
        return cls(roles, equipment_count, keep, repeat_cover, tuple(retained), tuple(retired))

    @property
    def accepts_spill(self) -> bool:
        # A freight schedule can print a separate spill block after its table.
        # Legal terms have no such region and would be replaced by a cargo page.
        return any(self.roles[i] != "legal_terms" for i in self.retained)

    def spill_page(self, print_order: list[int], occupied: Collection[int]) -> int | None:
        """Return the single destination of the complete spill block, in print order.

        An available narrative should carry actual pending text before loading a
        manifest with it. Keep captions, multi-line identifiers and values together.
        """
        for j, i in enumerate(print_order):
            if i not in occupied and self.roles[i] in _NARRATIVE:
                return j
        return next((j for j, i in enumerate(print_order) if self.roles[i] != "legal_terms"), None)

    def _cover_proposal(self, rng: random.Random, has_equipment_page: bool) -> int:
        # Keep the existing cover draw at the same point in the document RNG.
        # Only the deterministic placement step below enforces manifest demand.
        count = self.equipment_count
        if not self.retained or not count or self.keep_on_cover:
            return count
        if has_equipment_page and rng.random() < (0.48 if count >= 2 else 0.26):
            return 0
        if count == 1:
            return 1
        if count == 2:
            return 1 if has_equipment_page and rng.random() < 0.40 else 2
        return rng.randint(1, min(3, count - 1))

    def assign(self, rng: random.Random) -> tuple[int, int, dict[int, slice]]:
        """Return proposed and realized cover counts and the ordered rider slices.

        Slices partition the remaining equipment exactly once. An explicitly
        requested cover repeat instead starts the partition at the first row.
        """
        pages = [i for i in self.retained if self.roles[i] in _EQUIPMENT]
        proposed = self._cover_proposal(rng, bool(pages))
        count = self.equipment_count
        if not pages or not count:
            return proposed, count, {}
        required = sum(self.roles[i] in _MANIFEST for i in pages)
        cover = proposed if self.repeat_cover else min(proposed, count - required)
        # Keep the usual consecutive chunks. Reserve a row for each remaining
        # dedicated page, even if an earlier narrative could take the full chunk.
        chunk = (count - cover + len(pages) - 1) // len(pages)
        start = 0 if self.repeat_cover else cover
        assignments = {}
        for pos, index in enumerate(pages):
            dedicated = self.roles[index] in _MANIFEST
            required -= int(dedicated)
            desired = chunk + (cover if pos == 0 and self.repeat_cover else 0)
            end = min(start + max(int(dedicated), desired), count - required)
            if end > start:
                assignments[index] = slice(start, end)
                start = end
        if start != count:
            raise ValueError("Incomplete equipment assignment")
        return proposed, cover, assignments
