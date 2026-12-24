"""Opt-in second listing of equipment with its already sampled physical tare."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from document_ocr.synthesis.generators import validate_container_number


@dataclass(frozen=True, slots=True)
class TareRow:
    equipment_id: str
    tare_kg: int


@dataclass(frozen=True, slots=True)
class TareIndex:
    rows: tuple[TareRow, ...]

    @property
    def html(self) -> str:
        """One cargo description entry. Only the spaces between groups may wrap."""
        groups = ", ".join(
            f'<span class="nw">{row.equipment_id} TARE: {row.tare_kg} KG</span>'
            for row in self.rows
        )
        return f'<span class="cargo-lo">{groups}</span>'


def tare_index(
    containers: Sequence[Mapping[str, Any]], tare_by_id: Mapping[str, int], *, seed: int
) -> TareIndex:
    """List each physical tare exactly once in an independently sampled order.

    Supply the complete renderer inventory, including tares already incorporated
    into any VGM. The caller selects the counterfactual and checks printed fit.
    A permutation can coincide with the manifest order, especially for two IDs.
    """
    if type(seed) is not int:
        raise ValueError("An integer document seed is required")
    if not isinstance(containers, Sequence) or not containers:
        raise ValueError("A nonempty equipment inventory is required")
    ids: set[str] = set()
    for container in containers:
        if not isinstance(container, Mapping):
            raise ValueError("Expected an equipment record")
        key = container.get("equipmentIdentifier")
        if type(key) is not str or not validate_container_number(key):
            raise ValueError("Expected a valid canonical ISO 6346 equipment identifier")
        if key in ids:
            raise ValueError("Repeated equipment identifier")
        ids.add(key)
    if not isinstance(tare_by_id, Mapping) or tare_by_id.keys() != ids:
        raise ValueError("Tare map must cover exactly the listed equipment")

    # Canonicalize before shuffling so neither manifest order nor dictionary
    # insertion order influences the draw. Never advance the renderer's RNG.
    order = sorted(ids)
    random.Random(f"{seed}:equipment_tare_index").shuffle(order)
    rows = []
    for key in order:
        tare = tare_by_id[key]
        # R35 draw_loads reserves positive cargo under a 30,480 kg packed ceiling.
        if type(tare) is not int or not 0 < tare < 30480:
            raise ValueError("Expected a feasible integer tare in kilograms")
        rows.append(TareRow(key, tare))
    return TareIndex(tuple(rows))
