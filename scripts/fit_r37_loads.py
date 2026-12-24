"""Reproduce the two aggregate R35 utilization fits without storing donor records.

Run with PYTHONPATH=.:src:scripts and the training environment. Only linked
unblocked generator training groups may contribute target statistics. No
historical row allocations are inferred from shipment totals.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

from document_ocr.synthesis.direct_layout import r35_loads as loads
from document_ocr.synthesis.direct_layout import r35_scenario_sampler as sampler

ROOT = Path(__file__).resolve().parents[1]
HISTORY = "data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl"
SOURCES = "artifacts/r37-structure-20261220/sources.json"
GROUPS = "artifacts/r37-generator-data-20261220/dataset/private.json"
PINS = {
    HISTORY: "ad917e7b5fbbe3e30be5dd7eae580a187d57d3df26620c2be115bc43cf23f07e",
    SOURCES: "be65217845cf45b8ad56988ebbb2d648cea23e88787c5462a19fa1d4f093b804",
    GROUPS: "1472bc64dc1b804e92615fe9d2b5dc981bd4789eb528b2521cfa5ee36f3faab0",
}
SEEDS = range(49370000, 49380000)
FOLDS = 5
type Scores = tuple[float, float]
type Coefficients = tuple[float, float, float, float, float]


@dataclass(frozen=True)
class Shipment:
    group: str
    n: int
    mass: float | None
    volume: float | None
    payload: int
    cube: float

    @property
    def fold(self) -> int:
        return int(self.group, 16) % FOLDS


def _check(file: str) -> Path:
    path = ROOT / file
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != PINS[file]:
            raise ValueError(f"Unrecognized R37 fit input: {file}")
    return path


def training() -> tuple[list[Shipment], Counter[str]]:
    docs = json.loads(_check(SOURCES).read_bytes())["documents"]
    aliases = {r["source_document_id"]: r["staged_pdf_id"] for r in docs}
    groups = {r["source"]: r for r in json.loads(_check(GROUPS).read_bytes())}
    counts: Counter[str] = Counter()
    shipments = []
    eligible = set()
    with _check(HISTORY).open("rb") as stream:
        for line in stream:
            record = json.loads(line)
            source = aliases.get(record["sourceDocumentId"])
            if source is None:
                counts["unmatched"] += 1
                continue
            meta = groups[source]
            counts[meta["split"]] += 1
            if meta["split"] != "train":
                continue
            if meta["blocked"] or not meta["historical_real"] or source in eligible:
                raise ValueError("Invalid training lineage")
            eligible.add(source)
            target = record["target"]
            equipment = target.get("containerInformation", ())
            if not equipment:
                continue
            (item,) = target["goodsItemDetails"]
            limits = [
                loads._limits(c.get("sizeCategory"), c.get("typeCategory")) for c in equipment
            ]
            mass, volume = item.get("grossWeight"), item.get("volume")
            if volume and volume["unit"] != "cubic_metre":
                raise ValueError("Expected cubic metres")
            shipments.append(
                Shipment(
                    meta["group"],
                    len(equipment),
                    mass["value"] * float(loads._KG[mass["unit"]]) if mass else None,
                    volume["value"] if volume else None,
                    sum(w for w, _ in limits),
                    sum(v for _, v in limits),
                )
            )
    if len(eligible) != 140 or len({s.group for s in shipments}) != 113:
        raise ValueError("Unexpected eligible training population")
    return shipments, counts


def proposals() -> dict[bool, list[Scores]]:
    """Collect shipment demand before packing from a fixed CPU sampler window."""
    data: dict[bool, list[Scores]] = {False: [], True: []}

    def observe(
        equipment: Sequence[Mapping[str, Any]], quantities: Sequence[int], **kwargs: Any
    ) -> dict[str, loads.Load]:
        packed = loads.draw_loads(equipment, quantities, **kwargs)
        n = sum(quantities)
        data[len(equipment) > 1].append(
            (
                math.log(n * kwargs["unit_kg"] / sum(v.max_kg for v in packed.values())),
                math.log(n * kwargs["unit_m3"] / sum(v.max_m3 for v in packed.values())),
            )
        )
        return packed

    with patch.object(sampler, "draw_loads", observe):
        for seed in SEEDS:
            sampler.sample_r35_document_spec(seed=seed)
    return data


def _link(source: list[float], target: list[float]) -> tuple[float, float]:
    # Center on the median and match the interquartile spread. The fit uses
    # aggregate order statistics, so individual outliers cannot dominate.
    a, b, c = statistics.quantiles(source, n=4, method="inclusive")
    q = statistics.quantiles(target, n=4, method="inclusive")
    if a >= c or not 0 < q[0] < q[2] < 1:
        raise ValueError("Insufficient interior support for a utilization fit")
    x, y, z = [math.log(p / (1 - p)) for p in q]
    slope = (z - x) / (c - a)
    return y - slope * b, slope


def fit(source: list[Scores], history: list[Shipment]) -> Coefficients:
    """Give logged volume demand the observed rank dependence on mass.

    Orthogonalize the standardized volume score against mass, then mix it
    with standardized mass using the observed Spearman coefficient. A final
    affine fit absorbs the centering and scale of this mixed score.
    """
    mass = [t.mass / t.payload for t in history if t.mass is not None]
    volume = [t.volume / t.cube for t in history if t.volume is not None]
    pairs = [
        (t.mass / t.payload, t.volume / t.cube)
        for t in history
        if t.mass is not None and t.volume is not None
    ]
    x, y = [a for a, _ in source], [b for _, b in source]
    r = statistics.correlation(x, y)
    rho = statistics.correlation([a for a, _ in pairs], [b for _, b in pairs], method="ranked")
    if abs(r) >= 1 or abs(rho) >= 1:
        raise ValueError("Singular utilization dependence")
    beta = (
        (rho * math.sqrt((1 - r * r) / (1 - rho * rho)) - r)
        * statistics.stdev(y)
        / statistics.stdev(x)
    )
    a, b = _link(x, mass)
    c, e = _link([j + beta * i for i, j in source], volume)
    # Store aggregate parameters only, with deterministic finite precision.
    return round(a, 4), round(b, 4), round(c, 4), round(round(e, 4) * beta, 4), round(e, 4)


def main() -> None:
    history, counts = training()
    draws = proposals()
    terms = {}
    for multi, name in ((False, "single"), (True, "multi")):
        cohort = [s for s in history if (s.n > 1) == multi]
        terms[name] = {
            "mass": sum(t.mass is not None for t in cohort),
            "volume": sum(t.volume is not None for t in cohort),
            "paired": sum(t.volume is not None and t.mass is not None for t in cohort),
            "samples": len(draws[multi]),
            "parameters": fit(draws[multi], cohort),
            "leave_group_fold_out": [
                fit(draws[multi], [s for s in cohort if s.fold != i]) for i in range(FOLDS)
            ],
        }
    print(
        json.dumps(
            {
                "inputs_sha256": PINS,
                "split_counts": counts,
                "containerized": len(history),
                "containerized_groups": len({s.group for s in history}),
                "start": SEEDS.start,
                "stop_exclusive": SEEDS.stop,
                "scores_sha256": hashlib.sha256(json.dumps(draws).encode()).hexdigest(),
                "fits": terms,
            },
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
