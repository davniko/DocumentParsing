from decimal import Decimal
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

from document_ocr.synthesis.generators import DeterministicStream

spec = spec_from_file_location(
    "r32_unsealed_rider",
    Path(__file__).resolve().parents[1] / "scripts/synthesis/r32_unsealed_rider.py",
)
assert spec is not None and spec.loader is not None
module = module_from_spec(spec)
spec.loader.exec_module(module)
balanced_counts = module.balanced_counts


def test_rider_loads_conserve_quantity_and_stay_on_mass_and_volume_lattice():
    base = [80, 200, 190, 50, 150]
    capacity = [{"payloadKg": "6000", "volumeM3": "50"}] * len(base)
    for seed in range(25):
        stream = DeterministicStream(seed, "test", "fixed")
        args = (base, capacity, Decimal("22.3"), Decimal("21.8"), Decimal(".15"), 1, 4, stream)
        loads = balanced_counts(*args)
        assert loads == balanced_counts(*args)
        assert len(loads) == 20 and sum(loads) == 4 * sum(base)
        assert loads != base * 4
        assert all(len(str(n)) == len(str(base[i % 5])) for i, n in enumerate(loads))
        assert all(
            n > 0 and n % 10 == 0 and n * Decimal("22.3") <= 6000 and n * Decimal(".15") <= 50
            for n in loads
        )


def test_no_variability_and_nonrepresentable_precision_fail_closed():
    stream = DeterministicStream(9, "test", "frozen")
    with pytest.raises(ValueError, match="no independent load variability"):
        balanced_counts(
            [1] * 5,
            [{"payloadKg": "100", "volumeM3": "1"}] * 5,
            Decimal(100),
            Decimal(100),
            Decimal(1),
            1,
            4,
            stream,
        )
    with pytest.raises(ValueError, match="lattice"):
        balanced_counts(
            [1] * 5,
            [{"payloadKg": "100", "volumeM3": "1"}] * 5,
            Decimal(".3"),
            Decimal(".2"),
            Decimal(".1"),
            1,
            4,
            stream,
        )
