"""A second equipment disclosure must be an exact, independent tare listing."""

from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import FrozenInstanceError
from types import MappingProxyType
from typing import Any
from xml.etree import ElementTree

import pytest

from document_ocr.synthesis.direct_layout.equipment_index import tare_index
from document_ocr.synthesis.generators import iso6346_check_digit


def _inventory(count: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    tares = {}
    for i in range(count):
        body = f"RRSU{i:06d}"
        tares[body + iso6346_check_digit(body)] = (2200, 3820, 4140)[i % 3]
    return [{"equipmentIdentifier": key} for key in tares], tares


@pytest.mark.parametrize("count", [1, 2, 4, 5, 12, 22, 1000])
def test_complete_atomic_groups_preserve_exact_id_tare_pairs(count: int) -> None:
    containers, tares = _inventory(count)
    index = tare_index(containers, tares, seed=17)
    assert len(index.rows) == count
    assert {row.equipment_id: row.tare_kg for row in index.rows} == tares
    markup = ElementTree.fromstring(index.html)
    assert markup.tag == "span" and markup.attrib == {"class": "cargo-lo"}
    assert markup.text is None
    for i, (group, row) in enumerate(zip(markup, index.rows, strict=True)):
        assert group.tag == "span" and group.attrib == {"class": "nw"}
        assert not len(group)
        assert group.text == f"{row.equipment_id} TARE: {tares[row.equipment_id]} KG"
        assert group.tail == (", " if i + 1 < count else None)


def test_order_uses_only_named_seed_and_logical_ids() -> None:
    containers, tares = _inventory(5)
    containers[0]["verifiedGrossMass"] = {"unit": "kilogram", "value": 11200}
    original = deepcopy((containers, tares))
    state = random.getstate()
    result = tare_index(containers, tares, seed=17)
    assert random.getstate() == state
    assert (containers, tares) == original
    assert list(tares.items()) == list(original[1].items())
    assert result == tare_index(
        tuple(MappingProxyType(c) for c in reversed(containers)),
        MappingProxyType(dict(reversed(tares.items()))),
        seed=17,
    )
    ids = list(tares)
    assert [r.equipment_id for r in result.rows] == [ids[i] for i in (2, 1, 4, 3, 0)]
    assert result != tare_index(containers, tares, seed=18)
    # Equal masses still represent distinct equipment. A change to a weight
    # must not shuffle the order or change the remaining physical associations.
    adjusted = tare_index(containers, {**tares, ids[0]: 2300}, seed=17)
    assert adjusted.rows[:-1] == result.rows[:-1]
    assert adjusted.rows[-1].equipment_id == ids[0]
    assert adjusted.rows[-1].tare_kg == 2300
    assert "11200" not in result.html


def test_input_mutation_cannot_change_a_finished_listing() -> None:
    containers, tares = _inventory(2)
    result = tare_index(containers, tares, seed=0)
    expected = result.html
    containers[0].clear()
    tares.clear()
    assert result.html == expected
    assert isinstance(result.rows, tuple)
    with pytest.raises(FrozenInstanceError):
        result.rows[0].tare_kg = 2  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.rows = ()  # type: ignore[misc]


def test_missing_extra_or_repeated_inventory_is_rejected() -> None:
    containers, tares = _inventory(3)
    with pytest.raises(ValueError, match="nonempty"):
        tare_index([], {}, seed=1)
    with pytest.raises(ValueError, match="Repeated"):
        tare_index([*containers, containers[0]], tares, seed=1)
    with pytest.raises(ValueError, match="exactly"):
        tare_index(containers[:-1], tares, seed=1)
    with pytest.raises(ValueError, match="exactly"):
        tare_index(containers, {}, seed=1)
    del tares[next(iter(tares))]
    with pytest.raises(ValueError, match="exactly"):
        tare_index(containers, tares, seed=1)
    tares["BMOU0122510"] = 2200
    with pytest.raises(ValueError, match="exactly"):
        tare_index(containers, tares, seed=1)


@pytest.mark.parametrize(
    "identifier",
    [None, 42, "", "RRSU0000002", "rrsu0000001", "RRSU 0000001", "RRSU0000001<script>"],
)
def test_invalid_or_noncanonical_identifier_fails_before_print(identifier: Any) -> None:
    with pytest.raises(ValueError, match="ISO 6346"):
        tare_index([{"equipmentIdentifier": identifier}], {identifier: 2200}, seed=1)


@pytest.mark.parametrize("tare", [None, True, 0, -1, 2200.0, "2200", 30480, 99999])
def test_only_feasible_integer_kg_are_accepted(tare: Any) -> None:
    containers, tares = _inventory(1)
    tares[next(iter(tares))] = tare
    with pytest.raises(ValueError, match="integer tare"):
        tare_index(containers, tares, seed=1)


def test_malformed_records_or_seed_cannot_invoke_a_fallback() -> None:
    containers, tares = _inventory(1)
    with pytest.raises(ValueError, match="ISO 6346"):
        tare_index([{}], tares, seed=1)
    invalid: Any = None
    with pytest.raises(ValueError, match="equipment record"):
        tare_index([invalid], tares, seed=1)
    with pytest.raises(ValueError, match="exactly"):
        tare_index(containers, invalid, seed=1)
    for invalid in (False, 1.0, "1", random.Random(1)):
        with pytest.raises(ValueError, match="seed"):
            tare_index(containers, tares, seed=invalid)
