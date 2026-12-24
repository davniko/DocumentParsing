"""Package-source validation before a conflicting commodity can become a target."""

from __future__ import annotations

import io
import json
import random
from pathlib import Path
from typing import Any, get_args
from unittest.mock import Mock

import pytest

from document_ocr.label_schemas.bill_of_lading_r35 import (
    PackageFamilyR35,
    PackageMaterialR35,
    PackageQualifierR35,
    PackagesR35,
)
from document_ocr.synthesis.direct_layout import open_vocab_entities as vocab
from document_ocr.synthesis.direct_layout.html_realizer import (
    _format_pkg_surface,
    load_carrier_phrase_bank,
)
from document_ocr.synthesis.direct_layout.package_policy import (
    exact_closed_family,
    validate_commodity_package,
    validate_phrase_bank_packages,
)
from scripts import generate_pillar1_phrase_bank as generator

FIVE = {"TRAYS": "TRAY", "BINS": "BIN", "SLABS": "SLAB", "INGOTS": "INGOT", "TUBES": "TUBE"}


def _other(noun: str | None) -> dict[str, Any]:
    return {"package_family": "OTHER_PACKAGE_TYPE", "type_of_packages": noun}


def test_prompts_and_closed_rendered_nouns_follow_schema() -> None:
    _, prompt = generator._prompt_commodities_batch("dry maritime commodities", 10)
    for enum in (PackageFamilyR35, PackageMaterialR35, PackageQualifierR35):
        assert json.dumps(get_args(enum)) in prompt
    for family in get_args(PackageFamilyR35):
        if family == "OTHER_PACKAGE_TYPE":
            continue
        validate_commodity_package({"package_family": family})
        for qty in (1, 2):
            package = {"packageFamily": family, "packageQuantity": qty}
            _, surface = _format_pkg_surface(package, random.Random(43))
            noun = surface.split(" ", 1)[1]
            assert exact_closed_family(noun) == family, (family, noun)
            with pytest.raises(ValueError, match="conflicts"):
                validate_commodity_package(_other(noun))


def test_active_bank_matches_schema_and_retains_open_nouns() -> None:
    bank = load_carrier_phrase_bank()
    validate_phrase_bank_packages(bank)
    families = set()
    for c in bank["commodities"]:
        families.add(c["package_family"])
        PackagesR35.model_validate(
            {
                "packageFamily": c["package_family"],
                "packageMaterial": c.get("package_material"),
                "packageQualifiers": tuple(sorted(c.get("package_qualifiers") or [])) or None,
                "typeOfPackages": c.get("type_of_packages"),
            }
        )
    assert families.issuperset({*FIVE.values(), "OTHER_PACKAGE_TYPE"})
    for noun in vocab._OTHER_PACKAGE_NOUNS:
        validate_commodity_package(_other(noun))


@pytest.mark.parametrize(
    "noun",
    [
        *FIVE,
        "SACKS",
        "COLLIES",
        "SPOOLS",
        "CTNS",
        "IBC",
        "BOX(ES)",
        "PLASTIC BINS",
        "STEEL INTERMEDIATE BULK CONTAINERS",
        "INGOT(S)",
    ],
)
def test_loader_and_direct_draw_reject_closed_other_nouns(
    noun: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad = _other(noun)
    bank = {"box_captions": {}, "commodities": [_other("CARBOYS"), bad]}
    path = tmp_path / "source.json"
    path.write_text(json.dumps(bank))
    with pytest.raises(ValueError, match=r"commodities\[1\].*conflicts"):
        load_carrier_phrase_bank(path)
    with pytest.raises(ValueError, match=r"commodities\[1\].*conflicts"):
        generator._sanitize_and_validate({}, {}, {}, {}, bank)
    monkeypatch.setattr(vocab, "load_hs6_commercial_phrases", lambda: [])
    with pytest.raises(ValueError, match="conflicts"):
        vocab.sample_open_vocab_commodity(
            is_reefer=False,
            is_breakbulk=False,
            rng=random.Random(43),
            phrase_bank_commodities=[bad],
        )


@pytest.mark.parametrize(
    "item",
    [
        _other(None),
        _other("-"),
        _other("lowercase"),
        {"package_family": "TRAY", "type_of_packages": "TRAYS"},
        {"package_family": "TRAYS"},
        {"package_family": "BIN", "package_material": "INVALID"},
        {"package_family": "BIN", "package_qualifiers": ["INVALID"]},
    ],
)
def test_bad_axes_are_not_silently_removed(item: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        validate_phrase_bank_packages({"commodities": [item]})


def test_projection_only_changes_exact_noun_fields(tmp_path: Path) -> None:
    source, dest, second = (tmp_path / name for name in ("source", "corrected", "second"))
    rows = [
        {**_other(noun), "package_material": "METAL", "typical_qty_range": [2, 9]}
        for noun in (*FIVE, "CARBOYS")
    ]
    raw = (
        json.dumps({"commodities": rows, "unrelated": 11}, indent=2).replace("\n", "\r\n").encode()
    )
    source.write_bytes(raw)
    generator._correct_package_families(source, dest)
    assert source.read_bytes() == raw
    for row, family in zip(rows[:-1], FIVE.values(), strict=True):
        row.update(package_family=family, type_of_packages=None)
    assert json.loads(dest.read_bytes()) == {"commodities": rows, "unrelated": 11}
    assert b"\r\n" in dest.read_bytes()
    generator._correct_package_families(dest, second)
    assert second.read_bytes() == dest.read_bytes()
    with pytest.raises(FileExistsError):
        generator._correct_package_families(source, source)
    source.write_text(json.dumps({"commodities": [_other("CARDBOARD TRAYS")]}))
    with pytest.raises(ValueError, match="conflicts"):
        generator._correct_package_families(source, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_generator_rejects_bad_cache_and_new_response_without_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(generator, "CACHE_DIR", tmp_path)
    bad = json.dumps({"commodities": [_other("TRAYS")]})
    payload = json.dumps({"choices": [{"message": {"content": bad}}]}).encode()
    request = Mock(return_value=io.BytesIO(payload))
    monkeypatch.setattr("urllib.request.urlopen", request)
    with pytest.raises(ValueError, match="conflicts"):
        generator._call_openrouter("unused", "commodities_b", "system", "prompt")
    assert request.call_count == 1 and not list(tmp_path.iterdir())
    (tmp_path / "commodities_b.json").write_text(bad)
    with pytest.raises(ValueError, match="conflicts"):
        generator._call_openrouter("unused", "commodities_b", "system", "prompt")
    assert request.call_count == 1
