"""Campaign assignment, cross-batch continuity and evidence boundaries."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from document_ocr.synthesis.flow_v8 import stationery_selector as selector
from document_ocr.synthesis.flow_v8.packets import carrier_identity_from_r35_scenario
from document_ocr.synthesis.flow_v8.stationery import (
    load_stationery_bank,
    sample_default_stationery_profile,
)
from document_ocr.synthesis.flow_v8.stationery_style import (
    CAPTION_ROLES,
    layout_features,
    style_code,
)
from scripts.build_flow_v8_stationery_evidence import _outcomes, build

BL = "BILL_OF_LADING"
SWB = "SEA_WAYBILL"
MTD = "MULTIMODAL_TRANSPORT_DOCUMENT"
_ROLES = CAPTION_ROLES[:4]


def _regions(side: float) -> list[Any]:
    return [
        SimpleNamespace(role=r, box=(side, j / 10, side + 0.25, (j + 1) / 10))
        for j, r in enumerate(_ROLES)
    ]


def _request(doc: str, name: str, side: float, typ: str = BL, *, anon: bool = False) -> Any:
    carrier = carrier_identity_from_r35_scenario(
        {"transport": {"carrierName": "TEST LINE"}}, {}, {}, seed=1
    )
    packet = SimpleNamespace(
        carrier=replace(carrier, carrier_name=name, is_unbranded=anon),
        cover=SimpleNamespace(regions=_regions(side)),
        form_style="full_ruled",
    )
    return doc, 17, packet, typ


def _bank(tmp: Path, reverse: bool = False) -> Any:
    rows = []
    for swb in (False, True):
        for tier in ("regional", "unbranded"):
            for name, text in (("upper", "SHIPPER"), ("lower", "Name and address:")):
                prof = sample_default_stationery_profile(
                    17,
                    carrier=_request("doc", "issuer", 0.5)[2].carrier,
                    form_style="full_ruled",
                    is_sea_waybill=swb,
                )
                obj = prof.to_dict()
                obj.update(
                    profile_id=f"{tier}-{swb}-{name}",
                    carrier_tier=tier,
                    use_numbered_boxes=False,
                    provenance="layer1c_arm2plus_v2_offline",
                )
                obj["role_captions"].update({r: text for r in CAPTION_ROLES})
                rows.append(obj)
    path = tmp / f"bank-{reverse}.jsonl"
    if reverse:
        rows.reverse()
    path.write_text("".join(json.dumps(obj) + "\n" for obj in rows))
    path.with_suffix(".manifest.json").write_text(
        json.dumps(
            {
                "bank_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "n_profiles": len(rows),
                "schema_version": rows[0]["provenance"],
            }
        )
    )
    return load_stationery_bank(path)


@pytest.fixture()
def select(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    ev = tmp_path / "proof.npz"
    index = {r: i for i, r in enumerate(_ROLES)}
    layouts = []
    labels = []
    groups: list[int] = []
    swbs = []
    for swb in (False, True):
        for side, text in ((0.0, "SHIPPER"), (0.6, "Name and address:")):
            for _ in range(5):
                layouts.append(layout_features(((r.role, r.box) for r in _regions(side)), index))
                labels.append([style_code(text)] * len(CAPTION_ROLES))
                groups.append(len(groups))
                swbs.append(swb)
    np.savez_compressed(ev, layout=layouts, labels=labels, groups=groups, roles=_ROLES, swb=swbs)
    monkeypatch.setattr(selector, "_EVIDENCE", hashlib.sha256(ev.read_bytes()).hexdigest())
    bank = _bank(tmp_path)

    def assign(*rows: Any, db: str = "campaign", profiles: Any = bank) -> Any:
        return selector.select_stationery_batch(
            profiles, evidence_path=ev, registry_path=tmp_path / db, requests=list(rows)
        )

    return assign


def test_assigns_distinct_layout_compatible_profiles_and_replays(select: Any) -> None:
    a = _request("a", "Line A", 0)
    b = _request("b", "Line B", 0.6)
    picked, receipt = select(a, b)
    assert picked["a"].profile_id == "regional-False-upper"
    assert picked["b"].profile_id == "regional-False-lower"
    assert (picked, receipt) == select(b, a) == select(b, a, db="fresh")
    assert receipt["scope_counts"] == {"layout": 2}
    assert (picked, receipt) == select(a, b)
    again, _ = select(_request("c", "line   A", 0.6))
    assert again["c"] == picked["a"]


def test_registry_cross_instrument_identity_and_anonymous_independence(select: Any) -> None:
    picked, receipt = select(
        _request("d", "issuer", 0),
        _request("e", "issuer", 0.6, SWB),
        _request("f", "issuer", 0, MTD),
        _request("g", "", 0.6, anon=True),
        _request("h", "", 0, anon=True),
    )
    assert receipt["n_groups"] == 4
    assert picked["d"] == picked["f"]
    assert picked["e"].is_sea_waybill
    assert picked["e"].carrier_tier == picked["d"].carrier_tier
    assert picked["g"] != picked["h"] and picked["g"].carrier_tier == "unbranded"
    assert receipt["assignments"]["f"]["scope"] == "unmeasured_multimodal"


def test_unmeasured_prior_is_explicit_and_committed(select: Any) -> None:
    row = _request("i", "One", 0)
    row[2].cover.regions.pop()
    initial, rec = select(row, _request("ii", "Two", 0, MTD))
    assert rec["scope_counts"] == {"unmeasured_multimodal": 1, "below_measured_role_count": 1}
    again, rec = select(_request("later", "One", 0.6))
    assert initial["i"] == again["later"]
    assert rec["assignments"]["later"]["allocation"] == "issuer_prior"


def test_multiwave_capacity_and_no_rebinding(select: Any) -> None:
    first, _ = select(*[_request(str(i), f"Line {i}", 0.6) for i in range(9)])
    assert sorted(Counter(p.profile_id for p in first.values()).values()) == [4, 5]
    second, _ = select(_request("new", "OTHER", 0))
    assert len(set(Counter(p.profile_id for p in (first | second).values()).values())) == 1


def test_tampering_mismatched_bank_and_missing_evidence_fail(tmp_path: Path, select: Any) -> None:
    a = _request("a", "Line A", 0)
    select(a)
    with pytest.raises(ValueError, match="registry"):
        select(a, profiles=_bank(tmp_path, True))
    with closing(sqlite3.connect(tmp_path / "campaign")) as db, db:
        db.execute("DELETE FROM assigned")
    with pytest.raises(ValueError, match="altered"):
        select(a)
    (tmp_path / "proof.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="evidence"):
        select(a)


def test_requests_are_validated_before_commit(tmp_path: Path, select: Any) -> None:
    a = _request("a", "Line A", 0)
    for invalid in ([a, a], [_request("d", "bad", 0.1, "UNKNOWN")], [_request("b", "bad", -1)]):
        with pytest.raises(ValueError):
            select(*invalid)
    assert not (tmp_path / "campaign").exists()
    assert select()[0] == {}


def test_group_vote_prevents_duplicate_shipments_from_supplying_consensus() -> None:
    ref = selector._Reference(
        {},
        np.arange(10, dtype=float)[:, None],
        np.arange(10, dtype=np.int16)[:, None],
        np.zeros(10, dtype=bool),
        np.arange(10, dtype=np.int32) // 2,
    )
    assert ref.votes(np.array([0.0]), False, np.array([True]))[0].tolist() == [0, 2, 4, 6, 8]
    with pytest.raises(ValueError, match="support"):
        ref.votes(np.array([0.0]), True, np.array([True]))


def test_training_signal_requires_corroborated_role_and_static_not_entered(tmp_path: Path) -> None:
    leaf = {
        "semantic_role": "shipper",
        "proposal_role": "shipper",
        "region_id": "R",
        "reader_explicit_role_conflict": False,
    }
    region = {
        "semantic_role": "shipper",
        "id": "R",
        "static_line_ids": [1],
        "mixed_line_ids": [],
        "clerk_line_ids": [],
        "unresolved_line_ids": [],
    }
    text = {"text": "SHIPPER", "conf": 0.99, "native_idx": 1}
    proposal = {"regions": [region]}
    page = {"leaves": [leaf]}
    native = {"ocr_lines": [text]}
    assert _outcomes(page, proposal, native)[0] == style_code("SHIPPER")
    text["conf"] = 0.5
    assert _outcomes(page, proposal, native)[0] == -1
    text["conf"] = 1.0
    leaf["reader_explicit_role_conflict"] = True
    assert _outcomes(page, proposal, native)[0] == -1
    leaf["reader_explicit_role_conflict"] = False
    region["mixed_line_ids"] = [1]
    with pytest.raises(ValueError, match="ownership"):
        _outcomes(page, proposal, native)
    src = tmp_path / "training.jsonl"
    src.write_text('{"assigned_split":"val"}\n')
    with pytest.raises(ValueError, match="Nontraining"):
        build(src, tmp_path, tmp_path / "ev.npz")
