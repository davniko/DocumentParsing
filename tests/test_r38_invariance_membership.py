"""Access, withholding, split isolation and end-to-end proposal binding."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.r38_refine import invariance_check as checks
from scripts.r38_refine import invariance_membership as inv
from scripts.r38_supervision.store import address, encode, sha, table


def _meta(name, split="train", lane="known_form"):
    return dict(
        sha256=name,
        page_index=0,
        logical_index=0,
        pdf_id=name + ".0",
        owner=[name, 0],
        role="F",
        raster_sha256="raster" + name,
        split=split,
        use="bill",
        training_approved=False,
        transfer_approved=False,
        development_eligible=lane == "development",
        annotation_lane=lane,
        split_group_id=name,
        isolation_group_id="template" if lane != "development" else "dev",
        family_group_id=None,
        disposition="boundary_review" if lane == "known_form" else lane,
        shipment_boundaries=[],
        annotation_holds=[],
        isolation_boundaries=["protected"] if lane == "known_form" else [],
        limited_review_eligible=False,
        collision_signals=[],
        annotation_eligible=True,
        benchmark24_block=False,
    )


def _source(p):
    return dict(p, cohort="train" if p["split"] == "train" else "maritime")


def test_membership_split_lanes_and_shared_shipment_footprints():
    a, b, _c, d, e, _f = rows = [
        _meta("a"),
        _meta("b"),
        _meta("c", "expansion"),
        _meta("d"),
        _meta("e", "expansion"),
        _meta("f", "train", "development"),
    ]
    e["split_group_id"] = d["split_group_id"]
    sources = {p["sha256"]: _source(p) for p in rows}
    by = {address(r): r for r in rows}
    chosen, groups = inv.scope(by, sources)
    assert chosen == by and len(groups) == 5
    assert sorted(map(len, groups.values())) == [1, 1, 1, 1, 2]
    assert next(iter(groups.values())) == [address(a), address(b)]
    assert sum(len(k[-1]) == 2 for k in groups) == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("annotation_eligible", False),
        ("split", "val"),
        ("training_approved", True),
        ("limited_review_eligible", True),
        ("transfer_approved", True),
        ("use", "local"),
        ("shipment_boundaries", ["held"]),
        ("collision_signals", ["pixels"]),
        ("collision_signals", ["span_set"]),
        ("annotation_holds", ["reserve"]),
        ("development_eligible", True),
        ("annotation_lane", "development"),
        ("isolation_boundaries", []),
    ],
)
def test_fail_closed(field, value):
    p = _meta("a")
    p[field] = value
    with pytest.raises(ValueError):
        inv.scope({address(p): p}, {"a": _source(p)})


@pytest.mark.parametrize(
    "protected", ["protected", "hard", "held", "val", "acceptance_reserve", "transfer_reserve"]
)
def test_indirect_restricted_shipment_prevents_read(protected):
    p = _meta("a")
    other = _source(_meta("b"))
    other["split_group_id"] = p["split_group_id"]
    if protected.endswith("_reserve"):
        other["disposition"] = protected
    else:
        other["cohort"] = protected
    with pytest.raises(ValueError, match="Restricted"):
        inv.scope({address(p): p}, {"a": _source(p), "b": other})


def _ocr(row):
    x = 0 if row["sha256"] == "a" else 1
    labels = [
        "Shipper",
        "Consignee",
        "B/L No",
        "Notify party",
        "Gross weight",
        "Freight",
        "Place of delivery",
        "Vessel",
        ("ABC1234", "DEF6789")[x],
        "Page 1 of 1",
    ]
    coords = [
        (0, 0),
        (0, 10),
        (50, 0),
        (50, 40),
        (0, 60),
        (0, 70),
        (50, 60),
        (50, 70),
        (55, 12),
        (50, 85),
    ]
    return dict(
        **row,
        width_raw=100,
        height_raw=100,
        effective_dpi=200,
        n_pages=1,
        ocr_lines=[
            dict(native_idx=i, box_raw=[x, y, x + 30, y + 8], text=t)
            for i, (t, (x, y)) in enumerate(zip(labels, coords, strict=True))
        ],
    )


def _proposal(row):
    native = dict(
        sha256=row["sha256"],
        page_index=0,
        logical_index=0,
        record_sha256=row["native_record_sha256"],
        raster_sha256=row["raster_sha256"],
    )
    proposal = dict(
        source_sha256=row["sha256"],
        source_page_index=0,
        page_index=0,
        native_ref=native,
        split_binding=_meta(row["sha256"]),
        reader_errors=[],
        regions=[
            dict(
                id="R01",
                static_line_ids=list(range(10)),
                clerk_line_ids=[],
                mixed_line_ids=[],
                unresolved_line_ids=[],
                mixed_line_splits=[],
            )
        ],
        **{
            k: row[k]
            for k in (
                "use",
                "split",
                "role",
                "primitive_sha256",
                "raster_sha256",
                "training_approved",
            )
        },
    )
    proposal["proposal_sha256"] = sha(encode(proposal))
    return proposal


def test_separate_verified_release_and_review(monkeypatch, tmp_path):
    permitted = [_meta("a"), _meta("b")]
    withheld = dict(
        _meta("c"), annotation_lane="validation", annotation_eligible=False, split="val"
    )
    rows = {address(r): r for r in [*permitted, withheld]}
    sources = {r["sha256"]: _source(r) for r in rows.values()}
    chosen, groups = inv.scope(rows, sources)
    assert len(chosen) == 2
    calls = []

    def get(k):
        calls.append(k)
        assert k in chosen
        return _ocr(chosen[k])

    db = SimpleNamespace(
        get=get, selected=chosen, pages={k: dict(record_sha256=k[0]) for k in chosen}
    )
    frame = {
        k: dict(
            width_raw=100,
            height_raw=100,
            raster_sha256=p["raster_sha256"],
            deskew_applied=False,
            review_reasons=[],
        )
        for k, p in chosen.items()
    }
    vi = SimpleNamespace(
        get=lambda k: dict(frame=None),
        pages={k: dict(counts={}, primitive_sha256="pdf") for k in chosen},
    )

    def image(p):
        a = np.zeros((100, 100, 3), np.uint8)
        a[::2] = 255
        a[12, 56] = ord(p["sha256"])
        return a

    monkeypatch.setattr(inv.frames, "image", image)
    monkeypatch.setattr(inv, "_inputs", lambda: (chosen, groups, db, vi, frame, set()))
    monkeypatch.setattr(inv, "OUT", tmp_path)
    result = inv.run("build", 1)
    assert result == inv.run("verify", 1)
    assert calls == list(chosen) * 2 and result["counts"]["pairs"] == 1
    assert "ABC1234" not in (tmp_path / "pages.jsonl").read_text()
    manifest = json.loads((tmp_path / "summary.json").read_bytes())
    row = table(tmp_path, "pages.jsonl", manifest["files"])[0]
    proposal = _proposal(row)
    report = checks.analyze_membership(proposal, row)
    assert report["status"] == "comparable"
    assert report["counts"]["static_on_changed_print"] == 1
    assert report["counts"]["counter_digits_in_static"] == 1
    assert not report["training_approved"] and not row["transfer_approved"]
    with pytest.raises(ValueError):
        checks.analyze(proposal, row)
    for name, value in (
        ("transfer_approved", True),
        ("shipment_boundaries", ["val"]),
        ("membership_sha256", "wrong"),
        ("shipment_splits", ["val"]),
    ):
        bad = deepcopy(row)
        del bad["evidence_sha256"]
        bad[name] = value
        bad["evidence_sha256"] = sha(encode(bad))
        with pytest.raises(ValueError):
            checks.analyze_membership(proposal, bad)
    (tmp_path / "bills.jsonl").write_text("wrong")
    with pytest.raises(ValueError, match="Changed release"):
        inv.run("verify", 1)
