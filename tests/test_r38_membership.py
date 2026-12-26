"""Synthetic-only tests for the independent annotation boundary."""

from types import SimpleNamespace

import pytest

from scripts.r38_refine import membership as m


def _row(prior="boundary_review", use="bill"):
    return dict(
        split="val" if prior == "historical_validation" else "expansion",
        role="reference" if use == "fixed" else "F",
        use=use,
        disposition=prior,
        training_approved=False,
        development_eligible=prior == "development",
    )


@pytest.mark.parametrize(
    "prior,lane",
    [
        ("development", "development"),
        ("boundary_review", "known_form"),
        ("sparse_review", "sparse_review"),
    ],
)
def test_annotation_is_independent_of_transfer(prior, lane):
    p = m._permission(_row(prior), set(), set())
    assert p["annotation_lane"] == lane and p["annotation_eligible"]
    assert not p["limited_review_eligible"] and not p["training_approved"]
    assert not p["transfer_approved"] and not p["complete_document_verified"]


@pytest.mark.parametrize("use", ["bill", "local", "fixed"])
@pytest.mark.parametrize(
    "prior", ["historical_validation", "acceptance_reserve", "transfer_reserve"]
)
def test_locked_primary_cannot_supply_even_limited_evidence(use, prior):
    p = m._permission(_row(prior, use), {prior}, set())
    assert not p["annotation_eligible"] and not p["limited_review_eligible"]
    assert p["annotation_holds"] == [prior]


@pytest.mark.parametrize("use", ["bill", "local", "fixed"])
def test_shipment_hold_overrides_family_and_local_use(use):
    for hard, conflict in (({"protected"}, set()), (set(), {("s", 1)})):
        p = m._permission(_row(use=use), hard, conflict)
        assert not p["annotation_eligible"] and not p["limited_review_eligible"]
        assert p["annotation_lane"] == "shipment_review"
    if use != "bill":
        p = m._permission(_row("limited_only", use), set(), set())
        assert p["limited_review_eligible"] and not p["annotation_eligible"]


@pytest.mark.parametrize(
    "bad",
    [
        {"split": "val"},
        {"disposition": "control"},
        {"disposition": "limited_only"},
        {"development_eligible": True},
        {"training_approved": True},
        {"role": "reference"},
    ],
)
def test_fail_closed(bad):
    with pytest.raises(ValueError):
        m._permission(_row() | bad, set(), set())


def test_components_include_excluded_bridges_but_separate_form_from_shipment(monkeypatch):
    monkeypatch.setattr(m.store, "selected", lambda name: [])
    sources = {
        s: dict(
            group_id=None,
            ledger_proxy_id=None,
            family_group_id=None,
            split_group_id="a" if s == "b" else s,
            isolation_group_id="a",
            cohort="protected" if s == "a" else "train",
            disposition={"a": "control", "b": "excluded"}.get(s, "boundary_review"),
            isolation_boundaries=["protected"],
        )
        for s in "abcd"
    }
    history = [dict(members=["a", "b"], reasons=["equipment"])]
    pairs = [
        dict(left=["b", 0], right=["c", 0], v4="face_ink", aligned_headings=0),
        dict(left=["c", 0], right=["d", 0], v4=None, aligned_headings=4),
    ]
    first, hard, counts = m._boundaries(
        sources, history, pairs, [dict(sha256=s, split="train") for s in "cd"]
    )
    assert first == {
        "a": "shipment",
        "b": "shipment",
        "c": "v4_similarity",
        "d": "heading_locations",
    }
    assert hard == {"a": {"protected"}}
    assert counts["shipment"]["boundary_nonval_bills"] == 0
    assert counts["heading_locations"]["boundary_nonval_bills"] == 2
    with pytest.raises(ValueError, match="Form split"):
        m._boundaries(sources, history, pairs[:1], [])
    with pytest.raises(ValueError, match="Shipment split"):
        m._boundaries(sources, [], pairs, [])


def test_physical_duplicates_and_isolated_fragments_remain_separate():
    keys = [("a", 0), ("b", 0), ("c", 0), ("d", 0)]
    a, b, c, d = keys
    inventory = {k: dict(pixel_sha256=x) for k, x in zip(keys, "xyzy", strict=True)}
    data = {
        k: dict(characters=111, text_sha256=t, fragments={f: [8, 4, []] for f in fragments})
        for k, t, fragments in zip(keys, "xxyw", ["xyz", "xyz", "x", "x"], strict=True)
    }
    warnings, pairs = m._collisions(inventory, data, {"b"}, keys)
    assert warnings == {a: {"ocr", "span_set", "isolated_span"}, d: {"pixels"}}
    assert pairs == {(a, "b"): 2}
    assert b not in warnings and c not in warnings


def test_published_records_are_bound_to_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "OUT", tmp_path)
    candidate = dict(sha256="s", page_index=1, **m._permission(_row(), set(), set()))
    monkeypatch.setattr(m, "_compile", lambda: (dict(pages=[candidate]), {}))
    digest = m.build("build")["receipt_sha256"]
    assert m.records() == m.records(digest) == {("s", 1): candidate}
    with pytest.raises(ValueError, match="Changed input"):
        m.records("0" * 64)
    (tmp_path / "pages.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="Changed input"):
        m.records(digest)
    with pytest.raises(ValueError, match="Changed release"):
        m.records()


def test_native_shard_digest_and_address(tmp_path, monkeypatch):
    monkeypatch.setattr(m.native, "OUT", tmp_path)
    monkeypatch.setattr(m, "SIGNALS", {})
    key = ("s", 0)
    raw = m.store.encode(
        dict(
            source_sha256="s",
            source_page_index=0,
            raster_sha256="x",
            training_approved=False,
            ocr_lines=[dict(native_idx=0, text="Box 12345678", conf=0.9)],
        )
    )
    (tmp_path / "chunk").write_bytes(raw)
    shard = {"chunk": m.store.sha(raw)}
    db = SimpleNamespace(
        pages={
            key: dict(
                file="chunk",
                offset=0,
                length=len(raw),
                raster_sha256="x",
                record_sha256=m.store.sha(raw),
            )
        }
    )
    inventory = {key: dict(ocr_indexed=False)}
    data, counts = m._signals(db, shard, inventory)
    assert data[key]["characters"] == 11 and counts["additional_primaries"] == 1
    db.pages[key]["offset"] = 1
    with pytest.raises(ValueError, match="Unbound OCR"):
        m._signals(db, shard, inventory)
    (tmp_path / "chunk").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="Changed input"):
        m._signals(db, shard, inventory)
