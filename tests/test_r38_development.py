"""Verify development permissions, group assignment and exact sequence publication."""

import json

import pytest

from scripts.r38_supervision import development as dev
from scripts.r38_supervision.store import address


def _bill(s="file", group="one", label="recovered_local"):
    return dict(
        sha256=s,
        page_index=2,
        split="expansion",
        use="bill",
        development_eligible=True,
        disposition="development",
        training_approved=False,
        split_group_id=s,
        isolation_group_id=group,
        stratum=label,
        conditions={"packet": "FR"},
    )


def _packet():
    b = _bill()
    owner = list(address(b))
    sources = {}
    pages = {}
    refs = []
    for i, (s, n, role) in enumerate([("file", 2, "F"), ("other", 0, "R")]):
        sources[s] = dict(b, benchmark24=False, isolation_boundaries=[])
        pages[s, n] = dict(b, sha256=s, page_index=n, role=role, owner=owner)
        refs.append(
            dict(
                source_sha256=s,
                source_page_index=n,
                role=role,
                page_index=i,
                artwork="primary",
                raster_sha256="frame",
            )
        )
    doc = dict(
        owner=owner,
        source_sha256="file",
        sequence_observed=True,
        pages=refs,
        pdf_id="doc",
        split="expansion",
        use="bill",
        training_approved=False,
    )
    return b, doc, pages, sources


def test_stable_group_priority_scarcity_and_refusal_gap():
    rows = [
        _bill(),
        _bill("alias", "one", "recent_silver"),
        _bill("another", "two", "recent_silver"),
    ]
    rows.extend(_bill(f"s{i}", f"g{i}", "older_silver") for i in range(25))
    chosen, counts = dev.draw(rows)
    assert dev.draw(rows[::-1]) == (chosen, counts)
    assert len(chosen) == len({r["isolation_group_id"] for r in chosen}) == 22
    assert chosen[0]["sha256"] == "file"
    assert counts["recent_silver"]["shortfall"] == 19
    assert counts["older_silver"]["shortfall"] == 0
    assert counts["adverse_controls"]["shortfall"] == 20


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("use", "fixed"),
        ("use", "local"),
        ("split", "val"),
        ("development_eligible", False),
        ("disposition", "acceptance_reserve"),
        ("disposition", "transfer_reserve"),
        ("training_approved", True),
    ],
)
def test_permissions_on_every_page(field, bad):
    b, doc, pages, sources = _packet()
    assert not dev._eligible({**b, field: bad})
    pages["other", 0][field] = bad
    with pytest.raises(ValueError):
        dev._sequence(b, doc, pages, sources)


def test_unshortened_sequences_with_physical_addresses():
    b, doc, pages, sources = _packet()
    out = dev._sequence(b, doc, pages, sources)
    assert list(map(address, out)) == [("file", 2), ("other", 0)]
    assert [r["logical_index"] for r in out] == [0, 1]
    sources["other"]["benchmark24"] = True
    with pytest.raises(ValueError):
        dev._sequence(b, doc, pages, sources)
    doc["pages"][1].update(role="L", artwork="repeat")
    assert dev._sequence(b, doc, pages, sources) is None
    doc["pages"][1]["artwork"] = "reserved"
    assert dev._sequence(b, doc, pages, sources) is None
    doc["pages"][1]["page_index"] = 2
    with pytest.raises(ValueError):
        dev._sequence(b, doc, pages, sources)


def test_actual_version_over_silver_tag():
    b = dict(_bill(), split="train")
    source = dict(origin="local")
    h = dict(split="train", starts=[2], legacy_grade="r34v2_silver", training_approved=False)
    for v, label in [
        ("r34v2_silver", "recent_silver"),
        ("r33_mining", "older_silver"),
        ("r34_anonymized", "r34_gold"),
        ("none", None),
    ]:
        assert dev._stratum(b, source, {"file": dict(h, version=v)}) == label
    assert dev._stratum(_bill(), dict(origin="upstream", prior_record=True), {}) is None
    assert dev._stratum(_bill(), dict(origin="upstream", prior_record=False), {}) == "new_upstream"


def test_exclude_related_panel_and_publish(tmp_path, monkeypatch):
    b, doc, pages, sources = _packet()
    sources["file"]["origin"] = "local"
    for s, r in sources.items():
        r["sha256"] = s
    blocked = [_bill(f"blocked{i}", f"x{i}") | dict(benchmark24=True) for i in range(24)]
    excluded = _bill("related", "x0")
    tab = {
        ("splits", "sources"): [*sources.values(), *blocked],
        ("history", "sources"): [],
        ("native", "documents"): [doc],
        ("splits", "pages"): list(pages.values()),
        ("frames", "pages"): [
            dict(p, raster_sha256="frame", deskew_applied=False, review_reasons=[])
            for p in pages.values()
        ],
        ("vectors", "pages"): [
            dict(p, raster_sha256="frame", counts={}, source_kind="pdf") for p in pages.values()
        ],
        ("splits", "bills"): [b, excluded],
    }
    monkeypatch.setattr(dev, "_read", lambda stage, name: tab[stage, name])
    monkeypatch.setattr(dev, "OUT", tmp_path)
    report = dev.build("build")
    assert report == dev.build("verify")
    assert report["excluded_bills"] == {"exposed_isolation_group": 1}
    assert report["shortfall"] == 119
    path = tmp_path / "pages.jsonl"
    assert [r["sha256"] for r in map(json.loads, path.read_text().splitlines())] == [
        "file",
        "other",
    ]
    path.write_text("")
    with pytest.raises(ValueError, match="Changed release"):
        dev.build("verify")
