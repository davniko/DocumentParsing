from pathlib import Path

import pytest

from scripts import index_r37_intake as browse


def record():
    return dict(sha256="new", face_pages=[0], rider_pages=[2])


@pytest.mark.parametrize(
    ("others", "expected"),
    [(0, "no_shared_span"), (1, "compare_common_spans"), (4, "compare_common_spans")],
)
def test_all_frequencies_and_original_addresses(others, expected):
    evidence = {("new", 0): {"fragments": {}}, ("new", 2): {"fragments": {"h": [9, 8, [3]]}}}
    for i in range(others):
        evidence[str(i), 1] = {"fragments": {"h": [9, 8, [7]]}}
    (item,) = browse.common_spans([record()], evidence)
    assert item["review_lane"] == expected
    if others:
        (conflict,) = item["collisions"]
        assert conflict["page_index"] == 2
        assert conflict["line_indices"] == [3]
        assert len(conflict["peers"]) == others


def test_no_identifiers_is_not_a_clean_comparison():
    (item,) = browse.common_spans([record()], {("new", i): {"fragments": {}} for i in (0, 2)})
    assert item["review_lane"] == "no_observable_span"


def test_reject_external_links(tmp_path: Path, monkeypatch):
    folder = tmp_path / "private"
    folder.mkdir()
    monkeypatch.setattr(browse, "ROOT", folder)
    outside = tmp_path / "outside"
    outside.touch()
    with pytest.raises(ValueError):
        browse.relative(outside)
    inside = folder / "with space"
    inside.touch()
    assert browse.link(inside, "<title>") == '<a href="with%20space">&lt;title&gt;</a>'
