from copy import deepcopy

import pytest

from scripts.r38_refine import replay_physics as replay


def cases():
    page = {key: None for key in replay._PAGE}
    region = {key: None for key in replay._FIELDS}
    page.update(
        proposal_sha256="before",
        source_sha256="source",
        source_page_index=3,
        reader_errors=[],
        attempts=[1],
        training_approved=False,
        native_ref={},
        raster_sha256="render",
        primitive_sha256="vector",
        regions=[
            dict(
                region,
                id=f"R0{i}",
                reader_id=str(i),
                box_norm_raw_vlm=[0, 0, i, 1],
                edge_details={"left": {"peak_de": 0.01}},
            )
            for i in [1, 2]
        ],
    )
    other = deepcopy(page)
    other["proposal_sha256"] = "after"
    return ("source", 3), page, other


def test_reorder_with_diagnostic_only():
    key, p, q = cases()
    q["regions"].reverse()
    for i, r in enumerate(q["regions"], start=1):
        r["id"] = f"R0{i}"
        r["edge_details"]["left"]["peak_de"] = 0.02
    result = replay.compare(key, p, q)
    assert not result["target_conflict"] and result["diagnostics"] == dict(peak_de=2)
    q["regions"][1]["borders"] = {"left": "thin"}
    result = replay.compare(key, p, q)
    assert result["target_conflict"] and not result["training_approved"]
    assert result["affected_values"] == [
        dict(original_id="R01", reader_id="1", next_id="R02", changes={"borders": {"left": "thin"}})
    ]


@pytest.mark.parametrize("name", replay._PAGE)
def test_changed_page_measurement(name):
    key, p, q = cases()
    q[name] = []
    result = replay.compare(key, p, q)
    assert result["target_conflict"] and result["affected_page"] == {name: []}


@pytest.mark.parametrize("name", replay._FIELDS)
def test_changed_side_or_style(name):
    key, p, q = cases()
    q["regions"][1][name] = 1
    assert replay.compare(key, p, q)["target_conflict"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda q: q.update(training_approved=True),
        lambda q: q.update(raster_sha256="wrong"),
        lambda q: q.update(native_ref={"x": "y"}),
        lambda q: q["regions"][0].update(reader_id="2"),
        lambda q: q["regions"].pop(),
        lambda q: q["regions"][0].update(box_norm_raw_vlm=[0, 0, 9, 10]),
    ],
)
def test_upstream_substitution(mutate):
    key, p, q = cases()
    mutate(q)
    with pytest.raises(ValueError):
        replay.compare(key, p, q)
