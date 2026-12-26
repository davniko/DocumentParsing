"""An alternative training loss must never rewrite evidence or imply inventory."""

import json
from collections import Counter

import pytest
from test_r38_layout_targets import put
from test_r38_local_targets import _assemble, _records
from test_r38_rectangle_review import _build

from scripts.r38_refine import role_ablation as a
from scripts.r38_supervision.store import encode


def test_keep_masks_and_positives_separate():
    data = _assemble(_records())
    rows = data["regions"]
    put(rows[0], semantic_role=None)
    put(rows[1], region_kind=None)
    before = encode(data)
    trial = a.without_kind(data)
    assert len(trial) == 52 and not any(q["region_kind"] for q in trial)
    for t, new in zip(rows, trial, strict=True):
        assert new == dict(t["mask"], region_kind=False)
    assert trial[1]["semantic_role"] and not trial[0]["semantic_role"]
    trial[0].clear()
    assert encode(data) == before
    counts, _, _, _ = a._measure(data, "F", None)
    assert counts["kind_only"] == counts["role_only"] == 1
    assert counts["role_and_box"] == counts["both_and_box"] + 1
    assert counts["unobserved_tail"] == 45
    assert not counts["all_proposed_role"]


def test_zero_erasure_with_unsupported_type():
    data = _assemble(_records())
    for slot in data["regions"][:3]:
        put(slot, region_kind=None)
    proof = dict(
        erased=[], erased_tracks=[], issues=["unresolved_type_cap"], cells=dict(disputed_roles=[])
    )
    c, _, _, _ = a._measure(data, "F", proof)
    assert c["zero_erased_tracks_too"] == c["cap"] == c["cap_masked_role_at_most_limit"] == 1
    assert c["cap_masked_both_at_most_limit"] == c["all_proposed_both"] == 0


@pytest.mark.parametrize(
    ("key", "value"), [("erased", ["R02"]), ("erased", ["R53"]), ("erased_tracks", ["x"])]
)
def test_undeclared_erasures_fail(key, value):
    proof = dict(erased=[], erased_tracks=[], issues=[])
    proof[key] = value
    with pytest.raises(ValueError):
        a._measure(_assemble(_records()), "F", proof)


@pytest.mark.parametrize("index", [0, 51])
def test_no_fabricated_empty(index):
    data = _assemble(_records())
    put(data["regions"][index], semantic_role="[EMPTY]")
    with pytest.raises(ValueError):
        a.without_kind(data)


@pytest.mark.parametrize(
    ("n", "name"),
    [
        (0, "zero"),
        (1, "one_two"),
        (2, "one_two"),
        (3, "three_five"),
        (5, "three_five"),
        (6, "six_plus"),
    ],
)
def test_brackets(n, name):
    assert a._bracket(n) == name


def test_minimum_mismatches():
    c = a._ambiguity(
        {"a": Counter(brand_header=3, ref_box=3, execution_box=1), "b": Counter(ref_box=3)}
    )
    assert c["minimum_mismatches"] == 4 and c["pairs"] == 10 and c["multi_kind_roles"] == 1
    assert a._ambiguity({})["pairs"] == 0


@pytest.mark.parametrize("final", [True, False])
@pytest.mark.parametrize("hold", [None, "possible_copy"])
def test_certified_assessment(tmp_path, monkeypatch, final, hold):
    _, _, pin = _build(tmp_path, monkeypatch, final, hold=hold)
    monkeypatch.setattr(a, "ROOT", tmp_path)
    for mode in ("build", "verify"):
        a.run(mode, 3, pin, final)
    d = tmp_path / ("role-ablation-00003" if final else "role-inspection-00003")
    receipt = json.loads((d / "summary.json").read_bytes())
    assert not any(
        receipt[k]
        for k in ("training_approved", "inventory_approved", "field_supervision_approved")
    )
    assert len((d / "checks.jsonl").read_text().splitlines()) == int(not hold)
    (d / "checks.jsonl").write_text("wrong")
    with pytest.raises(ValueError):
        a.run("verify", 3, pin, final)
