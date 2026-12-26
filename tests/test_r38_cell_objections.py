"""Reproduce the difference between withheld evidence and missing cells."""

from copy import deepcopy

import pytest
from test_r38_cell_scope import BASE, case
from test_r38_ownership import inputs
from test_r38_track_scope import _case

from scripts.r38_refine import cell_objections as guard
from scripts.r38_refine import cell_scope, layout_targets, ownership, track_scope


def _row():
    history = dict(
        proposal_sha256="q",
        training_approved=False,
        attempts=[{"call_id": 1}],
        blocked_regions=["R01"],
        blocked_tracks=["freight"],
        withheld_fields={"R02": ["caption_h_norm", "orientation"], "R03": ["semantic_role"]},
        page_role_conflict=False,
        withhold_page_role=True,
    )
    return dict(
        cell_history=history,
        proposal_sha256="q",
        screen={"boxes": dict.fromkeys(["R01", "R02", "R03"])},
    )


def _token(**values):
    return dict(values=values, mask={k: v is not None for k, v in values.items()})


def _data():
    return dict(
        region_order=["R03", "R01", "R02"],
        regions=[
            _token(x1=0.25, semantic_role="shipper", region_kind="party_box"),
            _token(x1=None),
            _token(caption_h_norm=0, n_static_lines_bucket="0", orientation="horizontal", y1=0.3),
        ],
        conditioning=_token(page_role=None, has_freight_table=None),
        tables={"freight": [_token(used=None)]},
    )


def test_scoped_removal_preserves_other_cell_evidence():
    row, data = _row(), _data()
    before = deepcopy(row)
    guard.mask_fields(row, data)
    assert before == row
    assert data["regions"][0] == _token(x1=0.25, semantic_role=None, region_kind="party_box")
    assert data["regions"][2] == _token(
        caption_h_norm=None, n_static_lines_bucket=None, orientation=None, y1=0.3
    )
    guard.verify(row, data)


@pytest.mark.parametrize(
    "event",
    ["scope", "role", "field", "box", "table", "control", "bounds", "drawn", "binary", "divider"],
)
def test_no_local_or_auxiliary_resurrection(event):
    row, data = _row(), _data()
    guard.mask_fields(row, data)
    aux = dict(
        bounds={},
        drawn={},
        border_present={"R01": {"left": None}},
        divider_present={"freight": [{"hdr_left_divider": None}]},
    )
    guard.verify(row, data, auxiliary=aux)
    if event == "scope":
        row["cell_history"]["page_role_conflict"] = True
    if event == "role":
        data["conditioning"]["mask"]["page_role"] = True
    if event == "field":
        data["regions"][0]["mask"]["semantic_role"] = True
    if event == "box":
        data["regions"][1]["mask"]["x1"] = True
    if event == "table":
        data["tables"]["freight"][0]["mask"]["used"] = True
    if event == "control":
        data["conditioning"]["mask"]["has_freight_table"] = True
    if event in {"bounds", "drawn"}:
        aux[event]["R01"] = {"left": True}
    if event == "binary":
        aux["border_present"]["R01"]["left"] = False
    if event == "divider":
        aux["divider_present"]["freight"][0]["hdr_left_divider"] = True
    with pytest.raises(ValueError):
        guard.verify(row, data, auxiliary=aux)


def test_structural_dispute_enters_both_closures():
    p, m, o = case(BASE)
    obj = _row()
    o["screen"]["boxes"] = obj["screen"]["boxes"]
    o.update(cell_history=obj["cell_history"], proposal_sha256="q")
    c = cell_scope.analyze(p, m, o, None)
    assert c["reasons"] == {"R01": [guard.BLOCK]}
    assert c["local_only_reasons"] == [guard.BLOCK]
    p, m, o = _case()
    history = obj["cell_history"]
    history.update(proposal_sha256=p["proposal_sha256"], blocked_regions=[], withheld_fields={})
    o.update(cell_history=history, proposal_sha256=p["proposal_sha256"])
    assert guard.BLOCK in layout_targets.eligibility(p, m, o)[0]
    t = track_scope.analyze(p, m, o)
    assert "freight" in t["blocked_tracks"]
    assert guard.BLOCK in t["tracks"]["freight"]["attribute_conflicts"]
    history["page_role_conflict"] = True
    assert guard.SCOPE in layout_targets.eligibility(p, m, o)[0]
    history["training_approved"] = True
    with pytest.raises(ValueError):
        guard.conflicts(o)


def test_partial_line_retains_every_uncontested_character_interval(monkeypatch):
    args = inputs()
    args[0]["semantic"]["refs"]["review_sha256"] = "bound"
    event = dict(native_idx=1, start=0, end=1)
    prior = dict(
        training_approved=False, proposal_sha256="q", review_sha256="bound", disputed_spans=[event]
    )

    def caption(report, region, kinds):
        assert kinds == {1: [(0, 1, "unresolved"), (1, 7, "fixed"), (7, 8, "counter")]}
        return dict(
            masks={"n_static_lines_bucket": False, "caption_h_norm": False, "orientation": True},
            source=None,
        )

    monkeypatch.setattr(ownership.verified_style, "caption", caption)
    out = ownership.analyze(*args, history=prior)
    assert out["spans"][0]["reasons"] == ["historical_cell_objection"]
    assert [s["layout_supported"] for s in out["spans"]] == [False, True, True]
    event["end"] = 9
    with pytest.raises(ValueError):
        ownership.analyze(*args, history=prior)
    prior["review_sha256"] = "other"
    with pytest.raises(ValueError):
        ownership.analyze(*args, history=prior)
