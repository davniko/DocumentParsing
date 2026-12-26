"""The bill reader may never inherit permission from a similar page or from a task-specific hold."""

from types import SimpleNamespace

import pytest

from scripts.r38_refine import scope

KEY = ("s", 0)


def source(lane="known_form"):
    g = dict(
        sha256="s",
        page_index=0,
        split="expansion",
        use="bill",
        disposition="boundary_review" if lane == "known_form" else "sparse_review",
        training_approved=False,
        development_eligible=False,
    )
    ref = dict(pdf_id="p", raster_sha256="r", logical_index=0)
    row = dict(
        **g,
        **ref,
        annotation_lane=lane,
        annotation_eligible=True,
        limited_review_eligible=False,
        transfer_approved=False,
        prior_stage_status="unrequested",
        annotation_holds=[],
        shipment_boundaries=[],
        raster_only=False,
    )
    model = object.__new__(scope.Inventory)
    model.pages = {KEY: lane}
    model.authority = {KEY: row}
    model.corpus = SimpleNamespace(
        groups={KEY: g},
        db=SimpleNamespace(pages={KEY: ref}, selected={KEY: dict(raster_only=False)}),
    )
    return model


@pytest.mark.parametrize("lane", ["known_form", "sparse_review"])
@pytest.mark.parametrize(
    "field,bad",
    [
        ("annotation_lane", "local_only"),
        ("annotation_eligible", False),
        ("limited_review_eligible", True),
        ("prior_stage_status", "needs_review"),
        ("annotation_holds", ["other"]),
        ("shipment_boundaries", ["validation"]),
        ("raster_only", True),
        ("transfer_approved", True),
        ("raster_sha256", "other"),
        ("split", "val"),
        ("use", "fixed"),
        ("use", "local"),
        ("training_approved", True),
        ("development_eligible", True),
        ("disposition", "acceptance_reserve"),
        ("disposition", "transfer_reserve"),
        ("page_index", 1),
    ],
)
def test_independent_guards(lane, field, bad):
    model = source(lane)
    model.guard(KEY)
    model.authority[KEY][field] = bad
    if field in model.corpus.groups[KEY]:
        model.corpus.groups[KEY][field] = bad
    with pytest.raises(ValueError, match="independent"):
        model.guard(KEY)


def test_membership_pin_and_inventory(monkeypatch):
    plan = source()
    meta = dict(
        parents={
            scope.ORIGINAL: scope.RECEIPT,
            **{k: scope.acquire.PINS[k] for k in ("native", "splits")},
        },
        code={"path": "digest"},
        files={},
    )

    def pinned(stage, digest):
        assert (stage, digest) == ("membership", scope.MEMBERSHIP)
        return meta

    monkeypatch.setattr(scope.acquire, "pinned", pinned)
    called = []
    monkeypatch.setattr(scope, "read_checked", lambda *a: called.append(a))
    rows = [plan.authority[KEY]]
    monkeypatch.setattr(scope, "table", lambda *args: rows)
    assert scope.membership(plan.corpus) == plan.authority
    assert called == [("path", "digest")]
    rows.append(rows[0])
    with pytest.raises(ValueError, match="inventory"):
        scope.membership(plan.corpus)
    rows.pop()
    rows[0]["pdf_id"] = "different"
    with pytest.raises(ValueError, match="record"):
        scope.membership(plan.corpus)
    meta["parents"].clear()
    with pytest.raises(ValueError, match="parents"):
        scope.membership(plan.corpus)
