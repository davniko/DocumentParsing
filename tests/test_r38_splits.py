"""Private-data-independent tests of R38 blocking and arm assignment."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from PIL import Image

from scripts.r38_supervision import splits as split
from scripts.r38_supervision import splits_faces as faces
from scripts.r38_supervision.store import sha


def row(cohort="maritime", group=None):
    return dict(cohort=cohort, origin="upstream", group_id=group, primary=[0])


def test_closure_includes_excluded_bridge_and_hard_edges_not_family():
    sources = dict(a=row(group="a"), b=row(group="a"), c=row(), d=row(), e=row())
    sources["b"]["primary"] = []
    groups = [dict(group_id="a", members=["a", "b"], controls=[])]
    prior = [
        dict(members=["b", "c"], reasons=["equipment"]),
        dict(members=["c", "d"], reasons=["face_ink"]),
    ]
    shipping = split.shipments(sources, groups, prior)
    assert shipping == dict(a="a", b="a", c="a", d="d", e="e")
    isolation, _ = split.isolation(sources, shipping, prior, {}, {}, [])
    assert isolation == dict(a="a", b="a", c="a", d="a", e="e")
    with pytest.raises(ValueError, match="Incomplete original"):
        split.shipments(sources, [], prior)
    with pytest.raises(ValueError, match="endpoint"):
        split.components(sources, [("a", "missing")])


def test_no_edges_from_null_or_identical_terms():
    sources = {x: row() for x in "ab"}
    for r in sources.values():
        r["repeats"] = [1]
    result = split.shipments(sources, [], [])
    assert result == {"a": "a", "b": "b"}
    assert split.components(sources, [("a", "b")]) == split.components(
        reversed(sources), [("b", "a")]
    )


def test_held_neighbor_and_prior_proxy_never_reach_development():
    sources = dict(a=row("train"), b=row("train"), c=row("held"), d=row())
    sources["c"]["primary"] = []
    proxy = dict(cohort="core", family_group_id="archive")
    baseline = {"a": proxy, "b": proxy}
    matches = [dict(left=("b", 0), right=("c", 0))]
    assignments = split.split_rows(
        sources,
        baseline,
        {("a", 0): dict(split="train"), ("d", 0): dict(split="expansion")},
        {},
        [],
        set(),
        set(),
        {s: s for s in sources},
        [dict(sha256="d", page_index=0, unique_heading_locations=2)],
        matches,
    )
    assert assignments["a"]["direct_boundary_hits"] == []
    assert assignments["a"]["isolation_boundaries"] == ["held"]
    assert assignments["a"]["disposition"] == "boundary_review"
    assert assignments["b"]["direct_boundary_hits"] == ["held"]
    assert assignments["c"]["disposition"] == "control"
    assert assignments["d"]["disposition"] == "sparse_review"
    assert all(not x["development_eligible"] for x in assignments.values())


def test_arms_are_disjoint_deterministic_and_exclude_seen_and_mixed_blocks():
    groups = dict(a=["a", "b"], c=["c"], d=["d"], e=["e", "f"], g=["g", "h"], i=["i"])
    sources = {s: row() for s in "abcdefghi"}
    sources["f"]["origin"] = "local"
    arms = split.reserve(groups, sources, set("acdeg"), {"h"})
    assert set(arms) == {"a", "c", "d"}
    assert set(arms.values()) == {"acceptance_reserve", "transfer_reserve", "development"}
    assert split.reserve(dict(reversed(list(groups.items()))), sources, set("acdeg"), {"h"}) == arms


@pytest.mark.parametrize("flag", ["prior_record", "r34_direct", "benchmark24"])
def test_arm_validator_rejects_exposed_reserve(flag):
    record = dict(
        disposition="transfer_reserve",
        isolation_group_id="q",
        training_approved=False,
        development_eligible=False,
        cohort="maritime",
        origin="upstream",
        prior_record=False,
        r34_direct=False,
        benchmark24=False,
        isolation_boundaries=[],
    )
    record[flag] = True
    with pytest.raises(ValueError, match="Exposed reserve"):
        split.validate({"q": record}, [], [], [], [])


def test_rider_must_follow_owner_and_preserve_scope():
    source = dict(
        group_id="a",
        split_group_id="a",
        isolation_group_id="a",
        family_group_id=None,
        disposition="development",
        development_eligible=True,
        training_approved=False,
        cohort="maritime",
    )
    sources = {"a": source, "b": dict(source)}
    page = dict(
        sha256="b",
        page_index=2,
        split="expansion",
        group_id="a",
        role="R",
        owner=["a", 1],
        use="bill",
        training_approved=False,
    )
    assert split.project(page, sources)["owner"] == ["a", 1]
    sources["b"]["split_group_id"] = "b"
    with pytest.raises(ValueError, match="Detached rider"):
        split.project(page, sources)
    with pytest.raises(ValueError, match="permission"):
        split.project({**page, "training_approved": True}, sources)


def test_repeated_heading_does_not_vote_twice():
    result = dict(
        width=100,
        height=100,
        lines=[
            dict(text=text, bbox=[20, y, 25, y + 3])
            for text, y in (("SHIPPER", 2), ("SHIPPER", 40), ("Consignee", 48))
        ],
    )
    headings, points = faces.signature(result)
    assert headings == ("shipper", "consignee")
    assert {name for name, x, y in points} == {"consignee"}


def test_form_signals_separate_ink_heading_and_geometry():
    marks = {(str(i), i, i % 2) for i in range(4)}
    headings = [("a", "b", "c", "d"), ("a", "b", "c", "x"), ()]
    vec = np.asarray([[1.0, 0.0], [0.91, np.sqrt(1 - 0.91**2)], [0.0, 1.0]])
    assert list(faces.match(vec, headings, [marks, set(), marks])) == [
        (0, 1, "face_and_headings", 0),
        (0, 2, None, 4),
    ]
    assert list(faces.match(vec[:1].repeat(2, axis=0), [(), ()], [set(), set()])) == [
        (0, 1, "face_ink", 0)
    ]
    column = {(str(i), 0, i) for i in range(6)}
    assert not list(faces.spatial_pairs([column, column]))
    # Four shared headings among many more is insufficient.
    assert not list(faces.spatial_pairs([marks, marks | column]))


def test_wrong_raster_or_changed_capture_rejected(tmp_path):
    p = tmp_path / "page.json"
    r = tmp_path / "raster.png"
    raw = io.BytesIO()
    Image.new("L", (20, 30)).save(raw, "PNG")
    r.write_bytes(raw.getvalue())
    p.write_text(json.dumps(dict(result=dict(width=20, height=31, lines=[]))))
    view = faces.View(p, sha(p.read_bytes()), r, sha(r.read_bytes()), "F")
    with pytest.raises(ValueError, match="mismatch"):
        faces.capture(view)
    p.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Changed input"):
        faces.capture(view)


def test_suppressed_copy_cannot_reappear_in_reserve():
    records = {"a": dict(disposition="excluded"), "b": dict(disposition="acceptance_reserve")}
    inventory = [dict(sha256=x, pixel_sha256="shared") for x in "ab"]
    with pytest.raises(ValueError, match="Reserve artwork"):
        split.guard_reserve_pixels(records, inventory)
    inventory[1]["pixel_sha256"] = "different"
    split.guard_reserve_pixels(records, inventory)
