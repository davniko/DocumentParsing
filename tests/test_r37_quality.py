"""Public miniature cases for the maritime source release. No corpus paths needed."""

import json
from copy import deepcopy

import pytest

from scripts.r37_quality import evidence as ev
from scripts.r37_quality import observations, project, release, scope
from scripts.r37_rebuild.triage import digest


def tables():
    history, baseline, local = {}, {}, {}
    for s, split in (("a", "train"), ("b", "val"), ("c", "train")):
        history[s] = dict(
            sha256=s, split=split, family_group_id=s, original=s, training_approved=False
        )
        baseline[s] = dict(history[s], staged_sha256=s + "staged", source_document_id=s + "id")
        local[s] = dict(cohort=split, path=s, pages=2)
    excluded = dict(
        baseline["c"], recommendation="exclude_test", original_path="c", check_replacement=None
    )
    return dict(
        history=history,
        baseline=baseline,
        local=local,
        historical_checks={"a": {}},
        decisions={"c": excluded},
        riders=[],
        groups=[],
    )


def test_removal_preserves_splits_and_priorities():
    t = tables()
    sources = scope.apply_scope(t)
    assert set(sources) == {"a", "b"}
    assert sources["a"]["priority"] and not sources["b"]["priority"]
    assert sources["b"]["split"] == "val" and len(t["history"]) == 3


@pytest.mark.parametrize(
    "where,src,key,value",
    [
        ("baseline", "a", "source_document_id", "cid"),
        ("baseline", "a", "staged_sha256", "cstaged"),
        ("history", "b", "split", "train"),
        ("decisions", "c", "split", "val"),
        ("decisions", "c", "original_path", "a"),
        ("decisions", "c", "training_approved", True),
        ("decisions", "c", "recommendation", "allow"),
        ("local", "c", "cohort", "val"),
        ("local", "a", "path", "b"),
    ],
)
def test_bad_identity_or_split(where, src, key, value):
    t = tables()
    t[where][src][key] = value
    with pytest.raises(ValueError):
        scope.apply_scope(t)


def test_family_crosses_splits():
    t = tables()
    for source in ("baseline", "history"):
        t[source]["b"]["family_group_id"] = "a"
    with pytest.raises(ValueError):
        scope.apply_scope(t)


def test_published_receipt(tmp_path):
    t = {"test": [{"id": 1}]}
    folder = tmp_path / "release"
    expected = scope.write_release("dry", folder, t, {})
    assert not folder.exists()
    for mode in ("publish", "publish", "verify"):
        assert scope.write_release(mode, folder, t, {}) == expected
    with pytest.raises(ValueError, match="receipt"):
        scope.write_release("verify", folder, t, {"changed": True})
    (folder / "test.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="mismatch"):
        scope.write_release("verify", folder, t, {})


def review(s="a", **fields):
    return dict(sha256=s, reason="checked", **fields)


@pytest.mark.parametrize("roles", ["", "F", "FU", "FX", "FRR"])
def test_historical_review_needs_all_ordinals(roles):
    with pytest.raises(ValueError):
        ev.read_history([review(roles=roles, rotate={})], {"a": {"pages": 2}})


def test_history_and_expansion():
    h = review(roles="FL", rotate={"1": 180})
    assert ev.read_history([h], {"a": {"pages": 2}}) == {"a": h}
    with pytest.raises(ValueError):
        ev.read_history([], {"a": {"pages": 2}})
    x = review(page_index=0, decision="partial", rotate={})
    expected = {("a", 0): dict(indices=[0], scope="partial_face")}
    assert ev.read_expansion([x], expected)[("a", 0)] == x
    for bad in (
        dict(x, decision="candidate"),
        dict(x, rotate={"1": 90}),
        dict(x, page_index=False),
    ):
        with pytest.raises(ValueError):
            ev.read_expansion([bad], expected)


@pytest.mark.parametrize("turn", [{"1": 90}, {"00": 90}, {"0": 45}, {"0": True}, {"0": "90"}])
def test_invalid_turn(turn):
    with pytest.raises(ValueError):
        ev.collect_turns([review(rotate=turn)], {"a": 1})


def test_double_turn():
    turn = review(rotate={"0": 270})
    assert ev.collect_turns([turn], {"a": 1}) == {("a", 0): 270}
    with pytest.raises(ValueError):
        ev.collect_turns([turn, turn], {"a": 1})


def test_identities():
    a = review(decision="alternate", peers=["b"])
    b = review("b", decision="representative", peers=["a"])
    assert ev.read_identity([a, b], {"a": {}, "b": {}}, {"a"})["b"] == b
    with pytest.raises(ValueError, match="representative"):
        ev.read_identity([a], {"a": {}, "b": {}}, {"a"})
    other = review(page_index=1, decision="distinct", reference_ids=["b"])
    for refs in ([], ["a"], ["b", "b"]):
        with pytest.raises(ValueError):
            ev.read_restricted([dict(other, reference_ids=refs)], {("a", 1)}, {"b"})
    assert ev.read_restricted([other], {("a", 1)}, {"b"})[("a", 1)] == other


def test_individual_face_alias_no_chain_or_rider():
    h = {s: {"roles": "FR"} for s in "abc"}
    r = review(page_index=0, peer_sha256="b", peer_page_index=0)
    assert ev.read_aliases([r], h)[("a", 0)] == r
    for rows in ([dict(r, peer_page_index=1)], [r, dict(r, sha256="b", peer_sha256="c")]):
        with pytest.raises(ValueError):
            ev.read_aliases(rows, h)


def test_component_connects_new_peer_to_existing_group_and_rider():
    t = tables()
    t["groups"] = [dict(group_id="a", members=["a", "x"])]
    t["riders"] = [dict(parent=["x", 0], page=["y", 0])]
    (g,) = ev.groups(t, {}, {}, {}, [review(peer="b")])
    assert g["members"] == ["a", "b", "x", "y"] and g["restricted"] == ["b"]
    assert project.isolation("b", "val", {"b": g}) == ("a", True)
    with pytest.raises(ValueError):
        list(ev.groups(t, {}, {}, {}, [review(peer="c")]))


def test_blocks_retain_discontinuous_pages_and_skip_copies():
    assert list(project.blocks("ARRFCRBLDFR")) == [
        (3, [3, 5, 7], "FRL", [4]),
        (9, [9, 10], "FR", []),
    ]
    assert not list(project.blocks("RROT"))


def page(s, index, role):
    return dict(
        sha256=s,
        page_index=index,
        role=role,
        raster_sha256=f"{s}{index}",
        clockwise_degrees=0,
        page_sha256=f"{s}{index}ocr",
        nonblank_lines=1,
    )


def historical(roles="FR", identity=None, integrity=None, partial=False, parser=False):
    pages = {("a", i): page("a", i, c) for i, c in enumerate(roles)}
    reviews = dict(
        history={"a": dict(roles=roles)},
        identity={"a": dict(decision=identity)} if identity else {},
        integrity={"a": dict(decision=integrity)} if integrity else {},
        aliases={},
        numbering={("a", 0): dict(decision="partial")} if partial else {},
    )
    src = {"a": dict(sha256="a", split="train")}
    rows = list(
        project.historical_blocks(
            src["a"], reviews["history"]["a"], pages, {}, reviews, dict(parser_holds=parser)
        )
    )
    return rows, src, pages, reviews


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({}, "train_refinement"),
        ({"partial": True}, "partial"),
        ({"integrity": "structure"}, "structure_only"),
        ({"identity": "alternate"}, "quarantine"),
        ({"identity": "sandbox"}, "quarantine"),
        ({"integrity": "test"}, "quarantine"),
        ({"roles": "FLT", "integrity": "structure"}, "quarantine"),
        ({"parser": True}, "quarantine"),
    ],
)
def test_historical_queues(kwargs, expected):
    records, src, pages, reviews = historical(**kwargs)
    assert records[0]["queue"] == expected
    assert ("a", 0) in project.verify_bills(records, src, pages, reviews, {}, {})


@pytest.mark.parametrize(
    "case", ["order", "loss", "reuse", "empty", "digest", "split", "role", "pixels", "approval"]
)
def test_bill_mismatch_fails(case):
    records, src, pages, reviews = historical("FRFR")
    if case == "order":
        records[0]["members"].reverse()
    elif case == "loss":
        records.pop()
    elif case == "reuse":
        records[1]["members"][1] = records[0]["members"][1]
    elif case == "empty":
        pages["a", 1]["nonblank_lines"] = 0
    elif case == "digest":
        pages["a", 1]["page_sha256"] = "other"
    elif case == "split":
        records[0]["split"] = "val"
    elif case == "role":
        pages["a", 1]["role"] = "L"
    elif case == "pixels":
        records[1]["members"][1]["raster_sha256"] = pages["a", 3]["raster_sha256"] = "a1"
    else:
        records[0]["training_approved"] = True
    with pytest.raises(ValueError):
        project.verify_bills(records, src, pages, reviews, {}, {})


def test_separate_rider_and_protected_hold():
    k = ("x", 0)
    pages = {k: page("x", 0, "F"), ("x", 1): page("x", 1, "L"), ("y", 1): page("y", 1, "R")}
    origin = dict(
        sha256="x",
        page_index=0,
        roles="FR",
        indices=[0, 1],
        scope="historical_challenge",
        risks=[],
        copy_faces=[],
        restricted_group_alert=True,
        members=[pages[k], pages["x", 1]],
    )
    original = deepcopy(origin)
    reviews = dict(
        history={},
        aliases={},
        expansion={k: {"decision": "candidate"}},
        overrides={k: {"roles": "FL"}},
    )
    child = {k: ("y", 1)}
    with pytest.raises(ValueError, match="restricted"):
        project.expansion_block(origin, pages, {}, reviews, child)
    item = project.expansion_block(
        origin, pages, {"x": dict(group_id="x", restricted=["a"])}, reviews, child
    )
    assert item["queue"] == "quarantine" and origin == original
    assert "verify_provenance_before_using_facts" in item["concerns"]
    assert project.verify_bills([item], {}, pages, reviews, {k: origin}, child) == set(pages)
    with pytest.raises(ValueError):
        project.verify_bills([item], {}, pages, reviews, {k: origin}, {})


def test_verified_expansion_page(tmp_path):
    path = tmp_path / "ocr"
    row = page("x", 0, "F")
    path.write_text(json.dumps(dict(row, result={"lines": [1]}, raster_path="ras")))
    row.update(path=str(path), page_sha256=digest(path), lines=1)
    assert observations.expansion_page(row)["raster_path"] == "ras"
    for wrong in (dict(row, page_index=1), dict(row, raster_sha256="else"), dict(row, lines=2)):
        with pytest.raises(ValueError):
            observations.expansion_page(wrong)
    path.write_text("changed")
    with pytest.raises(ValueError):
        observations.expansion_page(row)


def test_booking_pair_is_bound_to_retired_train_amendment():
    t = tables()
    t["refinement"] = []
    t["faces"] = []
    t["decisions"] = {}
    for s, x in (("a", "u"), ("c", "v")):
        t["decisions"][s] = dict(kind="booking", split="train", check_replacement=[x, 0])
        t["faces"].append(
            dict(
                sha256=x, page_index=0, scope="archived_booking", adjudication=dict(members=[s, x])
            )
        )
    assert set(release.proposals(t)) == {("u", 0), ("v", 0)}
    t["decisions"]["a"]["split"] = "val"
    with pytest.raises(ValueError):
        release.proposals(t)
