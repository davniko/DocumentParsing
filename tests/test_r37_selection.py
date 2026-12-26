"""Contract checks for the source selection after the R37 quality review."""

import hashlib
import json
from zipfile import ZipFile

import pytest

from scripts.r37_selection import policy, release


def face(queue="train_refinement", **changes):
    base = dict(
        sha256="a",
        page_index=0,
        split="train",
        queue=queue,
        restricted=False,
        concerns=[],
        members=[dict(role="F")],
    )
    return {**base, **changes}


def notes():
    return dict(
        integrity={}, provenance={}, supplement={}, partial={}, parser={"parser": dict(sha256="a")}
    )


@pytest.mark.parametrize(
    "change",
    [
        {"reason": " "},
        {"decision": "unknown"},
        {"page_index": False},
        {"page_index": 1},
        {"sha256": "b"},
        {"extra": 1},
    ],
)
def test_review_must_match_exact_address_and_scope(change):
    row = dict(sha256="a", page_index=0, reason="verified", decision="local")
    with pytest.raises(ValueError):
        policy.panel([{**row, **change}], {("a", 0)}, {"local"})


def test_group_reaches_control_through_excluded_file_and_preserves_old_links():
    sources = {"a": {"cohort": "train"}, "b": {"cohort": "other"}, "c": {"cohort": "held"}}
    prior = [{"group_id": "b", "members": ["b", "c"]}]
    new = [{"sha256": "a", "peer": "b", "reason": "order"}]
    (group,) = policy.connected(prior, new, sources)
    assert group == dict(group_id="a", members=list("abc"), controls=["c"], train=["a"], val=[])
    assert policy.disposition(face(), notes(), group) == ("exclude", "new_boundary")
    assert policy.disposition(face(restricted=True), notes(), group) == (
        "exclude",
        "prior_boundary",
    )
    assert policy.blocked("expansion", group)
    for peer, source in [("a", "b"), ("a", "a"), ("z", "b")]:
        with pytest.raises(ValueError):
            list(
                policy.connected(
                    prior, [*new, dict(sha256=source, peer=peer, reason="id")], sources
                )
            )


def test_validation_never_becomes_training_and_mixed_groups_are_blocked():
    group = dict(train=[], val=["a"], controls=[])
    assert not policy.blocked("val", group)
    assert policy.blocked("train", group)
    assert policy.blocked("expansion", group)
    group["train"].append("b")
    assert all(policy.blocked(sp, group) for sp in policy.SPLITS)
    with pytest.raises(ValueError, match="isolation"):
        policy.disposition(face(restricted=True), notes(), None)


def test_partial_must_have_exact_pair_and_provenance_takes_priority():
    data = notes()
    key = ("a", 0)
    partial = face("partial")
    data["partial"][key] = dict(decision="local", issue="missing_content")
    assert policy.disposition(partial, data, None) == ("local", "missing_content")
    data["partial"][key] = dict(decision="candidate", issue="numbering")
    with pytest.raises(ValueError, match="numbered pair"):
        policy.disposition(partial, data, None)
    partial["members"].append(dict(role="L"))
    assert policy.disposition(partial, data, None) == ("bill", "numbering_resolved")
    data["provenance"][key] = dict(decision="unverified")
    data["integrity"][key] = dict(decision="visible")
    assert policy.disposition(partial, data, None) == ("local", "unverified_and_partial")
    assert policy.disposition(face(), data, None) == ("local", "unverified")
    for choice, use in [("fixed", "fixed"), ("exclude", "exclude")]:
        data["integrity"][key]["decision"] = choice
        assert policy.disposition(face(), data, None)[0] == use


def test_additional_reviews_and_quarantine():
    data = notes()
    assert policy.disposition(face(), data, None) == ("bill", "retained")
    data["supplement"][("a", 0)] = dict(issue="attachment")
    assert policy.disposition(face(), data, None) == ("local", "attachment")
    assert policy.disposition(face("structure_only"), data, None)[0] == "exclude"
    assert policy.disposition(face("quarantine"), data, None)[0] == "exclude"
    conflict = face("quarantine", concerns=["parser_conflict"])
    assert policy.disposition(conflict, data, None) == ("local", "rendered_face_only")
    for change in [
        dict(page_index=1),
        dict(sha256="z"),
        dict(concerns=["parser_conflict", "test"]),
        dict(members=[{}, {}]),
    ]:
        with pytest.raises(ValueError, match="parser"):
            policy.disposition({**conflict, **change}, data, None)


def occurrence(s, role="L", split="train", use="bill"):
    return dict(
        sha256=s,
        page_index=0,
        original_raster_sha256="hash",
        raster_sha256="frame",
        role=role,
        split=split,
        use=use,
        owner=[s, 0],
        group_id=None,
        training_approved=False,
    )


def test_terms_only_repeats_and_reservations():
    sources = {
        s: {"cohort": cohort}
        for s, cohort in zip("abcd", ["train", "other", "val", "hard"], strict=True)
    }
    inventory = {(s, 0): dict(pixel_sha256="same", raster_sha256="hash") for s in sources}
    train = occurrence("a")
    expansion = occurrence("b", split="expansion")
    val = occurrence("c", split="val")
    pages = [expansion, train, val]
    policy.artwork(pages, inventory, sources)
    assert [p["artwork"] for p in pages] == ["reserved"] * 3
    del inventory["d", 0]
    policy.artwork(pages, inventory, sources)
    assert [p["artwork"] for p in pages] == ["reserved", "reserved", "primary"]
    with pytest.raises(ValueError, match="Protected"):
        policy.artwork([occurrence("a", "R")], inventory, sources)
    del inventory["c", 0]
    policy.artwork(pages[:2], inventory, sources)
    assert [p["artwork"] for p in pages[:2]] == ["repeat", "primary"]
    with pytest.raises(ValueError, match="Duplicate active"):
        policy.artwork([train, occurrence("b", "F", "expansion")], inventory, sources)
    with pytest.raises(ValueError, match="frame"):
        policy.artwork([dict(train, original_raster_sha256="stale")], inventory, sources)


def test_work_page_resolves_owner_and_only_exposes_safe_parser_render():
    p = dict(occurrence("a", "F", use="local"), artwork="primary", original_pixel_sha256="x")
    r = dict(
        face("quarantine"),
        use="local",
        basis="rendered_face_only",
        occurrences=[p],
        group_id=None,
        complete_document_verified=False,
        training_approved=False,
    )
    sources = {"a": dict(cohort="train", pages=1, path="raw")}
    inputs = {
        ("a", 0): dict(
            source_path="raw",
            path="ocr",
            archive=None,
            raster_path="validated",
            parser_holds=["conflict"],
        )
    }
    (page,) = release.work_pages(
        [p, dict(p, artwork="reserved"), dict(p, artwork="repeat")], inputs
    )
    assert page["source_path"] is None and page["raster_only"]
    release.verify_lists([r], [], [page], sources, {})
    for change in [
        dict(owner=None),
        dict(use="bill"),
        dict(role="L"),
        dict(group_id="z"),
        dict(training_approved=True),
        dict(raster_only=False, source_path="raw"),
        dict(source_path="raw"),
        dict(artwork="repeat"),
    ]:
        with pytest.raises(ValueError):
            release.verify_lists([r], [], [{**page, **change}], sources, {})
    with pytest.raises(ValueError, match="Lost"):
        release.verify_lists([r], [], [], sources, {})


def test_reference_blocked_even_if_review_selected(monkeypatch):
    monkeypatch.setattr(release, "source_table", lambda _: [])
    refs = {"structural": {"a": dict(origin="historical", usable_indices=[0])}}
    with pytest.raises(ValueError, match="Protected structural"):
        list(release.references(refs, {}, {"a": {"cohort": "val"}}, {}))


def test_ledger_separates_mixed_records_and_never_restores_a_removal():
    sources = {"a": dict(cohort="train", pages=3), "b": dict(cohort="other", pages=1)}
    records = [dict(face(), use="bill"), dict(face(page_index=1), use="exclude")]
    p = dict(occurrence("a", "F"), artwork="primary")
    rows = list(release.source_index(sources, {"b"}, {}, records, [p], {}))
    assert rows[0]["starts"] == [dict(page_index=0, use="bill"), dict(page_index=1, use="exclude")]
    assert rows[0]["primary"] == [dict(page_index=0, use="bill")]
    assert not rows[1]["primary"] and rows[1]["origin"] == "upstream"
    with pytest.raises(ValueError, match="removal"):
        list(release.source_index(sources, {}, {}, records, [p], {"a": {}}))


@pytest.mark.parametrize("archived", [True, False])
def test_consumer_verifies_original_index_and_ocr_source(tmp_path, archived):
    file = tmp_path / "page"
    archive = tmp_path / "data.zip"
    payload = dict(page_index=3, result={"lines": [{"text": "entry"}, {"text": "   "}]})
    if archived:
        payload.update(source_sha256="staged", raster=dict(raster_sha256="frame"))
        with ZipFile(archive, "w") as z:
            z.writestr(file.name, json.dumps(payload))
    else:
        payload.update(sha256="original", raster_sha256="frame")
        file.write_text(json.dumps(payload))
    p = dict(
        sha256="original",
        page_index=3,
        raster_sha256="frame",
        nonblank_lines=1,
        archive=str(archive) if archived else None,
        path=file.name if archived else str(file),
        page_sha256=hashlib.sha256(json.dumps(payload).encode()).hexdigest(),
    )
    baseline = {"original": {"staged_sha256": "staged"}, "other": {"staged_sha256": "stale"}}
    release.verify_observations([p], baseline)
    for change in (
        dict(page_index=0),
        dict(nonblank_lines=2),
        dict(sha256="other"),
        dict(raster_sha256="wrong"),
        dict(page_sha256="stale"),
    ):
        with pytest.raises(ValueError):
            release.verify_observations([{**p, **change}], baseline)
