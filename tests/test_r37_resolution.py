"""Small public fixtures for the third round of generator data review."""

import hashlib
from copy import deepcopy

import pytest

from scripts.r37_rebuild.local import lines
from scripts.r37_resolution import decisions as d
from scripts.r37_resolution import readings as rd
from scripts.r37_resolution import reference as ref
from scripts.r37_resolution import release


def vote(s="a", decision="distinct", peers=()):
    return dict(
        sha256=s, page_index=0, reason="checked", lines=[1], decision=decision, peers=list(peers)
    )


def pair(*items, panel="overlap"):
    return dict(panel=panel, readings=list(items))


def source(s="a", q="identity_hold", cohort="maritime"):
    return dict(
        sha256=s, queue=q, cohort=cohort, blocks=[dict(face=0)], first_queue="compare_identity"
    )


def test_reader_panel():
    good = vote(decision="related", peers=["b"])
    assert rd.validate([good], {("a", 0)}, {"a", "b"}, {("a", 0): ["", "bill"]}) == {("a", 0): good}


@pytest.mark.parametrize(
    "change",
    [
        dict(page_index=False),
        dict(page_index=1),
        dict(lines=[]),
        dict(lines=[0]),
        dict(lines=[-1]),
        dict(lines=[1, 1]),
        dict(lines=[True]),
        dict(lines=[2]),
        dict(peers=["a"]),
        dict(peers=["q"]),
        dict(peers=["b", "b"]),
        dict(decision="unknown"),
        dict(decision="same"),
        dict(decision="related"),
        dict(reason="free text"),
        dict(unexpected="entry"),
    ],
)
def test_bad_reading(change):
    with pytest.raises(ValueError):
        rd.validate([{**vote(), **change}], {("a", 0)}, {"a", "b"}, {("a", 0): ["  ", "bill"]})


@pytest.mark.parametrize("records", [[], [vote(), vote()], [vote("b"), vote()]])
def test_no_panel_substitution(records):
    with pytest.raises(ValueError):
        rd.validate(records, {("a", 0), ("b", 0)}, {"a", "b"}, {("a", 0): ["", "bill"]})


@pytest.mark.parametrize(
    "q,fmt,panel",
    [
        ("identity_hold", "pdf", "overlap"),
        ("identity_hold", "image", "image"),
        ("observation_hold", "image", "image"),
        ("reference_or_repeat_hold", "pdf", "repeat"),
        ("authenticity_hold", "pdf", "origin"),
        ("prior_refinement", "pdf", None),
        ("test_network_hold", "pdf", None),
    ],
)
def test_reader_assignment(q, fmt, panel):
    assert rd.panel(source(q=q), fmt) == panel


@pytest.mark.parametrize(
    "panel,other,expected",
    [
        ("origin", "distinct", "historical_challenge"),
        ("overlap", "related", "pdf"),
        ("image", "distinct", "image"),
        ("origin", "unclear", "origin_unresolved"),
        ("repeat", "unclear", "identity_unresolved"),
        ("image", "same", "overlap_hold"),
        ("image", "unsuitable", "quality_hold"),
    ],
)
def test_one_negative_stops_ordinary_route(panel, other, expected):
    assert (
        d.disposition(source(), pair(vote(), vote(decision=other), panel=panel), None) == expected
    )


def test_controls_and_history():
    p = pair(vote(), vote())
    assert d.disposition(source(cohort="dummy"), p, None) == "historical_challenge"
    assert d.disposition(source(q="test_network_hold"), None, None) == "test_hold"
    assert d.disposition(source(q="prior_refinement"), None, None) == "previous"


def group():
    return dict(members=["a", "b"], sha256="a", scope="edition", keep="b", reason="same_render")


def evidence():
    return {
        (s, 0): pair(vote(s, "same", [t]), vote(s, "same", [t]))
        for s, t in [("a", "b"), ("b", "a")]
    }


def test_select_only_one_edition_or_link_multiple_forms():
    sources = {s: source(s) for s in "ab"}
    pairs = evidence()
    g = d.adjudications([group()], sources, pairs, {})
    assert [d.disposition(sources[s], pairs[s, 0], g[s]) for s in "ab"] == [
        "alternate_edition",
        "edition",
    ]
    g = d.adjudications([{**group(), "scope": "linked", "keep": None}], sources, pairs, {})
    assert {d.disposition(sources[s], pairs[s, 0], g[s]) for s in "ab"} == {"linked_forms"}


def test_archived_booking_stays_outside_expansion():
    booking = {**group(), "scope": "archived_booking", "keep": None}
    pairs = evidence()
    g = d.adjudications(
        [booking], {"a": source()}, pairs, {"b": dict(status="off_target_cover", split="train")}
    )
    assert d.disposition(source(), pairs["a", 0], g["a"]) == "archived_booking"
    with pytest.raises(ValueError):
        d.adjudications(
            [booking], {"a": source()}, pairs, {"b": dict(status="off_target_cover", split="val")}
        )


@pytest.mark.parametrize(
    "mistake", ["reference", "contradiction", "missing", "duplicate", "other_peer", "invalid_keep"]
)
def test_group_rejects_mistakes(mistake):
    g = group()
    records = [g]
    sources = {s: source(s) for s in "ab"}
    pairs = evidence()
    if mistake == "reference":
        sources.pop("b")
    elif mistake == "contradiction":
        pairs["a", 0]["readings"][0]["decision"] = "distinct"
    elif mistake == "missing":
        pairs["a", 0]["readings"][0]["peers"] = []
    elif mistake == "other_peer":
        pairs["a", 0]["readings"][0]["peers"].append("validation")
    elif mistake == "duplicate":
        records.append(g)
    else:
        g["keep"] = "c"
    with pytest.raises(ValueError):
        d.adjudications(records, sources, pairs, {})


def test_transitive_split_alert_and_ancillary_contact():
    refs = {
        s: dict(cohort=q)
        for s, q in zip("abcd", ["maritime", "train", "protected", "val"], strict=True)
    }
    peers = {("a", 0): pair(vote("a", "related", ["b"]), vote("a", "distinct", ["d"]))}
    (g,) = d.peer_groups(peers, [], [dict(left=["b", 0], right=["c", 0], relation="same")], refs)
    assert g == dict(
        group_id="a",
        members=list("abc"),
        restricted_peers=["c"],
        train_peers=["b"],
        training_approved=False,
    )


def test_legal_append_only(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "INPUT", tmp_path)
    src = {"a": {**source(), "codes": "FR?"}}

    def check(code):
        (tmp_path / "tails.jsonl").write_bytes(
            lines([dict(sha256="a", codes=code, reason="checked")])
        )
        return d.legal_sheets(src)

    assert check("FRL")["a"]["codes"] == "FRL"
    for code in ("FRR", "FLL", "FR", "FRA"):
        with pytest.raises(ValueError):
            check(code)


def block(s="a", pixel="p"):
    return dict(
        sha256=s,
        scope="pdf",
        training_approved=False,
        complete_document_verified=False,
        indices=[0],
        roles="F",
        page_index=0,
        members=[dict(sha256=s, page_index=0, pixel_sha256=pixel, external_exact=[])],
    )


def test_strict_duplicate_checks():
    a, b = block(), block("b")
    p = {(s, 0): k["members"][0] for s, k in zip("ab", [a, b], strict=True)}
    assert d.check_members([a], p, p, {}) == {"p"}
    with pytest.raises(ValueError, match="Duplicate"):
        d.check_members([a, b], p, p, {})
    with pytest.raises(ValueError, match="reference"):
        d.check_members([a], {("a", 0): p["a", 0]}, p, {})
    p["b", 0]["external_exact"] = [["a", 0]]
    with pytest.raises(ValueError, match="exact"):
        d.check_members([b], p, p, {})
    assert d.check_members([b], p, p, {"b": group()}) == {"p"}
    p["b", 0]["external_exact"].append(["protected", 0])
    with pytest.raises(ValueError, match="exact"):
        d.check_members([b], p, p, {"b": group()})


@pytest.mark.parametrize(
    "change",
    [
        dict(training_approved=True),
        dict(complete_document_verified=True),
        dict(scope="quality_hold"),
        dict(roles="R"),
        dict(indices=[1]),
        dict(members=[]),
    ],
)
def test_invalid_candidate(change):
    a = block()
    p = {("a", 0): a["members"][0]}
    with pytest.raises(ValueError):
        d.check_members([{**a, **change}], p, p, {})


def test_embedded_link_and_ordinal():
    assert list(ref.spans("  ABCD1234-12  ABCD123 A123456  0000/LONGTEXT")) == [
        hashlib.sha256(b"abcd1234").hexdigest()
    ]
    r = block()
    source_row = dict(source="file", queue="q", codes="F")
    r.update(source="file", queue="q")
    pages = {("a", 0): deepcopy(r["members"][0])}
    release.verify_block(("a", 0), r, source_row, pages)
    r["members"][0]["page_index"] = 1
    with pytest.raises(ValueError, match="observation"):
        release.verify_block(("a", 0), r, source_row, pages)


def test_preserve_partial_face_review_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(rd, "INPUT", tmp_path)
    row = dict(sha256="s", page_index=0, reason="missing_list", lines=[0], scope="partial_face")
    (tmp_path / "scope.jsonl").write_bytes(lines([row]))
    src = {"s": dict(queue="unresolved", codes="?", readings=[dict(codes="A"), dict(codes="F")])}
    assert rd.scope(src, {("s", 0): ["Waybill"]}) == {"s": row}
    src["s"]["readings"][0]["codes"] = "B"
    with pytest.raises(ValueError):
        rd.scope(src, {("s", 0): ["Waybill"]})


def test_history_preserves_split_and_separates_test_text(tmp_path, monkeypatch):
    monkeypatch.setattr(rd, "INPUT", tmp_path)
    warning = dict(sha256="x", page_index=0, reason="test_as_goods_and_transfer_log", lines=[0])
    (tmp_path / "historical.jsonl").write_bytes(lines([warning]))
    m = {s: dict(split="train", label_source="silver", family_group_id=s) for s in "xy"}
    v = {
        s: dict(
            split="train",
            sha256=s,
            parser_holds=[],
            sandbox_review_sources=[],
            test_language=["test"],
            wrong_ocr_joins=[],
            changed_pixels=[],
            cover_repeat_signals=[],
        )
        for s in "xy"
    }
    text = {("x", 0): ["TEST"], ("y", 0): ["Inspection test"]}
    a, b = list(rd.historical(m, v, {}, text))
    assert a["tasks"] == [warning["reason"]] and b["tasks"] == []
    m["y"]["split"] = "val"
    with pytest.raises(ValueError):
        list(rd.historical(m, v, {}, text))


def test_unindexed_page_reference_link_coverage(tmp_path, monkeypatch):
    tmp = tmp_path / "ref"
    tmp.write_bytes(
        lines([dict(sha256="x", page_index=1, matches=[dict(token="id", addresses=[["y", 0]])])])
    )
    monkeypatch.setattr(ref, "FILE", tmp)
    monkeypatch.setattr(release, "REFERENCE", hashlib.sha256(tmp.read_bytes()).hexdigest())
    signals = {("y", 0): dict(fragments={"id": 1})}
    physical = {("x", 1): {}, ("y", 0): {}}
    assert release.reference_links(physical, signals, signals) == {("y", 0): {("x", 1)}}
    with pytest.raises(ValueError):
        release.reference_links({}, signals, signals)
    tmp.write_bytes(b"")
    with pytest.raises(ValueError, match="digest"):
        release.reference_links(physical, signals, signals)


def test_offline_card_separates_frames_and_riders(monkeypatch):
    from scripts import index_r37_resolution as index

    monkeypatch.setattr(index, "relative", str)
    monkeypatch.setattr(index, "link", lambda target, label: f"{target} {label}")
    page = dict(sha256="s", page_index=1, ocr_path="original.json")
    rider = dict(sha256="t", page_index=0, ocr_path="rider.json")
    item = dict(
        **page,
        source="document",
        pool="local",
        roles="F",
        members=[page],
        risks=["check_frame"],
        special=None,
        legal_review=None,
        adjudication=None,
        comparison_group="x",
        review=None,
        upright=dict(path="upright.json", raster_path="upright.png"),
        restricted_group_alert=True,
        scaled=True,
    )
    views = {("s", 1): dict(preview="face.jpg"), ("t", 0): dict(preview="rider.jpg")}
    card = index.card(item, views, {("s", 1): [rider]})
    for token in (
        "Upright OCR",
        "original.json",
        "upright.png",
        "Check evaluation link",
        "Separate rider",
        "rider.json",
        "000002.png",
        "scaled source",
    ):
        assert token in card
    assert card.count("figure>") == 4
