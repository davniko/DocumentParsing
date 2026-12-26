"""Small synthetic cases. The private R37 files are unnecessary for these tests."""

import hashlib
import json

import pytest

from scripts import index_r37_recovery as index
from scripts.r37_recovery import release, retrieval, review, verify


def test_retrieval_ignores_in_document_copies_and_can_match_a_later_page():
    texts = {
        ("a", 0): ["Bill 01"],
        ("a", 1): ["Bill 01"],
        ("b", 0): ["Bill 02"],
        ("b", 2): ["Bill 01"],
        ("c", 0): [],
    }
    results = list(retrieval.retrieve(texts, {("a", 0): {"role": "F"}, ("a", 1): {"role": "R"}}))
    assert len(results) == 2
    for r in results:
        assert r["closest"] == {"other": ("b", 2), "score": 1}
        assert r["high_overlap"] == [r["closest"]]
        assert r["closest_cover"] is None


def test_retrieval_empty_and_common_evidence():
    queries = {("a", 0): {"role": "F"}}
    for words in [[], ["Same heading"]]:
        (r,) = retrieval.retrieve({("a", 0): words, ("b", 0): words}, queries)
        assert not r["high_overlap"]
        assert r["closest"] is None


def test_features_normalize_case_and_punctuation_within_lines():
    parts = retrieval.features(["A-C:123", "ITEM 2", "ITEM 2"])
    assert "ac123" in parts and "c123" in parts and "item2" in parts
    assert "123item" not in parts


def test_negative_language_only_triggers_review():
    r = dict(sha256="a", page_index=4, closest_cover=None)
    out = retrieval.rescreen(r, ["Commercial invoice", "Bill of Lading"], {"cohort": "other"})
    assert out["inspected"] and out["titles"] and out["other"]
    assert "role" not in out


def receipt():
    return dict(raster_sha256="hash", result=dict(lines=[dict(index=0, text="ABC 123")]))


def unpack(r):
    sha = hashlib.sha256(b"abc123").hexdigest()
    return retrieval.extract("key", r, {"key": dict(raster_sha256="hash", text_sha256=sha)})


def test_current_and_legacy_coordinate_bindings():
    r = receipt()
    assert unpack(r) == ["ABC 123"]
    r["result"]["coordinate_image_sha256"] = r.pop("raster_sha256")
    assert unpack(r) == ["ABC 123"]


@pytest.mark.parametrize("kind", ["index", "text", "absent", "conflict"])
def test_changed_ocr_rejected(kind):
    r = receipt()
    if kind == "index":
        r["result"]["lines"][0]["index"] = 1
    if kind == "text":
        r["result"]["lines"][0]["text"] = "ab"
    if kind == "absent":
        del r["raster_sha256"]
    if kind == "conflict":
        r["result"]["coordinate_image_sha256"] = "wrong"
    with pytest.raises(ValueError):
        unpack(r)


def test_neighbor_receipt_rejects_source_substitution(tmp_path):
    p = tmp_path / "page"
    p.write_text(json.dumps({"sha256": "new", "page_index": 0}))
    with pytest.raises(ValueError, match="substitution"):
        retrieval.read_page(
            dict(
                sha256="orig",
                page_index=0,
                ocr_page_path=str(p),
                ocr_page_sha256=retrieval.digest(p),
            )
        )


@pytest.mark.parametrize("codes", ["F", "FRL", "FC", "F?"])
def test_page_role_contract(codes):
    r = dict(codes=codes, reason="incidental")
    if codes == "FRL":
        assert review.checked_codes(r, 3, True) == codes
    else:
        with pytest.raises(ValueError):
            review.checked_codes(r, 3, True)
    with pytest.raises(ValueError):
        review.checked_codes(dict(codes="F", reason="wrong"), 1, True)


def test_review_membership():
    a = dict(sha256="a", reason="clear")
    b = dict(sha256="b", reason="clear")
    for bad in ([a, a], [b, a], [a], [a, {**b, "extra": True}]):
        with pytest.raises(ValueError):
            review.validate_records(bad, {"a", "b"}, set())
    assert review.agreed("FRLC", "FRAC") == "FR?C"
    with pytest.raises(ValueError):
        review.agreed("F", "FF")


def test_exact_alert_ignores_within_source_and_short_overlap():
    edge = dict(basis="pixels", matches=[("a", 1), ("b", 3)])
    edges = {("a", 0): [edge, dict(basis="single_span", matches=[("c", 0)])]}
    assert review.peers(edges) == {("a", 0): [("b", 3)]}


def test_cross_file_pairs_and_order_exceptions():
    pairs = [dict(left=("a", 0), right=("b", 0), relation="same")]
    ctx = {
        "a": [dict(peer="b", decision="possible_shipment")],
        "d": [dict(peer="a", decision="unclear")],
    }
    risks = release.alerts(pairs, ctx, {"a": [dict(decision="different")] * 2})
    assert risks["a"] == {
        "distinct_order_siblings",
        "similarity_review_same",
        "linked_from_span_review",
    }
    assert risks["b"] == {"similarity_review_same"}
    assert risks["d"] == {"span_review_unclear"}


def test_only_bound_peers_can_support_review(monkeypatch):
    s = dict(a=dict(disposition="resolve_bundle"))
    monkeypatch.setattr(review, "CONTEXT", {"bundle": {"resolve_bundle"}})
    monkeypatch.setattr(
        review,
        "rows",
        lambda path: [dict(sha256="a", reason="booking", peer="c", decision="possible_shipment")],
    )
    with pytest.raises(ValueError, match="Unbound"):
        review.context_readings(s, {"a": dict(collisions=[dict(peers=[("b", 0)])])})


def test_boundaries_copies_interruptions_and_unresolved():
    blocks = release.split_blocks("AFRLRCDDF?RFC")
    assert blocks == [
        dict(face=1, indices=[1, 2, 3, 4], roles="FRLR", copy_faces=[5]),
        dict(face=8, indices=[8], roles="F", copy_faces=[]),
        dict(face=11, indices=[11], roles="F", copy_faces=[12]),
    ]
    assert release.split_blocks("RCDAU") == []


@pytest.mark.parametrize(
    "queue,codes,cohort,compared,risks,expected",
    [
        ("format_hold", None, "other", False, set(), "format_hold"),
        ("other_document", None, "other", False, {"transport_scope"}, "transport_scope"),
        ("resolve_bundle", "FRCD", "maritime", True, set(), release.MAIN),
        ("resolve_bundle", "FRCD", "maritime", True, {"distinct_order_siblings"}, release.ORDERS),
        (
            "resolve_bundle",
            "FRCD",
            "maritime",
            True,
            {"distinct_order_siblings", "linked_from_span_review"},
            "identity_hold",
        ),
        ("verify_authenticity", "F", "dummy", True, set(), "provenance_hold"),
        ("verify_authenticity", "F", "maritime", True, {"authenticity_alert"}, "authenticity_hold"),
        ("resolve_history", "F", "other", False, set(), "reference_or_repeat_hold"),
        ("resolve_history", "F", "other", True, {"sandbox_link"}, "test_network_hold"),
        ("resolve_bundle", "F", "maritime", True, {"direct_rider_overlap"}, "identity_hold"),
        ("resolve_image_lineage", "F", "image", True, {"no_identity_span"}, "observation_hold"),
        ("resolve_image_lineage", "F", "image", True, set(), release.PHOTO),
        ("possible_form_only", "T", "dummy", False, set(), release.FORM),
        ("resolve_page_type", "?", "dummy", False, set(), "unresolved"),
        ("check_rider_or_missing_face", "U", "other", False, {"linked_rider"}, "linked_rider"),
        (review.FIRST, "FR", "maritime", True, set(), release.PRIOR),
        (review.FIRST, "FR", "maritime", True, {"span_review_unclear"}, "identity_hold"),
    ],
)
def test_routes(queue, codes, cohort, compared, risks, expected):
    src = dict(
        cohort=cohort,
        disposition=queue,
        historical_queue=cohort,
        format="image" if cohort == "image" else "pdf",
    )
    assert release.routing(src, dict(codes=codes), compared, risks) == expected


def test_separate_rider_agreement_and_parent_type(monkeypatch):
    screen = dict(a=dict(panel="missed", codes="U"), b=dict(panel="exception", codes="FR"))
    pages = {("a", 0): {"role": "R"}, ("b", 0): {"role": "F"}, ("b", 1): {"role": "R"}}
    rec = dict(page=["a", 0], candidate=["b", 0], reason="visible_id")
    monkeypatch.setattr(release, "rows", lambda path: [rec])
    assert release.rejoin(screen, pages)[0]["parent"] == ["b", 0]
    monkeypatch.setattr(
        release,
        "rows",
        lambda path: [rec if path.stem.endswith("_a") else {**rec, "candidate": None}],
    )
    assert release.rejoin(screen, pages)[0]["parent"] is None
    rec["candidate"] = ["b", 1]
    with pytest.raises(ValueError):
        release.rejoin(screen, pages)


def sample():
    src = {
        "a": dict(
            pages=4, disposition="resolve_bundle", source="src", cohort="maritime", hold_reason=[]
        )
    }
    ledger = [
        dict(
            sha256="a",
            page_count=4,
            codes="FRCD",
            queue=release.MAIN,
            first_queue="resolve_bundle",
            prior_roles=list("FRFR"),
            risks=[],
            pool="local",
            source="src",
            blocks=release.split_blocks("FRCD"),
            training_approved=False,
            complete_document_verified=False,
        )
    ]
    pp = {
        ("a", i): dict(
            ocr_page_path=str(i),
            ocr_page_sha256=str(i),
            ocr_pixels=str(i),
            risks=[],
            ocr_nonblank=1,
        )
        for i in range(4)
    }
    phys = {("a", i): dict(pixel_sha256=str(i), raster_sha256=str(i)) for i in range(4)}
    data = dict(
        sources=ledger,
        pages=list(release.evidence(ledger, pp, phys, {})),
        blocks=list(release.project(ledger, pp, phys)),
        orphan_links=[],
    )
    return data, src, pp, phys


@pytest.mark.parametrize(
    "bad",
    ["missing", "label", "ordinal", "reference", "copy", "duplicate", "join", "short", "promotion"],
)
def test_final_guard(bad):
    data, src, pp, phys = sample()
    assert release.validate(data, src, pp, phys) == 2
    b = data["blocks"][0]
    if bad == "missing":
        data["pages"].pop()
    if bad == "label":
        data["pages"][1]["role"] = "L"
    if bad == "ordinal":
        b["indices"][1] = 2
    if bad == "reference":
        phys["held", 0] = phys["a", 0]
    if bad == "copy":
        b["copy_faces"] = []
    if bad == "duplicate":
        data["blocks"].append(b)
    if bad == "join":
        b["members"][1]["ocr_sha256"] = "changed"
    if bad == "short":
        b["indices"].pop()
    if bad == "promotion":
        b["training_approved"] = True
    with pytest.raises(ValueError):
        release.validate(data, src, pp, phys)


def test_reject_corrupt_raster(tmp_path):
    raster = tmp_path / "im"
    raster.write_bytes(b"v1")
    obs = dict(
        sha256="s", page_index=1, raster_path=str(raster), raster_sha256=retrieval.digest(raster)
    )
    p = tmp_path / "p"
    p.write_text(json.dumps(obs))
    row = dict(**obs, ocr_path=str(p), ocr_sha256=retrieval.digest(p))
    assert verify.verify_observation(row) == ("s", 1)
    raster.write_bytes(b"v2")
    with pytest.raises(ValueError):
        verify.verify_observation(row)


def test_card_escapes_text_and_uses_original_page(monkeypatch):
    monkeypatch.setattr(index, "relative", lambda p: str(p))
    monkeypatch.setattr(index, "link", lambda p, t: t)
    src = dict(
        source="source",
        readings=[],
        context=[],
        risks=["<bad>"],
        queue="one",
        first_queue="two",
        pool="local",
    )
    row = dict(sha256="s", addresses=[("s", 3)], roles="F", page_index=3)
    v = {("s", 3): dict(preview="thumb", ocr_path="text", risks=["different_display_raster"])}
    html = index.card(row, src, v, v)
    assert "&lt;bad&gt;" in html and "000004.png" in html and "OCR rendering differs" in html
