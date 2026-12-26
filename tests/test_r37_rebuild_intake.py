"""Small ground-truth controls for intake, exclusion, page binding and decision paths."""

from __future__ import annotations

import hashlib
from collections import defaultdict

import pytest
from PIL import Image

from scripts.r37_rebuild import local, pages, screen, signals, triage


def fixture(path, kind="pdf"):
    im = Image.new("RGB", (92, 64), "white")
    im.putpixel((1, 1), (0, 0, 0))
    im.save(path, "PDF" if kind == "pdf" else "JPEG")
    data = path.read_bytes()
    return dict(
        sha256=hashlib.sha256(data).hexdigest(),
        format=kind,
        cohort="maritime",
        size=len(data),
        pages=1,
        path=str(path),
        aliases=[str(path)],
    )


def test_archive_immutable_and_verified(tmp_path):
    doc = fixture(tmp_path / "input")
    target = tmp_path / "local/copy.pdf"
    doc["path"] = str(target)
    local.copy_original(doc)
    local.copy_original(doc)
    target.write_bytes(b"partial")
    with pytest.raises(ValueError, match="digest"):
        local.copy_original(doc)
    target.unlink()
    doc["size"] += 1
    with pytest.raises(ValueError, match="size"):
        local.copy_original(doc)
    assert not target.exists()


def test_staged_alias_collision():
    identifiers = {}
    local.register(identifiers, "short", "first")
    local.register(identifiers, "short", "first")
    with pytest.raises(ValueError, match="Conflicting"):
        local.register(identifiers, "short", "second")


@pytest.mark.parametrize("kind", ["pdf", "image"])
def test_scan_original_ordinals(kind, tmp_path):
    doc = fixture(tmp_path / "test.pdf", kind)
    (page,) = pages.scan((doc, tmp_path))
    assert page["page_index"] == 0 and page["sha256"] == doc["sha256"]
    assert page == pages.scan((doc, tmp_path))[0]
    assert "preview" not in pages.scan(({**doc, "cohort": "held"}, tmp_path))[0]
    with pytest.raises(ValueError, match="count"):
        pages.scan(({**doc, "pages": 2}, tmp_path))
    for other in ("unreadable", "spreadsheet"):
        assert not pages.scan(({**doc, "format": other, "pages": 0}, tmp_path))
        with pytest.raises(ValueError, match="Unaccounted"):
            pages.scan(({**doc, "format": other}, tmp_path))


@pytest.mark.parametrize("data", [[], ["000 FX", "000 OO"], ["000 F"], ["000 UZ"], ["009 FR"]])
def test_review_failure(data):
    with pytest.raises(ValueError):
        screen.votes([{"sheet": "000", "pixels": ["one", "two"]}], data)


def test_review_bindings():
    assert screen.votes([{"sheet": "000", "pixels": ["one", "two"]}], ["000 F X"]) == {
        "one": "F",
        "two": "X",
    }
    assert triage.role("FFB") == "unresolved"
    assert triage.role("UUX") == "unresolved"
    assert triage.role("FF") == "F"


def observ(text):
    return signals.signature({"lines": [dict(text=text, index=0, recognition_score=0.97)]})


def test_nonsemantic_span_screen():
    assert not observ("CONTEST")["markers"]
    assert observ("Sandbox test")["markers"] == {"test": [0], "sandbox": [0]}
    assert not observ("  ")["text_sha256"]
    a, b, c, d = ("a", 0), ("b", 1), ("b", 2), ("c", 0)
    records = {
        k: dict(pixel_sha256=v, alnum=0)
        for k, v in [(a, "image"), (b, "image"), (c, "otherpage"), (d, "watermark")]
    }
    readings = {
        a: observ("ABCD1234567 987654321"),
        b: observ("ABCD1234567 987654321"),
        c: observ("ABCD1234567 999999999"),
        d: observ("COPY 987654321 ABCD1234567"),
    }
    result = triage.overlap_evidence(records, readings)
    assert next(e for e in result[a] if e["basis"] == "pixels")["matches"] == [b]
    assert next(e for e in result[a] if e["basis"] == "span_set")["matches"] == [b, d]
    assert any(e["basis"] == "single_span" and d in e["matches"] for e in result[a])
    assert not result.get(c)


def test_wrong_or_duplicate_ordinal():
    r = dict(sha256="s", page_index=3)
    with pytest.raises(ValueError, match="Duplicate"):
        triage.key_index([r, r])
    with pytest.raises(ValueError, match="Missing"):
        triage.classify(dict(sha256="s", cohort="other", pages=1), [r], False)


def bundle(roles, cohort="maritime", risks=(), form="pdf"):
    doc = dict(sha256="new", pages=len(roles), cohort=cohort, queue=cohort, format=form)
    pg = [
        dict(
            sha256="new",
            page_index=i,
            role=role,
            screen={"face_check": "Q"},
            risks=list(risks) if not i else [],
        )
        for i, role in enumerate(roles)
    ]
    return doc, pg


@pytest.mark.parametrize("cohort", ["train", "val", "held", "protected", "hard", "unregistered"])
def test_no_expansion_of_reference(cohort):
    with pytest.raises(ValueError, match="reference"):
        triage.classify(*bundle("F", cohort), False)


@pytest.mark.parametrize(
    ("roles", "expected"),
    [
        ("FRL", "retain_for_refinement"),
        ("FRFR", "resolve_bundle"),
        ("OF", "resolve_bundle"),
        ("FO", "resolve_bundle"),
        ("FXX", "verify_observation"),
        ("R", "check_rider_or_missing_face"),
        ("B", "possible_form_only"),
        ("X", "unreadable"),
        ("L", "terms_or_attachment"),
        ("OO", "other_document"),
        (["unresolved"], "resolve_page_type"),
    ],
)
def test_assembly_without_suffix_trimming(roles, expected):
    assert triage.classify(*bundle(roles), False) == expected


def test_protection_and_uncertain_cases():
    assert triage.classify(*bundle("F"), True) == "format_hold"
    assert triage.classify(*bundle("F", "other"), False) == "resolve_history"
    assert triage.classify(*bundle("F", "dummy"), False) == "verify_authenticity"
    assert triage.classify(*bundle("F", form="image"), False) == "resolve_image_lineage"
    assert triage.classify(*bundle("FR", risks=["reference_pixels"]), False) == (
        "known_face_review_remainder"
    )
    assert triage.classify(*bundle("FR", risks=["reference_span_set"]), False) == "compare_identity"
    d, p = bundle("F")
    p[0]["screen"] = {}
    with pytest.raises(ValueError, match="independent"):
        triage.classify(d, p, False)


def test_complete_binding_and_no_admission():
    d, _ = bundle("F")
    k = ("new", 0)
    view = {
        k: dict(pixel_sha256="im", pool="local", width=42, height=55, ink_below_220=0.02, alnum=0)
    }
    doc = {k[0]: dict(**d, path="p", pool="local")}
    index = {
        k: dict(
            path="q",
            page_sha256="h",
            source_path="p",
            cohort="maritime",
            raster_sha256="png",
            nonblank_lines=1,
        )
    }
    features = {
        k: dict(**observ("one line"), pixel_sha256="im", width=42, height=55, raster_sha256="png")
    }
    labels = {("local", "im"): dict(votes="FF", face_check="Q")}
    parser = {
        "new": dict(cohort="maritime", pool="local", manifest_pages=1, hold=False, reasons=[])
    }
    args = doc, view, parser, index, features, {}, {}, labels, defaultdict(set)
    sources, pg, allp, _ = triage.assemble(*args)
    assert not sources[0]["training_approved"]
    assert len(pg) == len(allp) == 1
    assert sources[0]["disposition"] == "retain_for_refinement"
    index[k]["source_path"] = "wrong"
    with pytest.raises(ValueError, match="observation"):
        triage.assemble(*args)
    del index[k]
    with pytest.raises(ValueError, match="partition"):
        triage.assemble(*args)


def test_sandbox_context_only_propagates_one_confirmed_cover_hop():
    signal = {("a", 1): observ("sandbox")}
    links = {
        ("a", 0): [
            {"basis": "span_set", "matches": [("b", 0), ("c", 1)]},
            {"basis": "single_span", "matches": [("d", 0)]},
        ],
        ("b", 0): [{"basis": "ocr", "matches": [("e", 0)]}],
    }
    assert triage.sandbox_links(signal, links) == {"a": ["a"], "b": ["a"]}


def test_mixed_bundle_does_not_inherit_single_eligibility():
    doc, sheets = bundle("FRLF")
    sheets[0]["risks"].append("reference_pixels")
    assert triage.classify(doc, sheets, False) == "resolve_bundle"
    doc, sheets = bundle("FR")
    sheets[1]["risks"].append("possible_test_or_masking")
    assert triage.classify(doc, sheets, False) == "verify_authenticity"
    doc, sheets = bundle("FL")
    sheets[1]["risks"].append("reference_pixels")
    assert triage.classify(doc, sheets, False) == "retain_for_refinement"


def test_binding_considers_changed_display_and_empty_ocr():
    key = ("file", 0)
    view = {key: dict(pixel_sha256="preview", width=10, height=10, pool="local", ink_below_220=0)}
    obs = {key: dict(**observ(""), width=9, height=9, pixel_sha256="raster")}
    readings = {("local", "preview"): {"votes": "FF", "face_check": "U"}}
    p = triage.reasons_for_page(
        key, view, obs, dict(path="new", page_sha256="abc"), readings, defaultdict(set), {}, set()
    )
    assert p["risks"] == ["different_display_raster", "empty_ocr", "scope_or_legibility"]


def test_independent_release_check_catches_a_reused_face():
    from scripts.r37_rebuild.verify import verify_queues

    originals = {
        "a": dict(cohort="maritime", path="a", pages=1),
        "b": dict(cohort="protected", pages=1),
    }
    source = {
        "a": dict(
            source="a",
            pages=1,
            roles=["F"],
            training_approved=False,
            disposition="retain_for_refinement",
            cohort="maritime",
            face_pages=[0],
            hold_reason=[],
        )
    }
    page = {
        ("a", 0): dict(
            screen={"face_check": "Q"}, ocr_nonblank=12, risks=[], role="F", ocr_pixels="seen"
        )
    }
    ref = {("b", 0): dict(pixel_sha256="seen")}
    with pytest.raises(ValueError, match="Repeated"):
        verify_queues(originals, page, source, source, {}, ref)
    ref[("b", 0)]["pixel_sha256"] = "different"
    assert verify_queues(originals, page, source, source, {}, ref) == 1
    source["a"]["training_approved"] = True
    with pytest.raises(ValueError, match="training"):
        verify_queues(originals, page, source, source, {}, ref)
