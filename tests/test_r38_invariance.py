"""Small synthetic paper, independently anchored packets and access failures."""

import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.r38_refine import invariance as inv
from scripts.r38_refine import invariance_signals as signals
from scripts.r38_supervision import store


def _ocr(texts):
    return dict(
        ocr_lines=[
            dict(native_idx=i, text=t, box_raw=[0, 10 * i, 8, 10 * i + 8])
            for i, t in enumerate(texts)
        ],
        role="F",
        page_index=0,
        n_pages=2,
    )


def test_counter_offsets_preserve_original_unicode_and_ambiguity():
    p = _ocr(
        [" Page 01 of 2 ", "§ PG. 9/11 end", "1 / 2", "homepage 01", "Page 3", "1st", "PAGE1OF2"]
    )
    found = signals.counters(p)
    assert [r["native_idx"] for r in found] == [0, 1, 2, 4, 6]
    assert [r["standalone"] for r in found] == [True, False, True, True, True]
    assert found[0]["ordinal_matches"] and found[0]["total_matches"]
    assert found[1]["numeric_spans"] == [(6, 7), (8, 10)]
    assert not found[1]["ordinal_matches"] and not found[1]["total_matches"]
    assert found[2]["syntax"] == "bare_fraction" and found[3]["total_matches"] is None


def _id(body):
    return body + str(signals.iso6346_expected_check_digit(body))


def _witness(label, ident, code=None):
    face = _ocr([label, ident])
    member = dict(_ocr([code or "No code"]), role="R")
    return signals.witness(face, [(("a", 0), face), (("b", 4), member)])


def test_contrast_requires_positive_and_respects_contradictions():
    x, y = _id("ABCU123456"), _id("DEFU123456")
    a = _witness("Bill of Lading No.", "EX1234", x)
    b = _witness("B/L No", "EX5555", y)
    assert signals.contrast(a, b) == ["disjoint_observed_equipment", "different_labeled_references"]
    assert set(a.equipment) == {x}
    assert a.citations()["equipment"][0]["page"] == ("b", 4)
    assert x not in json.dumps(a.citations())
    assert not signals.contrast(a, _witness("B/L No", "EX5555", x))
    assert not signals.contrast(a, _witness("B/L No", "EX1234", y))
    assert not signals.contrast(a, _witness("B/L No", "EX1235"))
    assert not signals.contrast(a, _witness("B/L No", "EX12345"))
    assert not signals.contrast(a, _witness("Booking No", "EX5555"))
    assert not signals.contrast(a, _witness("B/L No", "EX5555", "EX-1234"))
    assert not _witness("B/L No", "00000", x[:-1] + str((int(x[-1]) + 1) % 10)).equipment
    assert not signals.witness(_ocr(["B/L No", "A1234", "B5555"]), []).reference


@pytest.mark.parametrize(
    ("k", "v"),
    [
        ("cohort", "protected"),
        ("cohort", "val"),
        ("upstream_arm", "acceptance_reserve"),
        ("isolation_boundaries", ["val"]),
        ("training_approved", True),
        ("development_eligible", False),
        ("isolation_group_id", "other"),
    ],
)
def test_forbid_exposure(k, v):
    row = _meta("a")
    source = dict(row, cohort="train", upstream_arm=None, isolation_boundaries=[])
    assert not inv.scope([dict(row, disposition="boundary_review", development_eligible=False)], {})
    assert list(inv.scope([row], {"a": source})) == [("a", 0)]
    with pytest.raises(ValueError, match="Unsafe"):
        inv.scope([row], {"a": dict(source, **{k: v})})


def _meta(name):
    return dict(
        sha256=name,
        page_index=0,
        owner=[name, 0],
        split="train",
        use="bill",
        role="F",
        training_approved=False,
        disposition="development",
        development_eligible=True,
        split_group_id=name,
        isolation_group_id="test",
        family_group_id=None,
    )


def _paper(name, ident):
    labels = [
        "Shipper",
        "Consignee",
        "B/L No",
        "Notify party",
        "Gross weight",
        "Freight",
        "Place of delivery",
        "Vessel",
    ]
    p = _ocr([*labels, ident])
    for i, r in enumerate(p["ocr_lines"]):
        x = 60 if i in (2, 3, 6, 7, 8) else 5
        y = (55 if 4 <= i < 8 else 5) + (35 if i == 3 else 14 if i == 8 else (i % 2) * 10)
        r["box_raw"] = [x, y, x + 30, y + 8]
    p.update(width_raw=100, height_raw=100, raster_sha256=name, effective_dpi=200)
    return p


def test_registration_and_raster_variation_require_independent_coverage():
    left = _paper("a", "EX1234")
    right = _paper("b", "EX5678")
    a, b = map(signals.positions, (left, right))
    boxes = [box for _, _, box in signals.shared(a, b)]
    image = np.zeros((100, 100, 3), np.uint8)
    image[::2] = 255
    inks = signals.patches(image, boxes)
    assert len(signals.landmarks(a, b, 100, 100, (inks, inks))) == 8
    image[20, 61] = 45
    changed = signals.patches(image, boxes)
    results = signals.compare(a, b, inks, changed)
    assert results["changed_print"] == [(8, 8)]
    assert len(results["repeated_caption_candidate"]) == 8
    assert signals.compare(a, b, inks, inks)["ocr_disagreement"] == [(8, 8)]
    image[5, 5] = 12
    altered = signals.patches(image, boxes)
    assert signals.compare(a, b, inks, altered)["ink_change"] == [(0, 0)]
    assert not signals.landmarks(a, b, 100, 100, (inks, altered))
    left["ocr_lines"].append(dict(left["ocr_lines"][0], native_idx=9))
    assert not signals.landmarks(signals.positions(left), b, 100, 100)
    with pytest.raises(ValueError, match="crop"):
        signals.patches(image, [(-1, 0, 1, 1)])


def test_clipping_is_retained_and_only_measured_intersection_counts(monkeypatch):
    def rule(x, y, u, v, **kw):
        raw = dict(
            p1=(x, y),
            p2=(u, v),
            kind="stroke",
            width_px=1,
            width_pt=0.4,
            rgba=[1, 1, 1, 255],
            clipped=True,
            dashed=False,
            object_id=[1],
        )
        return dict(raw, **kw)

    declarations = [
        rule(2, 20, 98, 20),
        rule(60, 0, 60, 99),
        rule(2, 1, 98, 1),
        rule(3, 55, 98, 55),
        rule(20, 0, 22, 44),
        rule(10, 55, 98, 55, dashed=True),
    ]
    monkeypatch.setattr(signals.vectors_native, "iter_rules", lambda _: declarations)
    image = np.full((100, 100, 3), 255, np.uint8)
    image[20, 10:55] = 0
    image[30:90, 60] = 0
    obj = dict(frame=True, width_raw=100, height_raw=100)
    x, y, z, w = signals.rules(obj, 200, image).values()
    assert x["clipped"] and x["dark_run_px"] == (10, 55)
    assert y["dark_run_px"] == (30, 90)
    assert not z["dark_run_px"] and not w["dark_run_px"]
    assert signals.coincident(x, x) and not signals.coincident(x, z)
    assert not signals.coincident(x, dict(x, dark_run_px=(30, 98)))
    assert not signals.rules(obj, None, image)


def test_full_release_with_development_and_abstention(monkeypatch, tmp_path):
    a, b, c, d, e = keys = [(s, 0) for s in "abcde"]
    chosen = {k: _meta(k[0]) for k in keys}
    chosen[c].update(use="local")
    chosen[d].update(split_group_id="a")
    chosen[e].update(isolation_group_id="standalone")
    raw = {
        k: _paper(k[0], ident)
        for k, ident in zip((a, b, d, e), ("EX1234", "EX5678", "EX2233", "EX7889"), strict=True)
    }
    packets = {k: [(k, r)] for k, r in raw.items()}
    frame = {k: dict(raster_sha256=k[0], deskew_applied=False, review_reasons=[]) for k in keys}
    db = SimpleNamespace(
        selected=chosen, pages={k: dict(logical_index=0, record_sha256=k[0]) for k in keys}
    )
    vi = SimpleNamespace(
        pages={k: dict(primitive_sha256=k[0]) for k in keys}, get=lambda k: dict(frame=None)
    )

    def raster(meta):
        assert meta["sha256"] in "abd"
        image = np.zeros((100, 100, 3), np.uint8)
        image[::2] = 255
        image[20, 61] = ord(meta["sha256"])
        return image

    monkeypatch.setattr(inv.frames, "image", raster)
    monkeypatch.setattr(inv, "_load", lambda: (chosen, {a}, set(), db, vi, frame, raw, packets))
    monkeypatch.setattr(inv, "OUT", tmp_path)
    result = inv.run("build", 1)
    assert result == inv.run("verify", 1)
    assert result["counts"]["pairs"] == 2
    pages = list(map(json.loads, (tmp_path / "pages.jsonl").read_text().splitlines()))
    assert pages[1]["peer_group_count"] == 1
    assert pages[2]["status"] == "local_use_abstention" and pages[2]["nonblank_indices"] is None
    assert pages[4]["status"] == "no_same_role_peer_in_block"
    assert not any(p["training_approved"] or p["caption_cleared"] for p in pages)
    assert "EX1234" not in (tmp_path / "pages.jsonl").read_text()
    assert Counter(x["status"] for x in pages)["comparable"] == 3
    assert all(store.address(p) in keys for p in pages)
    (tmp_path / "pairs.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Changed release"):
        inv.run("verify", 1)


def test_reference_must_change_at_the_label_and_not_merely_in_ocr():
    a, b = ("a", 0), ("b", 0)
    chosen = {a: _meta("a"), b: _meta("b")}
    pages = {a: _paper("a", "EX1234"), b: _paper("b", "EX5555")}
    witnesses = {k: signals.witness(p, [(k, p)]) for k, p in pages.items()}
    pos = {k: signals.positions(p) for k, p in pages.items()}
    frame = {k: dict(deskew_applied=False, review_reasons=[]) for k in pages}
    candidates, rejected = inv._candidates(chosen, pages, frame, witnesses, pos)
    assert candidates == [(a, b, ["different_labeled_references"])]
    intersections = inv._intersections(candidates, pages, witnesses)
    assert intersections[a, b] == (60, 19, 90, 27)
    ink = {c: "same" for _, _, c in signals.shared(pos[a], pos[b])}
    visual = {a: (ink, {}, "1"), b: (ink, {}, "1")}

    def result():
        return inv._compare(candidates, chosen, pages, pos, visual, rejected, intersections)[0]

    assert not result() and rejected[a]["same_decoded_pixels"] == 1
    visual[b] = (ink.copy(), {}, "2")
    assert not result() and rejected[b]["unverified_reference_ink"] == 1
    visual[b][0][intersections[a, b]] = "different"
    assert result()
    visual[b][0][5, 5, 35, 13] = "unreliable"
    assert not result() and rejected[b]["insufficient_exact_ink_landmarks"] == 1
    frame[a]["review_reasons"] = ["skew"]
    assert (
        inv._candidates(chosen, pages, frame, witnesses, pos)[1][a]["different_or_uncertain_frame"]
        == 1
    )
    pages[b]["raster_sha256"] = "a"
    assert inv._candidates(chosen, pages, frame, witnesses, pos)[1][b]["same_raster"] == 1


def test_changing_common_crop_cannot_claim_full_extent():
    a, b = _ocr(["Fixed", "Page 1", "Mixed body"]), _ocr(["Fixed", "Page 2", "Mixed body revised"])
    b["ocr_lines"][2]["box_raw"][2] = 10
    x, y = signals.positions(a), signals.positions(b)
    pairs = list(signals.shared(x, y))
    ink = {box: "first" for _, _, box in pairs}
    second = {box: "second" for _, _, box in pairs}
    ink[pairs[0][2]] = None
    assert signals.compare(x, y, ink, second) == {
        "changed_overlap": [(2, 2)],
        "changed_print": [(1, 1)],
    }
