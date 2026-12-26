"""Private pixel provenance and control challenges on synthetic records."""

import io
import json
from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pypdfium2 as pdf
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from scripts.r38_refine import stationery as s
from scripts.r38_refine import stationery_controls as controls
from scripts.r38_refine import stationery_pdf as ink
from scripts.r38_supervision import store, vectors_native


def _counter(i):
    return dict(
        syntax="page_label",
        standalone=True,
        ordinal_matches=True,
        total_matches=True,
        native_idx=0,
        numeric_spans=[[5, 6], [10, 11]],
    )


def _paper(directory, i):
    text = f"Page {i + 1} of 2"
    source = PdfWriter()
    page = source.add_blank_page(150, 100)
    name = NameObject
    font = DictionaryObject(
        {
            name("/Type"): name("/Font"),
            name("/Subtype"): name("/Type1"),
            name("/BaseFont"): name("/Helvetica"),
        }
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 14 Tf 10 50 Td ({text}) Tj ET".encode())
    page[name("/Resources")] = DictionaryObject(
        {name("/Font"): DictionaryObject({name("/F1"): source._add_object(font)})}
    )
    page[name("/Contents")] = source._add_object(stream)
    f = io.BytesIO()
    source.write(f)
    data = f.getvalue()
    path = directory / f"{i}.pdf"
    path.write_bytes(data)
    doc = pdf.PdfDocument(data)
    page = doc[0]
    try:
        raster = ink._bitmap(page, 144)
        native = vectors_native.observe_pdf(page, 300, 200, 0)
    finally:
        page.close()
        doc.close()
    img = directory / f"{i}.png"
    assert cv2.imwrite(str(img), raster)
    attrs = dict(
        use="bill",
        training_approved=False,
        split="train",
        raster_sha256=store.sha(img.read_bytes()),
    )
    key = store.sha(data), 0
    source = dict(
        **attrs,
        source_path=path,
        raster_path=img,
        raster_only=False,
        clockwise_degrees=0,
        artwork="primary",
        sha256=key[0],
        page_index=key[1],
    )
    vector = dict(
        **attrs,
        source_kind="pdf",
        sha256=key[0],
        page_index=key[1],
        width_raw=300,
        height_raw=200,
        **native,
    )
    x, y = zip(*native["objects"][0]["quad_raster"], strict=True)
    left, t, u, v = int(min(x)) - 3, int(min(y)) - 3, int(max(x)) + 3, int(max(y)) + 3
    ocr = dict(
        **attrs,
        source_sha256=key[0],
        source_page_index=key[1],
        page_index=i,
        n_pages=2,
        effective_dpi=144,
        ocr_lines=[
            dict(
                native_idx=0,
                text=text,
                box_raw=[left, t, u, v],
                polygon_raw=[[left, t], [left, v], [u, v], [u, t]],
            )
        ],
    )
    return source, vector, ocr


def test_actual_pdf_intervention_restores_pixels_and_rejects_bad_ocr(tmp_path):
    src, v, ocr = _paper(tmp_path, 0)
    original = src["source_path"].read_bytes()
    hit, reasons = ink.observe(src, ocr, v, {0: (5, 6)}, {})
    assert not reasons and hit[0].proof["changed_pixels"] > 0
    assert hit[0].proof["object_indices"] == [0]
    assert src["source_path"].read_bytes() == original
    ocr["ocr_lines"][0]["text"] = "Page 3 of 9"
    assert ink.observe(src, ocr, v, {0: (5, 6)}, {})[1] == {0: "no_exact_pdf_chars"}
    with pytest.raises(ValueError, match="Detached"):
        ink.observe(dict(src, split="val"), ocr, v, {0: (5, 6)}, {})
    src["source_path"].write_bytes(b"bad")
    with pytest.raises(ValueError, match="Changed input"):
        ink.observe(src, ocr, v, {0: (5, 6)}, {})


def test_release_only_indexes_changing_digit(tmp_path, monkeypatch):
    docs = [_paper(tmp_path, i) for i in range(2)]
    keys = [store.address(x) for x, _, _ in docs]
    pages = {
        key: dict(
            annotation_eligible=True,
            role="F" if i == 0 else "R",
            split="train",
            use="bill",
            annotation_holds=[],
            shipment_boundaries=[],
            collision_signals=[],
            shipment_splits=["train"],
            training_approved=False,
            transfer_approved=False,
            raster_only=False,
            split_group_id="g",
            complete_primary_sequence=True,
            counters=[_counter(i)],
            owner=list(keys[0]),
            lines=[],
            logical_index=i,
            annotation_lane="development",
            native_record_sha256="obs",
            evidence_sha256="comparison",
        )
        for i, key in enumerate(keys)
    }
    db = SimpleNamespace(
        selected={store.address(src): src for src, _, _ in docs},
        get=lambda k: docs[keys.index(k)][2],
    )
    vi = SimpleNamespace(
        pages={store.address(v): v for _, v, _ in docs}, get=lambda k: docs[keys.index(k)][1]
    )
    monkeypatch.setattr(s, "_inputs", lambda: (pages, db, vi, []))
    monkeypatch.setattr(s, "OUT", tmp_path / "release")
    result = s.run("build")
    assert s.run("verify") == result
    assert result["counts"]["observations"] == {"changing_ordinal": 2}
    for path in s.OUT.glob("*.jsonl"):
        assert "Page 1 of 2" not in path.read_text()
    for row in map(json.loads, (s.OUT / "pages.jsonl").read_text().splitlines()):
        assert not row["caption_cleared"] and not row["loss_mask"]
        assert row["facts"][0]["span"] == [5, 6]
    pages[keys[0]]["collision_signals"] = ["isolated_span"]
    assert not s._plan(pages, db, vi, [])[1]
    (s.OUT / "pages.jsonl").write_text("different")
    with pytest.raises(ValueError, match="Changed release"):
        s.run("verify")


@pytest.mark.parametrize(
    "text",
    [
        "DRAFT",
        "COPY",
        "SAME AS CONSIGNEE",
        "Freight prepaid",
        "Shipper: PLACEHOLDER",
        "Non-negotiable",
        "Bill of Lading No.",
        "Page 1 of 2",
    ],
)
def test_non_caption_or_default_cannot_be_promoted(text):
    p = dict(
        ocr_lines=[
            dict(native_idx=0, text=text, box_raw=[0, 0, 10, 5]),
            dict(native_idx=1, text="Variable", box_raw=[0, 6, 9, 10]),
        ]
    )
    assert s._neighbor(p, 0) is None
    p["ocr_lines"][0]["text"] = "Shipper:"
    assert s._neighbor(p, 0) == 1
    p["ocr_lines"].append(dict(native_idx=2, text="Duplicate", box_raw=[1, 6, 10, 10]))
    assert s._neighbor(p, 0) is None


def _patch(value, y):
    image = np.zeros((4, 8, 3), np.uint8)
    image[1:3, 2:4] = value
    return ink.Print(
        dict(changed_box_px=(2, y + 1, 4, y + 3)),
        (0, y, 8, y + 4),
        image,
        np.zeros_like(image),
        (2, y, 4, y + 4),
    )


def test_equal_background_under_changed_neighbors_and_only_complete_triples():
    caption = [_patch(3, 0) for _ in range(3)]
    entries = [_patch(n, 7) for n in (1, 2, 3)]
    assert s.repeated(caption, entries)
    assert not s.repeated(caption, [entries[0], entries[1], entries[1]])
    altered = deepcopy(entries)
    altered[2].without[0, 0] = 1
    assert not s.repeated(caption, altered)
    caption[2].image[1, 2] = 5
    assert not s.repeated(caption, entries)
    a, b, c = (("a", 0, 1), ("b", 0, 1), ("c", 0, 1))
    groups = {"a": 1, "b": 2, "c": 3}
    edges = {a: {b, c}, b: {a}, c: {a}}
    assert not list(s._triangles(groups, edges))
    edges[b].add(c)
    edges[c].add(b)
    assert list(s._triangles(groups, edges)) == [(a, b, c)]
    groups["b"] = 1
    assert not list(s._triangles(groups, edges))


def test_reject_change_outside_ordinal_or_background_and_incomplete_sequences():
    p, q = _patch(1, 0), _patch(2, 0)
    assert s.ordinal(p, q)
    assert not s.ordinal(q, q)
    q.image[0, 0] = 1
    assert not s.ordinal(p, q)
    q.without[0, 0] = 1
    assert not s.ordinal(p, q)
    c = _counter(0)
    page = dict(page_index=0, n_pages=2, ocr_lines=[dict(text="Page 1 of 2")])
    assert s._valid_counter(page, c)
    assert not s._valid_counter(dict(page, n_pages=9), c)
    assert not s._valid_counter(dict(page, page_index=2), c)
    assert not s._counter(dict(counters=[c, c]))
    assert not s._counter(dict(counters=[dict(c, syntax="bare_fraction")]))


def test_independent_collision_control_can_detect_spurious_positive():
    rows = [dict(sha256="s", page_index=1, facts=[dict(native_idx=2)])]
    result = controls.compare(rows, {"injected": {(("s", 1), 2)}, "unrelated": {(("s", 1), 3)}})
    assert result["injected"]["collisions"] == 1
    assert result["unrelated"]["collisions"] == 0 and result["unrelated"]["shared_pages"] == 1


def test_changed_variable_reference_frame_stays_isolated():
    a, b, c = (("a", 0), ("b", 0), ("c", 0))

    def row(k):
        return dict(
            owner=list(k),
            training_approved=False,
            transfer_approved=False,
            role="F",
            annotation_lane="known_form",
            annotation_eligible=True,
            shipment_splits=["train"],
            split="train",
            use="bill",
            annotation_holds=[],
            shipment_boundaries=[],
            isolation_group_id="block",
            split_group_id=k[0],
            collision_signals=[],
            raster_only=False,
            lines=[dict(native_idx=0, peer_group_counts={"repeated_caption_candidate": 2})],
        )

    pages = {k: row(k) for k in (a, b, c)}
    vector = dict(source_kind="pdf", counts={"text": 2}, review_reasons=[])
    vi = SimpleNamespace(pages=dict.fromkeys(pages, vector))

    def get(k):
        return dict(
            ocr_lines=[
                dict(native_idx=0, text="Consignee", box_raw=[1, 1, 6, 6]),
                dict(native_idx=1, text=k[0], box_raw=[1, 7, 9, 10]),
            ]
        )

    db = SimpleNamespace(get=get)
    pairs = [
        dict(
            left=x,
            right=y,
            rule_indices=[[1, 2]],
            basis=["different_labeled_references", "disjoint_observed_equipment"],
            training_approved=False,
            transfer_approved=False,
            lines={"changed_print": [[1, 1]], "repeated_caption_candidate": [[0, 0]]},
        )
        for x, y in ((a, b), (a, c), (b, c))
    ]
    data, _, tri, _, _ = s._plan(pages, db, vi, pairs)
    assert len(tri) == 1 and len(s._windows(data, tri)) == 3
    assert not s._plan(pages, db, vi, pairs[:2])[2]
    pages[a]["annotation_lane"] = "development"
    with pytest.raises(ValueError, match="Unsafe peer"):
        s._plan(pages, db, vi, pairs)
    pages[a]["collision_signals"] = ["isolated_span"]
    assert not s._plan(pages, db, vi, pairs)[2]
    pages[a] = row(a)
    pages[a]["shipment_splits"] = ["train", "expansion"]
    assert not s._plan(pages, db, vi, pairs)[2]
    pages[a] = row(a)
    pairs[0]["basis"] = ["different_labeled_references"]
    assert not s._plan(pages, db, vi, pairs)[2]
