"""Reversible PDF and exact BGR vacancy tests. No release or network access."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_r38_rule_audit import _case, _sign
from test_r38_stationery import _paper
from test_r38_verified_rules import _case_row

from scripts.r38_refine import no_caption as n
from scripts.r38_supervision import controls, frames
from scripts.r38_supervision.store import address, encode, sha


def _fixture(*, blank=False):
    row, p, page = _case_row()
    _, _, image, _, _ = _case()
    line = page["ocr_lines"][0]
    line["conf"] = 1.0
    if blank:
        line["text"] = " "
    else:
        line.update(
            box_raw=[110, 210, 150, 230],
            polygon_raw=[[110, 210], [150, 210], [150, 230], [110, 230]],
        )
        image[211:215, 120:140] = 5
    error, corners, boxes = frames.projection(page, [line])
    line.update(box_deskewed=boxes[0].tolist(), raw_box_corners_deskewed=corners[0].tolist())
    page.update(
        n_pages=1,
        inverse_error_px=error,
        deskew_applied=False,
        effective_dpi=144,
        raster_renderer="test",
        raster_pdf_rotation=0,
    )
    p.update({k: v for k, v in page.items() if k != "ocr_lines"})
    fields = dict(region_kind="ref_box", semantic_role="bl_number", orientation="horizontal")
    region = p["regions"][0]
    region.update(
        **fields,
        clerk_line_ids=[] if blank else [0],
        mixed_line_ids=[],
        static_line_ids=[],
        unresolved_line_ids=[],
        mixed_line_splits=[],
        caption_placement="none",
        static_chrome_kind="none",
        vlm_borders=dict.fromkeys(n.verified_rules._SIDES, True),
        fill_style="none",
        ownership_confidence_mask={} if blank else {"0": "proposed"},
    )
    loc = dict(sha256=row["sha256"], page_index=row["page_index"])
    p["native_ref"] = dict(
        loc,
        pdf_id=page["pdf_id"],
        logical_index=0,
        raster_sha256=p["raster_sha256"],
        record_sha256=controls._raw_hash(page),
    )
    groups = dict(split_group_id="g", isolation_group_id="i")
    p["split_binding"].update(groups)
    p["primitive_sha256"] = "test"
    _sign(p)
    for o in (row, row["rules"], row["ink"], row["allocation"]):
        o["proposal_sha256"] = p["proposal_sha256"]
    refs = dict(
        **loc,
        **groups,
        split="train",
        native_record_sha256=p["native_ref"]["record_sha256"],
        arm="development",
        logical_index=0,
        review_sha256="review",
        proposal_sha256=p["proposal_sha256"],
        proof_spans=[] if blank else [dict(native_idx=0, start=0, end=len(line["text"]))],
    )
    row["style"] = dict(
        training_approved=False,
        reuse_approved=False,
        refs=refs,
        primitive_sha256=p["primitive_sha256"],
        deskew_wh=page["deskew_wh"],
    )
    row["typography"] = dict(training_approved=False)
    row["targeted"] = None
    span = dict(native_idx=0, start=0, end=len(line["text"]), proof_indices=[0])
    agreement = dict(
        region_id="R01",
        first=fields,
        second=dict(fields, instance="primary"),
        status="matched_proposal",
        canonical_mask="proposed",
        reasons=[],
        unresolved=False,
    )
    row["semantic"] = dict(
        training_approved=False,
        reuse_approved=False,
        refs=refs,
        regions=[agreement],
        spans=[]
        if blank
        else [
            dict(
                span,
                first=dict(kind="entry", region_id="R01", mask="proposed"),
                second=dict(kind="entry", region_id="R01"),
            )
        ],
    )
    cap = dict(
        region_id="R01",
        source=None,
        orientation=None if blank else "horizontal",
        stationery_line_ids=[],
        masks=dict(n_static_lines_bucket=False, caption_h_norm=False),
        reasons=["no_positive_stationery"],
    )
    atom = dict(
        span,
        region_id="R01",
        kind="entry",
        basis="historical_entry",
        semantic_index=0,
        layout_supported=True,
        reasons=[],
        witnesses=[],
    )
    owners = dict(
        training_approved=False, reuse_approved=False, captions=[cap], spans=[] if blank else [atom]
    )
    _bind_image(row, image)
    return row, p, page, image, owners


def _bind_image(row, image):
    for o in (row["rules"], row["style"], row["ink"]):
        o["deskewed_bgr_sha256"] = sha(memoryview(image))
    row["allocation"]["ink_sha256"] = sha(encode(row["ink"]))


def _entry(image):
    rect = (120, 211, 140, 215)
    patch = n.stationery_pdf.crop(image, rect).copy()
    proof = dict(changed_box_px=rect, changed_pixels=80, native_idx=0, object_indices=[2])
    return n.stationery_pdf.Print(proof, rect, patch, np.full_like(patch, 255), None)


@pytest.mark.parametrize("blank", [True, False])
def test_white_only_after_complete_allocation(monkeypatch, blank):
    args = _fixture(blank=blank)
    row, p, page, image, owners = args
    wire = encode([row, p, page, owners])
    before = image.copy()
    if not blank:
        assert n.analyze(*args)["counts"] == {"missing_originals": 1}

    def observe(*_):
        assert not blank
        return [_entry(image)]

    monkeypatch.setattr(n, "_intervene", observe)
    out = n.analyze(*args, originals=object())
    assert json.loads(encode(out)) == out and b"Example" not in encode(out)
    assert not out["training_approved"] and not out["reuse_approved"]
    region = out["regions"][0]
    assert region["source"] == ("blank_white" if blank else "entry_removed_white")
    assert region["n_static_lines_bucket"] == "0" and region["caption_h_norm"] == 0.0
    assert all(region["masks"].values())
    assert region["proof"]["interior_px"] == [101, 201, 300, 400]
    assert wire == encode([row, p, page, owners]) and np.array_equal(before, image)


@pytest.mark.parametrize("blank", [True, False])
@pytest.mark.parametrize("where", [(201, 101), (399, 299), (211, 180), (200, 180), (280, 300)])
def test_one_changed_channel_anywhere_in_cell_or_wall_blocks_zero(monkeypatch, blank, where):
    args = _fixture(blank=blank)
    row, _p, _page, image, _owners = args
    monkeypatch.setattr(n, "_intervene", lambda *_: [_entry(image)])
    image[where][2] ^= 1
    _bind_image(row, image)
    result = n.analyze(*args, originals=object())["regions"][0]
    assert result["source"] is result["n_static_lines_bucket"] is result["caption_h_norm"] is None
    assert not any(result["masks"].values())


@pytest.mark.parametrize(
    "reason",
    [
        "entry_missing",
        "partial",
        "gap",
        "fixed",
        "incomplete",
        "dispute",
        "focused",
        "unresolved",
        "incoming",
        "moved",
        "mixed",
        "repeat",
        "missing_second",
        "axis",
        "uncertain_slot",
        "unproved",
        "physical_failure",
        "mask",
    ],
)
def test_disagreement_and_absence_never_make_a_zero(monkeypatch, reason):
    args = _fixture()
    row, _p, _page, _image, owners = args
    atom = owners["spans"][0]
    c = owners["captions"][0]
    s = row["semantic"]
    if reason == "entry_missing":
        owners["spans"] = []
    if reason == "gap":
        atom["start"] += 1
    if reason == "partial":
        atom["end"] -= 1
    if reason == "fixed":
        s["spans"][0]["second"]["kind"] = "fixed"
    if reason == "incomplete":
        atom["layout_supported"] = False
    if reason == "dispute":
        s["regions"][0]["status"] = "disputed"
    if reason == "focused":
        row["targeted"] = {"regions": [dict(region_id="R01", reasons=["focused_role:disputed"])]}
    if reason == "unresolved":
        c["reasons"] = ["unresolved_ownership"]
    if reason == "incoming":
        c["incoming_disputes"] = [1]
    if reason == "moved":
        s["spans"][0]["second"]["region_id"] = "R02"
    if reason == "mixed":
        c["stationery_line_ids"] = [0]
    if reason == "repeat":
        s["regions"][0]["second"]["instance"] = "repeat"
    if reason == "missing_second":
        s["refs"]["review_sha256"] = None
    if reason == "axis":
        c["orientation"] = None
    if reason == "uncertain_slot":
        s["regions"][0]["canonical_mask"] = "unresolved"
    if reason == "unproved":
        atom["proof_indices"] = []
    if reason == "mask":
        c["masks"]["n_static_lines_bucket"] = True

    def observe(*_):
        assert reason == "physical_failure"
        return None

    monkeypatch.setattr(n, "_intervene", observe)
    region = n.analyze(*args, originals=object())["regions"][0]
    assert not any(region["masks"].values()) and region["reasons"]


@pytest.mark.parametrize(
    "reason", ["native", "pages", "raster", "scope", "controls", "rules", "mask", "claims"]
)
def test_detached_inputs_are_rejected(reason):
    args = _fixture()
    row, p, page, image, owners = args
    rules = n.verified_rules.analyze(row, p, page)
    if reason == "native":
        page["ocr_lines"][0]["text"] = "wrong"
    if reason == "pages":
        row["page_index"] += 1
    if reason == "raster":
        image[0, 0] = 1
    if reason == "scope":
        page["split"] = "val"
    if reason == "controls":
        row["semantic"]["refs"]["proof_spans"][0]["end"] -= 1
    if reason == "rules":
        rules["regions"][0]["edges"]["left"]["status"] = "wrong"
    if reason == "mask":
        owners["training_approved"] = True
    if reason == "claims":
        owners["captions"][0]["region_id"] = "other"
    with pytest.raises(ValueError):
        n.analyze(*args, rules=rules)


def test_other_boxes_or_unassigned_detection_inside():
    row, p, page, _image, _ = _fixture(blank=True)
    box = [101, 201, 300, 400]
    r = p["regions"][0]
    page["ocr_lines"][0]["box_deskewed"] = [100, 200, 105, 205]
    assert not n._allocated(box, r, p, row["allocation"], page)
    page["ocr_lines"][0]["box_deskewed"] = [10, 20, 90, 90]
    p["regions"].append(dict(id="other", box_norm_canonical=[0.1, 0.2, 0.3, 0.4]))
    assert not n._allocated(box, r, p, row["allocation"], page)


def test_real_pdf_reversible_removal_and_challenge_with_unseen_mark(tmp_path):
    src, v, page = _paper(tmp_path, 0)
    key = address(src)
    image = frames.image(src)
    text = page["ocr_lines"][0]["text"]
    proof = dict(native_idx=0, start=0, end=len(text))
    row = dict(sha256=key[0], page_index=key[1], semantic=dict(refs=dict(proof_spans=[proof])))
    originals = SimpleNamespace(
        history=SimpleNamespace(spans=lambda k, p: [dict(proof, text=text)]),
        corpus=SimpleNamespace(db=SimpleNamespace(selected={key: src})),
        vec={key: v},
    )
    p = dict(primitive_sha256=sha(encode(v)))
    prints = n._intervene(originals, row, p, page, image, [0])
    assert n._residual(image, (0, 0, 300, 200), prints)
    assert not n._residual(image, (0, 0, 300, 200), prints * 2)
    assert not n._residual(image, (0, 0, 5, 5), prints)
    image[1, 2, 1] = 254
    assert not n._residual(image, (0, 0, 300, 200), prints)
    with pytest.raises(ValueError, match="original"):
        n._intervene(originals, row, p, page, image, [0])
    page["ocr_lines"][0]["text"] = "changed"
    with pytest.raises(ValueError, match="independent"):
        n._intervene(originals, row, p, page, image, [0])


def test_reader_failure_and_missing_owners():
    row, p, page, image, owners = _fixture()
    row["semantic"] = None
    p["regions"] = None
    with pytest.raises(ValueError, match="Missing ownership"):
        n.analyze(row, p, page, image, owners)
    owners.update(captions=None, spans=None)
    out = n.analyze(row, p, page, image, owners)
    assert out["regions"] is None and out["counts"] == {"reader_failed": 1}


def test_open_boundary_cannot_establish_full_coverage():
    row, p, page, image, _ = _fixture(blank=True)
    physical = n.verified_rules.analyze(row, p, page)["regions"][0]
    r = p["regions"][0]
    band = row["rules"]["regions"][0]
    assert n._walls(image, r, physical, band)
    physical["edges"]["left"]["status"] = "clear_cut"
    assert n._walls(image, r, physical, band) is None
    physical["edges"]["left"]["status"] = "paired_raster"
    r["vlm_borders"]["left"] = False
    assert n._walls(image, r, physical, band) is None
