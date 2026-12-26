"""A PDF rule must cross OCR padding only. No private pages or ledger needed."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.r38_v2 import tables_header


def _title():
    gray = np.full((1800, 200), 255, np.uint8)
    gray[80:83] = 0
    gray[68:73, 55:145] = 0
    gray[90:93, 28:68] = 0
    gray[90:93, 118:158] = 0
    obj = dict(width_px=3.0, width_pt=1.1, object_id=[0], kind="line")
    scan = SimpleNamespace(gray=gray, rules=([], [(0, 200, 81.5, obj)]))
    lines = [
        dict(text="Title", box_deskewed=[50, 64, 150, 76]),
        dict(text="Left", box_deskewed=[24, 81, 72, 94]),
        dict(text="Right", box_deskewed=[114, 81, 165, 94]),
    ]
    page = dict(deskew_wh=[200, 1800], ocr_lines=lines)
    owners = [
        dict(
            native_idx=i,
            region_id="hdr",
            layout_supported=True,
            kind="fixed",
            reasons=[],
            start=0,
            end=len(line["text"]),
        )
        for i, line in enumerate(lines)
    ]
    h = dict(
        id="hdr",
        static_line_ids=[0, 1, 2],
        orientation="horizontal",
        caption_placement="top_center",
        box_norm_canonical=[0, 0, 1, 1],
    )
    cell = dict(line_ids=[0, 1, 2], basis="fixed", caption_placement="top_center")
    return h, cell, {1, 2}, owners, page, scan, [0, 60, 200, 100]


def test_padded_title_requires_and_preserves_a_measured_gap():
    args = _title()
    assert tables_header._padded_title(*args) == dict(
        line_id=0,
        band_px=[80, 83],
        blank_row_px=83,
        first_heading_top_px=81,
        pdf_center_px=81.5,
    )
    assert args[4]["ocr_lines"][1]["box_deskewed"] == [24, 81, 72, 94]


@pytest.mark.parametrize(
    "defect",
    [
        "placement",
        "partial_title",
        "foreign",
        "unconfirmed",
        "entry",
        "extra",
        "off_center",
        "title_touches",
        "no_pdf",
        "two_pdf",
        "no_rule",
        "broken",
        "upper_ink",
        "lower_ink",
        "rule_only",
        "crossed",
        "outside",
    ],
)
def test_padded_title_vetoes(defect):
    args = _title()
    h, cell, _, owners, page, scan, bounds = args
    lines = page["ocr_lines"]
    if defect == "placement":
        cell["caption_placement"] = "top_left"
    elif defect == "partial_title":
        owners[0]["end"] -= 1
    elif defect == "foreign":
        owners[1]["region_id"] = "other"
    elif defect == "unconfirmed":
        owners[2]["reasons"] = ["conflict"]
    elif defect == "entry":
        owners[1]["kind"] = "entry"
    elif defect == "extra":
        h["static_line_ids"].append(3)
        cell["line_ids"].append(3)
    elif defect == "off_center":
        lines[0]["box_deskewed"][2] = 99
    elif defect == "title_touches":
        lines[0]["box_deskewed"][3] = 81
    elif defect == "no_pdf":
        scan.rules[1].clear()
    elif defect == "two_pdf":
        scan.rules[1].append((0, 200, 80, scan.rules[1][0][3]))
    elif defect == "no_rule":
        scan.gray[80:83] = 255
    elif defect == "broken":
        scan.gray[80:83, 87] = 255
    elif defect == "upper_ink":
        scan.gray[79, 87] = 0
    elif defect == "lower_ink":
        scan.gray[83, 124] = 0
    elif defect == "rule_only":
        scan.gray[90:93, 28:68] = 255
    elif defect == "crossed":
        lines[1]["box_deskewed"][1] = 79
    elif defect == "outside":
        bounds[0] = 25
    else:
        raise AssertionError(defect)
    assert tables_header._padded_title(*args) is None
