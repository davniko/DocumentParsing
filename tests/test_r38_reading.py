"""Offline contract checks for fresh and repaired R38 reads."""

import json
from copy import deepcopy

import numpy as np
import pytest
from PIL import Image

from scripts.r38_refine import reading
from scripts.r38_supervision import reader, transport


@pytest.fixture
def sheet():
    lines = [
        ("Marks", [5, 5, 45, 13]),
        (" ", [45, 5, 55, 13]),
        ("Goods", [60, 5, 95, 13]),
        ("Crates", [10, 28, 73, 42]),
        ("...?", [5, 50, 23, 60]),
        ("Two", [9, 67, 45, 72]),
        ("Signed: Å一", [5, 80, 46, 94]),
        ("Signed: Å一", [53, 80, 97, 94]),
    ]
    page = dict(
        deskew_wh=[100, 100],
        ocr_lines=[
            dict(native_idx=i, text=text, conf=0.9, box_raw=box, box_deskewed=box)
            for i, (text, box) in enumerate(lines)
        ],
        page_index=0,
        role="F",
        selection="hidden_selection",
        review_reasons=["hidden_review"],
        control_spans=["hidden_control"],
        old_response="hidden_answer",
    )
    return page, np.full((100, 100, 3), [20, 70, 235], dtype=np.uint8)


def test_blind_wire_preserves_schema_ocr_and_clean_and_indexed_views(sheet):
    page, image = sheet
    before = deepcopy(page)
    pixels = image.copy()
    raw = reading.payload(page, image)
    assert raw == reading.payload(page, image, errors=[])
    assert page == before and np.array_equal(image, pixels)
    assert b"hidden_" not in raw
    actual = json.loads(raw)
    legacy = reader.build_request(page, Image.fromarray(pixels[:, :, ::-1]))
    expected = json.loads(transport.prepare(legacy, by_price=True))
    assert actual["provider"] == transport.routing(True)
    assert actual["provider"]["zdr"] and actual["provider"]["data_collection"] == "deny"
    assert actual["provider"]["sort"] == "price"
    system, views = actual["messages"]
    assert views == expected["messages"][1]
    assert system["content"].startswith(reader.SYSTEM_PROMPT)
    assert "total_pkgs_or_ctrs_words" in system["content"]
    assert "table_columns_resolved=false" in system["content"]
    assert "physically distinct fields" in system["content"]
    assert "packet-dependent" in system["content"]
    assert "unruled edges" in system["content"]
    assert "unsuccessful attempt" not in system["content"]
    assert actual["response_format"]["json_schema"] == reader.JSON_SCHEMA_SPEC
    assert json.dumps(actual["response_format"]) == json.dumps(expected["response_format"])
    actual["messages"][0] = expected["messages"][0]
    assert actual == expected


@pytest.mark.parametrize(
    "image",
    [
        None,
        np.zeros((100, 100), np.uint8),
        np.zeros((100, 100, 4), np.uint8),
        np.zeros((100, 100, 3), np.float32),
        np.zeros((100, 95, 3), np.uint8),
    ],
)
def test_refuse_wrong_frame(sheet, image):
    with pytest.raises(ValueError):
        reading.payload(sheet[0], image)


def test_repairs_do_not_disclose_control_or_previous_answer(sheet):
    errors = ["R09:invalid_box", "schema:hidden_answer:provider_key", "R09:invalid_box"]
    raw = reading.payload(*sheet, errors)
    assert b"hidden_" not in raw
    system, views, feedback = json.loads(raw)["messages"]
    assert "unsuccessful attempt" in system["content"]
    assert views == json.loads(reading.payload(*sheet))["messages"][1]
    assert feedback["content"].endswith(json.dumps(["R09:invalid_box", "schema_mismatch"]))
    assert raw == reading.payload(*sheet, tuple(errors))


@pytest.mark.parametrize(
    "invalid",
    [
        ["R01:entered_span_conflict=1"],
        ["duplicate_singleton:signature"],
        ["api:incomplete"],
        ["record_ids_not_entered_cargo=[7]\nprivate"],
        ["missing_native_ids=[1, private]"],
        ["R01:column_order", "reviewer answer"],
        [None],
        "missing_content",
        {"answer": "old"},
    ],
)
def test_refuse_untrusted_feedback(sheet, invalid):
    with pytest.raises(ValueError):
        reading.payload(*sheet, invalid)


def region(pos, role, kind, box, **ownership):
    data = dict(
        id=f"R{pos:02d}",
        semantic_role=role,
        region_kind=kind,
        box_1000=box,
        orientation="horizontal",
        borders=dict.fromkeys(("top", "bottom", "left", "right"), False),
        static_chrome_kind="none",
        caption_placement="none",
        static_line_ids=[],
        clerk_line_ids=[],
        mixed_line_ids=[],
        unresolved_line_ids=[],
        mixed_line_splits=[],
        table_column_headers=[],
        table_columns_resolved=True,
    )
    return {**data, **ownership}


@pytest.fixture
def observation():
    controls = dict.fromkeys(reader.Observation.model_fields["evidence"].annotation.model_fields)
    regions = [
        region(
            1,
            "cargo_header",
            "cargo_header",
            [0, 0, 1000, 200],
            static_line_ids=[0, 2],
            table_column_headers=[[0], [2]],
            table_columns_resolved=False,
        ),
        region(
            2,
            "cargo_canvas",
            "cargo_canvas",
            [0, 200, 1000, 620],
            clerk_line_ids=[3],
            unresolved_line_ids=[4],
        ),
        region(
            3,
            "total_pkgs_or_ctrs_words",
            "execution_box",
            [0, 620, 1000, 750],
            clerk_line_ids=[5],
        ),
    ]
    for pos, line, left in ((4, 6, 0), (5, 7, 500)):
        regions.append(
            region(
                pos,
                "signature",
                "execution_box",
                [left, 750, left + 500, 1000],
                mixed_line_ids=[line],
                mixed_line_splits=[dict(line_id=line, static_text="Signed:", clerk_text="Å一")],
            )
        )
    return dict(
        **controls,
        evidence=controls,
        visual_defects=[],
        regions=regions,
        cargo_logical_records=[dict(record_type="goods_item", line_ids=[3], continuation=None)],
        unresolved_record_line_ids=[],
    )


@pytest.mark.parametrize(
    ("defect", "error"),
    [
        ("outside_summary", "record_ids_not_entered_cargo=[5]"),
        ("ownership_unknown", "record_ids_not_entered_cargo=[4]"),
        ("missing_header", "R01:empty_or_repeated_header"),
    ],
)
def test_failures_are_detected_and_sent_without_rewriting_observations(
    sheet, observation, defect, error
):
    page, image = sheet
    broken = deepcopy(observation)
    if defect == "outside_summary":
        broken["cargo_logical_records"].append(
            dict(record_type="summary", line_ids=[5], continuation="none")
        )
    elif defect == "ownership_unknown":
        broken["unresolved_record_line_ids"] = [4]
    else:
        broken["regions"][0]["table_column_headers"] = [[0], [], [2]]
    failed = reader.validate_response(page, json.dumps(broken), reasoning_tokens=1)
    assert failed["parsed"] is None and failed["errors"] == [error]
    raw = reading.payload(page, image, failed["errors"])
    assert json.loads(raw)["messages"][-1]["content"].endswith(json.dumps([error]))
    # A structurally valid new observation still requires semantic and physical review.
    accepted = reader.validate_response(page, json.dumps(observation), reasoning_tokens=1)
    assert accepted["errors"] == []
    assert accepted["diagnostics"]["exact_mixed_split_count"] == 2
    assert accepted["diagnostics"]["entered_cargo_count"] == 1
    assert accepted["diagnostics"]["covered_count"] == 7
    assert {
        "R01:unresolved_columns",
        "R02:unresolved_ownership",
        "duplicate_singleton:signature",
    } <= set(accepted["review_reasons"])
