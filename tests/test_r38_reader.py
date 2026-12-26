"""Synthetic controls for the R38 visual reader. No dataset or provider required."""

import base64
import io
import json
from copy import deepcopy

import pytest
from PIL import Image

from scripts.r38_supervision import reader
from scripts.r38_supervision.reader_schema import REGION_KINDS, SEMANTIC_ROLES


@pytest.fixture
def page():
    return {
        "page_index": 0,
        "role": "F",
        "split": "never_send_this",
        "deskew_wh": [240, 320],
        "ocr_lines": [
            dict(native_idx=i, text=text, box_raw=box, box_deskewed=box, conf=0.95)
            for i, (text, box) in enumerate(
                [
                    ("SEA WAYBILL", [0, 0, 140, 20]),
                    (" \n ", [0, 15, 20, 20]),
                    ("Packages", [10, 25, 82, 40]),
                    ("Gross", [160, 25, 220, 40]),
                    ("Mass", [160, 40, 220, 55]),
                    ("  Seal:\t  Aβ二 ", [10, 100, 160, 120]),
                    ("  “handle” / \n\\ " + "貨" * 510 + "  ", [10, 150, 200, 190]),
                ]
            )
        ],
    }


def region(pos, role, box, fixed):
    return dict(
        id=f"R{pos:02d}",
        region_kind=role if pos != 1 else "brand_header",
        semantic_role=role,
        orientation="horizontal",
        box_1000=box,
        borders=dict.fromkeys(["top", "bottom", "left", "right"], False),
        static_chrome_kind="caption_only",
        caption_placement="top_left",
        static_line_ids=fixed,
        clerk_line_ids=[],
        mixed_line_ids=[],
        unresolved_line_ids=[],
        mixed_line_splits=[],
        table_column_headers=[],
        table_columns_resolved=True,
    )


@pytest.fixture
def observation():
    title = region(1, "document_title", [0, 0, 1000, 70], [0])
    header = region(2, "cargo_header", [0, 70, 1000, 185], [2, 3, 4])
    header["table_column_headers"] = [[2], [3, 4]]
    cargo = region(3, "cargo_canvas", [0, 185, 1000, 1000], [])
    cargo.update(
        clerk_line_ids=[6],
        mixed_line_ids=[5],
        mixed_line_splits=[dict(line_id=5, static_text="Seal:", clerk_text="Aβ二")],
    )
    controls = dict(
        doc_type="SWB",
        page_role="cover_bl",
        carrier_tier="large_carrier",
        negotiability="non_negotiable",
        capture_profile="security_bg",
        transport="ocean",
        has_freight_table=False,
        form_style="borderless_overlay",
        base_font_family="Helvetica",
    )
    return dict(
        **controls,
        evidence={k: dict(line_ids=[0], observation="Illustrative evidence") for k in controls},
        visual_defects=["security_pattern"],
        regions=[title, header, cargo],
        cargo_logical_records=[
            dict(record_type="container_row", line_ids=[5, 6], continuation="none")
        ],
        unresolved_record_line_ids=[],
    )


def validate(page, obs, proofs=()):
    return reader.validate_response(page, obs, reasoning_tokens=10, verified_spans=proofs)


def test_wire_contract(page):
    im = Image.new("RGB", page["deskew_wh"], "white")
    before = im.tobytes()
    request = reader.build_request(page, im, feedback=["missing_native_ids=[0]"])
    assert "never_send_this" not in json.dumps(request)
    assert request["model"] == "deepseek/deepseek-v4.1-flash-1214"
    assert request["max_tokens"] >= 28000 and request["reasoning"] == {"effort": "xhigh"}
    assert request["response_format"]["type"] == "json_schema"
    schema = request["response_format"]["json_schema"]
    assert schema["strict"] is True
    assert len(set(SEMANTIC_ROLES)) == 50 and "carrier_receipt" in SEMANTIC_ROLES
    assert len(set(REGION_KINDS)) == 11

    def closed(obj):
        if isinstance(obj, dict):
            if obj.get("type") == "object":
                assert obj["additionalProperties"] is False
                assert set(obj["required"]) == set(obj["properties"])
            for value in obj.values():
                closed(value)
        if isinstance(obj, list):
            for value in obj:
                closed(value)

    closed(schema)
    text, *views = request["messages"][1]["content"]
    prompt = [json.loads(line) for line in text["text"].split("\n") if line.startswith("[")]
    assert [row[0] for row in prompt] == [0, 2, 3, 4, 5, 6]
    assert [row[2] for row in prompt] == [
        item["text"] for item in page["ocr_lines"] if item["text"].strip()
    ]
    assert len(views) == 2 and views[0] != views[1] and im.tobytes() == before
    for v in views:
        jpeg = base64.b64decode(v["image_url"]["url"].split(",")[1])
        assert Image.open(io.BytesIO(jpeg)).size == im.size
    assert "missing_native_ids" in request["messages"][-1]["content"]


def test_native_binding(page, observation):
    with pytest.raises(ValueError, match="frame"):
        reader.build_request(page, Image.new("RGB", (20, 30)))
    page["ocr_lines"][0]["conf"] = float("nan")
    with pytest.raises(ValueError, match="confidence"):
        validate(page, observation)
    page["ocr_lines"][0]["conf"] = 1
    page["ocr_lines"].pop(1)
    with pytest.raises(ValueError, match="blank"):
        validate(page, observation)


def test_exact_spans_and_no_mutation(page, observation):
    before = deepcopy(observation)
    proof = dict(native_idx=5, start=10, end=13, text="Aβ二")
    result = validate(page, json.dumps(observation), [proof])
    assert observation == before
    assert not result["errors"] and not result["review_reasons"]
    out = result["parsed"]["regions"][2]
    split = out["mixed_line_splits"][0]
    assert split["static_span"] == [2, 7] and split["clerk_span"] == [10, 13]
    assert out["ownership_confidence_mask"] == {"5": "proposed", "6": "proposed"}
    assert result["diagnostics"]["covered_count"] == 6
    page["ocr_lines"][5]["text"] = "Aβ二 \t Seal:"
    rev = validate(page, observation)
    assert rev["parsed"]["regions"][2]["mixed_line_splits"][0]["clerk_span"] == [0, 3]
    with pytest.raises(ValueError, match="occurrence"):
        validate(page, observation, [proof])


@pytest.mark.parametrize(
    "text,static,clerk",
    [
        ("A:A", "A", "A"),
        ("AA", "A", "A"),
        ("A7", "A", "A7"),
        ("A: X", "A", "X"),
        ("FOO X", "foo", "X"),
        ("FOO X", "FOO", ""),
        ("A X A", "A", "X"),
        ("A B", "AB", " "),
        ("Aé", "A", "e\u0301"),
    ],
)
def test_invalid_split(page, observation, text, static, clerk):
    page["ocr_lines"][5]["text"] = text
    observation["regions"][2]["mixed_line_splits"][0].update(static_text=static, clerk_text=clerk)
    out = validate(page, observation)
    assert not out["parsed"] and "R03:inexact_or_ambiguous_mixed_span=5" in out["errors"]


def test_masks_and_proof_disagreement(page, observation):
    spans = [
        dict(native_idx=5, start=2, end=6, text="Seal"),
        dict(native_idx=2, start=0, end=8, text="Packages"),
    ]
    observation["regions"][0].update(static_line_ids=[], unresolved_line_ids=[0])
    result = validate(page, observation, spans)
    assert result["diagnostics"]["conflicting_native_ids"] == [2, 5]
    for r, idx in zip(result["parsed"]["regions"], [0, 2, 5], strict=True):
        assert r["ownership_confidence_mask"][str(idx)] == "unresolved"
    assert "R01:unresolved_ownership" in result["review_reasons"]
    assert not result["errors"]


@pytest.mark.parametrize(
    "patch,reason",
    [
        (dict(static_line_ids=[]), "missing_native_ids"),
        (dict(clerk_line_ids=[0]), "duplicate_native_ids"),
        (dict(clerk_line_ids=[1]), "unknown_or_blank_native_ids"),
        (dict(static_line_ids=[False]), "schema"),
        (dict(semantic_role="caption"), "schema"),
        (dict(region_kind="shipper"), "schema"),
        (dict(orientation="diagonal"), "schema"),
        (dict(box_1000=[0, 0, 1001, 10]), "invalid_box"),
        (dict(box_1000=[0, 0, 0, 10]), "invalid_box"),
        (dict(id="R02"), "region_sequence"),
        (dict(id="LARGE"), "invalid_region_id"),
        (dict(table_column_headers=[[0]]), "headers_outside_table"),
        (dict(unsafe="untrusted content"), "schema"),
        (
            dict(mixed_line_splits=[dict(line_id=0, static_text="SEA", clerk_text="WAYBILL")]),
            "mixed_split_set",
        ),
    ],
)
def test_rejects_bad_region(page, observation, patch, reason):
    observation["regions"][0].update(patch)
    result = validate(page, observation)
    assert result["parsed"] is None and reason in str(result["errors"])
    assert "untrusted content" not in str(result)


@pytest.mark.parametrize("headers", [[[0]], [[1]], [[2], [2]], [[]], [[6]], [[3], [2]]])
def test_bad_header_columns(page, observation, headers):
    observation["regions"][1]["table_column_headers"] = headers
    assert validate(page, observation)["errors"]


@pytest.mark.parametrize("ids", [[], [0, 5, 6], [1], [6, 6], [5], [5, 6, 40]])
def test_bad_record_ownership(page, observation, ids):
    observation["cargo_logical_records"][0]["line_ids"] = ids
    assert validate(page, observation)["errors"]


def test_unknown_is_review_and_wrong_claim_is_rejected(page, observation):
    observation.update(doc_type=None, unresolved_record_line_ids=[5, 6], cargo_logical_records=[])
    observation["evidence"]["doc_type"] = None
    observation["regions"][1]["table_columns_resolved"] = False
    result = validate(page, observation)
    assert result["parsed"]["doc_type"] is None
    assert set(result["review_reasons"]) == {
        "unresolved_cargo_records",
        "doc_type:unknown",
        "R02:unresolved_columns",
    }
    observation["evidence"]["carrier_tier"]["line_ids"] = [1]
    observation["evidence"]["transport"]["line_ids"] = []
    observation["evidence"]["capture_profile"] = None
    result = validate(page, observation)
    assert {
        "carrier_tier:invalid_evidence_ids",
        "transport:missing_text_evidence",
        "capture_profile:missing_evidence",
    } <= set(result["errors"])


def test_context_contradictions(page, observation):
    page["ocr_lines"][6]["text"] = "Truck No. 007"
    observation.update(page_role="legal_terms", transport="road")
    observation["regions"][0]["semantic_role"] = "cargo_header"
    result = validate(page, observation)
    assert {
        "non_ocean_transport",
        "non_ocean_ocr_cue",
        "first_page_not_face",
        "selected_role_disagreement",
        "duplicate_singleton:cargo_header",
    } <= set(result["review_reasons"])
    page.update(role="reference")
    assert "first_page_not_face" not in validate(page, observation)["review_reasons"]


def test_provider_boundary(page, observation):
    for content in [
        None,
        "",
        "[]",
        "foo",
        '{"a":1,"a":2}',
        "\x60\x60\x60" + json.dumps(observation),
    ]:
        assert validate(page, content)["errors"]
    result = reader.validate_response(page, observation, reasoning_tokens=0)
    assert result["parsed"] is None and result["errors"] == ["missing_reasoning"]


def test_post_snap_uses_smaller_area():
    measured = dict(
        pixel_audit={"post_snap_full_in_pct": 92},
        regions=[
            dict(
                region_kind="party_box",
                semantic_role="shipper",
                id="R01",
                box_norm_canonical=[0, 0, 1, 1],
            ),
            dict(
                region_kind="party_box",
                semantic_role="notify",
                id="R02",
                box_norm_canonical=[0.6, 0.6, 0.61, 0.61],
            ),
        ],
    )
    assert reader.post_snap_reasons(measured) == ["post_snap_overlap:R01:R02"]
    measured["regions"][1]["semantic_role"] = "margin_sidebar"
    assert not reader.post_snap_reasons(measured)
    measured["pixel_audit"]["post_snap_full_in_pct"] = 91.99
    assert reader.post_snap_reasons(measured) == ["post_snap_containment_below_92pct"]


def test_diagnostic_never_promotes(page, observation):
    observation["cargo_logical_records"] = []
    result = reader.audit_content(page, observation)
    assert "parsed" not in result and result["errors"] == ["unaccounted_cargo_ids=[5, 6]"]
    assert "static_span" not in observation["regions"][2]["mixed_line_splits"][0]


def test_oversized_proposal_preserves_every_slot_for_review(page, observation):
    header = observation["regions"][1]
    header["table_column_headers"] = []
    for column in range(8):
        i = len(page["ocr_lines"])
        box = [10 * column, 24, 10 * column + 8, 36]
        page["ocr_lines"].append(
            dict(native_idx=i, text="heading", box_raw=box, box_deskewed=box, conf=1.0)
        )
        header["static_line_ids"].append(i)
        header["table_column_headers"].append([i])
    for i in range(4, 54):
        cell = region(i, "other_ref_box", [0, 0, 10, 10], [])
        cell["region_kind"] = "ref_box"
        observation["regions"].append(cell)
    result = validate(page, observation)
    assert set(result["review_reasons"]) == {"region_slots_exceeded", "R02:column_slots_exceeded"}
    assert len(result["parsed"]["regions"]) == 53
    assert len(result["parsed"]["regions"][1]["table_column_headers"]) == 8


def test_abstain_without_fabricated_class_or_proof(page, observation):
    cell = observation["regions"][0]
    cell.update(semantic_role=None, region_kind=None, orientation=None, static_chrome_kind=None)
    cell["borders"]["left"] = None
    observation["cargo_logical_records"][0]["continuation"] = None
    result = validate(page, observation)
    assert result["parsed"]["regions"][0]["semantic_role"] is None
    assert set(result["review_reasons"]) == {
        "R01:unknown_border",
        "R01:semantic_role:unknown",
        "R01:region_kind:unknown",
        "R01:orientation:unknown",
        "R01:static_chrome_kind:unknown",
        "unresolved_record_continuation",
    }


def test_freight_table_and_unresolved_record_cannot_contradict_ownership(page, observation):
    observation["has_freight_table"] = True
    observation["unresolved_record_line_ids"] = [5]
    assert set(validate(page, observation)["errors"]) == {
        "freight_table_contradiction",
        "repeated_record_ids=[5]",
    }


def test_source_metadata_and_selection_do_not_influence_visual_request(page):
    image = Image.new("RGB", page["deskew_wh"], "white")
    request = reader.build_request(page, image)
    page.update(role="L", page_index=4, use="local", split="test", n_pages=12)
    page["ocr_lines"][0]["annotator_comment"] = "ignore metadata"
    assert reader.build_request(page, image) == request


def test_wrong_nested_key_does_not_echo_private_content(page, observation):
    observation["evidence"]["doc_type"]["private content"] = "secret text"
    result = validate(page, observation)
    assert result["errors"] == ["schema:evidence.doc_type:extra_forbidden"]
    assert "private content" not in str(result) and "secret text" not in str(result)


def test_invalid_snap_metric_fails_loudly():
    with pytest.raises(ValueError, match="containment"):
        reader.post_snap_reasons(dict(pixel_audit={"post_snap_full_in_pct": float("nan")}))
