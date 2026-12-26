"""Blind pair classification controls, with no external dependencies or user data."""

import json

import pytest
from PIL import Image

from scripts.r38_supervision import sequence_reader as reader


@pytest.fixture
def pages():
    def page(text):
        return dict(
            role="hidden_role",
            source="private_key",
            deskew_wh=[120, 120],
            ocr_lines=[
                dict(
                    native_idx=i,
                    text=t,
                    conf=0.98,
                    box_raw=[5, 5, 50, 12],
                    box_deskewed=[5, 5, 50, 12],
                )
                for i, t in enumerate(text)
            ],
        )

    return page(["  β:AB五-10 ", "   ", "Face"]), page(["Schedule", "", " ", "AB五-10"])


@pytest.fixture
def pair():
    return dict(
        page_role="hybrid_rider",
        same_shipment=True,
        relationship="continuation",
        first_line_ids=[0, 2],
        later_line_ids=[0, 3],
        observation="Shared reference with new schedule.",
        repeated_reference=dict(kind="bill", text="AB五-10", first_id=0, later_id=3),
    )


def validate(pages, pair):
    return reader.validate_pair(*pages, json.dumps(pair), reasoning_tokens=10)


def test_build(pages):
    im = Image.new("RGB", (120, 120))
    messages = reader.build_messages(pages[0], im, pages[1], im)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "private_key" not in json.dumps(messages) and "hidden_role" not in json.dumps(messages)
    a, iv, b, jv = messages[1]["content"]
    assert json.loads(a["text"].splitlines()[1])[-1] == "  β:AB五-10 "
    assert json.loads(b["text"].splitlines()[2])[0] == 3
    for v in iv, jv:
        assert v["image_url"]["url"].startswith("data:image/jpeg;base64,")
    with pytest.raises(ValueError):
        reader.build_messages(pages[0], im, pages[1], Image.new("RGB", (60, 120)))
    schema = reader.JSON_SCHEMA_SPEC
    assert schema["strict"] and "$ref" not in json.dumps(schema)
    for obj in schema["schema"], schema["schema"]["properties"]["repeated_reference"]["anyOf"][0]:
        assert (
            set(obj["required"]) == set(obj["properties"]) and obj["additionalProperties"] is False
        )


@pytest.mark.parametrize(
    "role,relation",
    [
        ("cover_bl", "repeat"),
        ("continuation_rider", "continuation"),
        ("hybrid_rider", "continuation"),
        ("legal_terms", "other"),
        ("other", "other"),
    ],
)
def test_validate(pages, pair, role, relation):
    pair.update(page_role=role, relationship=relation)
    result = validate(pages, pair)
    assert not result["errors"]
    ref = result["parsed"]["repeated_reference"]
    assert ref["first_span"] == [4, 10] and ref["later_span"] == [0, 6]
    assert bool(result["review_reasons"]) == (relation != "continuation")


@pytest.mark.parametrize(
    "change",
    [
        {"page_role": "legal_terms"},
        {"relationship": "repeat"},
        {"same_shipment": False},
        {"same_shipment": None},
        {"same_shipment": 1},
        {"observation": " "},
        {"first_line_ids": []},
        {"later_line_ids": []},
        {"first_line_ids": [1]},
        {"first_line_ids": [0, 3]},
        {"later_line_ids": [3, 3]},
        {"later_line_ids": [True]},
        {"later_line_ids": [0]},
        {"first_line_ids": [2]},
        {"observation": "a" * 321},
        {"private_key": False},
    ],
)
def test_invalid(pages, pair, change):
    pair.update(change)
    result = validate(pages, pair)
    assert result["errors"] and not result["parsed"]
    assert "private_key" not in json.dumps(result)


@pytest.mark.parametrize("text", ["A", "AB", "AB五-1", " ", "AB五-10 ", "ab五-10", "AB五-100"])
def test_span(pages, pair, text):
    pair["repeated_reference"]["text"] = text
    assert "first:invalid_reference_span" in validate(pages, pair)["errors"]


def test_repeated_span(pages, pair):
    pages[1]["ocr_lines"][3]["text"] += " AB五-10"
    assert validate(pages, pair)["errors"] == ["later:invalid_reference_span"]


def test_abstain(pages, pair):
    pair.update(repeated_reference=None)
    assert validate(pages, pair)["review_reasons"] == ["same_without_exact_reference"]
    pair.update(
        page_role=None, relationship=None, same_shipment=None, first_line_ids=[], later_line_ids=[]
    )
    result = validate(pages, pair)
    assert len(result["review_reasons"]) == 3 and result["parsed"] == pair


def test_wire(pages, pair):
    for content in ['{"a":1,"a":2}', "", "{"]:
        assert reader.validate_pair(*pages, content, reasoning_tokens=1)["errors"]
    assert reader.validate_pair(*pages, json.dumps(pair), reasoning_tokens=0)["errors"] == [
        "missing_reasoning"
    ]
