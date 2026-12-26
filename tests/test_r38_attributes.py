"""Synthetic, local-only checks for the blind attribute channel."""

import base64
import io
import json
from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from test_r38_verified_style import _case

from scripts.r38_refine import attributes as a
from scripts.r38_supervision import controls, frames
from scripts.r38_supervision.store import encode, sha


def _seal(p):
    p.pop("proposal_sha256", None)
    p["proposal_sha256"] = sha(encode(p))


def _scene():
    _, p, page = _case()
    lines = []

    def line(text, x, y, u, v):
        i = len(lines)
        lines.append(
            dict(
                native_idx=i,
                detection_index=i,
                text=text,
                conf=1.0,
                box_raw=[x, y, u, v],
                polygon_raw=[[x, y], [u, y], [u, v], [x, v]],
            )
        )

    line("SEA WAYBILL", 4, 2, 68, 12)
    line(" ", 70, 2, 98, 12)
    line(" Issuing NVOCC  二 ", 4, 14, 92, 25)
    for j in range(8):
        line(f"Head {j}", 2 + 12 * j, 46, 12 + 12 * j, 53)
    line("stack", 2, 54, 10, 59)
    line("entry", 4, 85, 50, 96)
    page["ocr_lines"] = lines
    error, corners, boxes = frames.projection(page, lines)
    page["inverse_error_px"] = p["inverse_error_px"] = error
    for t, b, c in zip(lines, boxes, corners, strict=True):
        t.update(box_deskewed=b.tolist(), raw_box_corners_deskewed=c.tolist())
    p["native_ref"]["record_sha256"] = controls._raw_hash(page)
    groups = [[3, 11], *[[i] for i in range(4, 11)]]
    regions = [
        dict(
            id="R01",
            basis="issuer",
            static_chrome_kind="brand_chrome",
            caption_placement="none",
            line_ids=[2],
        ),
        dict(
            id="R02",
            basis="fixed",
            static_chrome_kind="cargo_col_hdrs",
            caption_placement="top_left",
            line_ids=[3, 11],
        ),
        dict(
            id="R03",
            basis="entry_only",
            static_chrome_kind="none",
            caption_placement="none",
            line_ids=[12],
        ),
    ]
    cells = []
    for r, box in zip(regions, ([0, 0, 1, 0.2], [0, 0.2, 1, 0.4], [0, 0.4, 1, 1]), strict=True):
        cells.append(
            dict(
                id=r["id"],
                box_norm_canonical=box,
                static_chrome_kind=r["static_chrome_kind"],
                caption_placement=r["caption_placement"],
                semantic_role="cargo_header" if r["id"] == "R02" else "PRIOR_ANSWER",
                table_columns_resolved=True,
                table_column_headers=deepcopy(groups) if r["id"] == "R02" else [],
            )
        )
    p.update(
        regions=cells,
        stratum="comparison",
        doc_type="MBL",
        carrier_tier=None,
        form_style="semi_ruled_horiz",
        has_freight_table=False,
    )
    _seal(p)
    obs = dict(
        carrier_tier="nvocc_forwarder",
        carrier_basis="issuer_forwarder",
        carrier_ids=[2],
        doc_type="SWB",
        doc_basis="waybill_title",
        doc_ids=[0],
        form_style="semi_ruled_horiz",
        form_cells=["R02", "R03"],
        regions=regions,
        missing=[],
        tables={
            "cargo": dict(
                present=True, headings=True, region_id="R02", groups=groups, line_ids=[3, 4]
            ),
            "container": dict(
                present=None, headings=None, region_id=None, groups=None, line_ids=[]
            ),
            "freight": dict(
                present=False, headings=False, region_id=None, groups=[], line_ids=[12]
            ),
        },
    )
    return page, p, obs


def _check(page, p, obs):
    return a.validate(page, p, json.dumps(obs))


def test_strict_schema_and_evidence():
    schema = a.contract()
    assert schema == a.JSON_SCHEMA_SPEC and schema["strict"] is True
    assert b"$ref" not in encode(schema) and b"$defs" not in encode(schema)

    def inspect(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for value in node.values():
                inspect(value)
        elif isinstance(node, list):
            for value in node:
                inspect(value)

    inspect(schema)
    scene = _scene()
    prior = deepcopy(scene)
    out = _check(*scene)
    assert prior == scene and out["errors"] == []
    assert out["decisions"] == scene[-1] | {"has_freight_table": False}
    assert "column_slots_exceeded" in out["review_reasons"]
    assert "negative_requires_physical_check" in out["review_reasons"]
    assert out["diagnostics"]["controls"] == dict(
        doc_type="disagree",
        carrier_tier="first_unknown",
        form_style="agree",
        has_freight_table="agree",
    )
    assert out["diagnostics"]["groups"] == dict(
        cargo="agree", container="both_unknown", freight="first_unknown"
    )
    assert all(x not in encode(out) for x in (b"SEA WAYBILL", b"Issuing", b"PRIOR_ANSWER"))


def test_messages_are_invariant_to_answers_preserve_native_gaps_and_do_not_echo_feedback():
    page, p, _ = _scene()
    image = np.zeros((200, 100, 3), np.uint8)
    image[:, :, 2] = 255
    msg = a.messages(page, p, image)
    text, view = msg[1]["content"]
    decoded = json.loads(text["text"][text["text"].index("{") :])
    assert decoded["ocr"][1] == [2, 40, 70, 920, 125, " Issuing NVOCC  二 "]
    assert decoded["cells"][0] == ["R01", 0, 0, 1000, 200]
    assert "PRIOR_ANSWER" not in text["text"] and "sample" not in text["text"]
    assert (
        Image.open(io.BytesIO(base64.b64decode(view["image_url"]["url"].split(",")[1]))).getpixel(
            (0, 0)
        )[0]
        > 250
    )
    p.update(
        controls="private",
        doc_type="HBL",
        carrier_tier="large_carrier",
        has_freight_table=True,
        form_style=None,
    )
    for r in p["regions"]:
        r.update({k: "unseen" for k in r if k not in {"id", "box_norm_canonical"}})
    _seal(p)
    assert msg == a.messages(page, p, image)
    assert a.messages(page, p, image, ["region_set"])[:-1] == msg
    with pytest.raises(ValueError, match="Unsafe"):
        a.messages(page, p, image, ["raw_answer"])
    with pytest.raises(ValueError, match="BGR"):
        a.messages(page, p, image[1:])


@pytest.mark.parametrize("where", ["exposed", "val", "sparse", "detached", "ink", "region", "role"])
def test_scope_and_integrity(where):
    page, p, obs = _scene()
    if where == "exposed":
        p["stratum"] = "exposed"
    elif where == "val":
        p["split_binding"]["split"] = "val"
    elif where == "sparse":
        p["split_binding"].update(disposition="sparse_review", development_eligible=False)
    elif where == "detached":
        page["ocr_lines"][2]["box_deskewed"][0] += 1
    elif where == "ink":
        page["ocr_lines"][2]["text"] = "wrong"
    elif where == "region":
        p["regions"][1]["box_norm_canonical"] = [0, 0.5, 1, 0.5]
    else:
        p["split_binding"]["role"] = "R"
    _seal(p)
    with pytest.raises(ValueError):
        _check(page, p, obs)


def test_known_form_and_table_body_are_not_absence():
    page, p, obs = _scene()
    p["split_binding"].update(disposition="boundary_review", development_eligible=False)
    p["stratum"] = "known_form"
    _seal(p)
    freight = obs["tables"]["freight"]
    freight.update(present=True, region_id="R03")
    result = _check(page, p, obs)
    assert result["decisions"]["has_freight_table"] is True
    assert "table_body_only" in result["review_reasons"]
    freight.update(headings=True, groups=None)
    result = _check(page, p, obs)
    assert result["decisions"]["tables"]["freight"]["groups"] is None
    freight.update(headings=None)
    assert "header_groups_unknown" in _check(page, p, obs)["review_reasons"]
    freight.update(present=None, line_ids=[], region_id=None)
    assert _check(page, p, obs)["decisions"]["has_freight_table"] is None


@pytest.mark.parametrize(
    "change",
    [
        dict(doc_basis=None),
        dict(doc_ids=[]),
        dict(doc_ids=[1]),
        dict(doc_ids=[0, 0]),
        dict(doc_type="MBL", doc_basis="bill_and_ocean_issuer", doc_ids=[0]),
        dict(doc_type=None),
        dict(carrier_basis="line_and_scale", carrier_tier="large_carrier"),
        dict(carrier_ids=[]),
        dict(carrier_basis="issuer_charter"),
        dict(form_cells=["wrong"]),
        dict(form_cells=[]),
        dict(carrier_ids=[True]),
        dict(form_style=None),
        dict(missing=[dict(box_1000=[0, 0, 999, 1100], line_ids=[])]),
        dict(missing=[dict(box_1000=[0, 0, 100, 100], line_ids=[12])]),
        dict(arbitrary_private_material="private"),
        dict(regions=[]),
    ],
)
def test_no_unsupported_or_generated_text(change):
    page, p, obs = _scene()
    out = _check(page, p, obs | change)
    assert out["errors"] and set(out["errors"]) <= a._ERRORS
    assert out["decisions"] is None and b"private" not in encode(out)


@pytest.mark.parametrize(
    "change",
    [
        dict(present=False),
        dict(present=None),
        dict(headings=None),
        dict(headings=False),
        dict(region_id="wrong"),
        dict(line_ids=[90]),
        dict(groups=[[4], [3]]),
        dict(groups=[[]]),
        dict(groups=[]),
        dict(groups=[[3], [3]]),
        dict(groups=[[1]]),
        dict(groups=[[0]]),
    ],
)
def test_invalid_or_disjoint_header_claims(change):
    page, p, obs = _scene()
    obs["tables"]["cargo"].update(change)
    assert _check(page, p, obs)["decisions"] is None


def test_single_and_multiple_tables_never_share_header_ids():
    page, p, obs = _scene()
    cargo = obs["tables"]["cargo"]
    cargo.update(groups=[[3, 11]])
    assert _check(page, p, obs)["diagnostics"]["groups"]["cargo"] == "disagree"
    obs["tables"]["container"] = dict(cargo)
    assert _check(page, p, obs)["errors"] == ["header_citations"]


def test_spurious_cells_dynamic_print_and_missing_boxes_remain_distinct():
    page, p, obs = _scene()
    obs["missing"] = [dict(box_1000=[0, 0, 1000, 150], line_ids=[0])]
    first = obs["regions"][0]
    first.update(basis="extra", static_chrome_kind=None, caption_placement=None, line_ids=[])
    out = _check(page, p, obs)
    assert set(out["review_reasons"]) >= {"missing_cells", "cell_extra"}
    first.update(basis="dynamic", caption_placement="inline_left", line_ids=[0])
    assert "packet_dependent_print" in _check(page, p, obs)["review_reasons"]
    first.update(static_chrome_kind="caption_only")
    assert "cell_basis" in _check(page, p, obs)["errors"]
    first.update(basis="fixed", line_ids=[12])
    assert "cell_citations" in _check(page, p, obs)["errors"]
    first.update(
        basis="graphic", line_ids=[], static_chrome_kind="brand_chrome", caption_placement="none"
    )
    assert "visual_only_chrome" in _check(page, p, obs)["review_reasons"]
    first.update(basis="blank", static_chrome_kind="none")
    assert "negative_requires_physical_check" in _check(page, p, obs)["review_reasons"]


@pytest.mark.parametrize("bad", [None, "", "{", '{"private":0,"private":1}'])
def test_untrusted_replies_never_echo(bad):
    page, p, _ = _scene()
    result = a.validate(page, p, bad)
    assert not result["decisions"] and result["errors"] and b"private" not in encode(result)
