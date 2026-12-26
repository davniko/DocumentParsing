"""Offline R38 checks with artificial lines and physically distinct but repeated cells."""

import base64
import io
import json
from copy import deepcopy
from typing import get_args

import numpy as np
import pytest
from PIL import Image

from scripts.r38_refine import adjudicate as ad
from scripts.r38_supervision import controls, store


def seal(proposal):
    proposal.pop("proposal_sha256", None)
    proposal["proposal_sha256"] = store.sha(store.encode(proposal))
    return proposal


@pytest.fixture
def case():
    lines = []
    for i, raw in enumerate(
        [
            "Sheet 1 of 2",
            " \n ",
            "  Seal: β二 / β二 ",
            "Goods",
            "Issued",
            "Logo",
            "COPY",
            "  signature   ",
        ]
    ):
        box = [2, 2 + i * 8, 80, 8 + i * 8]
        lines.append(
            dict(
                native_idx=i,
                text=raw,
                conf=0.99,
                box_raw=box,
                box_deskewed=box[:],
                polygon_raw=[],
                detection_index=i,
            )
        )
    page = dict(
        pdf_id="must_not_send",
        page_index=0,
        n_pages=2,
        source_sha256="internal_sha",
        source_page_index=3,
        raster_sha256="internal_raster",
        page_sha256="internal_page",
        ocr_pipeline="engine",
        clockwise_degrees=0,
        raster_only=False,
        width_raw=96,
        height_raw=80,
        effective_dpi=200,
        raster_renderer="test",
        raster_pdf_rotation=0,
        role="F",
        use="bill",
        split="train",
        training_approved=False,
        ocr_lines=lines,
        deskew_wh=[96, 80],
        deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
    )
    defs = [
        ("brand_header", "page_number", [0], []),
        ("cargo_canvas", "cargo_canvas", [], [2, 3]),
        ("execution_box", "signature", [], [4]),
        ("execution_box", "signature", [], [7]),
        ("brand_header", "brand_logo", [5, 6], []),
    ]
    regions = []
    for n, (kind, role, fixed, entered) in enumerate(defs, 1):
        regions.append(
            dict(
                id=f"R{n:02d}",
                semantic_role=role,
                region_kind=kind,
                orientation="horizontal",
                box_norm_canonical=[0, (n - 1) / 5, 1, n / 5],
                static_line_ids=fixed,
                clerk_line_ids=entered,
                mixed_line_ids=[],
                mixed_line_splits=[],
                unresolved_line_ids=[],
            )
        )
    source = dict(sha256=page["source_sha256"], page_index=page["source_page_index"])
    proposal = seal(
        dict(
            **{k: v for k, v in page.items() if k != "ocr_lines"},
            regions=regions,
            reader_errors=[],
            native_ref=dict(source, record_sha256=controls._raw_hash(page)),
            split_binding=dict(
                source,
                split="train",
                use="bill",
                development_eligible=True,
                training_approved=False,
                disposition="development",
            ),
            control_line_ids=[2],
            control_spans=1,
            page_role="cover_bl",
            cargo_logical_records=[
                dict(record_type="goods_item", continuation="none", line_ids=[2, 3])
            ],
        )
    )
    rows = [
        dict(
            **{k: r[k] for k in ("id", "semantic_role", "region_kind", "orientation")},
            instance="primary",
            peer=None,
            evidence="Clear cell heading",
            **{k: [] for k in get_args(ad.Kind)},
        )
        for r in regions
    ]
    rows[0]["counter"] = [0]
    rows[1]["entry"] = [3]
    rows[2]["entry"] = [4]
    rows[3].update(entry=[7], instance="repeat", peer="R03")
    rows[4].update(issuer=[5], status=[6])
    response = dict(
        page_role="cover_bl",
        page_evidence="Titled face",
        regions=rows,
        splits=[
            dict(
                native_idx=2,
                pieces=[
                    dict(region_id="R02", kind=k, text=t)
                    for k, t in [
                        ("fixed", "Seal:"),
                        ("entry", "β二"),
                        ("fixed", "/"),
                        ("entry", "β二"),
                    ]
                ],
            )
        ],
        cargo=[
            dict(
                record_type="container_row",
                continuation=None,
                refs=[[2, 1], 3],
                evidence="Shared row baseline",
            )
        ],
        unresolved_cargo=[[2, 3]],
    )
    proof = dict(native_idx=2, start=8, end=10, text="β二")
    return page, proposal, response, proof


def run(case):
    p, r, response, proof = case
    return ad.validate(p, r, json.dumps(response), verified_spans=[proof])


def test_blind_request(case):
    page, proposal, _, _ = case
    src = np.zeros((80, 96, 3), np.uint8)
    src[:, :, 2] = 255
    msgs = ad.messages(page, proposal, src)
    assert [m["role"] for m in msgs] == ["system", "user"]
    prompt, view = msgs[1]["content"]
    assert all(
        v not in prompt["text"]
        for v in (
            "must_not_send",
            "internal_",
            "signature_secret",
            "cover_bl",
            "container_row",
            "page_number",
        )
    )
    assert "  Seal: β二 / β二 " in prompt["text"]
    assert '[2,"R02"' in prompt["text"] and '[1,"R' not in prompt["text"]
    im = Image.open(io.BytesIO(base64.b64decode(view["image_url"]["url"].split(",")[1])))
    assert im.size == (96, 80) and im.getpixel((1, 1))[0] > 250
    with pytest.raises(ValueError):
        ad.messages(page, proposal, src[:-1])
    schema = ad.JSON_SCHEMA_SPEC
    assert schema["strict"] and "$ref" not in json.dumps(schema)

    def check(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert set(node["required"]) == set(node["properties"])
                assert node["additionalProperties"] is False
            for v in node.values():
                check(v)
        elif isinstance(node, list):
            for v in node:
                check(v)

    check(schema)


def test_confirm_and_correct(case):
    frozen = deepcopy(case)
    out = run(case)
    assert not out["errors"]
    assert frozen == case
    d = out["decisions"]
    assert d["regions"][3]["instance"] == "repeat"
    assert d["ownership"][0]["spans"][0]["kind"] == "counter"
    assert [(s["start"], s["end"]) for s in d["ownership"][1]["spans"]] == [
        (2, 7),
        (8, 10),
        (11, 12),
        (13, 15),
    ]
    assert d["cargo"][0]["spans"][0] == dict(native_idx=2, start=8, end=10)
    assert d["unresolved_cargo"] == [dict(native_idx=2, start=13, end=15)]
    assert out["diagnostics"]["conflicting_native_ids"] == []
    assert out["diagnostics"]["changed_ownership_ids"] == [0, 2, 5, 6]
    assert out["diagnostics"]["new_records_unmatched"] == 1
    assert {
        "unresolved_cargo",
        "cargo_records_revised",
        "cargo[0]:unknown_continuation",
        "R04:instance:repeat",
    } <= set(out["review_reasons"])
    assert "β二" not in json.dumps(out, ensure_ascii=False)


@pytest.mark.parametrize("reason", ["fragment", "repeat", "distinct"])
def test_peer(case, reason):
    case[2]["regions"][3]["instance"] = reason
    assert f"R04:instance:{reason}" in run(case)["review_reasons"]


@pytest.mark.parametrize(
    "update,code",
    [
        ({"instance": "repeat", "peer": "R04"}, "invalid_peer"),
        ({"peer": "R01"}, "invalid_peer"),
        ({"peer": None}, "invalid_peer"),
        ({"instance": "primary", "peer": None}, "duplicate_primary"),
        ({"instance": "compound"}, "unexpected_peer"),
        ({"id": "R99"}, "region_partition"),
        ({"evidence": " "}, "missing_evidence"),
        ({"entry": [1, 7]}, "unknown_or_blank_native"),
        ({"entry": []}, "missing_native"),
        ({"entry": [2, 7]}, "duplicate_native"),
        ({"entry": [True]}, "schema:"),
        ({"semantic_role": "private_unknown"}, "schema:"),
    ],
)
def test_bad_region(case, update, code):
    case[2]["regions"][3].update(update)
    out = run(case)
    assert not out["decisions"] and code in str(out["errors"])
    assert "private_unknown" not in str(out)


@pytest.mark.parametrize("new", ["seal:", " Seal", " β二", " "])
def test_mixed_invalid(case, new):
    case[2]["splits"][0]["pieces"][0]["text"] = new
    assert "invalid_split=2" in run(case)["errors"]


def test_cross_cell_and_corrected_ownership(case):
    page, r, obs, proof = case
    obs["regions"][0].update(counter=[], fixed=[0])
    obs["regions"][2].update(instance="compound", semantic_role=None)
    obs["regions"][3].update(instance="unresolved", semantic_role=None, peer=None)
    obs["splits"][0]["pieces"][1].update(region_id="R03", kind="unresolved")
    obs["cargo"][0].update(refs=[2, 3, 7], continuation="to_next")
    obs.update(unresolved_cargo=[], page_role="hybrid_rider")
    out = run(case)
    assert not out["errors"]
    assert out["diagnostics"]["moved_native_ids"] == [2]
    assert out["diagnostics"]["changed_roles"] == ["R03", "R04"]
    assert out["diagnostics"]["conflicting_native_ids"] == [2]
    assert {
        "R01:fixed_numeric_counter",
        "R03:unresolved_ownership",
        "cargo_outside_canvas",
        "changed_page_role",
        "cargo[0]:unlinked_continuation",
    } <= set(out["review_reasons"])
    assert "history_proofs_not_checked" in ad.validate(page, r, json.dumps(obs))["review_reasons"]
    proof["end"] = 8
    with pytest.raises(ValueError):
        run(case)


@pytest.mark.parametrize(
    "refs,code",
    [
        ([2, 3], "ambiguous_or_nonentry_ref"),
        ([0, 3], "ambiguous_or_nonentry_ref"),
        ([[2, 2], 3], "invalid_entry_piece"),
        ([[2, 1]], "missing_entered_cargo"),
        ([[2, 1], 3, [2, 3]], "duplicate_entry_ref"),
        ([[2, 1], 3, [3, 0]], "duplicate_entry_ref"),
        ([[2], 3], "schema:"),
        ([[2, -1], 3], "invalid_entry_piece"),
        ([], "schema:"),
    ],
)
def test_cargo_invalid(case, refs, code):
    case[2]["cargo"][0]["refs"] = refs
    out = run(case)
    assert not out["decisions"] and code in str(out["errors"])


@pytest.mark.parametrize(
    "raw", ["{}", '{"region":1,"region":2}', "", "{", '{"internal_secret":false}']
)
def test_response_boundary(case, raw):
    out = ad.validate(*case[:2], raw)
    assert out["decisions"] is None and out["errors"] and "internal_secret" not in str(out)


@pytest.mark.parametrize(
    "alter", ["text", "box", "address", "receipt", "hold", "duplicated", "no_proposal"]
)
def test_detached_or_ineligible(case, alter):
    page, r, _, _ = case
    if alter == "text":
        page["ocr_lines"][2]["text"] = "wrong"
    if alter == "box":
        page["ocr_lines"][2]["box_deskewed"][0] = 3
    if alter == "address":
        r["native_ref"]["page_index"] = 5
    if alter == "hold":
        r["split_binding"]["development_eligible"] = False
    if alter == "duplicated":
        r["regions"][1]["clerk_line_ids"].append(0)
    if alter == "no_proposal":
        r["regions"] = None
    seal(r)
    if alter == "receipt":
        r["control_spans"] = 5
    with pytest.raises(ValueError):
        run(case)
