"""Private-data-free table checks with both the original and new physical path."""

import json
from copy import deepcopy

import numpy as np
import pytest
from test_r38_rule_audit import _sign
from test_r38_verified_columns import _scene

from scripts.r38_refine import attribute_tables as a
from scripts.r38_refine import masks, verified_columns, verified_rules
from scripts.r38_supervision import controls
from scripts.r38_supervision.store import encode, sha


def _absent():
    return dict(present=False, headings=False, groups=[], region_id=None, line_ids=[0])


def _review(
    name="freight", *, mode="open", prior=False, body=False, lane="development", payment=False
):
    (m, p, page, _, owners), assets = _scene(name, mode=mode, lane=lane)
    legal = mode == "legal"
    p.update({k: v for k, v in page.items() if k != "ocr_lines"})
    if legal:
        p["role"] = page["role"] = p["split_binding"]["role"] = "L"
    p.update(
        stratum="known_form" if lane == "boundary_review" else "development",
        doc_type=None,
        carrier_tier=None,
        form_style=None,
        reader_evidence=dict(has_freight_table=dict(line_ids=[0, 1])),
        cargo_logical_records=[],
        unresolved_record_line_ids=[],
    )
    p["masks"]["controls"] = dict(has_freight_table="proposed")
    p["native_ref"].update(
        logical_index=page["page_index"], pdf_id=page["pdf_id"], raster_sha256=page["raster_sha256"]
    )
    sem = m["semantic"]
    p["native_ref"]["record_sha256"] = sem["refs"]["native_record_sha256"] = controls._raw_hash(
        page
    )
    sem["refs"]["proof_spans"] = []
    m["variation"] = dict(flags=[], evidence=[])
    if body:
        assert name == "freight"
        r = p["regions"][0]
        r.update(
            static_chrome_kind="none",
            clerk_line_ids=[0, 1, 2],
            static_line_ids=[],
            table_column_headers=[],
        )
        p["freight_columns"] = []
        p["masks"]["freight_columns"] = ["unused"] * 7
        p["pixel_audit"]["table_evidence"]["freight"] = []
        for s in sem["spans"]:
            s["first"]["kind"] = "entry"
        if payment:
            p["has_freight_table"] = False
            r.update(semantic_role="freight_payable", region_kind="execution_box")
            sem["regions"][0]["first"].update(
                semantic_role="freight_payable", region_kind="execution_box"
            )
    tables = {n: _absent() for n in masks.TABLES}
    if not legal and not payment:
        tables[name] = dict(
            present=True,
            headings=not body,
            groups=deepcopy(p["regions"][0]["table_column_headers"]),
            region_id="R01",
            line_ids=[0, 1, 2],
        )
    cells = []
    for r, q in zip(p["regions"], sem["regions"], strict=True):
        if not prior:
            q["second"] = None
        r["caption_placement"] = "none"
        if r["id"] == "R01":
            cells.append(
                dict(
                    id=r["id"],
                    basis="entry_only" if body else "fixed",
                    static_chrome_kind=r["static_chrome_kind"],
                    caption_placement="none",
                    line_ids=[0, 1, 2],
                )
            )
        else:
            r["static_chrome_kind"] = "none"
            cells.append(
                dict(
                    id=r["id"],
                    basis="blank",
                    static_chrome_kind="none",
                    caption_placement="none",
                    line_ids=[],
                )
            )
    for atom, s in zip(owners["spans"], sem["spans"], strict=True):
        s["reasons"] = []
        if not prior:
            s["second"] = None
            atom.update(kind="unresolved", layout_supported=False, reasons=["no_fine_class"])
    d = dict(
        carrier_tier=None,
        carrier_basis=None,
        carrier_ids=[],
        doc_type=None,
        doc_basis=None,
        doc_ids=[],
        form_style=None,
        form_cells=[],
        tables=tables,
        regions=cells,
        missing=[],
        has_freight_table=tables["freight"]["present"],
    )
    _sign(p)
    for x in (m, m["ink"], m["allocation"], m["rules"], sem["refs"]):
        x["proposal_sha256"] = p["proposal_sha256"]
    m["allocation"]["ink_sha256"] = sha(encode(m["ink"]))
    rules = verified_rules.analyze(m, p, page)
    columns = verified_columns.analyze(
        m, p, page, rules, owners, **(assets if verified_columns.needs_assets(m, p) else {})
    )
    row = {
        k: m[k]
        for k in (
            "page_index",
            "logical_index",
            "pdf_id",
            "sha256",
            "training_approved",
            "proposal_sha256",
            "annotation_lane",
        )
    }
    row.update(reuse_approved=False, local=dict(rules=rules, columns=columns, owners=owners))
    return (p, m, row, d, page), assets


@pytest.mark.parametrize("prior", [True, False])
@pytest.mark.parametrize(
    "mode,hdr,body,start",
    [
        ("open", "none", "none", 0.51),
        ("tick", "thin", "none", 0.3605),
        ("rule", "thin", "thin", 0.3605),
        ("raster", None, None, 0.3605),
    ],
)
def test_two_inventories_retain_order_starts_and_independent_weights(prior, mode, hdr, body, start):
    args, assets = _review(mode=mode, prior=prior)
    assert a.needs_assets(*args[:-1]) is (not prior)
    before = encode(args)
    raster = assets["image"].copy()
    out = a.analyze(*args, **({} if prior else assets))
    assert json.loads(encode(out)) == out
    assert a in a.modules() and out["decision_sha256"] == sha(encode(args[3]))
    assert out["training_approved"] is out["reuse_approved"] is False
    assert before == encode(args) and np.array_equal(raster, assets["image"])
    t = out["tables"]["freight"]
    assert t["agreement"] == "exact_groups" and t["status"] == "supported_groups"
    assert not t["block_track"] and t["headings"] is t["present"] is True
    s0, s1, *tail = t["slots"]
    assert s0 == dict(
        k=0, used=True, x_start=0.14, hdr_left_divider="none", body_left_divider="none"
    )
    assert s1 == dict(k=1, used=True, x_start=start, hdr_left_divider=hdr, body_left_divider=body)
    assert len(tail) == 5 and all(s["used"] is False and s["x_start"] is None for s in tail)
    assert all(v is None for s in out["tables"]["cargo"]["slots"] for k, v in s.items() if k != "k")


@pytest.mark.parametrize("name", ["cargo", "container"])
def test_empty_neighbor_is_not_a_proven_body(name):
    args, assets = _review(name, lane="boundary_review")
    t = a.analyze(*args, **assets)["tables"][name]
    assert t["proof"]["body_id"] is None and t["present"]
    assert t["slots"][1]["body_left_divider"] is t["slots"][1]["x_start"] is None
    assert all(s["used"] is None for s in t["slots"][2:])


def test_partial_support_rejects_suffix_and_uncited_headers():
    args, assets = _review()
    d = args[3]
    d["missing"] = None
    t = a.analyze(*args, **assets)["tables"]["freight"]
    assert t["status"] == "supported_groups" and all(s["used"] is None for s in t["slots"][2:])
    d["regions"][0]["line_ids"] = [1]
    t = a.analyze(*args, **assets)["tables"]["freight"]
    assert t["reasons"] == ["incomplete_header_citations"] and not t["block_track"]


def test_presence_is_a_separate_head_from_count_and_cell_conflicts():
    args, _ = _review(prior=True)
    d = args[3]
    d["tables"]["freight"]["groups"] = [[0], [1]]
    t = a.analyze(*args)["tables"]["freight"]
    assert t["block_track"] and not t["block_presence"] and t["conflicts"] == ["different_groups"]
    d["tables"]["freight"].update(groups=[], headings=False)
    t = a.analyze(*args)["tables"]["freight"]
    assert (
        t["block_track"] and not t["block_presence"] and t["conflicts"] == ["heading_disagreement"]
    )
    d["tables"]["freight"] = _absent()
    d["has_freight_table"] = False
    t = a.analyze(*args)["tables"]["freight"]
    assert t["block_track"] and t["block_presence"] and t["status"] == "conflict"
    d["tables"]["freight"] = dict(
        present=None, headings=None, groups=None, region_id=None, line_ids=[]
    )
    d["has_freight_table"] = None
    t = a.analyze(*args)["tables"]["freight"]
    assert not t["block_track"] and t["reasons"] == ["review_abstained"]
    d["regions"][0].update(basis="compound", caption_placement=None, static_chrome_kind=None)
    t = a.analyze(*args)["tables"]["freight"]
    assert t["block_track"] and t["conflicts"] == ["defective_anchor"]


def test_body_only_is_present_with_no_printed_headers():
    args, _ = _review(body=True)
    assert not a.needs_assets(*args[:-1])
    t = a.analyze(*args)["tables"]["freight"]
    assert t["status"] == "supported_body_only" and t["headings"] is False and t["present"] is True
    assert all(s["used"] is False and s["x_start"] is None for s in t["slots"])
    args[3]["tables"]["freight"]["line_ids"] = [2]
    t = a.analyze(*args)["tables"]["freight"]
    assert t["present"] is None and t["reasons"] == ["unconfirmed_body"]


def test_freight_term_requires_two_absence_answers_with_common_local_citation():
    args, _ = _review(body=True, payment=True)
    t = a.analyze(*args)["tables"]["freight"]
    assert t["status"] == "supported_absent" and t["proof"]["joint_ids"] == [0]
    assert t["headings"] is t["present"] is False
    args[3]["tables"]["freight"]["line_ids"] = [2]
    t = a.analyze(*args)["tables"]["freight"]
    assert t["status"] == "withheld" and all(s["used"] is None for s in t["slots"])


def test_implicit_reassignment_blocks_source_as_well_as_destination():
    args, _ = _review("cargo", prior=True)
    d = args[3]
    d["tables"]["container"] = d["tables"]["cargo"]
    d["tables"]["cargo"] = dict(
        present=None, headings=None, region_id=None, line_ids=[], groups=None
    )
    output = a.analyze(*args)["tables"]
    assert output["cargo"]["block_track"] and output["container"]["block_track"]
    assert output["cargo"]["conflicts"] == ["reassigned_table_anchor"]
    assert output["container"]["conflicts"] == ["different_header_cell"]


def test_no_truncation_or_fabrication_when_overflow_or_ambiguous():
    p, _, _, d, _ = _review("cargo")[0]
    table = d["tables"]["cargo"]
    cells = {r["id"]: r for r in d["regions"]}
    table["groups"] = [[k] for k in range(masks.TRACK_COUNT + 1)]
    conflicts = a._conflicts(
        p, "cargo", *a._anchors(p, "cargo"), d["tables"], cells, dict(status="supported_groups")
    )
    assert "column_slots_exceeded" in conflicts and len(table["groups"]) == 8
    table["groups"] = None
    assert not a._conflicts(
        p, "cargo", *a._anchors(p, "cargo"), d["tables"], cells, dict(status="supported_groups")
    )


def test_absent_needs_context_legal_back_and_disputed_body():
    args, _ = _review("cargo", mode="legal", prior=True)
    assert all(
        t["status"] == "supported_absent" and t["present"] is False
        for t in a.analyze(*args)["tables"].values()
    )
    args, _ = _review("cargo", mode="legal")
    assert all(
        t["status"] == "withheld" and t["present"] is None
        for t in a.analyze(*args)["tables"].values()
    )
    args, _ = _review("cargo", prior=True)
    args[3]["tables"]["freight"].update(present=True, region_id="R02")
    args[3]["has_freight_table"] = True
    t = a.analyze(*args)["tables"]["freight"]
    assert t["block_presence"] and t["block_track"] and all(s["used"] is None for s in t["slots"])


@pytest.mark.parametrize(
    "failure,reason",
    [
        ("flag", "other_span_evidence"),
        ("owner", "contrary_ownership"),
        ("blank", "uniform_header_patch"),
        ("short_inside", "internal_pdf_band"),
    ],
)
def test_prior_disputes_and_empty_or_divided_ink_are_not_overruled(failure, reason):
    args, assets = _review(mode=failure if failure in ("blank", "short_inside") else "open")
    if failure == "flag":
        args[1]["variation"]["flags"] = [dict(native_idx=0, reason="static_on_changed_print")]
    elif failure == "owner":
        args[2]["local"]["owners"]["spans"][0]["reasons"] = ["entry_contradiction"]
    t = a.analyze(*args, **assets)["tables"]["freight"]
    assert reason in t["reasons"] and all(s["used"] is None for s in t["slots"])


def test_reject_detached_artifacts_and_unvalidated_decisions():
    args, assets = _review()
    with pytest.raises(ValueError, match="Missing attribute"):
        a.analyze(*args)
    assets["image"][0, 0] = 0
    with pytest.raises(ValueError, match="Detached column raster"):
        a.analyze(*args, **assets)
    args[3]["has_freight_table"] = False
    with pytest.raises(ValueError, match="Invalid blind"):
        a.analyze(*args, **assets)
    args[2]["proposal_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="Detached table"):
        a.analyze(*args, **assets)
