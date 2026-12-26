"""Synthetic controls. Exercise real rules and column eligibility without corpus access."""

import json
from collections import Counter
from copy import deepcopy
from itertools import product

import pytest
from test_r38_rule_audit import _sign
from test_r38_verified_columns import _scene

from scripts.r38_refine import page_controls as pc
from scripts.r38_refine import verified_columns, verified_rules
from scripts.r38_supervision.store import encode, sha


def _case(mode="open", *, lane="development", name="freight", fail=False):
    (row, p, page, _, owners), extra = _scene(name, mode=mode, lane=lane)
    role = "L" if mode == "legal" else "F"
    page["role"] = p["role"] = p["split_binding"]["role"] = role
    page["n_pages"] = p["n_pages"] = page["page_index"] + 1
    p["native_ref"]["record_sha256"] = pc.controls._raw_hash(page)
    p.update(
        form_style="borderless_overlay",
        transport="ocean",
        carrier_tier="large_carrier",
        capture_profile="digital",
        doc_type=None,
        negotiability=None,
        reader_evidence=dict(page_role=dict(line_ids=[0]), doc_type=None, negotiability=None),
    )
    p["masks"]["controls"] = {
        k: "proposed" if p[k] is not None else "unresolved" for k in pc.FIELDS
    }
    if fail:
        p.update(
            regions=None,
            reader_errors=["failed"],
            pixel_audit=None,
            page_role=None,
            stage_status="reader_failed",
        )
        row.update(ink=None, allocation=None, semantic=None, stage_status="reader_failed")
        row["rules"]["regions"] = None
        owners.update(spans=None, captions=None)
    _sign(p)
    digest = p["proposal_sha256"]
    row["proposal_sha256"] = row["rules"]["proposal_sha256"] = digest
    if not fail:
        row["semantic"]["page_role"]["status"] = "matched_proposal"
        row["semantic"]["refs"].update(
            proposal_sha256=digest, native_record_sha256=p["native_ref"]["record_sha256"]
        )
        row["ink"]["proposal_sha256"] = row["allocation"]["proposal_sha256"] = digest
        row["allocation"]["ink_sha256"] = sha(encode(row["ink"]))
    rules = verified_rules.analyze(row, p, page)
    columns = verified_columns.analyze(row, p, page, rules, owners, **({} if fail else extra))
    opens = dict(
        proposal_sha256=digest,
        training_approved=False,
        reuse_approved=False,
        deskewed_bgr_sha256=row["rules"]["deskewed_bgr_sha256"],
        regions=[
            dict(
                id=r["id"],
                edges={
                    side: dict(
                        proof=dict(source=f"proposal/regions/{i}/edge_details/{side}"),
                        weight_mask=False,
                        weight=None,
                        status="unresolved",
                    )
                    for side in verified_rules._SIDES
                },
            )
            for i, r in enumerate(p["regions"] or [])
        ]
        if not fail
        else None,
    )
    member = dict(
        source_sha256=page["source_sha256"],
        source_page_index=page["source_page_index"],
        page_index=page["page_index"],
        proposal_sha256=digest,
        artwork="primary",
        role=role,
        stage_status=p["stage_status"],
        local_role=p["page_role"],
        page_role=p["page_role"],
        local_line_ids=[0],
        role_support=pc._SHEETS[role],
        pair_call_id=3 if role == "L" else None,
    )
    packet = dict(
        pdf_id=p["pdf_id"],
        split=p["split"],
        use="bill",
        training_approved=False,
        sequence_supported=False,
        restrictions=["partial_reads"],
        pages=[{} for _ in range(p["page_index"])] + [member],
    )
    return row, p, page, rules, opens, packet, columns


@pytest.mark.parametrize("lane", ["development", "boundary_review", "sparse_review"])
def test_positive_header_and_local_role_without_inheritance(lane):
    args = _case(lane=lane)
    original = deepcopy(args)
    out = pc.analyze(*args)
    assert args == original
    assert json.loads(encode(out)) == out == pc.analyze(*args)
    assert out["training_approved"] is out["reuse_approved"] is False
    assert out["proposal_sha256"] == args[1]["proposal_sha256"]
    assert out["controls"] == {
        **dict.fromkeys(pc.FIELDS),
        "has_freight_table": True,
        "page_role": "cover_bl",
        "aspect_ratio": 1.0,
    }
    assert out["masks"] == {k: v is not None for k, v in out["controls"].items()}
    assert not out["blocks"]


def test_only_positive_absence_evidence_can_assign_false():
    legal = pc.analyze(*_case("legal", name="cargo"))
    assert legal["controls"]["has_freight_table"] is False
    assert legal["masks"]["has_freight_table"] is True
    other = pc.analyze(*_case(name="cargo"))
    assert other["controls"]["has_freight_table"] is None
    assert other["masks"]["has_freight_table"] is False


def test_failed_reader_does_not_create_page_labels():
    result = pc.analyze(*_case(fail=True))
    assert not any(result["masks"].values())
    assert result["blocks"] == ["reader_errors"]


@pytest.mark.parametrize(
    "defect", ["proof", "ledger", "scope", "order", "raw", "raster", "column", "track", "evidence"]
)
def test_detached_or_forged_inputs(defect):
    args = _case()
    m, _, page, rules, opens, packet, cols = args
    if defect == "proof":
        opens["regions"][0]["edges"]["top"]["proof"]["source"] += "/other"
    if defect == "ledger":
        packet["pages"][0]["proposal_sha256"] = "other"
    if defect == "scope":
        packet["training_approved"] = True
    if defect == "order":
        rules["regions"][0]["id"] = "other"
    if defect == "raw":
        page["ocr_lines"][0]["text"] += "other"
    if defect == "raster":
        opens["deskewed_bgr_sha256"] = "other"
    if defect == "column":
        cols["tables"]["freight"]["slots"][0]["native_ids"] = [101]
    if defect == "track":
        cols["tables"]["freight"]["slots"].pop()
    if defect == "evidence":
        m["semantic"]["refs"]["native_record_sha256"] = "other"
    with pytest.raises(ValueError):
        pc.analyze(*args)


def test_disputed_subtype_does_not_silence_independent_head():
    args = _case()
    args[0]["semantic"]["page_role"]["status"] = "disputed"
    result = pc.analyze(*args)
    assert result["masks"]["page_role"] is False
    assert result["masks"]["aspect_ratio"] is True


def test_weight_completion_proof_exhaustive():
    def proposed(weights):
        if all(x == "none" for x in weights):
            return "none"
        mode = Counter(x for x in weights if x in pc._STROKES)
        best = [x for x in mode if mode[x] == max(mode.values())]
        return best[0] if len(best) == 1 else None

    values = (*pc._STROKES, "none", "dashed")
    for example in product((*values, "unresolved"), repeat=4):
        fixed = [x for x in example if x != "unresolved"]
        completions = {
            proposed(fixed + list(unknown)) for unknown in product(values, repeat=4 - len(fixed))
        }
        got = pc._mode(Counter(example))
        assert got == (next(iter(completions)) if len(completions) == 1 else None)


def test_strictly_shared_walls_only():
    assert pc._adjacent(
        {
            1: ([("a", 0, 10)], [("b", 10, 20)]),
            2: ([("a", 0, 10)], [("a", 0, 10)]),
            3: ([("c", 0, 10)], [("d", 9, 20)]),
        }
    ) == ["c", "d"]


def test_open_weight_and_borderless_need_complete_evidence():
    args = _case()
    opens = args[4]
    for gap in opens["regions"][0]["edges"].values():
        gap.update(status="uniform_paper", weight_mask=True, weight="none")
        gap["proof"]["uniform_bgr"] = True
    result = pc.analyze(*args)
    assert result["controls"]["default_border_weight"] == "none"
    assert result["controls"]["form_style"] == "borderless_overlay"
    gap["proof"]["uniform_bgr"] = False
    with pytest.raises(ValueError):
        pc.analyze(*args)


@pytest.mark.parametrize("conflict", ["divider", "side", "rectangle", "old"])
def test_new_independent_rule_conflicts_block_even_without_initial_flag(conflict):
    _, p, _, rules, _, _, cols = _case()
    evidence = dict(region_count=1, both=[], strokes=[])
    if conflict == "divider":
        rules["tables"]["freight"]["tracks"][1]["body"]["status"] = "paired_raster"
    elif conflict == "side":
        evidence.update(strokes=[["R01", "top"]])
    elif conflict == "rectangle":
        rules["rectangles"].append(
            dict(index=0, edges={side: dict(weight_mask=True) for side in verified_rules._SIDES})
        )
    else:
        p["review_reasons"].append("form_style:borderless_with_measured_rules")
    assert pc._style(p, rules, cols, evidence, "none") == (None, True)


def test_global_style_requires_strict_majority_and_no_contrary_dividers():
    _, p, _, rules, _, _, cols = _case()
    e = dict(
        region_count=4,
        both=["a", "b"],
        horizontal=["a", "b", "c"],
        uniform_vertical=5,
        no_vertical_signal=True,
        strokes=[],
    )
    p["form_style"] = "full_ruled"
    assert pc._style(p, rules, cols, e, None) == (None, False)
    e["both"].append("c")
    assert pc._style(p, rules, cols, e, None) == ("majority_shared_grid", False)
    e["both"] = []
    p["form_style"] = "semi_ruled_horiz"
    assert pc._style(p, rules, cols, e, None) == ("majority_horizontal_and_open_vertical", False)
    e["uniform_vertical"] = 4
    assert pc._style(p, rules, cols, e, None) == (None, False)
    e["uniform_vertical"] = 5
    p["freight_columns"][1]["body_left_divider"] = None
    assert pc._style(p, rules, cols, e, None) == (None, False)


@pytest.mark.parametrize(
    "title,expected",
    [
        ("NON-NEGOTIABLE SEA WAYBILL", ("SWB", "non_negotiable")),
        ("Sea Waybill", ("SWB", None)),
        ("MULTIMODAL TRANSPORT DOCUMENT", ("MTD", None)),
        ("BILL OF LADING", None),
        ("COPY", None),
        ("ORIGINAL", None),
        ("SAMPLE HOUSE BILL OF LADING", None),
    ],
)
def test_only_literal_corroborated_document_titles(title, expected):
    q = dict(kind="fixed", mask="proposed", region_id="R01")
    span = dict(native_idx=0, first=q, second=q, proof_indices=[])
    region = dict(
        region_id="R01",
        first=dict(semantic_role="document_title"),
        second=dict(semantic_role="document_title", instance="primary"),
    )
    typed = dict(native_idx=0, id="R01", pdf_status="exact_sequence", runs=[{}])
    m = dict(
        semantic=dict(regions=[region], spans=[span]), typography=dict(lines=[typed]), targeted=None
    )
    p = dict(page_index=0, role="F", transport="ocean")
    page = dict(ocr_lines=[dict(text=title)])
    assert pc._titles(m, p, page) == ({0: expected} if expected else {})
    span["proof_indices"] = [1]
    assert not pc._titles(m, p, page)
    span["proof_indices"] = []
    typed["runs"] = []
    assert not pc._titles(m, p, page)
    typed["runs"] = [{}]
    region["second"] = None
    assert not pc._titles(m, p, page)
