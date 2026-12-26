"""Private-data-free challenge cases for unused tracks and heading suffixes."""

from copy import deepcopy

import pytest
from test_r38_allocation_inventory import _fixture, _local
from test_r38_attribute_tables import _review
from test_r38_layout_targets import payload, put
from test_r38_rule_audit import _sign

from scripts.r38_refine import allocation_absence as aa
from scripts.r38_refine import masks
from scripts.r38_supervision.store import encode, sha


def _payment():
    args = _fixture()
    p, m, o, row, data, _, _, page = args
    args[6] = None
    row.update(
        source_decision="bill_measured",
        annotation_holds=[],
        training_approved=False,
        attribute_call_id=None,
    )
    p.update(
        role="F",
        stratum="recent_silver",
        page_index=0,
        page_role="cover_bl",
        has_freight_table=False,
        reader_evidence=dict(has_freight_table=dict(line_ids=[0])),
        masks=dict(controls=dict(has_freight_table="proposed")),
        pixel_audit=dict(table_evidence={n: [] for n in masks.TABLES}, internal_header_rules={}),
        cargo_logical_records=[],
        unresolved_record_line_ids=[],
        diagnostics=dict(nonblank_count=4, conflicting_native_ids=[]),
    )
    for obj in [p, page]:
        obj.update(use="bill", split="train")
    o["annotation_lane"] = "development"
    o["local"]["columns"] = dict(tables={n: dict(status="proposed_empty") for n in masks.TABLES})
    for n in masks.TABLES:
        p[n + "_columns"] = []
    for j, (r, q) in enumerate(zip(p["regions"], m["semantic"]["regions"], strict=True)):
        role = "shipper" if j else "freight_payable"
        kind = "party_box" if j else "ref_box"
        r.update(
            orientation="horizontal",
            semantic_role=role,
            region_kind=kind,
            static_chrome_kind="caption_only",
            table_column_headers=[],
            table_columns_resolved=True,
        )
        q["first"].update(semantic_role=role, region_kind=kind)
        q["second"].update(semantic_role=role, region_kind=kind if j else "freight_table")
        put(data["regions"][j], semantic_role=role)
    for i, atom in enumerate(m["semantic"]["spans"]):
        atom["first"]["mask"] = "proposed"
        atom["second"]["kind"] = "entry" if i % 2 else "fixed"
    return args


def _result(args):
    before = encode(args)
    out = aa.analyze(*args)
    assert before == encode(args)
    return out


def _no(args):
    out = _result(args)
    assert out["has_freight_table"] is None
    assert all(v["start"] is None for v in out["tables"].values())


def test_positive_payment_negative_freight_only():
    args = _payment()
    out = _result(args)
    assert out["has_freight_table"] is False
    assert out["tables"]["freight"] == dict(
        start=0,
        reason="confirmed_payment_field",
        evidence=dict(region_id="R01", line_ids=[0, 1], direct=False),
    )
    assert out["tables"]["container"]["start"] is out["tables"]["cargo"]["start"] is None
    assert aa in aa.modules()


@pytest.mark.parametrize(
    "damage",
    [
        "forgotten_charge",
        "different_kind",
        "stored_true",
        "other_chrome",
        "no_answer",
        "no_evidence",
        "other_evidence",
        "missing_value",
        "wrong_owner",
        "unknown",
        "center",
        "extra_value",
        "bad_assignment",
        "unresolved",
        "possible_missed",
        "blank_header",
        "hidden",
        "mixed",
        "table_kind",
    ],
)
def test_two_roles_alone_never_prove_absence(damage):
    args = _payment()
    p, m, o, _, data, _, _, page = args
    r = p["regions"][0]
    q = m["semantic"]["regions"][1]["second"]
    if damage == "forgotten_charge":
        q["semantic_role"] = "freight_charges"
    elif damage == "different_kind":
        q["region_kind"] = "freight_table"
    elif damage == "stored_true":
        put(data["conditioning"], has_freight_table=True)
    elif damage == "other_chrome":
        p["regions"][1]["static_chrome_kind"] = "freight_col_hdrs"
    elif damage == "no_answer":
        p["has_freight_table"] = None
    elif damage == "no_evidence":
        p["reader_evidence"]["has_freight_table"] = None
    elif damage == "other_evidence":
        p["reader_evidence"]["has_freight_table"]["line_ids"] = [2]
    elif damage == "missing_value":
        m["semantic"]["spans"][1]["second"]["kind"] = "unresolved"
    elif damage == "wrong_owner":
        m["semantic"]["spans"][0]["second"]["region_id"] = "R02"
    elif damage == "unknown":
        q["semantic_role"] = None
    elif damage == "center":
        page["ocr_lines"][2]["box_deskewed"] = [11, 11, 22, 22]
    elif damage == "extra_value":
        m["semantic"]["spans"].append(deepcopy(m["semantic"]["spans"][1]))
    elif damage == "bad_assignment":
        p["diagnostics"]["conflicting_native_ids"] = [0]
    elif damage == "unresolved":
        q["instance"] = "compound"
    elif damage == "possible_missed":
        m["rules"]["rectangles"].append(
            dict(
                box_px=[85, 15, 99, 65],
                native_centers=[],
                envelope_intersections=[],
                all_pdf_corroborated=False,
            )
        )
        o["local"]["rules"]["rectangles"].append(
            dict(
                index=0,
                edges={s: dict(coordinate_mask=True, status="paired_raster") for s in masks.SIDES},
            )
        )
    elif damage == "blank_header":
        p["freight_columns"] = None
    elif damage == "hidden":
        r["table_columns_resolved"] = False
    elif damage == "mixed":
        r["mixed_line_ids"], r["clerk_line_ids"] = r["clerk_line_ids"], []
    elif damage == "table_kind":
        put(data["regions"][0], region_kind="freight_table")
    _no(args)


@pytest.mark.parametrize("damage", ["erased", "role", "function", "track", "masked_role"])
def test_erasure_never_supplies_a_negative(damage):
    args = _payment()
    if damage == "role":
        put(args[4]["conditioning"], page_role=None)
    _local(args, masked_role=damage == "masked_role", function=damage == "function")
    if damage == "erased":
        args[5]["erased"] = ["R02"]
    if damage == "track":
        args[5]["erased_tracks"] = ["container"]
    _no(args)


@pytest.mark.parametrize(
    "damage", ["split", "use", "call", "digest", "exposed", "incomplete", "binding"]
)
def test_detached_or_restricted(damage):
    args = _payment()
    if damage == "split":
        args[3]["split"] = "val"
    if damage == "use":
        args[3]["use"] = "protected"
    if damage == "call":
        args[3]["attribute_call_id"] = 6
    if damage == "digest":
        args[3]["proposal_sha256"] = "0" * 64
    if damage == "exposed":
        args[0]["stratum"] = "exposed"
    if damage == "incomplete":
        args[7]["ocr_lines"][0]["text"] = " "
    if damage == "binding":
        args[2]["annotation_lane"] = "sparse_review"
    with pytest.raises(ValueError):
        aa.analyze(*args)


def _tail():
    (p, m, o, d, page), _ = _review(prior=True)
    p["diagnostics"] = dict(nonblank_count=len(page["ocr_lines"]), conflicting_native_ids=[])
    _sign(p)
    for obj in (
        m,
        m["rules"],
        m["ink"],
        m["allocation"],
        m["semantic"]["refs"],
        o,
        o["local"]["rules"],
        o["local"]["columns"],
    ):
        obj["proposal_sha256"] = p["proposal_sha256"]
    m["allocation"]["ink_sha256"] = sha(encode(m["ink"]))
    boxes = {r["id"]: r["box_norm_canonical"] for r in p["regions"]}
    o.update(screen=dict(boxes=boxes, cardinality=dict(unresolved_instances=[])), alternate=None)
    row = dict(
        sha256=m["sha256"],
        page_index=m["page_index"],
        proposal_sha256=p["proposal_sha256"],
        route="measurements",
        annotation_lane=o["annotation_lane"],
        split=p["split"],
        use="bill",
        source_decision="bill_measured",
        training_approved=False,
        annotation_holds=[],
        attribute_call_id=7,
        alternate_sha256=None,
    )
    review = dict(
        binding=dict(row, task="attribute_review"),
        call_id=7,
        training_approved=False,
        errors=[],
        decisions=d,
    )
    m["semantic"]["page_role"].update(
        status="matched_proposal", first=p["page_role"], second=p["page_role"]
    )
    for q in m["semantic"]["spans"]:
        q["placement_status"] = "matched_proposal"
    data = payload()
    data["region_order"] = list(boxes)
    for j, r in enumerate(p["regions"]):
        put(data["regions"][j], semantic_role=r["semantic_role"])
    put(data["conditioning"], page_role=p["page_role"], has_freight_table=True)
    source = o["local"]["columns"]["tables"]["freight"]
    source["slots"][1].update(x_start=None)
    source["slots"][1]["masks"]["x_start"] = False
    data["tables"]["freight"] = masks.table(source)
    return [p, m, o, row, data, None, review, page]


def test_suffix_without_made_up_divider():
    args = _tail()
    out = _result(args)
    vote = out["tables"]["freight"]
    assert vote["start"] == 2
    assert vote["evidence"]["unobserved_starts"] == [1]
    assert out["has_freight_table"] is None
    assert args[4]["tables"]["freight"][1]["values"]["x_start"] is None


@pytest.mark.parametrize(
    "damage",
    ["missing", "partial", "blind_absence", "no_review", "split_group", "unconfirmed_starts"],
)
def test_no_tail_on_unconfirmed_groups(damage):
    args = _tail()
    d = args[6]["decisions"]
    if damage == "missing":
        d["missing"] = None
    elif damage == "partial":
        d["regions"][0]["line_ids"] = [0]
    elif damage == "blind_absence":
        d["tables"]["freight"].update(groups=[], present=False, headings=False, region_id=None)
        d["has_freight_table"] = False
    elif damage == "no_review":
        args[6] = None
        args[3]["attribute_call_id"] = None
    elif damage == "split_group":
        d["tables"]["freight"]["groups"] = [[0], [1]]
    elif damage == "unconfirmed_starts":
        put(args[4]["tables"]["freight"][1], x_start=0.8)
        with pytest.raises(ValueError, match="Changed positive"):
            aa.analyze(*args)
        return
    assert _result(args)["tables"]["freight"]["start"] is None


def _terms():
    args = _payment()
    p, m, _, _, data, _, _, _ = args
    p.update(role="L", page_index=1, page_role="legal_terms")
    m["semantic"].update(
        page_role=dict(first="legal_terms", second="legal_terms", status="matched_proposal"),
        refs=dict(proof_spans=[]),
        records=[],
    )
    put(data["conditioning"], page_role="legal_terms")
    for i, (r, q) in enumerate(zip(p["regions"], m["semantic"]["regions"], strict=True)):
        role = f"legal_col_{i + 1}"
        r.update(
            static_line_ids=[2 * i, 2 * i + 1],
            clerk_line_ids=[],
            semantic_role=role,
            region_kind="legal_clause",
            static_chrome_kind="legal_prose",
        )
        put(data["regions"][i], semantic_role=role)
        for reading in (q["first"], q["second"]):
            reading.update(semantic_role=role, region_kind="legal_clause")
    for atom in m["semantic"]["spans"]:
        atom["second"]["kind"] = "fixed"
    return args


def test_empty_terms_require_an_identified_fixed_use_for_every_line():
    args = _terms()
    out = _result(args)
    assert out["has_freight_table"] is False
    assert {q["start"] for q in out["tables"].values()} == {0}
    assert {q["reason"] for q in out["tables"].values()} == {"identified_terms_print"}


@pytest.mark.parametrize(
    "damage", ["cover", "cargo_record", "signature", "volatile", "control", "reference", "region"]
)
def test_contradictory_terms(damage):
    args = _terms()
    p, m, _, _, data, _, _, _ = args
    if damage == "cover":
        p["page_index"] = 0
    if damage == "cargo_record":
        m["semantic"]["records"].append({})
    if damage == "signature":
        p["regions"][0]["clerk_line_ids"], p["regions"][0]["static_line_ids"] = [1], [0]
    if damage == "volatile":
        m["semantic"]["spans"][0]["second"]["kind"] = "counter"
    if damage == "control":
        put(data["conditioning"], has_freight_table=True)
    if damage == "reference":
        m["semantic"]["refs"]["proof_spans"].append({})
    if damage == "region":
        p["regions"][0]["region_kind"] = "cargo_header"
    _no(args)


def _goods():
    p, m, o, _, data, _, _, page = _payment()
    p.update(role="R", page_role="continuation_rider")
    t = dict(present=True, headings=True, region_id="R01", groups=[[0], [1]], line_ids=[0, 1])
    d = dict(tables=dict(cargo=t, container=dict(line_ids=[0, 2]), freight=dict(line_ids=[0])))
    h, b = p["regions"]
    h.update(
        semantic_role="cargo_header",
        region_kind="cargo_header",
        static_chrome_kind="cargo_col_hdrs",
        table_column_headers=t["groups"],
        static_line_ids=[0, 1],
        clerk_line_ids=[],
    )
    b.update(
        semantic_role="cargo_canvas",
        region_kind="cargo_canvas",
        static_chrome_kind=None,
        static_line_ids=[],
        clerk_line_ids=[2, 3],
    )
    cells = dict(
        R01=dict(basis="fixed", static_chrome_kind="cargo_col_hdrs", line_ids=[0, 1]),
        R02=dict(basis="entry_only", static_chrome_kind=None, line_ids=[2, 3]),
    )
    o["local"]["columns"]["tables"]["cargo"].update(
        status="supported_groups", header_id="R01", body_id="R02"
    )
    for i in [0, 1]:
        put(data["tables"]["cargo"][i], used=True)
    rows = [
        (r, dict(semantic_role=r["semantic_role"], region_kind=r["region_kind"]))
        for r in p["regions"]
    ]
    m["semantic"]["records"] = [
        dict(
            first=dict(record_type="goods_item"),
            second=dict(record_type="goods_item"),
            spans=[dict(native_idx=2)],
        )
    ]
    return p, m, o, data, d, rows, cells, page


def test_full_review_with_independent_cargo_evidence():
    args = _goods()
    out = aa._container(*args[:-1])
    assert out["reason"] == "reviewed_goods_only" and out["start"] == 0
    assert out["evidence"]["goods_ids"] == [2]


@pytest.mark.parametrize(
    "damage",
    [
        "no_blind",
        "summary",
        "cargo_unresolved",
        "missing_body",
        "equipment1",
        "equipment2",
        "unknown",
        "different_context",
        "other_role",
        "caption",
        "no_cited_goods",
    ],
)
def test_container_track_omission_never_suffices(damage):
    p, m, o, data, d, rows, cells, _ = _goods()
    if damage == "no_blind":
        d = None
    if damage == "summary":
        m["semantic"]["records"][0]["first"]["record_type"] = "summary"
    if damage == "cargo_unresolved":
        p["unresolved_record_line_ids"] = [2]
    if damage == "missing_body":
        o["local"]["columns"]["tables"]["cargo"]["body_id"] = None
    if damage == "equipment1":
        p["cargo_logical_records"] = [dict(record_type="container_row")]
    if damage == "equipment2":
        m["semantic"]["records"][0]["second"]["record_type"] = "container_row"
    if damage == "unknown":
        m["semantic"]["records"][0]["second"]["record_type"] = None
    if damage == "different_context":
        d["tables"]["cargo"]["groups"] = [[1], [0]]
    if damage == "other_role":
        rows[1][1]["region_kind"] = "container_band"
    if damage == "caption":
        cells["R02"]["static_chrome_kind"] = "cargo_col_hdrs"
    if damage == "no_cited_goods":
        cells["R02"]["line_ids"] = [3]
    assert aa._container(p, m, o, data, d, rows, cells)["start"] is None


@pytest.mark.parametrize("cited,accept", [([0], True), ([1], False), ([2], False)])
def test_rider_only_with_cited_common_context(cited, accept):
    p, m, _, data, d, rows, cells, page = _goods()
    issued = dict(zip(data["region_order"], data["regions"][:2], strict=True))
    d["tables"]["freight"]["line_ids"] = cited
    vote = aa._freight(p, m, page, rows, issued, {}, {}, d, cells)
    assert (vote["start"] == 0) is accept
