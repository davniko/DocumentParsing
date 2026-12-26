"""Private reconciliation checks. Fixtures are artificial with no network or disk evidence."""

import json
from copy import deepcopy
from typing import get_args

import pytest

from scripts.r38_refine import adjudicate, resolution
from scripts.r38_supervision import controls, store


def seal(proposal):
    proposal.pop("proposal_sha256", None)
    proposal["proposal_sha256"] = store.sha(store.encode(proposal))


@pytest.fixture
def case():
    lines = []
    for i, raw in enumerate(
        ["Sheet 1 of 2", "   ", "  Seal: β二X", "Boxes", "Signed", "Signed copy", "Private"]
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
        pdf_id="synthetic",
        page_index=0,
        n_pages=2,
        source_sha256="doc",
        source_page_index=3,
        raster_sha256="raster",
        page_sha256="page",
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
        ("cargo_canvas", "cargo_canvas", [], [3]),
        ("execution_box", "signature", [], [4]),
        ("execution_box", "signature", [], [5]),
        ("party_box", "shipper", [], [6]),
    ]
    regions = []
    for n, (kind, role, fixed, entered) in enumerate(defs, 1):
        ids = [2] if n == 2 else []
        regions.append(
            dict(
                id=f"R{n:02d}",
                semantic_role=role,
                region_kind=kind,
                orientation="horizontal",
                box_norm_canonical=[0, (n - 1) / 5, 1, n / 5],
                static_line_ids=fixed,
                clerk_line_ids=entered,
                mixed_line_ids=ids,
                mixed_line_splits=[],
                unresolved_line_ids=[],
                ownership_confidence_mask={str(i): "proposed" for i in fixed + entered + ids},
            )
        )
    regions[1]["mixed_line_splits"] = [
        dict(
            line_id=2,
            static_text="Seal:",
            clerk_text="β二X",
            static_span=[2, 7],
            clerk_span=[8, 11],
        )
    ]
    address = dict(sha256=page["source_sha256"], page_index=page["source_page_index"])
    masks = dict(
        controls=dict(page_role="proposed"),
        regions=["proposed"] * 5 + ["unused"] * 47,
        cargo_logical_records=["proposed"],
    )
    proposal = dict(
        **{k: v for k, v in page.items() if k != "ocr_lines"},
        regions=regions,
        reader_errors=[],
        native_ref=dict(
            address,
            record_sha256=controls._raw_hash(page),
            logical_index=0,
            pdf_id=page["pdf_id"],
            raster_sha256=page["raster_sha256"],
        ),
        split_binding=dict(
            address,
            split="train",
            use="bill",
            role="F",
            development_eligible=True,
            training_approved=False,
            disposition="development",
            split_group_id="s",
            isolation_group_id="g",
        ),
        control_line_ids=[2],
        control_spans=1,
        page_role="cover_bl",
        masks=masks,
        cargo_logical_records=[
            dict(record_type="container_row", continuation="none", line_ids=[2, 3])
        ],
        unresolved_record_line_ids=[],
    )
    rows = [
        dict(
            **{k: r[k] for k in ("id", "semantic_role", "region_kind", "orientation")},
            instance="primary",
            peer=None,
            evidence="Clear cell heading",
            **{k: [] for k in get_args(adjudicate.Kind)},
        )
        for r in regions
    ]
    rows[0]["counter"] = [0]
    rows[1]["entry"] = [3]
    rows[2]["entry"] = [4]
    rows[3].update(entry=[5], instance="fragment", peer="R03")
    rows[4]["entry"] = [6]
    obj = dict(
        page_role="cover_bl",
        page_evidence="Titled face",
        regions=rows,
        splits=[
            dict(
                native_idx=2,
                pieces=[
                    dict(region_id="R02", kind=k, text=t)
                    for k, t in [("fixed", "Seal:"), ("entry", "β二X")]
                ],
            )
        ],
        cargo=[
            dict(
                record_type="container_row",
                continuation="none",
                refs=[2, 3],
                evidence="Shared row baseline",
            )
        ],
        unresolved_cargo=[],
    )
    seal(proposal)
    return page, proposal, obj, [dict(native_idx=2, start=8, end=10, text="β二")]


def args(case):
    page, p, obj, proofs = case
    seal(p)
    review = adjudicate.validate(page, p, json.dumps(obj), verified_spans=proofs)
    assert not review["errors"], review["errors"]
    review.update(
        binding=dict(
            sha256="doc",
            page_index=3,
            task="cell_review",
            selection=store.PARENT,
            proposal_sha256=p["proposal_sha256"],
            raster="raster",
        ),
        status="answered",
        training_approved=False,
        call_id=99,
    )
    return page, p, review, proofs


def test_exact_proof_only_and_disagreement(case):
    inputs = args(case)
    before = deepcopy(inputs)
    out = resolution.analyze(*inputs)
    assert before == inputs
    assert out == resolution.analyze(*inputs)
    assert not out["training_approved"] and not out["reuse_approved"]
    assert out["refs"]["review_sha256"] == store.sha(store.encode(inputs[2]))
    printed = json.dumps(out, ensure_ascii=False)
    assert all(v not in printed for v in ["Private", "β二", "Signed copy", "Shared row baseline"])
    assert out["spans"][0]["status"] == "disputed"
    assert {"fixed_vs_variable", "variable:counter", "fixed_numeric_counter"} <= set(
        out["spans"][0]["reasons"]
    )
    assert [(s["start"], s["end"], s["status"]) for s in out["spans"] if s["native_idx"] == 2] == [
        (2, 7, "matched_proposal"),
        (8, 10, "historical_entry"),
        (10, 11, "matched_proposal"),
    ]
    assert out["spans"][-1]["status"] == "matched_proposal"
    assert out["regions"][2]["first_same_role"] == ["R04"]
    assert "peer:fragment" in out["regions"][2]["reasons"]
    assert out["regions"][3]["unresolved"]
    assert out["regions"][3]["second"]["peer"] == "R03"
    assert out["records"][0]["membership_status"] == "matched_proposal"
    assert out["records"][0]["status"] == "unresolved"  # Static cargo cue still needs checking.
    assert out["records"][0]["span_indices"] == [2, 3, 4]


@pytest.mark.parametrize("kind", ["status", "counter", "notice", "issuer", "unresolved", "fixed"])
def test_counter_issuance_and_unknown(case, kind):
    row = case[2]["regions"][0]
    row["counter"] = []
    row[kind] = [0]
    out = resolution.analyze(*args(case))
    span = out["spans"][0]
    if kind in {"counter", "status", "notice"}:
        assert span["status"] == "disputed" and "fixed_vs_variable" in span["reasons"]
    else:
        assert (
            span["status"]
            == dict(fixed="matched_proposal", issuer="candidate", unresolved="unresolved")[kind]
        )
    assert out["regions"][0]["unresolved"]


def test_history_does_not_spread_across_changed_boundaries(case):
    _, p, obj, proofs = case
    p["control_spans"] = 2
    proofs.append(dict(native_idx=2, start=9, end=11, text="二X"))
    parts = obj["splits"][0]["pieces"]
    parts[0]["text"] = "Seal: β"
    parts[1]["text"] = "二X"
    out = resolution.analyze(*args(case))
    positive = [s for s in out["spans"] if s["status"] == "historical_entry"]
    assert [(s["start"], s["end"], s["proof_indices"]) for s in positive] == [
        (8, 9, [0]),
        (9, 10, [0, 1]),
        (10, 11, [1]),
    ]
    assert positive[0]["ownership_status"] == "disputed"
    assert "different_boundaries" in positive[0]["reasons"]
    assert positive[1]["ownership_status"] == "candidate"
    assert len(out["records"]) == 2 and out["records"][0]["overlapping_records"] == [1]


def test_region_change_is_not_span_confirmation(case):
    obj = case[2]
    obj["regions"][4]["entry"] = []
    obj["regions"][2]["entry"].append(6)
    obj["regions"][4]["semantic_role"] = "consignee"
    obj["page_role"] = "hybrid_rider"
    out = resolution.analyze(*args(case))
    assert out["spans"][-1]["ownership_status"] == "matched_proposal"
    assert out["spans"][-1]["placement_status"] == "disputed"
    assert out["spans"][-1]["status"] == "disputed"
    assert out["regions"][4]["fields"]["semantic_role"] == "disputed"
    assert out["page_role"]["status"] == "disputed"


@pytest.mark.parametrize("target", ["row", "order", "split", "endpoint", "unknown", "abstain"])
def test_alternative_records(case, target):
    cargo = case[2]["cargo"]
    if target == "row":
        cargo[0]["record_type"] = "summary"
    if target == "order":
        cargo[0]["refs"] = [3, 2]
    if target == "split":
        cargo.append(dict(cargo[0], refs=[3]))
        cargo[0]["refs"] = [2]
    if target == "endpoint":
        cargo[0]["continuation"] = "to_next"
        case[1]["cargo_logical_records"][0]["continuation"] = "to_next"
    if target == "unknown":
        cargo[0]["continuation"] = None
    if target == "abstain":
        cargo.clear()
        case[2]["unresolved_cargo"] = [2, 3]
    records = resolution.analyze(*args(case))["records"]
    if target == "row":
        assert records[0]["type_status"] == "disputed"
    elif target == "endpoint":
        assert records[0]["status"] == "unresolved"
        assert "missing_continuation_endpoint" in records[0]["reasons"]
    elif target == "unknown":
        assert records[0]["continuation_status"] == "unresolved"
    elif target == "abstain":
        assert all(r["status"] == "unresolved" for r in records)
    else:
        assert len(records) == (3 if target == "split" else 2)
        assert all(r["membership_status"] == "disputed" for r in records)
        assert records[1]["overlapping_records"] == [0]


@pytest.mark.parametrize(
    "disposition,arm",
    [
        ("boundary_review", "known_form"),
        ("sparse_review", "sparse_review"),
        ("development", "development"),
    ],
)
def test_review_only_arms(case, disposition, arm):
    page, p, _, proofs = case
    p["split_binding"].update(disposition=disposition, development_eligible=arm == "development")
    p["masks"]["regions"][4] = "unresolved"
    p["masks"]["controls"]["page_role"] = "unresolved"
    seal(p)
    out = resolution.analyze(page, p, None, proofs)
    assert out["refs"]["arm"] == arm
    assert out["regions"][-1]["unresolved"]
    assert out["page_role"]["status"] == "unresolved"
    assert out["spans"][-1]["status"] == "candidate"
    assert not out["training_approved"] and not out["reuse_approved"]
    assert "no_second_read" in out["review_reasons"]


def test_failed_review_no_negative_label(case):
    page, p, review, proofs = args(case)
    review.update(errors=["region_partition"], decisions=None)
    out = resolution.analyze(page, p, review, proofs)
    assert out["refs"]["call_id"] == 99
    assert "second_read_failed" in out["review_reasons"]
    assert out["counts"]["spans"].get("matched_proposal", 0) == 0


@pytest.mark.parametrize(
    "change",
    [
        "page",
        "proof",
        "missing_proof",
        "role",
        "mask",
        "cargo",
        "receipt",
        "region",
        "review_binding",
        "pending",
        "hold",
        "local",
        "bad_span",
        "bad_record",
    ],
)
def test_detached_or_corrupt(case, change):
    page, p, review, proofs = args(case)
    if change == "page":
        page["ocr_lines"][0]["text"] = "bad"
    if change == "proof":
        proofs[0]["start"] = 7
    if change == "missing_proof":
        proofs.clear()
    if change == "role":
        p["split_binding"]["role"] = "R"
    if change == "mask":
        p["masks"]["regions"][1] = "unused"
    if change == "cargo":
        p["cargo_logical_records"][0]["line_ids"] = [2, 2]
    if change == "region":
        p["regions"][1]["mixed_line_splits"][0]["static_span"] = [1, 7]
    if change == "hold":
        p["split_binding"]["disposition"] = "held"
    if change == "local":
        p["split_binding"]["use"] = "local"
    seal(p)
    review["binding"]["proposal_sha256"] = p["proposal_sha256"]
    if change == "receipt":
        p["regions"][0]["id"] = "R99"
    if change == "review_binding":
        review["binding"]["raster"] = "wrong"
    if change == "pending":
        review["status"] = "pending"
    if change == "bad_span":
        review["decisions"]["ownership"][-1]["spans"][0]["start"] = 1
    if change == "bad_record":
        review["decisions"]["cargo"][0]["spans"][0]["end"] = 9
    with pytest.raises(ValueError):
        resolution.analyze(page, p, review, proofs)


def test_preserve_overflow_regions_without_any_slot_promotion(case):
    page, p, _, proofs = case
    for i in range(6, 54):
        p["regions"].append(
            dict(
                p["regions"][-1],
                id=f"R{i:02d}",
                semantic_role="other_static_box",
                clerk_line_ids=[],
                ownership_confidence_mask={},
            )
        )
    p["masks"]["regions"] = ["unresolved"] * 52
    seal(p)
    out = resolution.analyze(page, p, None, proofs)
    assert len(out["regions"]) == 53
    assert all(r["canonical_slot"] is None and r["unresolved"] for r in out["regions"])
    assert "region_slots_exceeded" in out["review_reasons"]


def test_record_agrees_without_promotion(case):
    _, p, obj, _ = case
    region = p["regions"][1]
    region.update(clerk_line_ids=[2, 3], mixed_line_ids=[], mixed_line_splits=[])
    obj.update(splits=[])
    obj["regions"][1]["entry"] = [2, 3]
    out = resolution.analyze(*args(case))
    assert out["records"][0]["status"] == "matched_proposal"
    assert out["regions"][1]["status"] == "matched_proposal"
    assert sum(s["status"] == "historical_entry" for s in out["spans"]) == 1
    assert out["training_approved"] is out["reuse_approved"] is False


def test_two_entry_pieces_on_one_detection(case):
    _, _, obj, _ = case
    obj["splits"][0]["pieces"][1]["text"] = "β二"
    obj["splits"][0]["pieces"].append(dict(region_id="R02", kind="entry", text="X"))
    obj["cargo"][0]["refs"] = [[2, 1], 3]
    obj["cargo"].append(dict(obj["cargo"][0], refs=[[2, 2]]))
    records = resolution.analyze(*args(case))["records"]
    assert records[0]["overlapping_records"] == [1, 2]
    assert records[1]["overlapping_records"] == [0]
    assert records[2]["overlapping_records"] == [0]
    assert records[1]["spans"][0]["end"] == records[2]["spans"][0]["start"]


def test_abstention_not_a_missing_record(case):
    _, p, obj, _ = case
    p["masks"]["cargo_logical_records"] = []
    p.update(cargo_logical_records=[], unresolved_record_line_ids=[2, 3])
    obj.update(cargo=[], unresolved_cargo=[2, 3])
    records = resolution.analyze(*args(case))["records"]
    assert len(records) == 2
    assert all(
        r["status"] == "unresolved"
        and r["first"]["source"] == "abstention"
        and r["second"]["source"] == "abstention"
        for r in records
    )


def test_same_model_cannot_override_a_mask(case):
    _, p, _, _ = case
    p["regions"][4]["ownership_confidence_mask"]["6"] = "unresolved"
    p["masks"]["regions"][4] = "unresolved"
    result = resolution.analyze(*args(case))
    assert result["spans"][-1]["status"] == "unresolved"
    assert "initial_ownership_mask" in result["regions"][4]["reasons"]


@pytest.mark.parametrize("disposition", ["boundary_review", "sparse_review"])
@pytest.mark.parametrize("failed", [False, True])
def test_second_read_requires_known_form_stratum_and_authorized_arm(case, disposition, failed):
    page, p, review, proofs = args(case)
    p["split_binding"].update(disposition=disposition, development_eligible=False)
    if failed:
        review.update(errors=["region_partition"], decisions=None)
    for stratum in ("exposed", "comparison", "known_form", "sparse_review"):
        p["stratum"] = stratum
        seal(p)
        review["binding"]["proposal_sha256"] = p["proposal_sha256"]
        if disposition == "boundary_review" and stratum == "known_form":
            result = resolution.analyze(page, p, review, proofs)
            assert result["refs"]["arm"] == "known_form"
            assert "restricted_arm:known_form" in result["review_reasons"]
            assert not result["training_approved"] and not result["reuse_approved"]
        else:
            with pytest.raises(ValueError):
                resolution.analyze(page, p, review, proofs)
