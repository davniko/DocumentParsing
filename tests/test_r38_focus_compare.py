"""Offline cross-reading checks through the actual proposal and crop validators."""

import json
from copy import deepcopy
from typing import get_args

import pytest
from test_r38_focus import case as case
from test_r38_focus import piece, seal
from test_r38_focus import response as response

from scripts.r38_refine import abstention, adjudicate, focus, focus_compare, focused, resolution
from scripts.r38_supervision import store


def _second(page, p, proofs, *, duplicated=False):
    rows = [
        dict(
            **{k: r[k] for k in ("id", "semantic_role", "region_kind", "orientation")},
            instance="primary",
            peer=None,
            evidence="Clear borders",
            **{k: [] for k in get_args(adjudicate.Kind)},
        )
        for r in p["regions"]
    ]
    rows[0]["counter"] = [0]
    rows[1]["unresolved" if duplicated else "entry"] = [2]
    rows[2]["fixed"] = [3]
    rows[3]["entry"] = [4]
    rows[4].update(entry=[5], instance="repeat", peer="R04")
    rows[5]["entry"] = [6]
    obj = dict(
        page_role="cover_bl",
        page_evidence="Titled face",
        regions=rows,
        splits=[],
        cargo=[],
        unresolved_cargo=[2] if duplicated else [],
    )
    review = adjudicate.validate(page, p, json.dumps(obj), verified_spans=proofs)
    assert review["errors"] == (["ambiguous_or_nonentry_ref=2"] if duplicated else [])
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
        call_id=12,
    )
    data = {"content": json.dumps(obj)}
    review.update(
        previous_attempt={} if duplicated else None,
        response_sha256=store.sha(store.encode(data)),
        cost_or_reservation_nano=1,
    )
    if duplicated:
        corrected, receipt = abstention.reconcile(
            page, p, proofs, review, (12, review["binding"], "answered", 1, data)
        )
        return review, corrected, receipt
    return review, review, None


def _setup(case, obj, *, second=False, bad_attempt=False, duplicated=False):
    page, p, proofs, _, auth = case
    p["stage_status"] = "needs_review"
    p["masks"]["cargo_columns"] = ["proposed"] * 2 + ["unused"] * 5
    seal(p)
    raw, review, receipt = (
        _second(page, p, proofs, duplicated=duplicated) if second else (None, None, None)
    )
    s = resolution.analyze(page, p, review, proofs)
    job = focus.plan(page, p, raw, proofs, auth)

    def attempt(number, answer, previous):
        result = focus.validate(page, p, job, json.dumps(answer), verified_spans=proofs)
        result.update(
            binding=focused.binding(job, p, 13, "extraction", b"offline", number),
            call_id=13 + number,
            status="answered",
            response_sha256="answer",
            previous_attempt=previous,
        )
        return result

    prior = attempt(1, {}, None) if bad_attempt else None
    result = attempt(2 if prior else 1, obj, prior)
    variation = dict(
        training_approved=False,
        flags=[],
        evidence=[
            dict(
                native_idx=0,
                region_id="R01",
                peer_group_counts={},
                counters=[
                    dict(
                        native_idx=0,
                        standalone=True,
                        syntax="page_label",
                        numeric_spans=[[5, 6], [10, 11]],
                    )
                ],
            ),
            dict(
                native_idx=2, region_id="R02", peer_group_counts={"changed_overlap": 1}, counters=[]
            ),
            dict(
                native_idx=3,
                region_id="R03",
                peer_group_counts={"repeated_caption_candidate": 1},
                counters=[],
            ),
        ],
    )
    m = dict(
        sha256="doc",
        page_index=3,
        pdf_id=p["pdf_id"],
        logical_index=0,
        annotation_lane=job["arm"],
        proposal_sha256=p["proposal_sha256"],
        stage_status=p["stage_status"],
        training_approved=False,
        semantic=s,
        variation=variation,
        comparison_derivation=receipt,
    )
    return page, m, p, result, job


def test_derived_duplicate_at_same_call_is_not_a_new_review(case, response):
    args = _setup(case, response, second=True, duplicated=True)
    out = focus_compare.analyze(*args)
    refs = out["refs"]
    assert refs["call_id"] == 12
    assert refs["review_sha256"] != refs["original_review_sha256"]
    assert refs["dispatch_review_sha256"] == refs["original_review_sha256"]
    assert refs["later_cell_review"] is False
    assert refs["comparison_derivation"]["lines"] == [2]
    assert all(s["second"]["kind"] == "unresolved" for s in out["spans"] if s["native_idx"] == 2)
    args[1]["comparison_derivation"]["original_review_sha256"] = "wrong"
    with pytest.raises(ValueError, match="Detached dispatch review"):
        focus_compare.analyze(*args)


def test_later_review(case, response):
    page, m, p, _, _ = args = _setup(case, response)
    _, later, _ = _second(page, p, case[2])
    later["call_id"] = 15
    m["semantic"] = resolution.analyze(page, p, later, case[2])
    out = focus_compare.analyze(*args)
    assert out["refs"]["later_cell_review"] is True
    assert "cell_review_updated_after_dispatch" in out["review_reasons"]


def test_controls_and_native_counter_boundaries(case, response):
    case[2][0].update(start=9, end=10, text="二")
    response["lines"][1]["pieces"] = [
        piece("R02", "issuer", "Seal:"),
        piece("R02", "fixed", "β二"),
        piece("R03", "entry", "X"),
    ]
    args = _setup(case, response, bad_attempt=True)
    before = deepcopy(args)
    out = focus_compare.analyze(*args)
    assert args == before
    assert out["counts"]["failed_attempts"] == 1 and not out["counts"]["failed"]
    assert out["attempts"][0]["errors"]
    assert out["attempts"][1]["call_id"] == 15
    assert out["training_approved"] is out["reuse_approved"] is out["loss_mask"] is False
    assert "β" not in str(out) and "Printed caption" not in str(out)
    assert all(not a["loss_mask"] for a in out["spans"])
    line = [s for s in out["spans"] if s["native_idx"] == 2]
    assert [(s["start"], s["end"]) for s in line] == [(2, 7), (8, 9), (9, 10), (10, 11)]
    assert line[0]["ownership"]["status"] == "refinement"
    assert line[1]["ownership"]["candidate"] is None
    assert line[2]["ownership"]["candidate"] == "entry"
    assert line[2]["proof_indices"] == [0]
    assert "focus_conflicts_with_positive" in line[2]["reasons"]
    assert line[3]["placement"]["status"] == "disputed"
    assert [r["region_id"] for r in out["regions"]][:3] == ["R01", "R02", "R03"]
    assert "focused_fixed_on_line_with_change" in out["lines"][1]["reasons"]
    assert all("focused_fixed_on_line_with_change" not in s["reasons"] for s in line)
    assert "multiple_focused_owners" in out["lines"][1]["reasons"]
    assert [(s["start"], s["end"]) for s in out["spans"] if s["counter_indices"]] == [
        (5, 6),
        (10, 11),
    ]
    assert out["relations"][0]["status"] == "focus_only"
    assert out["relations"][0]["candidate"] is None
    assert out["relations"][0]["singleton_collisions"] == ["first", "focus"]


def test_no_majority_override_and_peer_edge(case, response):
    out = focus_compare.analyze(*_setup(case, response, second=True))
    assert not out["attempts"][0]["errors"]
    assert out["relations"][0]["candidate"] == "repeat"
    assert out["relations"][0]["status"] == "compatible"
    # Two counter votes versus one fixed, and two fixed versus one entry.
    counter = out["spans"][0]
    assert counter["ownership"] == dict(
        status="disputed", vs_first="different", vs_second="same", candidate=None
    )
    caption = next(s for s in out["spans"] if s["native_idx"] == 2)
    assert caption["ownership"] == dict(
        status="disputed", vs_first="same", vs_second="different", candidate=None
    )


@pytest.mark.parametrize(
    "kind", ["distinct", "fragment", "unresolved", "compound", "artifact", "alone"]
)
def test_relation_conflicts(case, response, kind):
    for r in response["regions"]:
        r["relation"] = kind
        if kind not in {"distinct", "fragment"}:
            r["peer"] = None
    out = focus_compare.analyze(*_setup(case, response, second=True))
    assert out["relations"][0]["candidate"] is None
    if kind == "unresolved":
        assert out["relations"][0]["status"] == "abstained"
    elif kind in {"compound", "artifact"}:
        assert out["relations"][0]["status"] == "physical_scope_review"
    else:
        assert out["relations"][0]["status"] == "disputed"


def test_header_groups_and_split(case, response):
    case[1]["regions"][2].update(table_column_headers=[[3]], table_columns_resolved=True)
    out = focus_compare.analyze(*_setup(case, response))
    assert "fused_header" in out["review_reasons"]
    assert [r["status"] for r in out["headers"]] == ["compatible", "renumbered"]
    assert out["headers"][0]["first"]["stack"] == [3]
    assert [m["slot"] for m in out["headers"][0]["first"]["affected_masks"]] == [0, 1]


@pytest.mark.parametrize(
    ("col", "kind", "status"),
    [
        (8, "fixed", "column_capacity"),
        ("none", "entry", "removed"),
        (None, "fixed", "abstained"),
        (0, "status", "nonfixed_header"),
    ],
)
def test_header_masks(case, response, col, kind, status):
    case[1]["regions"][2].update(table_column_headers=[[3]])
    response["lines"][2]["pieces"] = [piece("R03", kind, column=col)]
    out = focus_compare.analyze(*_setup(case, response))
    header = out["headers"][0]
    assert header["status"] == status
    assert "unresolved_original_track" in header["reasons"]
    assert header["candidate"] is None and not header["loss_mask"]


def test_failure_retains_all_requested_targets(case):
    out = focus_compare.analyze(*_setup(case, {}))
    assert out["counts"]["failed"] == 1
    assert out["counts"]["role_focus_failed"] == 2
    assert out["counts"]["ownership_focus_failed"] == len(out["spans"])
    assert [r["native_idx"] for r in out["lines"]] == [0, 2, 3]
    assert out["counts"]["positive_atoms"] == 1
    assert out["attempts"][0]["errors"]
    assert all(r["focus"] is None for r in out["spans"])


def test_crop_abstention_not_negative(case, response):
    response["lines"][0]["pieces"] = [piece(None, "unresolved", column=None)]
    out = focus_compare.analyze(*_setup(case, response))
    assert out["spans"][0]["placement"]["status"] == "abstained"
    assert out["spans"][0]["ownership"]["status"] == "abstained"
    assert "unknown_column=0" in out["review_reasons"]
    assert out["counts"]["role_compatible"] == 2


@pytest.mark.parametrize(
    "corrupt",
    [
        "source",
        "arm",
        "proof",
        "request",
        "target",
        "retry",
        "interval",
        "authority",
        "evidence",
        "proposal",
        "review",
    ],
)
def test_reject_detachment(case, response, corrupt):
    page, m, p, result, job = args = _setup(case, response)
    if corrupt == "source":
        page["ocr_lines"][0]["text"] = "wrong"
    elif corrupt == "arm":
        m["annotation_lane"] = "known_form"
    elif corrupt == "proof":
        next(r for r in m["semantic"]["spans"] if r["proof_indices"])["proof_indices"] = []
    elif corrupt == "request":
        result["binding"]["proposal_sha256"] = "wrong"
    elif corrupt == "target":
        result["decisions"]["lines"].pop()
    elif corrupt == "retry":
        result["binding"]["attempt"] = 2
    elif corrupt == "interval":
        result["decisions"]["lines"][0]["spans"][0]["end"] = 2
    elif corrupt == "authority":
        job["authority_sha256"] = "wrong"
    elif corrupt == "evidence":
        m["variation"]["evidence"][0]["counters"][0]["numeric_spans"] = [[0, 1]]
    elif corrupt == "proposal":
        p["regions"][0]["semantic_role"] = "signature"
    elif corrupt == "review":
        m["semantic"]["refs"]["review_sha256"] = "other"
    with pytest.raises(ValueError):
        focus_compare.analyze(*args)
