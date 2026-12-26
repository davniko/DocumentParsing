"""Private-free probes through the two semantic validators and audit reconciliation."""

import math
from collections import Counter
from copy import deepcopy

import pytest
from test_r38_resolution import args
from test_r38_resolution import case as case

from scripts.r38_refine import agreement, resolution
from scripts.r38_supervision.store import encode


def _sample(case, *, call="answered", before=True, after=False, focus=False):
    case[1]["stratum"] = "sample"
    page, p, review, proofs = args(case)
    if call == "unanswered":
        review.update(decisions=None, errors=["api:incomplete"], status="incomplete")
    if call == "none":
        review = None
    s = resolution.analyze(page, p, review, proofs)
    q = (
        dict(
            first=[] if before else ["before_block"],
            after=[] if after else ["after_block"],
            usable_second=call == "answered",
            has_crop=focus,
        )
        if review
        else None
    )
    r = dict(
        **p["split_binding"],
        pdf_id=p["pdf_id"],
        annotation_lane="development",
        proposal_sha256=p["proposal_sha256"],
        logical_index=0,
        native_record_sha256=p["native_ref"]["record_sha256"],
        route="review",
        source_decision="bill_measured",
        first_screen=q,
        stage2_screen=q["after"] if q else [],
        review_call_id=review["call_id"] if review else None,
        annotation_holds=[],
    )
    m = dict(
        **{
            k: r[k]
            for k in (
                "pdf_id",
                "logical_index",
                "annotation_lane",
                "sha256",
                "page_index",
                "proposal_sha256",
                "training_approved",
            )
        },
        comparison_derivation=None,
        semantic=s,
        targeted={} if focus else None,
    )
    return m, p, r


def _report(sample):
    stats = {}
    agreement.update(stats, *sample)
    result = agreement.finalize(stats)
    assert result == agreement.finalize(stats)
    return result


def test_native_occurrences_not_atom_count_or_length(case):
    sample = _sample(case, focus=True)
    before = deepcopy(sample)
    report = _report(sample)
    assert before == sample
    assert b"Private" not in encode(report) and b"synthetic" not in encode(report)
    group = report["groups"]["all"]
    c, f = group["counts"], group["fields"]
    assert c["native_lines"] == 6 and c["comparison_intervals"] > 6
    assert c["fixed_with/counter"] == c["fixed_with_opposite_family"] == 1
    assert c["also_focused"] == 1
    assert f["print_family"]["opportunities"] == 6
    assert f["print_family"]["events"]["disputed"] == 1
    assert f["owner_region"]["events"]["matched"] == 6
    assert f["span_boundaries"]["events"]["matched"] == 6
    assert f["line_joint"]["micro"]["agreement"] == pytest.approx(5 / 6)
    assert f["record_membership"]["events"]["matched"] == 1
    assert f["record_type"]["events"]["matched"] == 1
    assert f["semantic_role"]["opportunities"] == 5
    assert "geometry" not in f
    assert report["training_approved"] is report["reuse_approved"] is False
    assert group["screen_retention"]["agreement"] == 0
    assert group["screen_retention"]["bounds95"] == [0.0, 1.0]
    for cut in (
        "before/pass",
        "after/blocked",
        "transition/pass_blocked",
        "before/pass/role/F",
        "lane/development",
        "source/sample",
        "split/train",
        "role/F",
    ):
        assert report["groups"][cut] == group


def test_equal_print_family_and_changed_exact_boundary_are_distinct(case):
    m, p, r = _sample(case)
    atoms = [a for a in m["semantic"]["spans"] if a["native_idx"] == 2]
    assert len(atoms) == 3
    for a in atoms:
        if a["second"]["kind"] == "entry":
            a["second"] = dict(a["second"], start=a["start"], end=a["end"])
    f = _report((m, p, r))["groups"]["all"]["fields"]
    assert f["print_family"]["events"]["disputed"] == 1
    assert f["span_boundaries"]["events"]["disputed"] == 1
    assert f["line_joint"]["events"]["disputed"] == 2


def test_record_regrouping_only_once(case):
    case[2]["cargo"] = [dict(case[2]["cargo"][0], refs=[i]) for i in [2, 3]]
    group = _report(_sample(case))["groups"]["all"]
    f = group["fields"]
    assert group["counts"]["secondary_only_record"] == 2
    assert group["counts"]["second_records"] == 2
    assert f["record_membership"]["events"]["disputed"] == 1
    assert f["record_type"]["micro"]["agreement"] is None
    assert f["record_continuation"]["opportunities"] == 0


def test_new_record_on_first_abstention_is_visible_without_an_extra_vote(case):
    _, p, review, _ = case
    p["masks"]["cargo_logical_records"] = []
    p.update(cargo_logical_records=[], unresolved_record_line_ids=[2, 3])
    review["cargo"][0]["refs"] = [3]
    review["unresolved_cargo"] = [2]
    group = _report(_sample(case))["groups"]["all"]
    c = group["counts"]
    assert c["first_record_abstentions"] == 2
    assert c["second_record_on_first_abstention"] == c["second_records"] == 1
    assert c.get("secondary_only_record", 0) == 0
    for head in ("record_membership", "record_type", "record_continuation"):
        assert group["fields"][head]["opportunities"] == 0


def test_unknown_joint_with_disputed_subfields_is_not_a_complete_pair(case):
    _, p, review, _ = case
    p["regions"][1]["orientation"] = None
    review["regions"][2]["orientation"] = None
    p["regions"][3]["orientation"] = review["regions"][3]["orientation"] = None
    for i in (1, 2, 3):
        review["regions"][i]["region_kind"] = "party_box"
    f = _report(_sample(case))["groups"]["all"]["fields"]["region_joint"]
    assert f["unknown_with_dispute"] == 3
    for name in ("first_unknown", "second_unknown", "both_unknown"):
        assert f["events"][name] == 1
    assert f["events"]["disputed"] == 0
    assert f["opportunities"] == sum(f["events"].values()) == 5
    assert f["micro"]["weight"] == 2
    assert f["matched_fraction_all"] == 2 / 5


@pytest.mark.parametrize("difference", ["none", "family", "owner", "boundary"])
def test_line_conflict_with_abstention_counts_once_per_native_line(case, difference):
    m, p, row = _sample(case)
    atoms = [a for a in m["semantic"]["spans"] if a["native_idx"] == 2]
    assert len(atoms) == 3
    atoms[0]["second"]["kind"] = "unresolved"
    for atom in atoms[1:]:
        if difference == "family":
            atom["second"]["kind"] = "fixed"
        elif difference == "owner":
            atom["second"]["region_id"] = "R03"
        elif difference == "boundary":
            atom["second"] = dict(atom["second"], start=atom["start"], end=atom["end"])
    f = _report((m, p, row))["groups"]["all"]["fields"]
    assert f["line_joint"]["unknown_with_dispute"] == int(difference != "none")
    assert f["print_family"]["unknown_with_dispute"] == int(difference == "family")
    for name in ("line_joint", "print_family"):
        field = f[name]
        assert field["events"]["second_unknown"] == 1
        assert field["micro"]["weight"] == 5
        assert field["opportunities"] == sum(field["events"].values()) == 6


def test_missing_counterpart_is_visible(case):
    row = dict(first={"source": "record"}, second=None, overlapping_records=[])
    fields = {"record_membership": Counter()}
    agreement._records(fields, Counter(), {"records": [row]}, True)
    assert fields["record_membership"] == {"no_counterpart": 1}


def test_unknown_is_not_equal_to_another_unknown(case):
    case[1]["regions"][2]["orientation"] = None
    case[2]["regions"][2]["orientation"] = None
    case[2]["regions"][1]["orientation"] = None
    case[1]["regions"][3]["orientation"] = None
    f = _report(_sample(case))["groups"]["all"]["fields"]["orientation"]
    assert f["events"]["second_unknown"] == f["events"]["first_unknown"] == 1
    assert f["events"]["both_unknown"] == 1
    assert f["micro"]["agreement"] == 1 and f["micro"]["weight"] == 2
    assert f["matched_fraction_all"] == 2 / 5
    assert f["all_matched_pages"] == 0


@pytest.mark.parametrize("call", ["none", "unanswered"])
def test_failed_or_unrequested_reread_has_no_agreement_rate(case, call):
    group = _report(_sample(case, call=call))["groups"]["all"]
    head = group["fields"]["semantic_role"]
    assert head["events"]["unanswered"] == (0 if call == "none" else 5)
    assert head["page_balanced"]["agreement"] is None
    assert head["isolation_balanced"]["bounds95"] is None
    assert group["reviewed_isolation_groups"] == int(call != "none")
    assert group["counts"]["not_requested" if call == "none" else "unanswered"] == 1


def test_reader_failure_not_a_failed_reread(case):
    m, p, r = _sample(case, call="none")
    m["semantic"] = None
    p.update(regions=None, reader_errors=["incomplete"])
    r["source_decision"] = "bill_reader_failed"
    group = _report((m, p, r))["groups"]["all"]
    assert group["counts"]["first_failed"] == 1
    assert group["fields"]["orientation"]["opportunities"] == 0


def test_page_and_group_weighting_with_variable_size_pages():
    rows = [
        ("X", Counter(matched=1)),
        ("X", Counter(disputed=1)),
        ("Y", Counter(matched=8)),
        ("Z", Counter(second_unknown=3)),
    ]
    out = agreement._summarize(rows)
    assert out["micro"]["agreement"] == pytest.approx(0.9)
    assert out["page_balanced"]["agreement"] == pytest.approx(2 / 3)
    assert out["isolation_balanced"]["agreement"] == pytest.approx(0.75)
    assert out["micro"]["effective_groups"] == pytest.approx(100 / (2**2 + 8**2))
    assert out["page_balanced"]["effective_groups"] == pytest.approx(9 / 5)
    assert out["isolation_balanced"]["effective_groups"] == 2
    assert out["matched_fraction_all"] == pytest.approx(9 / 13)
    assert out["pages"] == 4 and out["all_matched_pages"] == 2


def test_hoeffding_clustering_not_independent_items():
    grouped = agreement._summarize([("same", Counter(matched=5, disputed=5))] * 200)
    separate = agreement._summarize([(j, Counter(matched=5, disputed=5)) for j in range(200)])
    assert grouped["micro"]["bounds95"] == [0.0, 1.0]
    r = math.sqrt(math.log(40) / (2 * 200))
    assert separate["micro"]["bounds95"] == pytest.approx([0.5 - r, 0.5 + r])


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "arm",
        "scope",
        "group",
        "answer",
        "cells",
        "atom",
        "owner",
        "line",
        "history",
        "digest",
        "interleaved",
        "crop",
    ],
)
def test_detached_or_duplicate_rejected(case, change):
    m, p, r = _sample(case)
    s = m["semantic"]
    stats = {}
    if change == "duplicate":
        agreement.update(stats, m, p, r)
    elif change == "arm":
        r["annotation_lane"] = "known_form"
    elif change == "scope":
        r["annotation_holds"].append("restricted")
    elif change == "group":
        r["isolation_group_id"] = "changed"
    elif change == "answer":
        s["regions"][1]["second"] = None
    elif change == "cells":
        s["regions"][1]["region_id"] = "R09"
    elif change == "atom":
        s["spans"][0]["end"] = 999
    elif change == "owner":
        s["spans"][0]["second"]["region_id"] = "R09"
    elif change == "line":
        p["regions"][1]["clerk_line_ids"].append(0)
    elif change == "history":
        r["stage2_screen"] = []
    elif change == "digest":
        r["proposal_sha256"] = "other"
    elif change == "interleaved":
        s["spans"].append(s["spans"][0])
    elif change == "crop":
        r["first_screen"]["has_crop"] = True
    with pytest.raises(ValueError):
        agreement.update(stats, m, p, r)
