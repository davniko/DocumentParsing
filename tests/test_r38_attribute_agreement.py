"""Synthetic private-free attribute comparisons, including a real strict review round trip."""

from copy import deepcopy

import pytest
from test_r38_attributes import _check, _scene, _seal

from scripts.r38_refine import attribute_agreement as aa
from scripts.r38_refine import attribute_review
from scripts.r38_supervision.store import encode


def _sample(scene=None, *, known=False, cell=False, status="answered", repair=False):
    page, p, obs = scene or _scene()
    lane = "known_form" if known else "development"
    if known:
        p["split_binding"].update(disposition="boundary_review", development_eligible=False)
        p["stratum"] = "known_form"
    p["page_role"] = "cover_bl"
    p["reader_evidence"] = {
        k: dict(line_ids=ids, observation="private observation") if p[k] is not None else None
        for k, ids in (("carrier_tier", [2]), ("doc_type", [0]), ("has_freight_table", []))
    }
    _seal(p)
    review = _check(page, p, obs)
    assert not review["errors"]
    prior = None
    for attempt in range(1, 3 if repair else 2):
        state = "invalid" if attempt == 1 and repair else status
        entry = (
            review
            if state == "answered"
            else dict(decisions=None, errors=["private"], diagnostics={})
        )
        prior = dict(
            **entry,
            status="answered" if state == "invalid" else state,
            call_id=10 + attempt,
            training_approved=False,
            previous_attempt=prior,
            binding=attribute_review.binding(page, p, bytes([attempt]), attempt),
        )
    q = dict(first=[], after=["mask"], usable_second=True, has_crop=True) if cell else None
    row = dict(
        **p["split_binding"],
        logical_index=0,
        pdf_id=p["pdf_id"],
        annotation_lane=lane,
        proposal_sha256=p["proposal_sha256"],
        raster_sha256=p["raster_sha256"],
        native_record_sha256=p["native_ref"]["record_sha256"],
        annotation_holds=[],
        source_decision="bill_measured",
        first_screen=q,
        stage2_screen=q["after"] if cell else [],
        route="review",
        review_call_id=7 if cell else None,
        attribute_call_id=prior["call_id"],
    )
    refs = dict(
        **row, arm=lane, call_id=row["review_call_id"], review_sha256="hash" if cell else None
    )
    semantic = dict(
        refs=refs,
        page_role=dict(first=p["page_role"], second="cover_bl" if cell else None),
        regions=[dict(second={} if cell else None) for _ in p["regions"]],
        training_approved=False,
        reuse_approved=False,
    )
    m = dict(**row, semantic=semantic, targeted={} if cell else None)
    return m, p, row, prior


def _report(sample):
    before = deepcopy(sample)
    stats = {}
    aa.update(stats, *sample)
    out = aa.finalize(stats)
    assert out == aa.finalize(stats) and before == sample
    assert out["training_approved"] is out["reuse_approved"] is False
    assert not any(
        v in encode(out) for v in (b"private", b"sample", b"PRIOR_ANSWER", b"SEA WAYBILL")
    )
    return out["groups"]


def test_control_matrices_negative_classes_and_screen_history():
    groups = _report(_sample(cell=True, repair=True))
    g = groups["all"]
    assert g["counts"]["cells"] == 3 and g["counts"]["negative_joint/matched"] == 1
    assert g["counts"]["repaired"] == g["counts"]["reviewed"] == g["counts"]["usable"] == 1
    assert g["counts"]["also_cell_reviewed"] == g["counts"]["also_focused"] == 1
    assert g["classes"]["static_chrome_kind"]["none"] == {"none": 1}
    assert g["classes"]["caption_placement"]["none"] == {"none": 2}
    assert g["classes"]["carrier_tier"]["unknown"] == {"nvocc_forwarder": 1}
    assert g["classes"]["doc_type"]["MBL"] == {"SWB": 1}
    assert g["classes"]["has_freight_table"]["false"] == {"false": 1}
    assert g["fields"]["carrier_tier"]["events"]["first_unknown"] == 1
    assert g["fields"]["carrier_tier"]["micro"]["agreement"] is None
    assert g["fields"]["doc_type"]["events"]["disputed"] == 1
    assert g["fields"]["form_style"]["micro"]["agreement"] == 1
    assert g["fields"]["cell_joint"]["opportunities"] == 3
    assert g["fields"]["cell_joint"]["page_balanced"]["bounds95"] == [0, 1]
    assert g["citations"]["doc_type"]["MBL"]["SWB"]["intersection"] == 1
    assert g["citations"]["has_freight_table"]["false"]["false"]["first_empty"] == 1
    assert "form_style" not in g["citations"]
    for key in (
        "before/pass",
        "after/blocked",
        "transition/pass_blocked",
        "stage2/blocked",
        "source/comparison",
        "lane/development/role/F",
        "lane/development",
        "role/F",
    ):
        assert g == groups[key]


@pytest.mark.parametrize(
    "ids,metric", [([0], "no_overlap"), ([2], "exact_id_set"), ([0, 2], "intersection")]
)
def test_tier_agreement_does_not_imply_same_evidence(ids, metric):
    scene = _scene()
    scene[1]["carrier_tier"] = "nvocc_forwarder"
    scene[2]["carrier_ids"] = ids
    groups = _report(_sample(scene, known=True))
    assert "before/pass" not in groups
    assert groups["lane/known_form"] == groups["stage2/pass"]
    g = groups["all"]
    assert g["fields"]["carrier_tier"]["events"]["matched"] == 1
    c = g["citations"]["carrier_tier"]["nvocc_forwarder"]["nvocc_forwarder"]
    assert c[metric] == 1 and c["shared_ids"] == int(2 in ids)


@pytest.mark.parametrize("basis", ["fragment", "extra", "compound", None])
def test_cell_inventory_and_omissions_are_independent(basis):
    scene = _scene()
    obs = scene[2]
    obs["regions"][0].update(
        static_chrome_kind=None, caption_placement=None, basis=basis, line_ids=[]
    )
    obs["missing"] = [
        dict(box_1000=[0, 0, 1000, 150], line_ids=[0]),
        dict(box_1000=[0, 200, 1000, 320], line_ids=[]),
    ]
    g = _report(_sample(scene))["all"]
    c = g["counts"]
    assert c["omitted_boxes"] == 2 and c["omitted_boxes_with_citations"] == 1
    assert c["missing_reported"] == 1
    assert c["pages_with_cell_problems"] == int(basis is not None)
    if basis is not None:
        assert c["pages_with/" + basis] == 1
    assert g["fields"]["cell_joint"]["events"]["second_unknown"] == 1
    assert g["classes"]["static_chrome_kind"]["brand_chrome"] == {"unknown": 1}


def test_unknown_missing_not_negative_and_unknown_controls_not_matching():
    scene = _scene()
    scene[2].update(missing=None, carrier_tier=None, carrier_basis=None, carrier_ids=[])
    g = _report(_sample(scene))["all"]
    assert g["counts"]["missing_unknown"] == 1 and "no_omission_reported" not in g["counts"]
    assert g["fields"]["carrier_tier"]["events"]["both_unknown"] == 1
    assert g["citations"]["carrier_tier"]["unknown"]["unknown"]["both_empty"] == 1


def test_cell_joint_unknown_retains_known_contradiction():
    scene = _scene()
    scene[1]["regions"][0].update(static_chrome_kind=None, caption_placement="top_left")
    scene[1]["regions"][2].update(static_chrome_kind="brand_chrome", caption_placement=None)
    g = _report(_sample(scene))["all"]
    f = g["fields"]["cell_joint"]
    assert f["events"]["first_unknown"] == f["unknown_with_dispute"] == 2
    assert f["micro"]["weight"] == 1 and f["events"]["disputed"] == 0
    assert f["opportunities"] == sum(f["events"].values()) == 3
    assert g["counts"]["negative_joint/first_unknown"] == 1
    assert g["fields"]["static_chrome_kind"]["events"]["disputed"] == 1
    assert g["fields"]["caption_placement"]["events"]["disputed"] == 1


def test_verified_columns_are_only_compared_when_present():
    g = _report(_sample())["all"]
    assert g["tables"]["cargo"]["same_anchor_and_ordered_groups"] == 1
    assert g["tables"]["cargo"]["second_over_capacity"] == 1
    assert g["counts"]["no_omission_reported"] == 1
    assert g["fields"]["cargo_header"]["events"]["matched"] == 1
    assert g["fields"]["container_header"]["events"]["both_unknown"] == 1
    assert g["fields"]["freight_header"]["events"]["first_unknown"] == 1
    assert g["fields"]["has_freight_table"]["events"]["matched"] == 1


@pytest.mark.parametrize(
    "delta,counter,event",
    [
        (
            dict(present=False, headings=False, groups=[], region_id=None),
            "second_absent",
            "disputed",
        ),
        (dict(headings=False, groups=[]), "second_body_only", "disputed"),
        (dict(groups=None), "second_grouping_unknown", "second_unknown"),
        (dict(region_id=None), "second_unanchored", "second_unknown"),
        (dict(groups=[[3, 11]]), "second_single_column", "disputed"),
    ],
)
def test_header_claim_vs_indeterminate(delta, counter, event):
    scene = _scene()
    scene[2]["tables"]["cargo"].update(delta)
    g = _report(_sample(scene))["all"]
    assert g["tables"]["cargo"][counter] == 1
    assert g["fields"]["cargo_header"]["events"][event] == 1


@pytest.mark.parametrize("change", ["duplicate", "empty", "open", "anchor", "stack"])
def test_ambiguous_prior_and_changed_header_identity(change):
    scene = _scene()
    a, b, _ = scene[1]["regions"]
    if change == "duplicate":
        a["semantic_role"] = "cargo_header"
    if change == "empty":
        b["table_column_headers"] = []
    if change == "open":
        b["table_columns_resolved"] = False
    if change == "anchor":
        a.update(semantic_role="cargo_header", table_column_headers=b["table_column_headers"])
        b["semantic_role"] = "cargo_canvas"
    if change == "stack":
        b["table_column_headers"][0].reverse()
    g = _report(_sample(scene))["all"]
    c = g["tables"]["cargo"]
    if change in {"anchor", "stack"}:
        assert c["same_id_set"] == c["same_column_count"] == 1
        assert c["same_anchor_and_ordered_groups"] == 0
        assert g["fields"]["cargo_header"]["events"]["disputed"] == 1
    else:
        assert g["fields"]["cargo_header"]["events"]["first_unknown"] == 1


@pytest.mark.parametrize("status", ["unconfirmed", "invalid", "not_requested", "first_failed"])
def test_failed_and_unrequested_channels(status):
    m, p, r, a = _sample(status=status)
    if status in {"not_requested", "first_failed"}:
        r["attribute_call_id"] = None
        a = None
    if status == "first_failed":
        m["semantic"] = None
        p.update(regions=None, reader_errors=["invalid"])
        r["source_decision"] = "bill_reader_failed"
    g = _report((m, p, r, a))["all"]
    f = g["fields"]["cell_joint"]
    assert f["micro"]["agreement"] is None
    if a:
        assert f["events"]["unanswered"] == 3
        assert g["classes"]["form_style"]["semi_ruled_horiz"] == {"unanswered": 1}
        assert g["counts"]["api_failure" if status == "unconfirmed" else "invalid_answer"] == 1
    else:
        assert g["counts"][status] == 1 and f["opportunities"] == 0


@pytest.mark.parametrize(
    "what",
    [
        "duplicate",
        "membership",
        "detached",
        "call",
        "unsafe",
        "raster",
        "diagnostics",
        "cell",
        "not_allowed",
        "repair",
        "approval",
        "missing",
        "unknown_output",
    ],
)
def test_detached_or_unapproved(what):
    m, p, r, a = _sample(repair=True)
    stats = {}
    if what == "duplicate":
        aa.update(stats, m, p, r, a)
    if what == "membership":
        a["binding"]["membership"] = "bad"
    if what == "detached":
        a["binding"]["proposal_sha256"] = "bad"
    if what == "call":
        r["attribute_call_id"] = 7
    if what == "unsafe":
        a["binding"]["task"] = "cell_review"
    if what == "raster":
        r["raster_sha256"] = "bad"
    if what == "diagnostics":
        a["diagnostics"].clear()
    if what == "cell":
        a["decisions"]["regions"].reverse()
    if what == "not_allowed":
        p["stratum"] = "exposed"
    if what == "repair":
        a["previous_attempt"]["errors"] = []
    if what == "approval":
        a["training_approved"] = True
    if what == "missing":
        a = None
    if what == "unknown_output":
        a["decisions"]["regions"][0]["basis"] = "private"
    with pytest.raises(ValueError) as err:
        aa.update(stats, m, p, r, a)
    assert "private" not in str(err.value)


def test_third_answer_is_one_corroboration_opportunity():
    m, p, row, r = _sample(repair=True)
    prior = dict(r, decisions=None, errors=["cell_citations"], diagnostics={})
    r.update(
        call_id=13,
        previous_attempt=prior,
        binding=dict(
            r["binding"],
            attempt=3,
            request_sha256="4" * 64,
            clarification=aa.attribute_chain.VERSION,
            previous_sha256=attribute_review.sha(encode(prior)),
        ),
    )
    row["attribute_call_id"] = 13
    all_stats = _report((m, p, row, r))["all"]["counts"]
    assert (
        all_stats["reviewed"]
        == all_stats["repaired"]
        == all_stats["clarified"]
        == all_stats["usable"]
        == 1
    )
    prior["previous_attempt"]["errors"].append("cell_basis")
    with pytest.raises(ValueError, match="history"):
        aa.update({}, m, p, row, r)
