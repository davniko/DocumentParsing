"""An inadmissible answer can reveal local problems, but never authorizes labels."""

import json
from copy import deepcopy

import pytest
from test_r38_resolution import case as case
from test_r38_resolution import seal

from scripts.r38_refine import adjudicate, rejected_cells, resolution
from scripts.r38_supervision.store import PARENT, encode, sha


@pytest.fixture
def setup(request, monkeypatch):
    page, p, q, proofs = request.getfixturevalue("case")
    for r in p["regions"]:
        r["table_column_headers"] = []
    seal(p)
    q["regions"][3]["instance"] = "distinct"

    def record(data, attempt, previous):
        result = adjudicate.validate(page, p, data["content"], verified_spans=proofs)
        assert bool(result["errors"]) == (attempt < 3)
        return dict(
            **result,
            binding=dict(
                task="cell_review",
                attempt=attempt,
                selection=PARENT,
                sha256="doc",
                page_index=3,
                proposal_sha256=p["proposal_sha256"],
                raster=page["raster_sha256"],
                through=10,
                plan_sha256="plan",
                previous_sha256=sha(encode(previous)),
            ),
            call_id=attempt * 4,
            status="answered",
            previous_attempt=previous,
            training_approved=False,
            response_sha256=sha(encode(data)),
        )

    def authority(k, b, previous):
        assert k == ("doc", 3) and b["previous_sha256"] == sha(encode(previous))
        return dict(role="F", annotation_lane="development")

    monkeypatch.setattr(rejected_cells.cell_clarification, "verify_prior", authority)

    def inputs(a, b=None, final=None):
        rejected = {}
        prev = None
        for n, r in enumerate((a, b if b is not None else q), 1):
            old = deepcopy(r)
            old["cargo"][0]["refs"].append(598)
            data = {"content": json.dumps(old)}
            prev = record(data, n, prev)
            rejected[prev["call_id"]] = data
        review = record({"content": json.dumps(final if final is not None else q)}, 3, prev)
        m = dict(
            sha256="doc",
            page_index=3,
            proposal_sha256=p["proposal_sha256"],
            semantic=resolution.analyze(page, p, review, proofs),
        )
        return p, m, page, review, rejected

    return deepcopy(q), inputs


def test_identical_structural_claims_create_no_grant_or_blocker(setup):
    a, inputs = setup
    args = inputs(a)
    before = deepcopy(args)
    out = rejected_cells.analyze(*args)
    assert args == before and not out["training_approved"]
    assert out == rejected_cells.analyze(*args)
    assert out["blocked_regions"] == out["blocked_tracks"] == out["disputed_spans"] == []
    assert out["withheld_fields"] == {} and not out["withhold_page_role"]
    assert all(
        term not in encode(out)
        for term in [b"Private", b"Clear cell", b"Signed", b"content", b"evidence"]
    )
    assert rejected_cells.analyze(*args[:3], None, None) is None
    assert rejected_cells.analyze(*args[:3], args[3]["previous_attempt"], None) is None


@pytest.mark.parametrize("event", ["compound", "artifact", "fragment", "unresolved"])
def test_scoped_instance_objection_and_linked_primary(setup, event):
    a, inputs = setup
    target = a["regions"][3]
    target.update(instance=event, peer="R03" if event == "fragment" else None)
    out = rejected_cells.analyze(*inputs(a))
    if event == "unresolved":
        assert out["blocked_regions"] == []
        assert out["withheld_fields"] == {"R04": ["region_kind", "semantic_role"]}
    else:
        assert out["blocked_regions"] == (["R03", "R04"] if event == "fragment" else ["R04"])
    assert not out["blocked_tracks"]


def test_peer_conflict_does_not_destroy_geometry(setup):
    a, inputs = setup
    a["regions"][3]["instance"] = "repeat"
    o = rejected_cells.analyze(*inputs(a))
    assert o["withheld_fields"] == {"R03": ["semantic_role"], "R04": ["semantic_role"]}
    assert not o["blocked_regions"]


def test_role_and_orientation_only_then_table_links(setup):
    a, inputs = setup
    a["regions"][1].update(semantic_role="container_schedule_band", orientation="rotated_ccw_90")
    a["regions"][4].update(region_kind="ref_box")
    o = rejected_cells.analyze(*inputs(a))
    assert o["withheld_fields"] == {
        "R02": ["caption_h_norm", "orientation", "semantic_role"],
        "R05": ["region_kind"],
    }
    assert o["blocked_tracks"] == ["cargo", "container"] and not o["blocked_regions"]


def test_assignment_masks_both_ends_and_dependent_track(setup):
    a, inputs = setup
    a["regions"][1]["entry"] = []
    a["regions"][4]["entry"].append(3)
    o = rejected_cells.analyze(*inputs(a))
    assert o["blocked_regions"] == ["R02", "R05"] and o["blocked_tracks"] == ["cargo"]
    assert o["disputed_spans"] == [
        dict(
            native_idx=3,
            start=0,
            end=5,
            call_id=4,
            first_id="R02",
            prior_id="R05",
            current_id="R02",
            reason="placement",
        )
    ]


def test_unicode_overlap_masks_only_unproven_part_of_mixed_line(setup):
    a, inputs = setup
    a["splits"][0]["pieces"][1]["kind"] = "fixed"
    o = rejected_cells.analyze(*inputs(a))
    assert not o["blocked_regions"] and not o["blocked_tracks"]
    assert o["disputed_spans"] == [
        dict(
            native_idx=2,
            start=10,
            end=11,
            call_id=4,
            first_id="R02",
            prior_id="R02",
            current_id="R02",
            reason="stationery",
        )
    ]
    assert o["withheld_fields"] == {
        "R02": [
            "caption_h_norm",
            "caption_placement",
            "n_static_lines_bucket",
            "static_chrome_kind",
        ]
    }


@pytest.mark.parametrize("error", ["duplicate", "missing", "bad_id", "repeat_id", "invalid_split"])
def test_no_guessing_from_invalid_parts_even_if_some_evidence_is_usable(setup, error):
    a, inputs = setup
    a["regions"][4]["semantic_role"] = "consignee"
    a["regions"][1]["fixed"].append(3)
    if error != "duplicate":
        a["regions"][1]["entry"] = []
        if error == "missing":
            a["regions"][1]["fixed"] = []
        if error == "bad_id":
            a["regions"][1]["id"] = "2"
        if error == "repeat_id":
            a["regions"].append(deepcopy(a["regions"][1]))
        if error == "invalid_split":
            a["regions"][1]["fixed"] = []
            a["splits"][0]["pieces"][1].update(kind="fixed", text="unseen")
    out = rejected_cells.analyze(*inputs(a))
    assert not out["disputed_spans"]
    assert out["withheld_fields"] == {"R05": ["semantic_role"]}


def test_wrong_function_is_not_a_local_cell(setup):
    a, inputs = setup
    a["page_role"] = "other"
    o = rejected_cells.analyze(*inputs(a))
    assert o["page_role_conflict"] and o["withhold_page_role"] and not o["blocked_regions"]


@pytest.mark.parametrize(
    "error", ["missing", "foreign", "payload", "comparison", "proposal", "raster", "scope", "late"]
)
def test_detached_inputs_are_refused(setup, error):
    a, inputs = setup
    p, m, page, new, old = inputs(a)
    if error == "missing":
        old.pop(4)
    if error == "foreign":
        old[1000] = old[4]
    if error == "payload":
        old[4]["content"] += " "
    if error == "comparison":
        m["semantic"]["spans"] = m["semantic"]["spans"][:-1]
    if error == "proposal":
        m["proposal_sha256"] = "unrelated"
    if error == "raster":
        new["binding"]["raster"] = "unrelated"
    if error == "scope":
        new["training_approved"] = True
    if error == "late":
        new["call_id"] = 9
    with pytest.raises(ValueError):
        rejected_cells.analyze(p, m, page, new, old)


def test_prior_change_to_secondary_does_not_invalidate_unanimous_primary(setup):
    a, inputs = setup
    a["regions"][4].update(semantic_role="signature", instance="distinct", peer="R03")
    out = rejected_cells.analyze(*inputs(a))
    assert out["withheld_fields"] == {"R05": ["semantic_role"]} and not out["blocked_regions"]


def test_retained_compound_already_scoped_but_prior_artifact_cannot_disappear(setup):
    a, inputs = setup
    a["regions"][4].update(semantic_role=None, instance="compound")
    b = deepcopy(a)
    out = rejected_cells.analyze(*inputs(a, b, final=b))
    assert not out["blocked_regions"] and not out["withheld_fields"]
    a["regions"][4]["instance"] = "artifact"
    assert rejected_cells.analyze(*inputs(a, b, final=b))["blocked_regions"] == ["R05"]


def test_orientation_conflict_does_not_withhold_ink_count_or_static_type(setup):
    a, inputs = setup
    a["regions"][0]["orientation"] = "rotated_ccw_90"
    x = rejected_cells.analyze(*inputs(a))
    assert x["withheld_fields"] == {"R01": ["caption_h_norm", "orientation"]}


def test_already_visible_ownership_dispute_is_not_counted_twice(setup):
    a, inputs = setup
    a["regions"][0].update(counter=[], fixed=[0])
    x = rejected_cells.analyze(*inputs(a))
    assert not x["disputed_spans"]


def test_duplicate_placement_claim_has_no_evidentiary_weight(setup):
    a, inputs = setup
    a["regions"][2]["fixed"] = [6]
    x = rejected_cells.analyze(*inputs(a))
    assert not x["disputed_spans"] and not x["blocked_regions"]


def test_scope_conflict_and_rider_subtype_are_separate(setup):
    a, inputs = setup
    p, m, page, review, old = inputs(a)
    lines, outputs = rejected_cells._history(p, m, page, review, old)
    p["page_role"] = "continuation_rider"
    m["semantic"]["page_role"]["second"] = "continuation_rider"
    for _, q in outputs:
        q["page_role"] = "hybrid_rider"
    x = rejected_cells._inspect(p, m, lines, outputs)
    assert x["withhold_page_role"] and not x["page_role_conflict"]


def test_primary_inversion_preserves_peer_link(setup):
    a, inputs = setup
    a["regions"][2].update(instance="distinct", peer="R04")
    a["regions"][3].update(instance="primary", peer=None)
    x = rejected_cells.analyze(*inputs(a))
    assert not x["withheld_fields"]


def test_rejected_input_may_not_be_ignored(setup):
    a, inputs = setup
    p, m, page, review, old = inputs(a)
    with pytest.raises(ValueError):
        rejected_cells.analyze(p, m, page, review["previous_attempt"], old)


@pytest.fixture
def repair(request):
    page, p, q, proofs = request.getfixturevalue("case")
    for r in p["regions"]:
        r["table_column_headers"] = []
    seal(p)
    q["regions"][3]["instance"] = "distinct"

    def record(data, previous=None):
        n = 2 if previous else 1
        check = adjudicate.validate(page, p, data["content"], verified_spans=proofs)
        return dict(
            **check,
            binding=dict(
                selection=PARENT,
                task="cell_review",
                attempt=n,
                sha256="doc",
                page_index=3,
                raster=page["raster_sha256"],
                proposal_sha256=p["proposal_sha256"],
                request_sha256=sha(encode(n)),
            ),
            previous_attempt=previous,
            training_approved=False,
            status="answered",
            call_id=4 * n,
            cost_or_reservation_nano=n,
            response_sha256=sha(encode(data)),
        )

    def inputs(a, final=None, *, abstain=False, malformed=None):
        old = deepcopy(a)
        old["cargo"][0]["refs"].append(598)
        raw = json.dumps(old)
        data = dict(content=malformed(raw) if malformed else raw)
        previous = record(data)
        assert previous["errors"]
        newest = deepcopy(q if final is None else final)
        if abstain:
            newest["regions"][4].update(entry=[], unresolved=[6])
            newest["unresolved_cargo"] = [6]
        payload = dict(content=json.dumps(newest))
        review = record(payload, previous)
        rec = None
        effective, receipt = review, None
        if abstain:
            rec = (8, review["binding"], "answered", 2, payload)
            effective, receipt = rejected_cells.abstention.reconcile(page, p, proofs, review, rec)
            assert receipt
        assert effective["decisions"]
        m = dict(
            sha256="doc",
            page_index=3,
            proposal_sha256=p["proposal_sha256"],
            semantic=resolution.analyze(page, p, effective, proofs),
            comparison_derivation=receipt,
        )
        return (p, m, page, review, {4: data}), rec

    return deepcopy(q), inputs


@pytest.mark.parametrize("derived", [True, False])
def test_second_review_preserves_original_and_effective_provenance(repair, derived):
    a, inputs = repair
    a["regions"][2].update(instance="compound")
    args, rec = inputs(a, abstain=derived)
    before = deepcopy((args, rec))
    o = rejected_cells.analyze(*args, reconciliation=rec)
    assert (args, rec) == before
    assert o["plan_sha256"] is None and not o["training_approved"]
    assert o["original_review_sha256"] == sha(encode(args[3]))
    assert o["review_sha256"] == args[1]["semantic"]["refs"]["review_sha256"]
    assert (o["review_sha256"] != o["original_review_sha256"]) is derived
    assert o["blocked_regions"] == ["R03"]
    assert all(
        t not in encode(o) for t in (b"Private", b"Clear cell", b"Signed", b"content", b"evidence")
    )


@pytest.mark.parametrize(
    "fault",
    [
        "first_unanswered",
        "first_used",
        "first_valid",
        "first_unused",
        "first_hash",
        "first_task",
        "same_request",
        "missing_prior",
        "wrong_rejection",
        "detached_request",
        "latest_unanswered",
        "bad_ledger",
        "changed_derivation",
        "no_reconciliation",
        "unneeded_reconciliation",
        "wrong_units",
        "wrong_attempt",
        "changed_effective",
    ],
)
def test_detached_repair_refused(repair, fault):
    a, inputs = repair
    (p, m, page, r, old), rec = inputs(a, abstain=fault != "unneeded_reconciliation")
    first = r["previous_attempt"]
    if fault == "first_unanswered":
        first["status"] = "failed"
    if fault == "first_used":
        first["decisions"] = {}
    if fault == "first_valid":
        first["errors"] = []
    if fault == "first_unused":
        first["previous_attempt"] = {}
    if fault == "first_hash":
        first["response_sha256"] = "0" * 64
    if fault == "first_task":
        first["binding"]["task"] = "attribute_review"
    if fault == "same_request":
        first["binding"]["request_sha256"] = r["binding"]["request_sha256"]
    if fault == "missing_prior":
        old.clear()
    if fault == "wrong_rejection":
        first["errors"].append("different")
    if fault == "detached_request":
        first["binding"]["raster"] = "different"
    if fault == "latest_unanswered":
        r["status"] = "failed"
    if fault == "bad_ledger":
        rec[-1]["content"] += " "
    if fault == "changed_derivation":
        m["comparison_derivation"]["lines"] = [3]
    if fault == "no_reconciliation":
        rec = None
    if fault == "unneeded_reconciliation":
        rec = ()
    if fault == "wrong_units":
        first["binding"]["region_units"] = rejected_cells.recheck.UNITS
    if fault == "wrong_attempt":
        first["binding"]["attempt"] = 2
    if fault == "changed_effective":
        m["semantic"]["refs"]["review_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        rejected_cells.analyze(p, m, page, r, old, reconciliation=rec)


def test_second_unknown_is_not_a_positive_contradiction_but_role_and_orientation_are(repair):
    a, inputs = repair
    a["regions"][2].update(instance="unresolved", semantic_role=None)
    a["regions"][3].update(
        instance="unresolved", peer=None, orientation="rotated_ccw_90", semantic_role="consignee"
    )
    args, _ = inputs(a)
    out = rejected_cells.analyze(*args)
    assert out["withheld_fields"] == {"R04": ["caption_h_norm", "orientation", "semantic_role"]}
    assert not out["blocked_regions"]


def test_reclassified_primary_is_not_equivalent_to_reversal(repair):
    a, inputs = repair
    final = deepcopy(a)
    final["regions"][2].update(semantic_role="shipper", instance="distinct", peer="R05")
    final["regions"][3].update(instance="primary", peer=None)
    args, _ = inputs(a, final)
    out = rejected_cells.analyze(*args)
    assert out["withheld_fields"] == {"R04": ["semantic_role"]}
    assert out["objections"] == [dict(id="R04", reason="lost_primary", peer="R03", call_id=4)]


@pytest.mark.parametrize("damage", ["tab", "unknown", "duplicate_key", "broken", "bad_id", "empty"])
def test_invalid_content_never_grants_but_can_retain_a_unique_structural_objection(repair, damage):
    a, inputs = repair
    a["regions"][4]["semantic_role"] = "consignee"
    mutate = dict(
        tab=lambda s: s.replace("Clear cell", "Clear\tcell"),
        unknown=lambda s: s.replace("consignee", "invalid_label"),
        duplicate_key=lambda s: '{"page_role":"other",' + s[1:],
        broken=lambda s: s[:-1],
        bad_id=lambda s: s.replace("R05", "R0\t5"),
        empty=lambda s: "",
    )[damage]
    args, _ = inputs(a, malformed=mutate)
    x = rejected_cells.analyze(*args)
    if damage == "tab":
        assert x["withheld_fields"] == {"R05": ["semantic_role"]}
        assert x["attempts"][0]["diagnostic_parse"] == "prose_control_only"
    else:
        assert x["attempts"][0]["unattributable"]
        assert not x["withheld_fields"] and not x["objections"]
    assert not x["training_approved"] and not x["page_role_conflict"]


@pytest.mark.parametrize(
    "damage", ["none", "cross", "wrong", "reallocated", "multiple", "masked", "stationery"]
)
def test_detector_envelope_settles_only_placement(repair, monkeypatch, damage):
    a, inputs = repair
    a["regions"][1]["entry"] = []
    a["regions"][4]["fixed" if damage == "stationery" else "entry"].append(3)
    args, _ = inputs(a)
    p, m, _, _, _ = args
    m["allocation"] = dict(allocation_px={"R01": []} if damage == "reallocated" else {})
    hulls = {3: {"cross": [0, 15, 28, 21], "wrong": [0, 43, 51, 44]}.get(damage, [0, 20, 28, 31])}
    boxes = {r["id"]: r["box_norm_canonical"] for r in p["regions"]}
    if damage == "multiple":
        boxes["R01"] = [0, 0, 1, 0.28]
    if damage == "masked":
        for s in m["semantic"]["spans"]:
            if s["native_idx"] == 3:
                s["first"]["mask"] = "unresolved"
    monkeypatch.setattr(rejected_cells.extents, "_geometry", lambda page: (None, hulls, None))
    monkeypatch.setattr(rejected_cells.screen, "geometry", lambda p, alloc: (boxes, set()))
    if damage == "masked":
        q = deepcopy(a)
        q["cargo"][0]["refs"].append(598)
        x = rejected_cells._inspect(
            p,
            m,
            {i: line for i, line in enumerate(args[2]["ocr_lines"])},
            [(args[3]["previous_attempt"], q)],
            page=args[2],
            repair=True,
        )
    else:
        x = rejected_cells.analyze(*args)
    if damage in {"none", "stationery"}:
        assert not x["blocked_regions"] and x["resolutions"] == [
            dict(
                call_id=4, id="R02", prior_id="R05", reason="unique_detector_envelope", native_idx=3
            )
        ]
        assert bool(x["withheld_fields"]) == (damage == "stationery")
    else:
        assert x["blocked_regions"] == ["R02", "R05"] and not x["resolutions"]


def _grid(mode, fault, *, gate=None):
    # All references are local synthetic OCR IDs. No shipment text is needed.
    heading = "freight_charges" if mode == "freight" else "cargo_header"
    track = "freight" if mode == "freight" else "cargo"
    groupings = [[0], [1]]
    src = {
        "H": dict(
            semantic_role=heading,
            ownership_confidence_mask={"0": "proposed", "1": "proposed"},
            table_columns_resolved=True,
            table_column_headers=groupings,
        ),
        "F": dict(semantic_role="other_static_box", ownership_confidence_mask={"3": "proposed"}),
    }
    if mode != "freight":
        src["B"] = dict(semantic_role="cargo_canvas", ownership_confidence_mask={"2": "proposed"})
    boxes = {"H": [0, 0, 10, 2], "B": [0, 2, 10, 8], "F": [0, 8, 10, 10]}
    if mode == "freight":
        del boxes["B"]
    hulls = [[0, 0, 5, 1], [5, 0, 10, 1], [0, 2, 10, 7], [0, 9, 10, 10]]
    current = {
        r: dict(semantic_role=v["semantic_role"], instance="primary", peer=None)
        for r, v in src.items()
    }
    old = deepcopy(current)
    if mode == "body":
        old["B"]["instance"] = "compound"
    else:
        old["F"].update(instance="distinct", semantic_role=heading, peer="H")
    attrs = {
        r: dict(
            id=r,
            line_ids=[int(i) for i in v["ownership_confidence_mask"]],
            basis="fixed",
            static_chrome_kind="caption_only",
        )
        for r, v in src.items()
    }
    attrs["H"]["static_chrome_kind"] = track + "_col_hdrs"
    if "B" in src:
        attrs["B"].update(basis="entry_only", static_chrome_kind="none")
    t = dict(
        present=True,
        region_id="H",
        headings=True,
        groups=deepcopy(groupings),
        line_ids=[0, 1] if mode == "freight" else [0, 1, 2],
    )
    tables = {
        "cargo": dict(present=False, region_id=None),
        "freight": dict(present=False, region_id=None),
        track: t,
    }
    claims = {
        int(i): [dict(kind="fixed" if r != "B" else "entry", region_id=r)]
        for r, v in src.items()
        for i in v["ownership_confidence_mask"]
    }
    sem = dict(
        spans=[
            dict(native_idx=i, first=dict(x, mask="proposed"), second=deepcopy(x))
            for i, parts in claims.items()
            for x in parts
        ]
    )
    if fault == "order":
        t["groups"].reverse()
    if fault == "heading":
        t["headings"] = None
    if fault == "ambiguous":
        claims[1][0]["kind"] = "unresolved"
    if fault == "mask":
        sem["spans"][1]["first"]["mask"] = "unresolved"
    if fault == "owner":
        sem["spans"][1]["second"]["kind"] = "entry"
    if fault == "outside":
        hulls[2][3] = 9
    if fault == "intrusion":
        hulls.append([1, 1, 3, 7])
    if fault == "overlap":
        boxes["F"][1] = 7
    if fault == "split":
        boxes["B"][2] = 9
    if fault == "attributed":
        t["line_ids"].append(3)
    if fault == "body":
        attrs["B"]["basis"] = "compound"
    if fault == "no_link":
        old["F"]["peer"] = None
    if fault == "wrong_actor":
        current["F"]["semantic_role"] = heading
    if fault == "fragments":
        old["F"]["instance"] = "fragment"
    if fault == "invalid":
        old["H"]["instance"] = "unresolved"
    if fault == "mismatched_heading":
        attrs["H"]["static_chrome_kind"] = "caption_only"
    if fault == "mixed":
        claims[0].append(dict(kind="entry", region_id="F"))
    if fault == "on_band":
        hulls[3] = [0, 1, 10, 2]
    if fault == "empty":
        attrs["H"]["line_ids"] = []
    if fault == "second":
        current["F"].update(instance="distinct", peer="R")
    if fault in ("second", "peer_dispute"):
        src["R"] = dict(semantic_role="other_static_box", ownership_confidence_mask={})
        old["R"] = current["R"] = dict(
            semantic_role="other_static_box", instance="primary", peer=None
        )
        boxes["R"] = [12, 0, 14, 10]
        if fault == "peer_dispute":
            current["F"].update(instance="distinct", peer="H")
    att = dict(decisions=dict(regions=list(attrs.values()), tables=tables, missing=[]))

    if gate is not None:
        return src, old, claims, current, sem, boxes, hulls, att
    return list(rejected_cells._bands(src, old, claims, current, sem, boxes, hulls, att))


@pytest.mark.parametrize("mode", ["cargo", "body", "freight"])
@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "order",
        "heading",
        "ambiguous",
        "invalid",
        "mismatched_heading",
        "mixed",
        "mask",
        "owner",
        "empty",
        "attributed",
    ],
)
def test_corrected_table_unit_requires_independent_matching_heading(mode, fault):
    actual = _grid(mode, fault)
    if fault == "none" and mode == "body":
        assert actual == [dict(id="B", header="H", reason="continuous_grouped_body")]
    elif fault == "none":
        assert actual == [dict(id="F", header="H", reason="disjoint_secondary")]
    else:
        assert not actual


@pytest.mark.parametrize("fault", ["overlap", "outside", "intrusion", "split", "body"])
def test_compound_needs_intact_separate_band(fault):
    assert not _grid("body", fault)


@pytest.mark.parametrize(
    "fault", ["second", "peer_dispute", "no_link", "fragments", "wrong_actor", "overlap", "on_band"]
)
def test_reclassified_secondary_does_not_challenge_a_verified_primary_only_when_disjoint(fault):
    actual = _grid("cargo", fault)
    assert bool(actual) == (fault == "second")


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "unversioned",
        "existing_rubric",
        "missing",
        "invalid",
        "caller",
        "page",
        "membership",
        "unrelated_overlap",
    ],
)
def test_scoped_band_proof_needs_an_independent_bound_band_aware_review(monkeypatch, fault):
    src, old, claims, current, sem, boxes, hulls, att = _grid("body", "none", gate=True)
    sem.update(refs=dict(call_id=8))
    # No ownership reclassification. This exercises the band-only path.
    for s in sem["spans"]:
        s.update(start=0, end=1)
        for q in claims[s["native_idx"]]:
            q.update(start=0, end=1)
    lines = {i: dict(text="x") for i in claims}
    p = dict(proposal_sha256="hash", deskew_wh=[1, 1])
    row = dict(binding={})
    m = dict(semantic=sem, sha256="doc", page_index=3, allocation=dict(allocation_px={}))
    page = dict(raster_sha256="frame")
    att.update(
        binding=dict(
            region_units=rejected_cells.recheck.UNITS,
            task="attribute_review",
            selection=PARENT,
            membership=rejected_cells.scope.MEMBERSHIP,
            proposal_sha256="hash",
            sha256="doc",
            page_index=3,
            raster="frame",
        ),
        errors=[],
        status="answered",
        training_approved=False,
        call_id=9,
    )
    issues = set()
    if fault == "missing":
        att["decisions"]["missing"] = [dict()]
    if fault == "invalid":
        att["errors"] = ["error"]
    if fault == "caller":
        att["call_id"] = 8
    if fault == "page":
        att["binding"]["page_index"] = 2
    if fault == "membership":
        att["binding"]["membership"] = "wrong"
    if fault == "unversioned":
        del att["binding"]["region_units"]
    if fault == "existing_rubric":
        row["binding"]["region_units"] = rejected_cells.recheck.UNITS
    if fault == "unrelated_overlap":
        issues.add("substantial_overlap_pairs")
    monkeypatch.setattr(rejected_cells.screen, "geometry", lambda p, alloc: (boxes, issues))
    monkeypatch.setattr(rejected_cells.extents, "_geometry", lambda page: (None, hulls, None))
    args = p, m, page, src, old, current, claims, lines, row, att
    if fault in {"invalid", "caller", "page", "membership"}:
        with pytest.raises(ValueError, match="Detached band"):
            list(rejected_cells._corrections(*args))
    else:
        results = list(rejected_cells._corrections(*args))
        if fault in {"none", "unrelated_overlap"}:
            assert results == [
                dict(
                    id="B",
                    header="H",
                    reason="continuous_grouped_body",
                    attribute_sha256=sha(encode(att)),
                )
            ]
        else:
            assert not results
