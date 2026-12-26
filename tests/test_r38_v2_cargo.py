"""Private-data-free adversarial tests of the cargo role-only projection."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_r38_cargo_components import _payload
from test_r38_cargo_components import packet as packet
from test_r38_local_isolation import _scene

from scripts.r38_refine import geometry_checks, masks
from scripts.r38_supervision.store import address, encode, sha
from scripts.r38_v2 import cargo


@pytest.fixture(scope="module")
def original():
    # The first detection exceeds its top edge over empty space. The
    # whole-cell enclosing rectangle then hits the upper-left route box.
    return _scene(
        [[50, 200, 950, 300], [50, 300, 950, 600], [50, 100, 300, 200]],
        [[420, 197, 570, 230], [160, 325, 360, 360], [90, 115, 200, 145]],
    )


def test_whole_envelope_invents_overlap(original):
    p, m, o, native = original
    base = geometry_checks.Baseline(native, p)
    before = encode(original)
    assert cargo._physical(p, m, o, native, base, {"body": "R02"}, {"R01", "R02"}, {"R03"}) == (
        "cargo_separate_native",
        {"hull_peers": ["R03"]},
    )
    assert before == encode(original)
    # No actual veto to explain if the peer is retained.
    assert cargo._physical(p, m, o, native, base, {"body": "R02"}, {"R01", "R02"}, set()) is None


@pytest.mark.parametrize(
    "change",
    [
        "other_line",
        "other_polygon",
        "from_below",
        "center",
        "frame",
        "header_body",
        "envelope_overlap",
        "negative",
        "collapsed",
        "reverse",
    ],
)
def test_foreign_or_conflicting_evidence_remains_masked(original, change):
    p, _, _, native = original
    base = geometry_checks.Baseline(native, p)
    pair = {"R02", "R01"}
    frames = np.stack([base.rects, base.rects])
    # The body tail alone may overhang its heading. Neither the center
    # nor the detector envelope touches the other owner's evidence.
    base.boxes[1, 1] = 299
    assert cargo._separate(base, pair, frames)
    if change == "other_line":
        base.boxes[0, 0] = 290
    elif change == "other_polygon":
        base.poly[0, 0] = 290
    elif change == "from_below":
        base.boxes[2, 3] = 210
    elif change == "center":
        base.centers[1, 1] = 300
    elif change == "frame":
        frames[0, 2, 3] = 201
    elif change == "header_body":
        frames[-1, 0, 3] = 301
    elif change == "envelope_overlap":
        base.boxes[1, 0:2] = (200, 229)
        base.boxes[1, 2] = 430
    elif change == "negative":
        frames[0, 0, 0] = -1
    elif change == "collapsed":
        frames[0, 1, 1] = frames[0, 1, 3]
    elif change == "reverse":
        frames[-1, 2, 1:4:2] = [650, 750]
    else:
        raise AssertionError(change)
    assert not cargo._separate(base, pair, frames)


def _paths(original):
    p, m, _, native = deepcopy(original)
    base = geometry_checks.Baseline(native, p)
    rects = base.rects.copy()
    rects[2] = [50, 600, 950, 800]
    base.boxes[2] = base.poly[2] = [90, 620, 180, 660]
    base.centers[2] = [135, 640, 135, 640]
    base.regions[2]["semantic_role"] = "freight_charges"
    for j, side, peak in [(1, "bottom", 599.5), (2, "top", 600)]:
        base.regions[j]["edge_details"][side] = dict(
            status="observed",
            measured_px=peak,
            canonical_px=600,
            span_px=[55, 945],
            corroborated_pt=0.5,
            vector_matches=[
                dict(
                    object_id=[1],
                    width_pt=0.5,
                    clipped=False,
                    dashed=False,
                    offset_px=599.75 - peak,
                )
            ],
        )
        m["rules"]["regions"][j]["edges"][side]["paths"] = [
            dict(width_pt=0.5, center_px=c, witnesses=[dict(span_px=[50, 950], object_id=[n])])
            for n, c in [(1, 599.75), (2, 605)]
        ]
    return (
        base,
        m,
        rects,
        {"R03"},
        "R02",
        dict(side="bottom", original_px=600, without_blocked_px=599.5),
    )


def test_second_pdf_declaration_preserves_center_assignment_only(original):
    args = _paths(original)
    before = args[2].copy()
    replay, e = cargo._shared(*args)
    assert e == dict(peer="R03", path_center_px=599.75, compared_px=[599.75, 605], shift_px=0.5)
    assert replay[1, 3] == 599.5 and np.array_equal(args[2], before)


@pytest.mark.parametrize(
    "change",
    [
        "no_peer",
        "different",
        "same_position_other_object",
        "dash",
        "span",
        "second",
        "shift",
        "new_spill",
        "displaced",
    ],
)
def test_shared_wall_requires_same_path_and_stable_membership(original, change):
    args = _paths(original)
    base, m, _, held, _, adjustment = args
    upper = base.regions[2]["edge_details"]["top"]
    paths = m["rules"]["regions"][2]["edges"]["top"]["paths"]
    if change == "no_peer":
        held.clear()
    elif change == "different":
        paths[0]["center_px"] = 599.875
    elif change == "same_position_other_object":
        upper["vector_matches"][0]["object_id"] = [7]
        paths[0]["witnesses"][0]["object_id"] = [7]
    elif change == "dash":
        upper["vector_matches"][0]["dashed"] = True
    elif change == "span":
        upper["span_px"] = [58, 940]
    elif change == "second":
        paths[1]["center_px"] = 641
    elif change == "shift":
        adjustment["without_blocked_px"] = 598
    elif change == "new_spill":
        base.boxes[1, 3] = 600
    elif change == "displaced":
        adjustment["side"] = "top"
    else:
        raise AssertionError(change)
    assert cargo._shared(*args) is None


def _objection():
    old = dict(status="answered", call_id=1, response_sha256="hash", previous_attempt=None)
    latest = dict(previous_attempt=old)
    attempt = dict(call_id=1, response_sha256="hash")
    history = dict(
        attempts=[attempt],
        training_approved=False,
        review_sha256=sha(encode(latest)),
        proposal_sha256="prop",
        blocked_regions=[],
        blocked_tracks=[],
    )
    return latest, history


def test_history_is_local_but_cannot_be_dropped_or_substituted():
    latest, hist = _objection()
    hist.update(
        page_role_conflict=False,
        withhold_page_role=False,
        disputed_spans=[],
        withheld_fields={"R03": ["region_kind"]},
        objections=[{"id": "R03"}],
    )
    o = dict(attribute_history=None, cell_history=hist, proposal_sha256="prop")
    args = o, latest, dict(previous_attempt=None), {"R01", "R02"}
    assert cargo._history(*args)
    hist["objections"][0]["id"] = "R01"
    assert not cargo._history(*args)
    hist["attempts"][0]["call_id"] = 9
    with pytest.raises(ValueError, match="Detached cargo review"):
        cargo._history(*args)
    del o["cell_history"]
    assert not cargo._history(*args)


def test_rejected_attribute_attempt_carries_negative_evidence_only():
    latest, hist = _objection()
    item = hist["attempts"][0]
    item.update(
        blocked_regions=[],
        blocked_tracks=[],
        invalid_cell_citations=[],
        verified_bands=[],
        invalid_missing=False,
        missing_reports=0,
    )
    args = (
        dict(proposal_sha256="prop", attribute_history=hist),
        dict(previous_attempt=None),
        latest,
        {"R01", "R02"},
    )
    assert cargo._history(*args)
    item["invalid_cell_citations"].append("R02")
    assert not cargo._history(*args)
    item["invalid_cell_citations"].clear()
    item["missing_reports"] = 1
    assert not cargo._history(*args)


@pytest.fixture
def page(packet, monkeypatch):
    # Reuse the V1 reviewed fixture and isolate the categorical projection.
    # The real physical replay is tested independently above.
    p, m, o, row, native, proof, lost, review, s = packet
    key = address(row)
    data = _payload()
    for slot in data["regions"][:2]:
        slot.update(masks.token(dict.fromkeys(masks.REGION), masks.REGION))
    row.update(role="F", logical_index=0, use="bill", transfer_approved=False, split="train")
    ids = data["region_order"]
    common = dict(sha256=key[0], page_index=key[1], proposal_sha256=p["proposal_sha256"])
    ml = dict(
        **common,
        targets=data,
        training_approved=False,
        field_supervision_approved=True,
        transfer_approved=False,
        view="conditional_fields",
        annotation_lane=row["annotation_lane"],
        split="train",
        bounds={},
        drawn={},
        border_present={k: dict.fromkeys(masks.SIDES) for k in ids},
    )
    cell = s.checks[key]
    cell["previous_attempt"] = review["previous_attempt"] = None
    proof.update(
        masked_role=True,
        erased_tracks=sorted(masks.TABLES),
        erased=sorted(lost),
        target_sha256=sha(encode(data)),
    )
    m.update(comparison_derivation=None, typography={"lines": []}, variation={"evidence": []})
    for item in m["semantic"]["spans"]:
        item.update(placement_status="matched_proposal", ownership_status="matched_proposal")
    o["attribute_history"] = None
    stub = SimpleNamespace(
        index={rid: i for i, rid in enumerate(ids)}, own=[[0, 1, 2], [3], [4], [5]]
    )
    monkeypatch.setattr(geometry_checks, "Baseline", lambda *_: stub)
    monkeypatch.setattr(
        cargo, "_physical", lambda *_: ("cargo_separate_native", {"hull_peers": ["R04"]})
    )
    return SimpleNamespace(
        key=key,
        manifest=row,
        index=dict(scope="local"),
        local_index=dict(scope="local"),
        proposal=p,
        measurement=m,
        cell=cell,
        attribute=review,
        observation=o,
        native=native,
        local_trace=dict(**common, proof=proof),
        local=dict(targets=data),
        ml=ml,
    )


def test_exact_type_only_claims_without_erasure_mutation(page):
    before = deepcopy(page)
    claims = cargo.claims(page)
    assert page == before and len(claims) == 4
    assert {(c.path, c.value) for c in claims} == {
        (("region", rid, field), role)
        for rid, role in [("R01", "cargo_header"), ("R02", "cargo_canvas")]
        for field in ("region_kind", "semantic_role")
    }
    assert all(c.rule == "cargo_separate_native" and c.witness["entry_ids"] == [3] for c in claims)


@pytest.mark.parametrize(
    "issue",
    [
        "held",
        "role",
        "scope",
        "reserved",
        "approval",
        "compound",
        "column",
        "unsafe",
        "bad_review",
        "extra",
        "presence",
        "unmasked",
        "blocked",
    ],
)
def test_no_overwrites_or_approval_expansion(page, issue):
    proof = page.local_trace["proof"]
    if issue == "held":
        page.ml = None
    elif issue == "role":
        page.manifest["role"] = "R"
    elif issue == "scope":
        page.local_index["scope"] = "whole"
    elif issue == "reserved":
        page.manifest["split"] = page.ml["split"] = "val"
    elif issue == "approval":
        page.ml["training_approved"] = True
    elif issue == "compound":
        proof["cells"]["reasons"]["R02"].append("compound")
    elif issue == "column":
        page.ml["targets"]["tables"]["cargo"][0]["mask"]["used"] = True
    elif issue == "unsafe":
        page.measurement["typography"]["lines"].append(
            dict(native_idx=3, pdf_status="text_disagrees")
        )
    elif issue == "bad_review":
        page.attribute["errors"] = ["cell_citations"]
    elif issue == "extra":
        page.ml["drawn"]["R01"] = {}
    elif issue == "presence":
        page.ml["border_present"]["R02"]["top"] = False
    elif issue == "unmasked":
        page.ml["targets"]["regions"][0]["values"]["semantic_role"] = "cargo_header"
    elif issue == "blocked":
        proof["tables"]["tracks"]["cargo"]["blocked"] = True
    else:
        raise AssertionError(issue)
    assert cargo.claims(page) == ()
