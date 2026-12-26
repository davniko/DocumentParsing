"""Private queue order and upper bounds. Only synthetic physical evidence."""

from copy import deepcopy

import pytest

pytest.importorskip("cv2")
from test_r38_attribute_chrome import _case

from scripts.r38_refine import attribute_opportunity as opp
from scripts.r38_supervision.store import address, encode, sha

KIND, PLACE = opp.local_targets.PRINT


def _inputs(**kwargs):
    p, m, o, agreement, page = _case(**kwargs)
    o["alternate"] = None
    data = dict(region_order=["R01"], regions=[dict(mask={KIND: False, PLACE: False})])
    proof = dict(erased=[], alternate_sha256=None)
    return (p, m, o, data, proof, page), agreement


@pytest.mark.parametrize("lane", ["development", "known_form"])
@pytest.mark.parametrize("fine", [False, True])
@pytest.mark.parametrize("separate", [False, True])
def test_perfect_agreement_reaches_both_bounds_without_mutating_sources(lane, fine, separate):
    args, decision = _inputs(lane=lane, fine=fine, separate=separate)
    saved = deepcopy(args)
    p, m, o, data, _, page = args
    actual = opp.ch.analyze(p, m, o, decision, page)["R01"]
    expected = frozenset(("R01", field) for field in (KIND, PLACE) if actual[field])
    assert len(expected) == 2 and opp.possibilities(*args) == expected
    assert args == saved
    data["regions"][0]["mask"][KIND] = True
    assert opp.possibilities(*args) == {("R01", PLACE)}
    data["regions"][0]["mask"][PLACE] = True
    assert not opp.possibilities(*args)
    data["regions"][0]["mask"][KIND] = False
    assert opp.possibilities(*args) == {("R01", KIND)}


def _alternate(p, o, proof, joint):
    alt = dict(
        proposal_sha256=p["proposal_sha256"],
        changes=[dict(region_id="R01")],
        invalidations=dict(regions={"R01": [KIND, PLACE]}),
    )
    if joint:
        alt["mechanism"] = "joint_drawn_wall"
        proof["wall"] = dict(resolved=True, alternate=alt)
    else:
        o["alternate"] = alt
        proof["wall"] = dict(resolved=False)
    alt["observation_sha256"] = proof["alternate_sha256"] = sha(encode(alt))
    return alt


@pytest.mark.parametrize(
    "mutation", ["erased", "moved", "joint", "variable", "focus", "unknown", "caption"]
)
def test_prior_evidence_can_only_reduce_count(mutation):
    args, _ = _inputs()
    p, m, o, _, proof, _ = args
    if mutation == "erased":
        proof["erased"] = ["R01"]
    elif mutation in ("joint", "moved"):
        _alternate(p, o, proof, mutation == "joint")
    elif mutation == "variable":
        m["variation"]["flags"] = [dict(native_idx=0)]
    elif mutation == "focus":
        m["targeted"] = dict(regions=[dict(region_id="R01", semantic_role={"status": "disputed"})])
    elif mutation == "unknown":
        o["screen"]["cardinality"]["unknown_slots"] = ["R01"]
    elif mutation == "caption":
        o["local"]["owners"]["captions"][0]["incoming_disputes"] = [1]
    assert not opp.possibilities(*args)


@pytest.mark.parametrize(
    "error",
    ["wrong_slot", "live_excluded", "proof", "changed", "gate", "geometry", "address", "owner"],
)
def test_detached_or_corrupted_inputs_cannot_silently_become_zero(error):
    args, _ = _inputs()
    p, m, o, data, proof, _ = args
    if error == "wrong_slot":
        data["region_order"] = ["R02"]
    elif error == "live_excluded":
        proof["erased"] = ["R01"]
        data["regions"][0]["mask"][KIND] = True
    elif error == "proof":
        proof["alternate_sha256"] = "a" * 64
    elif error == "changed":
        alt = _alternate(p, o, proof, True)
        alt["invalidations"]["regions"]["R01"].pop()
    elif error == "gate":
        o["screen"]["training_approved"] = True
    elif error == "geometry":
        m["typography"]["lines"][0]["polygon_box_px"] = [0, 0, 1, 1]
    elif error == "address":
        o["page_index"] += 1
    elif error == "owner":
        o["local"]["owners"]["spans"][0]["region_id"] = "R02"
    with pytest.raises(ValueError):
        opp.possibilities(*args)


def test_targets_resolved_by_source_slot_not_original_proposal_order():
    args, _ = _inputs()
    p, _, o, data, proof, _ = args
    p["regions"].append(dict(id="R02", static_chrome_kind="none", caption_placement="none"))
    data["region_order"].insert(0, "R02")
    data["regions"].insert(0, dict(mask={KIND: True, PLACE: True}))
    assert opp._pending(p, o, data, proof) == {"R01": {KIND, PLACE}}


def _entry(i, group, n, lane="development"):
    return dict(
        sha256=f"{i:064x}",
        page_index=0,
        annotation_lane=lane,
        isolation_group_id=group,
        split="train",
        role="F",
    ), frozenset((f"R{j:02d}", PLACE) for j in range(1, n + 1))


def test_diverse_positive_first_even_when_lane_exhausted_and_zeros_belong_to_only_one_lane():
    items = [
        _entry(1, "A", 9),
        _entry(2, "A", 8),
        _entry(3, "B", 4),
        _entry(4, "A", 5),
        _entry(5, "C", 2),
        _entry(6, "D", 1, "known_form"),
        _entry(7, "E", 0, "known_form"),
        _entry(8, "D", 0, "known_form"),
    ]
    before = deepcopy(items)
    ordered, meta = opp.rank(items)
    assert items == before
    assert opp.rank(reversed(items)) == (ordered, meta)
    # 8/2 ties 4/1, favor unseen B. 5/3 then follows 2/1.
    assert ordered[:6] == [items[i - 1][0] for i in [1, 6, 3, 2, 5, 4]]
    assert ordered[6:] == list(opp.priorities.rank([items[6][0], items[7][0]]))
    assert meta == dict(
        positive_pages=6,
        zero_pages=2,
        positive_groups=4,
        all_groups=5,
        upper_bound=29,
        by_field={KIND: 0, PLACE: 29},
        upper_bound_by_local_rank=[9, 1, 4, 8, 2, 5, 0, 0],
    )


def test_hash_breaks_ties_and_zero_suffix_preserves_prior_strata():
    same = [_entry(i, "A", 2) for i in range(10)]
    zeros = [_entry(11, "X", 0), _entry(12, "Y", 0, "known_form")]
    expected = sorted((r for r, _ in same), key=lambda r: sha(encode(address(r))))
    tail = list(opp.priorities.rank([r for r, _ in zeros]))
    assert opp.rank(zeros)[0] == tail
    assert opp.rank(same + zeros)[0] == expected + tail
    ordered, stats = opp.rank([])
    assert ordered == [] and stats["upper_bound_by_local_rank"] == []


@pytest.mark.parametrize("bad", ["duplicate", "lanes", "other", "field"])
def test_repeated_or_incoherent_question_rejected(bad):
    first = _entry(1, "A", 1)
    second = dict(
        duplicate=first,
        lanes=_entry(2, "A", 0, "known_form"),
        other=_entry(2, "B", 0, "diagnostic"),
        field=(_entry(2, "A", 1)[0], {("R01", "region_kind")}),
    )[bad]
    with pytest.raises(ValueError, match="local question"):
        opp.rank([first, second])


def test_table_opportunity_needs_citable_heading_and_geometric_alignment():
    boxes = {0: [5, 5, 45, 20], 1: [55, 5, 95, 20]}
    lines = {i: dict(box_deskewed=box) for i, box in boxes.items()}
    parts = {i: [dict(kind="fixed")] for i in boxes}
    r = dict(
        id="R01",
        orientation="horizontal",
        semantic_role="cargo_header",
        region_kind="cargo_header",
        static_chrome_kind="cargo_col_hdrs",
        table_columns_resolved=True,
        table_column_headers=[[0], [1]],
        mixed_line_ids=[],
        clerk_line_ids=[],
        box_norm_canonical=[0, 0, 1, 1],
    )
    args = (dict(targeted=None), {}, r, lines, boxes, parts, [0, 1], dict(deskew_wh=[100, 100]))
    assert opp._possible_kind(*args) == "aligned_heading_groups"
    r["box_norm_canonical"] = [0, 0.2, 1, 1]
    assert opp._possible_kind(*args) is None
    r["box_norm_canonical"] = [0, 0, 1, 1]
    boxes[1][0] = 42
    assert opp._possible_kind(*args) is None


def test_brand_requires_issuer_basis_and_supported_role():
    r = dict(
        id="R01",
        orientation="horizontal",
        semantic_role="brand_logo",
        region_kind="brand_header",
        static_chrome_kind="brand_chrome",
        table_column_headers=[],
        mixed_line_ids=[],
        clerk_line_ids=[],
        box_norm_canonical=[0, 0, 1, 1],
    )
    boxes = {0: [5, 5, 45, 20]}
    lines = {0: dict(box_deskewed=boxes[0])}
    args = (
        dict(targeted=None),
        {},
        r,
        lines,
        boxes,
        {0: [dict(kind="issuer")]},
        [0],
        dict(deskew_wh=[100, 100]),
    )
    assert opp._possible_kind(*args) == "paired_issuer_header"
    r["semantic_role"] = "cargo_header"
    assert opp._possible_kind(*args) is None
