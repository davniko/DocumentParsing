"""Structural and numeric invariants of the Stage C simultaneous-flow experiment."""

import numpy as np
import pytest
import torch

from document_ocr.synthesis.flow_v8 import grammar as g
from scripts.flow_v8_mixed_feasibility import (
    EVENTS,
    KNOWN,
    MASK,
    PREFIX,
    RANDOM,
    Mixed,
    allocate,
    event_loss,
    losses,
)
from scripts.flow_v8_mixed_sample import (
    boxes,
    check_stream,
    eligible,
    first_failure,
    fits,
    frame_lengths,
    sample,
)

HEADER = [
    *g.build_conditioning_prefix("cover_bl", None, False, "sparse"),
    g.CCOL_TOKEN_IDS[2],
    g.FCOL_TOKEN_IDS[0],
]
SHIPPER = g.TOKEN_TO_ID["LEAF:shipper"]
CONSIGNEE = g.TOKEN_TO_ID["LEAF:consignee"]
BODY = [g.OPEN_V_ID, SHIPPER, g.OPEN_H_ID, g.SPACER_ID, CONSIGNEE, g.CLOSE_ID, g.CLOSE_ID]


def test_share_slot_alignment_including_split_close_and_spacer():
    topo, policy = check_stream(HEADER, BODY)
    assert policy
    # Mixed positions contain an irrelevant root, two child allocations,
    # two nested allocations and irrelevant closures.
    val = [97, 0, np.log(3), 0, np.log(4), 14, 23]
    tree = allocate(topo, BODY, val)
    np.testing.assert_allclose(
        boxes(tree), [[0, 0, 1, 0.25], [0.2, 0.25, 1, 1]], rtol=0, atol=1e-14
    )
    shifted = [0, 5, 5 + np.log(3), -2, np.log(4) - 2, 0, 0]
    np.testing.assert_allclose(
        boxes(allocate(topo, BODY, shifted)), boxes(tree), rtol=0, atol=1e-14
    )
    for invalid in [val[:-1], [*val[:-1], np.nan]]:
        with pytest.raises(ValueError):
            allocate(topo, BODY, invalid)


def test_likelihood_unknown_observes_occupied_and_excludes_pad():
    torch.manual_seed(29)
    logits = torch.randn(1, 3, len(EVENTS), requires_grad=True)
    ids = torch.tensor([[SHIPPER, g.LEAF_UNK_ID, g.PAD_ID]])
    score = ids != g.PAD_ID
    result = event_loss(logits, ids, score)
    p = logits.softmax(-1)[0]
    expected = (
        -(
            p[0, EVENTS.index(SHIPPER)].log()
            + p[1, [-i for i in range(1, len(g.LEAF_KNOWN_IDS) + 1)]].sum().log()
        )
        / 2
    )
    torch.testing.assert_close(result, expected)
    result.backward()
    assert logits.grad[0, 2].count_nonzero() == 0
    assert event_loss(logits, ids, ~torch.ones_like(score)) == 0


def test_suffix_sets_enforce_branch_arity_and_close_exactly():
    assert frame_lengths(g.MAX_TREE_DEPTH, 0) == frozenset(range(3, g.MAX_BRANCH_CHILDREN + 2))
    assert fits((g.MAX_BRANCH_CHILDREN,), 1)
    assert not fits((g.MAX_BRANCH_CHILDREN,), 2)
    assert not fits((g.MAX_BRANCH_CHILDREN - 1,), 3)
    assert not fits((g.MAX_BRANCH_CHILDREN - 1,), 4)
    assert fits((g.MAX_BRANCH_CHILDREN - 1,), 5)
    assert not fits((1, 0), 4)
    assert fits((1, 0), 5)
    with pytest.raises(ValueError):
        frame_lengths(0, 0)


def test_prefix_filter_never_rejects_witness_or_admits_early_close():
    fsm = g.CanonicalTreeSyntaxFSM(enforce_generation_policy=True)
    for token in HEADER:
        fsm.step_token(token)
    for i, token in enumerate(BODY):
        options = eligible(fsm, len(BODY) - i)
        assert token in options
        if i == 4:
            assert g.SPACER_ID not in options
            assert g.OPEN_V_ID not in options
        if i == 6:
            assert options == [g.CLOSE_ID]
        fsm.step_token(token)
    assert first_failure(HEADER, BODY[:-1]) == (len(BODY) - 1, "unfinished")
    assert first_failure(HEADER, [g.OPEN_V_ID, g.OPEN_V_ID]) == (1, "illegal_split")
    assert check_stream(HEADER, BODY[:-1]) == (None, False)


def test_interleaved_sampling_emits_exact_lengths_and_handles_impossible_length():
    torch.manual_seed(10)
    model = Mixed().eval()
    header = torch.tensor([HEADER] * 4)
    lengths = torch.tensor([3, 5, 19, 65])[:, None]
    live = torch.arange(65)[None, :] < lengths
    ids, values, report = sample(model, header, live, 8, PREFIX, constrain=True)
    assert torch.isfinite(values).all()
    assert report["failed"] == 1
    assert (ids[0] == MASK).any()
    assert (ids[~live] == g.PAD_ID).all()
    for i in (1, 2, 3):
        topo, policy = check_stream(HEADER, ids[i, live[i]].tolist())
        assert topo is not None and policy
    for route in [PREFIX, RANDOM]:
        ids, _, report = sample(model, header, live, 8, route)
        assert report["failed"] == 0 and not torch.any(ids == MASK)
    with pytest.raises(ValueError):
        sample(model, header, live, 8, KNOWN)
    with pytest.raises(ValueError):
        sample(model, header, live, 8, RANDOM, constrain=True)


@pytest.mark.parametrize("only_geometry", [True, False])
def test_training_path_has_finite_gradients(only_geometry):
    torch.manual_seed(19)
    model = Mixed()
    batch = (torch.tensor([HEADER] * 16), torch.tensor([BODY] * 16), torch.zeros((16, len(BODY))))
    velocity, events = losses(model, batch, only_geometry, torch.Generator().manual_seed(7))
    assert velocity > 0 and (events == 0 if only_geometry else events > 0)
    (velocity + events).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_reconstruction_pairs_source_indices_by_traversal():
    from dataclasses import replace
    from types import SimpleNamespace

    from scripts.flow_v8_mixed_sample import roundtrip

    body = [g.OPEN_V_ID, SHIPPER, CONSIGNEE, g.CLOSE_ID]
    topo, _ = check_stream(HEADER, body)
    children = tuple(replace(c, leaf_idx=1 - i) for i, c in enumerate(topo.tree.children))
    row = SimpleNamespace(
        tree=replace(topo.tree, children=children),
        leaves=[SimpleNamespace(structural_role=name) for name in ("consignee", "shipper")],
    )
    panel = SimpleNamespace(
        header=torch.tensor([HEADER]), ids=torch.tensor([body]), target=torch.zeros(1, 4)
    )
    assert roundtrip([row], panel) == {"records": 1, "max_error": 0.0, "reordered": 1}
    row.leaves.reverse()
    with pytest.raises(ValueError, match="role identity"):
        roundtrip([row], panel)
