"""Count evidence must survive packing independently of the shape in the prefix."""

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from document_ocr.synthesis.flow_v8 import grammar as g
from document_ocr.synthesis.flow_v8.topo_lm import prepare_topology_tensors, topology_loss
from scripts.build_flow_v8_stage3_dataset import _validate_form_options


def _track(exact=None, lower=None, agreed=None, proposal=0):
    return SimpleNamespace(
        name="cargo",
        exact_count=exact,
        lower_bound_count=lower,
        corroborated_count=agreed,
        proposal_col_count=proposal,
    )


def test_prefix_evidence_is_distinct_from_conditioning():
    assert g.resolve_count(_track(0)) == g.CountCondition(0, 0, "terminal")
    assert g.resolve_count(_track(1)).count == 1
    assert g.resolve_count(_track(5, 3, 5, 4)) == g.CountCondition(5, 0, "terminal")
    assert g.resolve_count(_track(None, 3, 5, 5)) == g.CountCondition(5, 3, "censored")
    assert g.resolve_count(_track(None, 3, None, 6)) == g.CountCondition(3, 3, "censored")
    assert g.resolve_count(_track(agreed=4)) == g.CountCondition(4, 0, "corroborated")
    assert g.resolve_count(_track(proposal=4)) == g.CountCondition(4, -1, "proposal")
    assert g.resolve_count(_track(proposal=8)).count is None
    assert g.resolve_count(_track(), absent=True).constraint == -1
    assert g.resolve_count(_track(), absent=True, absence_certified=True).constraint == 0


@pytest.mark.parametrize(
    "track",
    [_track(8), _track(-1), _track(3, 4), _track(4, None, 3), _track(lower=0), _track(proposal=-1)],
)
def test_conflicting_or_unsupported_measurements_raise(track):
    with pytest.raises(ValueError):
        g.resolve_count(track)


def test_invalid_controls_are_never_silently_replaced():
    with pytest.raises(ValueError):
        g.resolve_count(_track(3), absent=True)
    for position in range(4):
        args = ["cover_bl", None, True, "dense"]
        args[position] = "invalid"
        with pytest.raises(ValueError):
            g.build_conditioning_prefix(*args)
    with pytest.raises(ValueError, match="finite positive"):
        prepare_topology_tensors([])


def test_same_grid_token_different_loss_after_pack():
    inputs = []
    for i, confirmed in enumerate((True, False)):
        inputs.append(
            SimpleNamespace(
                effective_page_role="cover_bl",
                form_style_v2=None,
                form_style_proposal=None,
                has_freight_table_v2=False if confirmed else None,
                has_freight_table_proposal=False,
                cargo_table=_track(4) if confirmed else _track(None, 2, 4, 4),
                freight_table=_track(),
                cluster_sampling_weight=1 + i,
                leaves=[SimpleNamespace(structural_role=g.SEMANTIC_ROLES[0])],
                tree=g.GuillotineNode(kind="leaf", leaf_idx=0),
            )
        )
    packed = prepare_topology_tensors(inputs)
    assert packed.tokens[0].tolist() == packed.tokens[1].tolist()
    assert packed.tokens.shape[1] == g.HEADER_LEN + 2
    assert packed.count_constraints.tolist() == [[0, 0], [2, -1]]
    assert packed.sampling_probs.tolist() == pytest.approx([1 / 3, 2 / 3])


@pytest.mark.parametrize("smooth", [0.0, 0.07])
def test_marginal_count_and_unnamed_leaf_match_direct_probability(smooth):
    # Targets are shifted left for causal prediction.
    start = g.PREFIX_LEN - 1
    y = torch.tensor(
        [
            [g.BOS_ID] * start
            + [g.CCOL_TOKEN_IDS[5], g.FCOL_TOKEN_IDS[4], g.LEAF_UNK_ID, g.EOS_ID, g.PAD_ID],
            [g.BOS_ID] * start
            + [g.CCOL_UNK_ID, g.FCOL_TOKEN_IDS[0], g.SPACER_ID, g.EOS_ID, g.PAD_ID],
        ]
    )
    z = torch.randn(
        *y.shape, g.VOCAB_SIZE, generator=torch.Generator().manual_seed(941), requires_grad=True
    )
    loss = topology_loss(z, y, torch.tensor([[3, -1], [-1, 0]]), label_smoothing=smooth)
    lp = z.log_softmax(-1)
    point = sum(
        -(1 - smooth) * lp[i, j, y[i, j]] - smooth * lp[i, j].mean()
        for i, j in [(0, start + 3), (1, start + 1), (1, start + 2), (1, start + 3)]
    )
    lower = -lp[0, start, list(g.CCOL_TOKEN_IDS[3:-1])].logsumexp(0)
    occupied = -lp[0, start + 2, list(g.LEAF_KNOWN_IDS)].logsumexp(0)
    expected = (point + lower + occupied) / 6
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(z.grad).all()
    assert not z.grad[:, :start].any() and not z.grad[:, -1].any()
    assert not z.grad[0, start + 1].any() and not z.grad[1, start].any()
    assert z.grad[0, start + 2, g.LEAF_UNK_ID] > 0
    assert z.grad[0, start, g.CCOL_TOKEN_IDS[3]] < 0
    assert z.grad[0, start, g.CCOL_TOKEN_IDS[2]] > 0


def test_form_options_are_explicit_and_controls_remain_separate():
    args = Namespace(
        stationery_bank=None,
        stationery_evidence=None,
        stationery_registry=None,
        measured_print=False,
        untouched_control=False,
    )
    _validate_form_options(args)
    args.measured_print = True
    with pytest.raises(ValueError, match="stationery-bank"):
        _validate_form_options(args)
    args.stationery_bank = "bank"
    _validate_form_options(args)
    args.stationery_evidence = "evidence"
    with pytest.raises(ValueError, match="together"):
        _validate_form_options(args)
    args.stationery_registry = "attempts"
    _validate_form_options(args)
    args.untouched_control = True
    with pytest.raises(ValueError, match="untouched"):
        _validate_form_options(args)


def test_validation_weights_observed_events_independently_of_batching():
    from document_ocr.synthesis.flow_v8.topo_lm import _validation_nll

    model = torch.nn.Embedding(g.VOCAB_SIZE, g.VOCAB_SIZE)
    with torch.no_grad():
        model.weight.zero_()
        model.weight[g.SPACER_ID, g.EOS_ID] = 4
    prompt = g.build_conditioning_prefix("cover_bl", None, False, "dense")
    t = torch.tensor(
        [
            [
                *prompt,
                g.CCOL_UNK_ID,
                g.FCOL_TOKEN_IDS[0],
                g.SPACER_ID,
                g.EOS_ID,
                g.PAD_ID,
                g.PAD_ID,
            ],
            [
                *prompt,
                g.CCOL_TOKEN_IDS[4],
                g.FCOL_TOKEN_IDS[0],
                g.OPEN_V_ID,
                g.LEAF_UNK_ID,
                g.CLOSE_ID,
                g.EOS_ID,
            ],
        ]
    )
    counts = torch.tensor([[-1, -1], [3, 0]])
    expected = topology_loss(model(t[:, :-1]), t[:, 1:], counts).item()
    assert _validation_nll(model, t, counts, 1) == pytest.approx(expected)
    assert _validation_nll(model, t, counts, 2) == pytest.approx(expected)
    with pytest.raises(ValueError, match="observed events"):
        _validation_nll(model, t[:0], counts[:0], 2)
