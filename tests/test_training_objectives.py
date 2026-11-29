from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from transformers.loss.loss_utils import ForMaskedLMLoss

from document_ocr.training.objectives import (
    calibrated_focal_smoothing_weight,
    install_training_objective,
)


class _AlignedModel(torch.nn.Module):
    config = SimpleNamespace(is_encoder_decoder=True)
    loss_function = staticmethod(ForMaskedLMLoss)


@pytest.mark.parametrize("gamma", [0.1, 1.0, 2.0])
def test_focal_matches_differentiated_reference_and_accumulated_token_mean(gamma: float) -> None:
    model = _AlignedModel()
    install_training_objective(model, focal_gamma=gamma)
    logits = torch.randn(2, 3, 11, generator=torch.Generator().manual_seed(1), requires_grad=True)
    labels = torch.tensor([[4, 3, 1], [5, -100, -100]])
    keep = labels != -100
    gold = logits[keep].softmax(-1).gather(1, labels[keep][:, None])
    reference = (-(1 - gold).pow(gamma) * gold.log()).mean()
    actual = sum(
        model.loss_function(z, y, 11, num_items_in_batch=keep.sum())
        for z, y in zip(logits.split(1), labels.split(1), strict=True)
    )
    torch.testing.assert_close(actual, reference)
    ga, = torch.autograd.grad(actual, logits, retain_graph=True)
    gr, = torch.autograd.grad(reference, logits)
    torch.testing.assert_close(ga, gr)
    assert not torch.count_nonzero(ga[~keep])


@pytest.mark.parametrize("gamma", [0.1, 1.0, 2.0])
def test_focal_extremes_and_padding_have_finite_gradients(gamma: float) -> None:
    model = _AlignedModel()
    install_training_objective(model, focal_gamma=gamma)
    z = torch.tensor([[100., -100.], [100., -100.], [2., -2.]], requires_grad=True)
    loss = model.loss_function(z, torch.tensor([0, 1, -100]), 2)
    loss.backward()
    torch.testing.assert_close(loss.detach(), torch.tensor(100.))
    torch.testing.assert_close(z.grad, torch.tensor([[0., 0.], [.5, -.5], [0., 0.]]))


def test_smoothed_uniform_over_vocabulary_with_unequal_microbatches() -> None:
    model = _AlignedModel()
    install_training_objective(model, label_smoothing=.01)
    z = torch.randn(2, 3, 13, generator=torch.Generator().manual_seed(0), requires_grad=True)
    y = torch.tensor([[5, -100, -100], [3, 8, 2]])
    keep = y != -100
    lp = z[keep].log_softmax(-1)
    ref = (-.99 * lp.gather(1, y[keep][:, None]).mean() - .01 * lp.mean())
    actual = sum(
        model.loss_function(x, t, 13, num_items_in_batch=keep.sum())
        for x, t in zip(z.split(1), y.split(1), strict=True)
    )
    torch.testing.assert_close(actual, ref)
    ga, = torch.autograd.grad(actual, z, retain_graph=True)
    gr, = torch.autograd.grad(ref, z)
    torch.testing.assert_close(ga, gr)


@pytest.mark.parametrize("gamma", [0.25, 0.5, 1.0, 2.0])
def test_detached_confidence_matches_reference_and_preserves_exact_equilibrium(
    gamma: float,
) -> None:
    m = _AlignedModel()
    eps = 0.01
    vocab = 11
    install_training_objective(
        m,
        focal_gamma=gamma,
        label_smoothing=eps,
        focal_smoothing_mode="detached_confidence",
    )
    z = torch.randn(2, 3, vocab, generator=torch.Generator().manual_seed(12), requires_grad=True)
    y = torch.tensor([[0, -100, -100], [7, 4, 1]])
    keep = y != -100
    log_probs = z[keep].log_softmax(-1)
    nll = -log_probs.gather(1, y[keep][:, None]).squeeze(1)
    unif_ce = -log_probs.mean(dim=-1)
    weights = (1.0 - (-nll).exp()).detach().clamp(min=eps).pow(gamma)
    ref = (weights * ((1.0 - eps) * nll + eps * unif_ce)).mean()
    whole = m.loss_function(z, y, vocab)
    accumulated = sum(
        m.loss_function(a, b, vocab, num_items_in_batch=keep.sum())
        for a, b in zip(z.split(1), y.split(1), strict=True)
    )
    torch.testing.assert_close(whole, ref)
    torch.testing.assert_close(accumulated, ref)
    expected, = torch.autograd.grad(ref, z, retain_graph=True)
    observed, = torch.autograd.grad(accumulated, z)
    torch.testing.assert_close(observed, expected)
    assert not torch.count_nonzero(observed[~keep])

    # Exact zero-gradient equilibrium at p_gold = 1 - eps + eps / V for every gamma.
    p_gold = 1.0 - eps + eps / vocab
    p_other = eps / vocab
    z_eq = torch.full((1, 1, vocab), float(torch.tensor(p_other).log()), requires_grad=True)
    with torch.no_grad():
        z_eq[0, 0, 3] = float(torch.tensor(p_gold).log())
    loss_eq = m.loss_function(z_eq, torch.tensor([[3]]), vocab)
    grad_eq, = torch.autograd.grad(loss_eq, z_eq)
    torch.testing.assert_close(grad_eq, torch.zeros_like(grad_eq), atol=1e-6, rtol=0)


@pytest.mark.parametrize("gamma", [0.25, 0.5, 1.0, 2.0])
def test_equilibrium_matched_focal_smoothing_matches_reference_and_exact_equilibrium(
    gamma: float,
) -> None:
    m = _AlignedModel()
    eps = 0.01
    vocab = 11
    install_training_objective(
        m,
        focal_gamma=gamma,
        label_smoothing=eps,
        focal_smoothing_mode="equilibrium_matched",
    )
    alpha = calibrated_focal_smoothing_weight(
        label_smoothing=eps, focal_gamma=gamma, vocab_size=vocab
    )
    z = torch.randn(2, 3, vocab, generator=torch.Generator().manual_seed(12), requires_grad=True)
    y = torch.tensor([[0, -100, -100], [7, 4, 1]])
    keep = y != -100
    probs = z[keep].softmax(-1)
    gold = probs.gather(1, y[keep][:, None])
    ref = -(1 - alpha) * ((1 - gold).pow(gamma) * gold.log()).mean() - alpha * probs.log().mean()
    whole = m.loss_function(z, y, vocab)
    accumulated = sum(
        m.loss_function(a, b, vocab, num_items_in_batch=keep.sum())
        for a, b in zip(z.split(1), y.split(1), strict=True)
    )
    torch.testing.assert_close(whole, ref)
    torch.testing.assert_close(accumulated, ref)
    expected, = torch.autograd.grad(ref, z, retain_graph=True)
    observed, = torch.autograd.grad(accumulated, z)
    torch.testing.assert_close(observed, expected)
    assert not torch.count_nonzero(observed[~keep])

    # Exact zero-gradient equilibrium at p_gold = 1 - eps (fixing the old p*=0.9308 shift).
    p_gold = 1.0 - eps
    p_other = eps / (vocab - 1)
    z_eq = torch.full((1, 1, vocab), float(torch.tensor(p_other).log()), requires_grad=True)
    with torch.no_grad():
        z_eq[0, 0, 3] = float(torch.tensor(p_gold).log())
    loss_eq = m.loss_function(z_eq, torch.tensor([[3]]), vocab)
    grad_eq, = torch.autograd.grad(loss_eq, z_eq)
    torch.testing.assert_close(grad_eq, torch.zeros_like(grad_eq), atol=1e-6, rtol=0)


@pytest.mark.parametrize("mode", ["detached_confidence", "equilibrium_matched"])
def test_combined_smoothing_keeps_restoring_signal_on_extremely_confident_token(
    mode: str,
) -> None:
    m = _AlignedModel()
    install_training_objective(
        m,
        focal_gamma=1.0,
        label_smoothing=0.01,
        focal_smoothing_mode=mode,  # type: ignore[arg-type]
    )
    z = torch.tensor([[100.0, -100.0], [100.0, -100.0]], requires_grad=True)
    loss = m.loss_function(z, torch.tensor([0, -100]), 2)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(z.grad).all()
    # Positive gradient on gold logit and negative on non-gold logit pulls p back down toward 1-eps.
    assert z.grad[0, 0] > 0
    assert z.grad[0, 1] < 0
    torch.testing.assert_close(z.grad[1], torch.zeros(2))


def test_calibrated_focal_weight_for_gemma_vocab_matches_analytical_values() -> None:
    assert calibrated_focal_smoothing_weight(
        label_smoothing=0.01, focal_gamma=0.0, vocab_size=262_144
    ) == pytest.approx(0.01)
    assert calibrated_focal_smoothing_weight(
        label_smoothing=0.01, focal_gamma=1.0, vocab_size=262_144
    ) == pytest.approx(0.00020147, rel=1e-4)
    with pytest.raises(ValueError, match="vocab_size"):
        calibrated_focal_smoothing_weight(label_smoothing=0.01, focal_gamma=1.0, vocab_size=1)
    with pytest.raises(ValueError, match="1 / vocab_size"):
        calibrated_focal_smoothing_weight(label_smoothing=0.5, focal_gamma=1.0, vocab_size=2)


@pytest.mark.parametrize("options", [{"focal_gamma": 1.0}, {"label_smoothing": .01},
                                     {"focal_gamma": 1.0, "label_smoothing": .01}])
def test_only_training_uses_experimental_loss(options: dict[str, float]) -> None:
    m = _AlignedModel()
    install_training_objective(m, **options)
    z = torch.tensor([[[3., -2., 0.], [0., 2., 0.5]]], dtype=torch.bfloat16)
    y = torch.tensor([[0, -100]])
    raw = ForMaskedLMLoss(z, y, 3)
    assert m.loss_function(z, y, 3) != raw
    clone = copy.deepcopy(m).eval()
    torch.testing.assert_close(clone.loss_function(z, y, 3), raw, atol=0, rtol=0)
    assert m.loss_function(z, y, 3) != raw
    m.eval()
    torch.testing.assert_close(m.loss_function(z, y, 3), raw, atol=0, rtol=0)
    assert m.state_dict() == {}


def test_noop_and_reject_invalid_or_inapplicable_objectives() -> None:
    m = _AlignedModel()
    install_training_objective(m)
    assert m.loss_function is ForMaskedLMLoss
    for g, s in ((-1., .01), (-1., 0.), (float("nan"), 0.), (0., 1.), (0., -.1)):
        with pytest.raises(ValueError):
            install_training_objective(m, focal_gamma=g, label_smoothing=s)
    with pytest.raises(ValueError, match="focal_smoothing_mode"):
        install_training_objective(
            m,
            focal_gamma=1.0,
            label_smoothing=0.01,
            focal_smoothing_mode="invalid_mode",  # type: ignore[arg-type]
        )
    m.config = SimpleNamespace(is_encoder_decoder=False)
    with pytest.raises(ValueError, match="aligned"):
        install_training_objective(m, focal_gamma=1.)
