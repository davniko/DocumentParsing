from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from transformers.loss.loss_utils import ForMaskedLMLoss

from document_ocr.training.objectives import install_training_objective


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


@pytest.mark.parametrize("gamma", [.25, 1., 2.])
def test_combined_loss_and_gradient_match_soft_target_reference(gamma: float) -> None:
    m = _AlignedModel()
    eps = .01
    install_training_objective(m, focal_gamma=gamma, label_smoothing=eps)
    z = torch.randn(2, 3, 11, generator=torch.Generator().manual_seed(12), requires_grad=True)
    y = torch.tensor([[0, -100, -100], [7, 4, 1]])
    keep = y != -100
    probs = z[keep].softmax(-1)
    gold = probs.gather(1, y[keep][:, None])
    ref = -(1 - eps) * ((1 - gold).pow(gamma) * gold.log()).mean() - eps * probs.log().mean()
    whole = m.loss_function(z, y, 11)
    accumulated = sum(m.loss_function(a, b, 11, num_items_in_batch=keep.sum())
                      for a, b in zip(z.split(1), y.split(1), strict=True))
    torch.testing.assert_close(whole, ref)
    torch.testing.assert_close(accumulated, ref)
    expected, = torch.autograd.grad(ref, z, retain_graph=True)
    observed, = torch.autograd.grad(accumulated, z)
    torch.testing.assert_close(observed, expected)
    assert not torch.count_nonzero(observed[~keep])


def test_combined_smoothing_keeps_signal_on_extremely_confident_correct_token() -> None:
    m = _AlignedModel()
    install_training_objective(m, focal_gamma=.5, label_smoothing=.01)
    z = torch.tensor([[100., -100.], [100., -100.]], requires_grad=True)
    loss = m.loss_function(z, torch.tensor([0, -100]), 2)
    loss.backward()
    torch.testing.assert_close(loss.detach(), torch.tensor(1.))
    torch.testing.assert_close(z.grad, torch.tensor([[.005, -.005], [0., 0.]]))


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
    m.config = SimpleNamespace(is_encoder_decoder=False)
    with pytest.raises(ValueError, match="aligned"):
        install_training_objective(m, focal_gamma=1.)
