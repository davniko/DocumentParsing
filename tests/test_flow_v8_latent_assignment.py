"""The event-conditioned diagnostic must agree with exact enumeration."""

import itertools

import numpy as np
import pytest

from scripts.flow_v8_latent_assignment import posterior


@pytest.mark.parametrize("required", [(), (1,), (0, 2), (2, 1, 0)])
def test_event_posterior_matches_all_joint_assignments(required):
    p = np.array([[0.2, 0.7, 0.1], [0.1, 0.7, 0.2], [0.4, 0.4, 0.2], [0.2, 0.5, 0.3]])
    z, marginal, map_path = posterior(p, required)
    brute = np.zeros_like(p)
    evidence = 0.0
    best = 0.0
    ids = np.arange(len(p))
    for labels in itertools.product(range(p.shape[1]), repeat=len(p)):
        if not set(required) <= set(labels):
            continue
        mass = np.prod(p[ids, labels])
        evidence += mass
        brute[ids, labels] += mass
        best = max(mass, best)
    assert np.isclose(z, evidence)
    np.testing.assert_allclose(marginal, brute / evidence)
    assert np.isclose(np.prod(p[ids, map_path]), best)
    assert set(required) <= set(map_path)


def test_exchangeability_does_not_localize_and_marginal_can_miss():
    z, marginal, path = posterior(np.array([[0.5, 0.5], [0.5, 0.5]]), (0, 1))
    assert np.isclose(z, 0.5)
    np.testing.assert_allclose(marginal, 0.5)
    assert len(set(marginal.argmax(1))) == 1
    assert len(set(path)) == 2


def test_false_obligation_can_force_confident_error():
    z, marginal, path = posterior(np.array([[0.999, 0.001]]), (1,))
    assert np.isclose(z, 0.001)
    assert np.isclose(marginal[0, 1], 1.0)
    assert path[0] == 1
    with pytest.raises(ValueError, match="Insufficient"):
        posterior(np.array([[0.9, 0.1]]), (0, 1))
    with pytest.raises(ValueError, match="obligation"):
        posterior(np.array([[0.9, 0.1]]), (0, 0))
    with pytest.raises(ValueError, match="positive"):
        posterior(np.array([[1.0, 0.0]]), (0,))


def test_hidden_targets_are_blind_and_missing_owner_stress_is_counted():
    import torch

    from scripts.flow_v8_latent_assignment import Case, evaluate, g

    class Probe:
        def __call__(self, tokens):
            assert tokens.tolist() == [[g.BOS_ID, g.LEAF_UNK_ID]] * 2
            # The first position precedes the hidden leaf. Predict role zero there.
            logits = torch.zeros((2, 2, g.VOCAB_SIZE))
            logits[:, 0, g.LEAF_KNOWN_IDS[0]] = 8.0
            logits[:, 1, g.LEAF_KNOWN_IDS[1]] = 8.0
            return logits

    positions = (g.BOS_ID, g.LEAF_UNK_ID, g.EOS_ID)
    cases = [
        Case("required", "g", positions, (1,), ((0, 1),), (1,), None),
        Case("absent", "g", positions, (1,), ((0, 0),), (1,), 1),
    ]
    results = evaluate(Probe(), cases)["panels"]
    assert results["required"]["raw"] == 0 and results["required"]["map"] == 1
    assert results["absent"]["raw"] == 1 and results["absent"]["map"] == 0
    assert results["absent"]["high_wrong"] == 1 and results["absent"]["map_decoy"] == 1
    assert results["absent"]["majority_decoy"] == 0
