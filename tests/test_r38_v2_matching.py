"""Synthetic, CPU-only checks of continuous minibatch OT under scalar masks."""

import itertools
import math

import numpy as np
import pytest

pytest.importorskip("scipy.optimize", reason="Matching needs the train dependency group")
from scripts.r38_v2.matching import match_noise


def _cost(noise, target, observed, order):
    """Scalar oracle, skipping hidden coordinates before reading their values."""
    total = 0.0
    for j, i in enumerate(order):
        losses = [
            (float(noise[i].flat[k]) - float(target[j].flat[k])) ** 2
            for k in np.flatnonzero(observed[j])
        ]
        total += math.fsum(losses) / len(losses)
    return total


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (5, 2, 4), (4, 52, 4)])
def test_minimum_cost_bijection_matches_exhaustive_search(shape, dtype):
    rng = np.random.default_rng(42)
    z = rng.normal(size=shape).astype(dtype)
    x = rng.random(shape).astype(dtype)
    known = rng.random(shape) < 0.4
    known.reshape(shape[0], -1)[:, 0] = True
    x[~known] = np.nan
    for data in (x, z, known):
        data.setflags(write=False)
    order = match_noise(z, x, known)
    assert order.dtype == np.intp
    assert sorted(order) == list(range(len(x)))
    optimum = min(_cost(z, x, known, p) for p in itertools.permutations(range(len(x))))
    assert _cost(z, x, known, order) == optimum


def test_noise_rows_cannot_borrow_their_initial_target_mask():
    # Masking each noise row in advance prefers a different pairing after
    # swapping the targets. A full draw can compete for either coordinate.
    z = np.array([[0.0, 0.0], [0.5, 0.5]])
    x = np.array([[0.5, np.nan], [np.nan, 1.0]])
    known = np.eye(2, dtype=bool)
    assert match_noise(z, x, known).tolist() == [0, 1]
    assert match_noise(z, x[::-1], known[::-1]).tolist() == [1, 0]


def test_equal_target_weight_despite_unequal_observation_counts():
    z = np.array([[0.0, 0.0], [1.0, 0.5]])
    x = np.zeros_like(z)
    known = np.array([[True, False], [True, True]])
    # Identity costs 0 + 1.25/2, swap costs 1 + 0. Raw sums prefer the swap.
    assert match_noise(z, x, known).tolist() == [0, 1]


def test_returns_sources_in_target_order_and_preserves_a_small_residual():
    # Squared distance by norm expansion can cancel this difference.
    near = np.nextafter(1.0, 0.0)
    z = np.array([[1.0], [near], [0.0]])
    x = z[[1, 2, 0]]
    assert match_noise(z, x, np.ones_like(x, dtype=bool)).tolist() == [1, 2, 0]


@pytest.mark.parametrize("seed", [42, 190, 20261224])
def test_reordering_either_batch_and_changing_masked_storage_has_no_effect(seed):
    rng = np.random.default_rng(seed)
    # Strided arrays, interior holes and unknown suffixes, as in a packed
    # 52-region page. Different rows can have different subsets of x/y sides.
    shape = (32, 4, 52)
    z = rng.normal(size=shape).transpose(0, 2, 1)
    x = rng.random(shape).transpose(0, 2, 1)
    active = (rng.random(shape) < 0.4).transpose(0, 2, 1)
    active[:, 1, 0] = True
    active[:, 2, :] = False
    active[:, 44:, :] = False
    expected = match_noise(z, x, active)
    noise_order, target_order = rng.permutation(len(z)), rng.permutation(len(x))
    for hidden in (np.nan, -np.inf, np.inf, np.finfo(float).max, -17.5):
        x[~active] = hidden
        z[:, ~active.any(axis=0)] = hidden
        with np.errstate(all="raise"):
            result = match_noise(z[noise_order], x[target_order], active[target_order])
        np.testing.assert_array_equal(noise_order[result], expected[target_order])


def test_exact_ties_are_stable_for_distinct_visible_rows():
    # All pairings cost one. Neither original row index nor hidden values may
    # decide which of the three distinguishable noise draws goes to each target.
    z = np.array([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, 1.0]])
    active = np.eye(3, dtype=bool)
    x = np.zeros_like(z)
    order = match_noise(z, x, active)
    x[~active] = [np.nan, np.inf, 5.0, -9.0, 7.0, 0.25]
    perms = list(itertools.permutations(range(3)))
    for p, q in itertools.product(perms, repeat=2):
        got = match_noise(z[list(p)], x[list(q)], active[list(q)])
        np.testing.assert_array_equal(np.asarray(p)[got], order[list(q)])


def test_identical_rows_remain_distinct_assignments():
    z = np.ones((5, 2))
    known = np.ones_like(z, dtype=bool)
    assert sorted(match_noise(z, z, known)) == list(range(5))


@pytest.mark.parametrize("shape", [(), (2,), (0, 2), (3, 0), (1, 2, 0)])
def test_rejects_empty_or_missing_batch_or_feature_dimensions(shape):
    x = np.ones(shape)
    with pytest.raises(ValueError):
        match_noise(x, x, np.ones_like(x, dtype=bool))


@pytest.mark.parametrize("i", [0, 1, 2])
def test_rejects_implicit_broadcast_and_unstated_masks(i):
    z = np.ones((3, 2))
    args = [z, z, z > 0]
    inputs = args.copy()
    inputs[i] = inputs[i][:, :1]
    with pytest.raises(ValueError):
        match_noise(*inputs)
    for invalid in (args[i].tolist(), args[i].astype(np.int32), np.ma.array(args[i])):
        inputs[i] = invalid
        with pytest.raises(TypeError):
            match_noise(*inputs)


def test_no_support_is_not_a_zero_cost_free_assignment():
    z = np.ones((2, 2))
    known = np.array([[True, True], [False, False]])
    with pytest.raises(ValueError, match="at least one"):
        match_noise(z, z, known)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_rejects_nonfinite_observations_and_unusable_candidate_draws(bad):
    x = np.array([[0.1, 0.2], [0.3, 0.4]])
    known = np.eye(2, dtype=bool)
    y = x.copy()
    y[0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        match_noise(x, y, known)
    # Candidate zero needs this second coordinate for target one.
    z = x.copy()
    z[0, 1] = bad
    with pytest.raises(ValueError, match="finite"):
        match_noise(z, x, known)


@pytest.mark.parametrize("bad", [1e300, 1e-300])
def test_unrepresentable_squared_cost_is_an_explicit_failure(bad):
    with pytest.raises(ValueError, match="scale"):
        match_noise(np.array([[bad]]), np.zeros((1, 1)), np.ones((1, 1), dtype=bool))
