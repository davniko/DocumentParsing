"""Offline count-prior diagnostics retain even unsupported external prompts."""

import numpy as np
import pytest

from scripts.flow_v8_prompt_decode import interventions, inverse, stats
from scripts.flow_v8_prompt_support import (
    BINS,
    CELL,
    DENSITY,
    STYLE,
    Front,
    K,
    analyze_support,
    evaluate,
    fit,
    group_weights,
    histogram,
    rake,
    score,
)


def records():
    # Every isolation component contains all three inventory sizes.
    return [
        Front(j % 2, j % 2, n + j % 2, str(j), 1, True, True)
        for j in range(4)
        for n in (20, 25, 34)
    ]


def test_group_influence_and_holdout():
    data = records() + records()[:3]
    assert np.isclose(group_weights(data).sum(), 4)
    grouped = histogram(data, group_weights(data))
    fit_all = fit(grouped)
    labels = [Front(1, 2, 17, "ext", 1, False, False)]
    for p_d, p_k in fit_all.values():
        np.testing.assert_allclose(p_d.sum(-1), 1)
        np.testing.assert_allclose(p_k.sum(-1), 1)
        assert np.all(p_d > 0)
        for i in range(len(DENSITY)):
            assert not p_k[:, :, i, i != BINS].any()
        assert not p_k[..., 17].any()
    # Zero held-out mass is reported even though the count CRPS stays finite.
    observed = score(labels, fit_all)["grid"]
    assert np.isfinite(observed).all()
    assert observed[0, -1] == 1
    with pytest.raises(ValueError, match="Overlap"):
        evaluate(data, data[:2])
    with pytest.raises(ValueError, match="empty conditional"):
        fit(histogram(data[:2], [1, 1]))


def test_raking_and_correlation():
    rows = records()
    traces = [dict(style="full_ruled", grid=grid, density="medium") for grid in [True, False, True]]
    results = analyze_support(rows, rows, rows, traces)
    for name in ("fixed_margins", "fixed_grid_style", "coupled_grid", "coupled_grid_and_style"):
        d = results["distributions"][name]
        joint = np.array(d["cell"])
        assert joint.shape == CELL and np.all(joint > 0)
        np.testing.assert_allclose(joint.sum((0, 2)), STYLE, atol=1e-12)
        np.testing.assert_allclose(joint.sum((0, 1)), DENSITY, atol=1e-12)
        np.testing.assert_allclose(joint.sum((1, 2)), [1 / 3, 2 / 3], atol=1e-12)
        assert d["k"]["grid"] > d["k"]["no_grid"]
    with pytest.raises(ValueError, match="positive finite"):
        rake(np.zeros(CELL), (np.array([0.5, 0.5]), STYLE, DENSITY))
    with pytest.raises(ValueError, match="marginal probabilities"):
        rake(np.ones(CELL), (STYLE, DENSITY))


def test_paired_counts_match_common_quantiles():
    data = records()
    rng = np.random.default_rng(713919)
    replay = []
    for i in range(12):
        for j in [1, 2]:
            replay.append(
                dict(
                    attempt=j,
                    id=str(i),
                    style="borderless_overlay",
                    grid=i % 2 == 1,
                    density="medium",
                    k=int(rng.choice([25, 26], p=[0.5, 0.5])),
                    seed=int(rng.integers(2**32)),
                )
            )
    panels = interventions(data, replay)
    for a, b, c in zip(
        panels["reference"], panels["grid_k"], panels["grid_density_k"], strict=True
    ):
        assert a["seed"] == b["seed"] == c["seed"]
        assert a["grid"] == b["grid"] == c["grid"]
        assert a["style"] == b["style"] == c["style"]
        assert a["density"] == b["density"]
        assert a["k"] in K and b["k"] in {25, 26}
    replay[0]["k"] = 30
    with pytest.raises(ValueError, match="drift"):
        interventions(data, replay)
    with pytest.raises(ValueError, match="quantile"):
        inverse(np.array([1.0, 0.0]), 1.0)
    with pytest.raises(ValueError, match="Exactly two"):
        stats([dict(id="x", attempt=1, tokens=[], errors=["fail"])])


def test_controlled_scores_are_per_request_and_retain_invalid_draws():
    from document_ocr.synthesis.flow_v8 import grammar as g

    draws = [
        dict(
            id="x",
            attempt=attempt,
            grid=True,
            density="sparse",
            k=22,
            tokens=[g.LEAF_KNOWN_IDS[0]] * 22,
            errors=errors,
        )
        for attempt, errors in [(1, ["reject"]), (2, [])]
    ]
    got, flags = stats(draws)
    assert got["requests"] == 1 and got["valid"] == 0 and got["valid_in_two"] == 1
    assert got["matched"] == 0 and got["matched_in_two"] == 1
    assert got["mean_actual_k_by_grid"] == [None, None]
    np.testing.assert_array_equal(flags, [[False, False, False, True, True]])
