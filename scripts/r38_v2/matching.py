"""CPU minibatch matching for a future masked continuous Flow objective.

This is a training utility (NumPy and SciPy in the train dependency group).
It pairs whole noise draws with targets. It neither aligns regions within
a page nor decides which records, coordinates or conditions may be used.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment


def match_noise(
    noise: NDArray[np.floating[Any]],
    target: NDArray[np.floating[Any]],
    observed: NDArray[np.bool_],
) -> NDArray[np.intp]:
    """Return one noise row index per target, minimizing total observed MSE.

    All three arrays have shape (batch, ...) in matching units and slot order.
    For V2 region coordinates keep proposal order and pad to a common length
    with false scalar masks. Bounds alone are not observed coordinates. Omit
    type-only examples from this objective. Each target needs at least one
    observed scalar. Use separate batches for conditions that must not mix.

    For target j and noise i the cost is the mean of (noise[i] - target[j])²
    over observed[j] alone. Masked target storage can contain arbitrary values,
    including NaNs. Draw full noise rows independently before masking. Gather
    paired noise as noise[match_noise(noise, target, observed)]. Apply the
    target masks downstream to clean inputs, interpolation, velocity and loss.

    Ordering by visible content before assignment stabilizes exact ties under
    batch permutation. Rows identical on all relevant coordinates and masks
    are interchangeable. Space is O(batch² + batch * coordinates).
    """
    if any(type(a) is not np.ndarray for a in (noise, target, observed)):
        raise TypeError("Expected plain NumPy arrays with explicit observation masks")
    if target.ndim < 2 or not target.size or not (noise.shape == target.shape == observed.shape):
        raise ValueError("Expected equal, nonempty batch and coordinate dimensions")
    if any(a.dtype.kind != "f" or not np.can_cast(a.dtype, np.float64) for a in (noise, target)):
        raise TypeError("Expected floating-point coordinates representable in float64")
    if observed.dtype != np.bool_:
        raise TypeError("Expected one boolean observation per scalar")

    batch = len(target)
    mask = observed.reshape(batch, -1)
    counts = mask.sum(axis=1)
    if not counts.all():
        raise ValueError("Every target needs at least one observed coordinate")

    # Avoid NaN * 0, including in the ordering used for ties. A coordinate
    # shared by *any* target needs a valid draw in *every* noise row.
    values = np.zeros(mask.shape, dtype=np.float64)
    np.copyto(values, target.reshape(mask.shape), where=mask)
    draws = np.zeros_like(values)
    np.copyto(draws, noise.reshape(mask.shape), where=mask.any(axis=0))
    if not np.isfinite(values).all() or not np.isfinite(draws).all():
        raise ValueError("Observed targets and candidate noise must be finite")

    cost = np.empty((batch, batch), dtype=np.float64)
    # Compute differences before squaring to preserve nearby matches. Boolean
    # indexing makes one private scratch array per target, never a B x B x D cube.
    try:
        with np.errstate(over="raise", invalid="raise", under="raise"):
            for j, keep in enumerate(mask):
                delta = draws.T[keep]
                delta -= values[j, keep, None]
                np.square(delta, out=delta)
                cost[j] = delta.sum(axis=0)
            cost /= counts[:, None]
    except FloatingPointError as error:
        raise ValueError("Coordinate scale exceeds float64 matching precision") from error

    targets = sorted(range(batch), key=lambda j: (mask[j].tobytes(), values[j].tobytes()))
    sources = sorted(range(batch), key=lambda i: draws[i].tobytes())
    _, chosen = linear_sum_assignment(cost[np.ix_(targets, sources)])
    result = np.empty(batch, dtype=np.intp)
    result[targets] = np.asarray(sources)[chosen]
    return result
