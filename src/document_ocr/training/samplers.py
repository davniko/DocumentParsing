"""Deterministic length-bucketed and feature-floor-preserving IPF training samplers."""

from __future__ import annotations

import math
import operator
import random
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from document_ocr.training.config import StratifiedIpfConfig

_TOL = 1e-9


def _validate_lengths(lengths: Sequence[int]) -> tuple[int, ...]:
    validated_lengths: list[int] = []
    for raw_length in lengths:
        if isinstance(raw_length, bool):
            raise ValueError("bucketed sampler input lengths must not be boolean")
        try:
            length = operator.index(raw_length)
        except TypeError as error:
            raise ValueError("bucketed sampler input lengths must be integers") from error
        if length <= 0:
            raise ValueError("bucketed sampler input lengths must be positive")
        validated_lengths.append(length)
    if not validated_lengths:
        raise ValueError("bucketed sampler dataset must not be empty")
    return tuple(validated_lengths)


def _validate_batch_and_seed(batch_size: int, seed: int) -> None:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("bucketed sampler batch_size must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("bucketed sampler seed must be a non-negative integer")


def _bucket_and_shuffle(
    indices: list[int],
    lengths: Sequence[int],
    *,
    batch_size: int,
    rng: random.Random,
) -> list[int]:
    """Group selected indices into length-homogeneous microbatches and shuffle microbatches."""

    shuffled = list(indices)
    rng.shuffle(shuffled)
    if batch_size == 1:
        return shuffled

    tie_rank = {pos: rank for rank, pos in enumerate(shuffled)}
    # Preserve exact multiplicity when indices contains repeats (enumerate positions).
    order = sorted(
        range(len(shuffled)),
        key=lambda pos: (-lengths[shuffled[pos]], tie_rank[shuffled[pos]], pos),
    )
    ordered_indices = [shuffled[pos] for pos in order]
    batches = [
        ordered_indices[offset : offset + batch_size]
        for offset in range(0, len(ordered_indices), batch_size)
    ]
    rng.shuffle(batches)
    flattened: list[int] = []
    for batch in batches:
        flattened.extend(batch)
    return flattened


def extract_ipf_features(target: Mapping[str, Any]) -> frozenset[str]:
    """Extract schema-level feature flags used for IPF layout balancing."""

    features: set[str] = set()
    containers = target.get("containerInformation") or []
    if len(containers) == 0:
        features.add("containers:0")
    elif len(containers) >= 5:
        features.add("containers:5+")

    for container in containers:
        if not isinstance(container, Mapping):
            continue
        if not (container.get("seals") or container.get("sealNumbers")):
            features.add("unsealed_container")
        if container.get("temperatureSetpoint") is not None:
            features.add("thermal_reefer")
        ctype = container.get("typeCategory")
        if ctype == "OPEN_TOP":
            features.add("ctrType:OPEN_TOP")
        elif ctype == "PRESSURIZED_TANK":
            features.add("ctrType:PRESSURIZED_TANK")

    if target.get("masterBillOfLadingNumber"):
        features.add("masterBillOfLadingNumber")

    transport = target.get("transport")
    if isinstance(transport, Mapping) and transport.get("vesselImoNumber"):
        features.add("vesselImoNumber")

    route = target.get("route")
    if isinstance(route, Mapping) and route.get("transshipmentPort") is not None:
        features.add("route:transshipmentPort")

    parties = target.get("parties")
    if isinstance(parties, Mapping) and parties.get("forwardingAgent") is not None:
        features.add("party:forwardingAgent")

    for goods in target.get("goodsItemDetails") or []:
        if not isinstance(goods, Mapping):
            continue
        dgs = goods.get("dangerousGoods") or []
        if dgs:
            features.add("dangerousGoods")
            for dg in dgs:
                if not isinstance(dg, Mapping):
                    continue
                if dg.get("flashPoint") is not None:
                    features.add("dg_flashPoint")
                if dg.get("subsidiaryHazardCategories"):
                    features.add("dg_subsidiary")
        for mass_key in ("grossWeight", "netWeight"):
            mass = goods.get(mass_key)
            if isinstance(mass, Mapping) and mass.get("unit") == "pound":
                features.add("unit:pound")

    return frozenset(features)


def _waterfill_project(
    weights: list[float],
    lowers: list[float],
    uppers: list[float],
    target_sum: float,
) -> list[float]:
    """Scale weights proportionally into [lower, upper] so sum(weights) == target_sum."""

    min_sum = sum(lowers)
    max_sum = sum(uppers)
    if target_sum < min_sum - _TOL or target_sum > max_sum + _TOL:
        raise ValueError(
            f"infeasible IPF projection: target_sum={target_sum:.2f} outside "
            f"[{min_sum:.2f}, {max_sum:.2f}]"
        )
    if abs(target_sum - max_sum) <= _TOL:
        return list(uppers)
    if abs(target_sum - min_sum) <= _TOL:
        return list(lowers)

    # Monotone bisection on multiplicative factor lambda > 0: w_i(lam) = clip(lam * w_i, lo, hi).
    base = [max(w, 1e-12) for w in weights]
    lo_lam = 0.0
    hi_lam = 1.0
    def _projected_sum(lam: float) -> float:
        return sum(min(uppers[i], max(lowers[i], lam * base[i])) for i in range(len(base)))

    while _projected_sum(hi_lam) < target_sum:
        hi_lam *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo_lam + hi_lam)
        if _projected_sum(mid) < target_sum:
            lo_lam = mid
        else:
            hi_lam = mid
    lam = 0.5 * (lo_lam + hi_lam)
    return [min(uppers[i], max(lowers[i], lam * base[i])) for i in range(len(base))]


@dataclass(frozen=True, slots=True)
class IpfSamplingPlan:
    """Resolved deterministic per-layout sampling plan computed by IPF."""

    epoch_size: int
    group_ids: tuple[str, ...]
    group_indices: tuple[tuple[int, ...], ...]
    group_target_draws: tuple[float, ...]
    group_max_draws: tuple[int, ...]
    requested_floors: Mapping[str, float]
    realized_exposures: Mapping[str, float]
    kish_ess: float
    total_records: int
    singleton_groups: int
    singleton_max_repeat: float
    multi_max_repeat: float
    config: Mapping[str, Any]

    def report(self) -> dict[str, Any]:
        return {
            "epoch_size": self.epoch_size,
            "total_records": self.total_records,
            "total_groups": len(self.group_ids),
            "singleton_groups": self.singleton_groups,
            "kish_ess": round(self.kish_ess, 3),
            "kish_ess_fraction": round(self.kish_ess / max(1, len(self.group_ids)), 6),
            "singleton_max_repeat": round(self.singleton_max_repeat, 4),
            "multi_max_repeat": round(self.multi_max_repeat, 4),
            "min_group_draws": round(min(self.group_target_draws), 4),
            "max_group_draws": round(max(self.group_target_draws), 4),
            "max_min_group_ratio": round(
                max(self.group_target_draws) / max(min(self.group_target_draws), 1e-9), 3
            ),
            "requested_feature_floors": dict(sorted(self.requested_floors.items())),
            "realized_feature_exposures": {
                key: round(val, 6) for key, val in sorted(self.realized_exposures.items())
            },
            "config": dict(self.config),
        }


def build_stratified_ipf_plan(
    *,
    groups: Sequence[str],
    features: Sequence[frozenset[str]],
    config: StratifiedIpfConfig,
) -> IpfSamplingPlan:
    """Compute a feature-floor-preserving IPF layout allocation over training records."""

    if len(groups) != len(features):
        raise ValueError("IPF groups and features must have identical length")
    if not groups:
        raise ValueError("IPF dataset must not be empty")

    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, group_id in enumerate(groups):
        if not isinstance(group_id, str) or not group_id:
            raise ValueError(f"IPF group identifier at index {idx} must be a non-empty string")
        grouped[group_id].append(idx)

    group_ids = tuple(sorted(grouped))
    group_indices = tuple(tuple(grouped[gid]) for gid in group_ids)
    counts = [len(idxs) for idxs in group_indices]

    # Exact integer ceiling per group respects repeat caps strictly on every single epoch.
    uppers: list[float] = []
    max_int_draws: list[int] = []
    lowers: list[float] = []
    for count in counts:
        raw_cap = config.max_singleton_repeat if count == 1 else config.max_multi_repeat * count
        # For integer caps like 1.0 on singletons, hard integer cap is 1 (never 2).
        int_cap = math.floor(raw_cap + _TOL)
        if int_cap < 1 and raw_cap > 0:
            int_cap = 1
        eff_cap = min(raw_cap, float(int_cap))
        uppers.append(eff_cap)
        max_int_draws.append(int_cap)
        lowers.append(min(config.min_layout_draws, eff_cap))

    epoch_size = float(config.epoch_size)
    if sum(uppers) < epoch_size - _TOL:
        raise ValueError(
            f"stratified_ipf.epoch_size ({config.epoch_size}) exceeds maximum capacity under "
            f"repeat caps ({sum(uppers):.1f}); lower epoch_size or raise repeat caps"
        )

    # Precompute per-group feature rates for every requested floor + diagnostic tracking.
    tracked_features = sorted(set(config.feature_floors) | {f for fs in features for f in fs})
    feat_rates: dict[str, list[float]] = {}
    for feat in tracked_features:
        rates = [
            sum(1 for i in idxs if feat in features[i]) / len(idxs) for idxs in group_indices
        ]
        feat_rates[feat] = rates

    for feat, floor in config.feature_floors.items():
        max_possible = (
            sum(uppers[g] * feat_rates[feat][g] for g in range(len(group_ids))) / epoch_size
        )
        if max_possible <= 0.0:
            raise ValueError(
                f"stratified_ipf.feature_floors names {feat!r} with zero support in training split"
            )
        if floor > max_possible + _TOL:
            raise ValueError(
                f"stratified_ipf.feature_floors[{feat!r}]={floor:.4f} exceeds maximum feasible "
                f"share under repeat caps ({max_possible:.4f})"
            )

    weights = [
        min(float(c) ** config.layout_exponent, u) for c, u in zip(counts, uppers, strict=True)
    ]
    weights = _waterfill_project(weights, lowers, uppers, epoch_size)

    for _ in range(config.iterations):
        for feat, floor in sorted(config.feature_floors.items()):
            rates = feat_rates[feat]
            current = sum(weights[g] * rates[g] for g in range(len(group_ids))) / epoch_size
            if current < floor - 1e-6 and current > 0.0:
                boost = floor / current
                weights = [
                    min(uppers[g], weights[g] * (1.0 + (boost - 1.0) * rates[g]))
                    if rates[g] > 0.0
                    else weights[g]
                    for g in range(len(group_ids))
                ]
                weights = _waterfill_project(weights, lowers, uppers, epoch_size)

    probs = [w / epoch_size for w in weights]
    kish_ess = 1.0 / sum(p * p for p in probs)
    realized = {
        feat: sum(weights[g] * feat_rates[feat][g] for g in range(len(group_ids))) / epoch_size
        for feat in tracked_features
    }
    singleton_repeats = [
        weights[g] / counts[g] for g in range(len(group_ids)) if counts[g] == 1
    ]
    multi_repeats = [
        weights[g] / counts[g] for g in range(len(group_ids)) if counts[g] > 1
    ]

    return IpfSamplingPlan(
        epoch_size=config.epoch_size,
        group_ids=group_ids,
        group_indices=group_indices,
        group_target_draws=tuple(weights),
        group_max_draws=tuple(max_int_draws),
        requested_floors=dict(config.feature_floors),
        realized_exposures=realized,
        kish_ess=kish_ess,
        total_records=len(groups),
        singleton_groups=len(singleton_repeats),
        singleton_max_repeat=max(singleton_repeats, default=0.0),
        multi_max_repeat=max(multi_repeats, default=0.0),
        config=config.model_dump(mode="json"),
    )


class BucketedShuffledSampler:
    """Group microbatches by length to avoid padding waste, then shuffle microbatch order."""

    def __init__(
        self,
        *,
        lengths: Sequence[int],
        batch_size: int,
        seed: int,
    ) -> None:
        _validate_batch_and_seed(batch_size, seed)
        self._lengths: tuple[int, ...] = _validate_lengths(lengths)
        self._batch_size = batch_size
        self._seed = seed
        self._epoch = 0

    def __len__(self) -> int:
        return len(self._lengths)

    @property
    def lengths(self) -> tuple[int, ...]:
        return self._lengths

    def set_epoch(self, epoch: int) -> None:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self._epoch = epoch

    def epoch_indices(self, epoch: int) -> list[int]:
        """Compute the deterministic full-epoch index permutation for one epoch."""

        rng = random.Random(self._seed + epoch * 1_000_003)
        return _bucket_and_shuffle(
            list(range(len(self._lengths))),
            self._lengths,
            batch_size=self._batch_size,
            rng=rng,
        )

    def __iter__(self) -> Iterator[int]:
        indices = self.epoch_indices(self._epoch)
        self._epoch += 1
        return iter(indices)


class StratifiedIpfBucketedSampler:
    """Deterministic per-epoch IPF layout sampler with cycling + bucketed microbatching.

    Each epoch selects exactly ``plan.epoch_size`` indices:
      - Per-group integer counts strictly respect ``group_max_draws`` (so
        ``max_singleton_repeat=1.0`` guarantees every singleton is drawn <= 1x/epoch).
      - Within each group, distinct records cycle without replacement across epochs
        before any record in that group is revisited.
      - Selected indices are then grouped into length-homogeneous microbatches and
        globally shuffled, eliminating both padding waste and length sawtooths.
    """

    def __init__(
        self,
        *,
        plan: IpfSamplingPlan,
        lengths: Sequence[int],
        batch_size: int,
        seed: int,
    ) -> None:
        _validate_batch_and_seed(batch_size, seed)
        self._lengths: tuple[int, ...] = _validate_lengths(lengths)
        if len(self._lengths) != plan.total_records:
            raise ValueError(
                f"IPF plan record count ({plan.total_records}) differs from "
                f"lengths ({len(self._lengths)})"
            )
        self._plan = plan
        self._batch_size = batch_size
        self._seed = seed
        self._epoch = 0

    def __len__(self) -> int:
        return self._plan.epoch_size

    @property
    def plan(self) -> IpfSamplingPlan:
        return self._plan

    def set_epoch(self, epoch: int) -> None:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self._epoch = epoch

    def _epoch_group_counts(self, epoch: int) -> list[int]:
        """Deterministic cap-respecting integer draw counts summing to plan.epoch_size."""

        base_counts: list[int] = []
        residuals: list[tuple[float, int]] = []
        for idx, (target_w, cap) in enumerate(
            zip(self._plan.group_target_draws, self._plan.group_max_draws, strict=True)
        ):
            floored = min(cap, math.floor(target_w + 1e-12))
            base_counts.append(floored)
            if floored < cap:
                frac = max(0.0, target_w - floored)
                residuals.append((frac, idx))

        remainder = self._plan.epoch_size - sum(base_counts)
        if remainder < 0 or remainder > len(residuals):
            raise RuntimeError(
                f"IPF integer allocation error: remainder={remainder}, eligible={len(residuals)}"
            )
        if remainder > 0:
            # Deterministic epoch-varying systematic draw weighted by fractional residuals.
            rng = random.Random(self._seed + epoch * 999_983 + 17)
            order = list(range(len(residuals)))
            rng.shuffle(order)
            # Sort descending by (frac + tiny deterministic jitter) so higher-fraction groups
            # get priority while equal-fraction groups rotate fairly across epochs.
            total_frac = sum(frac for frac, _ in residuals)
            if total_frac <= _TOL:
                selected = [residuals[pos][1] for pos in order[:remainder]]
            else:
                # Systematic sampling over shuffled fractional weights guarantees exact expectation.
                step = total_frac / remainder
                offset = rng.uniform(0.0, step)
                selected = []
                acc = 0.0
                threshold = offset
                for pos in order:
                    frac, gid_idx = residuals[pos]
                    if frac <= 0.0:
                        continue
                    acc += frac
                    if acc + 1e-12 >= threshold and len(selected) < remainder:
                        selected.append(gid_idx)
                        threshold += step
                if len(selected) < remainder:
                    chosen_set = set(selected)
                    for pos in order:
                        gid_idx = residuals[pos][1]
                        if gid_idx not in chosen_set:
                            selected.append(gid_idx)
                            chosen_set.add(gid_idx)
                            if len(selected) == remainder:
                                break
            for gid_idx in selected:
                base_counts[gid_idx] += 1
        return base_counts

    def _draw_from_group_cycle(self, group_idx: int, start_pos: int, count: int) -> list[int]:
        """Draw ``count`` records with strict <= ceil(count/pool_len) per-epoch repeat bound.

        Every group member receives ``count // pool_len`` copies, plus the remaining
        ``count % pool_len`` slots advance round-robin through a fixed deterministic
        permutation of the group. This guarantees:
          1. Within any single epoch, no member appears more than ``ceil(count / pool_len)``
             times (strictly <= 2 when ``max_multi_repeat <= 2.0``).
          2. Across epochs, cumulative draw counts of any two members in the same group
             differ by at most 1 (zero random starvation or duplicate clustering).
        """

        pool = self._plan.group_indices[group_idx]
        pool_len = len(pool)
        if count == 0:
            return []
        if pool_len == 1:
            return [pool[0]] * count

        base_perm = list(pool)
        perm_rng = random.Random(self._seed * 131 + group_idx * 100_003)
        perm_rng.shuffle(base_perm)

        full_copies, remainder = divmod(count, pool_len)
        drawn: list[int] = base_perm * full_copies if full_copies else []
        offset = start_pos % pool_len
        for step in range(remainder):
            drawn.append(base_perm[(offset + step) % pool_len])
        return drawn

    def epoch_indices(self, epoch: int) -> list[int]:
        """Compute the exact deterministic IPF + bucketed microbatch indices for ``epoch``."""

        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        # Compute cumulative cycle offsets up to ``epoch`` deterministically (O(epoch * G), <1ms).
        offsets = [0] * len(self._plan.group_ids)
        for prior in range(epoch):
            prior_counts = self._epoch_group_counts(prior)
            for idx, count in enumerate(prior_counts):
                offsets[idx] += count

        counts_now = self._epoch_group_counts(epoch)
        selected: list[int] = []
        for idx, count in enumerate(counts_now):
            if count > 0:
                selected.extend(self._draw_from_group_cycle(idx, offsets[idx], count))

        if len(selected) != self._plan.epoch_size:
            raise RuntimeError(
                f"IPF sampler produced {len(selected)} indices, expected {self._plan.epoch_size}"
            )
        rng = random.Random(self._seed + epoch * 1_000_003)
        return _bucket_and_shuffle(
            selected,
            self._lengths,
            batch_size=self._batch_size,
            rng=rng,
        )

    def __iter__(self) -> Iterator[int]:
        indices = self.epoch_indices(self._epoch)
        self._epoch += 1
        return iter(indices)


class BucketedShuffledTrainingMixin:
    """Install BucketedShuffledSampler (or StratifiedIpfBucketedSampler) for training."""

    _use_length_sorted_eval: bool = True
    _ipf_plan: IpfSamplingPlan | None = None

    def _get_train_sampler(self, train_dataset: Any = None) -> Any:
        dataset = train_dataset if train_dataset is not None else self.train_dataset  # type: ignore[attr-defined]
        if dataset is None:
            raise RuntimeError("bucketed shuffled training requires a train dataset")
        length_column = self.args.length_column_name  # type: ignore[attr-defined]
        try:
            lengths = dataset[length_column]
        except (KeyError, TypeError) as error:
            raise RuntimeError(
                f"bucketed shuffled training requires dataset column {length_column!r}"
            ) from error
        seed = (
            self.args.data_seed  # type: ignore[attr-defined]
            if self.args.data_seed is not None  # type: ignore[attr-defined]
            else self.args.seed  # type: ignore[attr-defined]
        )
        if self._ipf_plan is not None:
            return StratifiedIpfBucketedSampler(
                plan=self._ipf_plan,
                lengths=lengths,
                batch_size=self.args.per_device_train_batch_size,  # type: ignore[attr-defined]
                seed=seed,
            )
        return BucketedShuffledSampler(
            lengths=lengths,
            batch_size=self.args.per_device_train_batch_size,  # type: ignore[attr-defined]
            seed=seed,
        )
