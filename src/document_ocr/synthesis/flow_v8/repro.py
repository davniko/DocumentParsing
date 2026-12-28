"""Reproducibility, pinned model bundles, isolated RNG substreams, and disposition traces.

Prevents three verified engineering bugs:
1. Silent cross-version checkpoint mixing (independent optional CLI flags falling back to
   unsuffixed V8.0 artifacts).
2. Shared-RNG phase shifts between layout geometry and Clerk formatting (`case219`).
3. Silent packet loss or silent exhaustion returns without explicit disposition accounting.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

FLOW_V8_CONTRACT_VERSION = "flow_v8_physical_contract_v1"

BundleVersion = Literal["v8.0", "v8.3"]
DispositionStatus = Literal[
    "accepted",
    "rejected_topology",
    "rejected_coherence",
    "rejected_clerk",
    "rejected_conservation",
    "rejected_gate0",
]

KNOWN_FLOW_BUNDLES: Mapping[str, tuple[str, str, str]] = {
    "v8.0": (
        "artifacts/flow_v8/stage1_topo_lm/best_topo_lm.pt",
        "artifacts/flow_v8/stage2_flow_dit/best_flow_full_multipage.pt",
        "artifacts/flow_v8/dataset_r38_v8",
    ),
    "v8.3": (
        "artifacts/flow_v8/stage1_topo_lm_v8_3/best_topo_lm.pt",
        "artifacts/flow_v8/stage2_flow_dit_v8_3/best_flow_full_multipage.pt",
        "artifacts/flow_v8/dataset_r38_v8_3",
    ),
}

# Immutable release receipts in topology, geometry, compiled split order. The
# directory digest includes the optional compilation metadata when present.
_RELEASE_SHA256 = {
    "v8.0": (
        "b24ec0d761d2a93ca7d41c11020e98188edd8b479b468674359eb0ce6cb35191",
        "1f623f08f67224285349cdc3af6890368e02da0be55cc9bd6b79d4a266e594cb",
        "b9023102ddbd3f4d46642dfa72dadf962e9ad37a465190b10ab348065274543d",
    ),
    "v8.3": (
        "facd32093902945f2f0f33f60ae8a11ecfda5e4bae7a470c62117e68282f718e",
        "547dfc4549acf1f867061b96f10d31ae394f4001b9dd9b9999dfd17e2dcfdd1a",
        "ecf27db604275f5beedd38f0ea9730aff2ebadc61f13b970e718f2e154d1ba06",
    ),
}


def sha256_file(path: Path) -> str:
    """Return full lowercase hex SHA-256 digest of `path`."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dataset_dir(dataset_dir: Path) -> str:
    """Compute a deterministic SHA-256 digest over a compiled Flow V8 dataset directory."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Compiled Flow V8 dataset directory not found: {dataset_dir}")
    h = hashlib.sha256()
    required = ("train_pages.jsonl", "val_pages.jsonl")
    optional = ("manifest.json", "compile_summary.json", "stats.json")
    for name in required:
        fp = dataset_dir / name
        if not fp.is_file():
            raise FileNotFoundError(
                f"Compiled Flow V8 dataset {dataset_dir} is missing required file {name!r}"
            )
        h.update(f"{name}:{sha256_file(fp)}\n".encode("ascii"))
    for name in optional:
        fp = dataset_dir / name
        if fp.is_file():
            h.update(f"{name}:{sha256_file(fp)}\n".encode("ascii"))
    return h.hexdigest()


def derive_sub_rng(base_seed: int, namespace: str, *parts: object) -> random.Random:
    """Derive a deterministic, isolated `random.Random` substream for one semantic component.

    Guarantees that random draws consumed by one section (e.g., cover layout geometry or
    party formatting) NEVER shift the RNG phase of an unrelated downstream section (e.g.,
    cargo row spacing or freight table formatting).
    """
    key = "|".join([str(int(base_seed)), str(namespace), *(str(p) for p in parts)])
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, byteorder="big", signed=False))


@dataclass(frozen=True, slots=True)
class PinnedFlowBundle:
    """Immutable, SHA-256-verified triple of `(topo_lm, flow_dit, compiled_dataset)`."""

    bundle_version: str
    topo_lm_path: Path
    topo_lm_sha256: str
    flow_dit_path: Path
    flow_dit_sha256: str
    dataset_dir: Path
    dataset_manifest_sha256: str
    contract_version: str = FLOW_V8_CONTRACT_VERSION

    def verify(self) -> None:
        """Check the files immediately before use, even for an older saved receipt."""
        current = resolve_pinned_flow_bundle(
            bundle_version=None if self.bundle_version == "custom" else self.bundle_version,
            topo_lm_path=self.topo_lm_path,
            flow_dit_path=self.flow_dit_path,
            dataset_dir=self.dataset_dir,
        )
        if current != self:
            raise ValueError("Flow bundle changed since pinning or receipt is inconsistent")

    def to_dict(self) -> dict[str, str]:
        return {
            "bundle_version": self.bundle_version,
            "contract_version": self.contract_version,
            "topo_lm_path": str(self.topo_lm_path),
            "topo_lm_sha256": self.topo_lm_sha256,
            "flow_dit_path": str(self.flow_dit_path),
            "flow_dit_sha256": self.flow_dit_sha256,
            "dataset_dir": str(self.dataset_dir),
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
        }


def resolve_pinned_flow_bundle(
    *,
    bundle_version: str | None = None,
    topo_lm_path: Path | str | None = None,
    flow_dit_path: Path | str | None = None,
    dataset_dir: Path | str | None = None,
    repo_root: Path | None = None,
) -> PinnedFlowBundle:
    """Resolve and hash a pinned Flow V8 artifact triple with zero silent mixing.

    Rules:
    - A named release must match its recorded content, including when moved.
    - For custom weights, specify all three paths and omit the release name.
    - Partial path overrides without a complete triple raise `ValueError` loudly so a V8.3
      checkpoint can never silently pair with a V8.0 dataset or vice versa.
    """
    root = Path(repo_root) if repo_root is not None else Path.cwd()
    explicit_paths = (topo_lm_path, flow_dit_path, dataset_dir)
    n_explicit = sum(p is not None for p in explicit_paths)

    if bundle_version is not None:
        key = str(bundle_version).strip().lower()
        if key not in KNOWN_FLOW_BUNDLES:
            raise ValueError(
                f"Unknown Flow V8 bundle_version={bundle_version!r}; "
                f"expected one of {sorted(KNOWN_FLOW_BUNDLES)}"
            )
        if n_explicit not in (0, 3):
            raise ValueError(
                "Partial path overrides alongside --bundle-version are forbidden to prevent "
                "cross-version artifact mixing; specify either --bundle-version alone or all "
                "three explicit paths (--topo-ckpt, --flow-ckpt, --compiled-dataset-dir)."
            )
        if n_explicit == 0:
            rel_topo, rel_flow, rel_ds = KNOWN_FLOW_BUNDLES[key]
            t_path = (root / rel_topo).resolve()
            f_path = (root / rel_flow).resolve()
            d_path = (root / rel_ds).resolve()
        else:
            t_path = Path(topo_lm_path).resolve()  # type: ignore[arg-type]
            f_path = Path(flow_dit_path).resolve()  # type: ignore[arg-type]
            d_path = Path(dataset_dir).resolve()  # type: ignore[arg-type]
        resolved_version = key
    else:
        if n_explicit != 3:
            raise ValueError(
                "Must specify either bundle_version ('v8.0' or 'v8.3') OR ALL THREE explicit "
                "paths (topo_lm_path, flow_dit_path, dataset_dir); partial flags with silent "
                "V8.0 defaults are forbidden."
            )
        t_path = Path(topo_lm_path).resolve()  # type: ignore[arg-type]
        f_path = Path(flow_dit_path).resolve()  # type: ignore[arg-type]
        d_path = Path(dataset_dir).resolve()  # type: ignore[arg-type]
        resolved_version = "custom"

    if not t_path.is_file():
        raise FileNotFoundError(f"Stage-1 TopoLM checkpoint not found: {t_path}")
    if not f_path.is_file():
        raise FileNotFoundError(f"Stage-2 FlowDiT checkpoint not found: {f_path}")
    digests = (sha256_file(t_path), sha256_file(f_path), sha256_dataset_dir(d_path))
    if resolved_version != "custom":
        expected = _RELEASE_SHA256[resolved_version]
        changed = [
            label
            for label, digest, pin in zip(
                ("topology", "geometry", "dataset"), digests, expected, strict=True
            )
            if digest != pin
        ]
        if changed:
            raise ValueError(
                f"Flow {resolved_version} SHA-256 mismatch for {', '.join(changed)}. "
                "For a custom bundle supply all three paths without a version."
            )
    return PinnedFlowBundle(
        bundle_version=resolved_version,
        topo_lm_path=t_path,
        topo_lm_sha256=digests[0],
        flow_dit_path=f_path,
        flow_dit_sha256=digests[1],
        dataset_dir=d_path,
        dataset_manifest_sha256=digests[2],
    )


@dataclass(frozen=True, slots=True)
class TopologyDraw:
    """One generation attempt. Unassembled or unparseable draws have no column counts."""

    sample: int
    seed: int
    decode_attempt: int
    cargo_cols: int | None
    freight_cols: int | None
    has_freight_grid: bool | None
    reject_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample": self.sample,
            "seed": self.seed,
            "decode_attempt": self.decode_attempt,
            "cargo_cols": self.cargo_cols,
            "freight_cols": self.freight_cols,
            "has_freight_grid": self.has_freight_grid,
            "reject_reasons": list(self.reject_reasons),
        }


@dataclass(slots=True)
class CoverAttempt:
    """One initial or repair round with its decoded proposals and realized table plans."""

    round_index: int
    topology_seed: int
    topology_samples: int = 1
    conditioning_density: str | None = None
    effective_density: str | None = None
    flow_seed: int | None = None
    batch_index: int | None = None
    error: str = ""
    hard_reject_reasons: list[str] = field(default_factory=list)
    soft_warnings: list[str] = field(default_factory=list)
    topology_draws: list[TopologyDraw] = field(default_factory=list)
    effective_cargo_cols: int | None = None
    effective_freight_cols: int | None = None
    effective_freight_grid: bool | None = None
    freight_originals_above_route: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "topology_seed": self.topology_seed,
            "topology_samples": self.topology_samples,
            "topology_draws": [draw.to_dict() for draw in self.topology_draws],
            "effective_cargo_cols": self.effective_cargo_cols,
            "effective_freight_cols": self.effective_freight_cols,
            "effective_freight_grid": self.effective_freight_grid,
            "freight_originals_above_route": self.freight_originals_above_route,
            "conditioning_density": self.conditioning_density,
            "effective_density": self.effective_density,
            "flow_seed": self.flow_seed,
            "batch_index": self.batch_index,
            "error": self.error,
            "hard_reject_reasons": list(self.hard_reject_reasons),
            "soft_warnings": list(self.soft_warnings),
        }


@dataclass(slots=True)
class PacketDispositionRecord:
    """Explicit lifecycle accounting for one requested synthetic document packet."""

    packet_id: str
    seed: int
    topology_mode: str
    requested_form_style: str
    effective_form_style: str | None
    requested_density: str
    effective_density: str | None
    requested_freight_grid: bool
    cover_attempts: list[CoverAttempt] = field(default_factory=list)
    selected_round: int | None = None
    disposition: DispositionStatus = "accepted"
    hard_reject_reasons: list[str] = field(default_factory=list)
    soft_warnings: list[str] = field(default_factory=list)
    detail: str = ""

    @property
    def topo_attempts(self) -> int:
        return sum(a.topology_samples for a in self.cover_attempts)

    @property
    def coherence_attempts(self) -> int:
        return len(self.cover_attempts)

    def to_dict(self) -> dict[str, Any]:
        selected = (
            self.cover_attempts[self.selected_round] if self.selected_round is not None else None
        )
        return {
            "packet_id": self.packet_id,
            "seed": self.seed,
            "topology_mode": self.topology_mode,
            "requested_form_style": self.requested_form_style,
            "effective_form_style": self.effective_form_style,
            "requested_density": self.requested_density,
            "effective_density": self.effective_density,
            "requested_freight_grid": self.requested_freight_grid,
            "effective_freight_grid": selected.effective_freight_grid if selected else None,
            "effective_cargo_cols": selected.effective_cargo_cols if selected else None,
            "effective_freight_cols": selected.effective_freight_cols if selected else None,
            "topo_attempts": self.topo_attempts,
            "coherence_attempts": self.coherence_attempts,
            "cover_attempts": [a.to_dict() for a in self.cover_attempts],
            "selected_round": self.selected_round,
            "disposition": self.disposition,
            "hard_reject_reasons": list(self.hard_reject_reasons),
            "soft_warnings": list(self.soft_warnings),
            "detail": self.detail,
        }


@dataclass(slots=True)
class PacketDispositionTrace:
    """Aggregate disposition funnel across a synthesis batch (zero silent packet drops)."""

    records: list[PacketDispositionRecord] = field(default_factory=list)

    def add(self, rec: PacketDispositionRecord) -> None:
        self.records.append(rec)

    def summary(self) -> dict[str, Any]:
        disp_counts = Counter(r.disposition for r in self.records)
        mode_counts = Counter(r.topology_mode for r in self.records)
        hard_counts: Counter[str] = Counter()
        attempt_counts: Counter[str] = Counter()
        attempt_errors = 0
        soft_counts: Counter[str] = Counter()
        density_relaxed = 0
        total_topo_attempts = 0
        total_coh_attempts = 0
        draw_count = 0
        draw_reasons: Counter[str] = Counter()
        observed_pairs = 0
        chosen_pairs = 0
        requested_grids = 0
        fulfilled_grids = 0
        mismatched_grid_requests = 0
        selected_cargo: Counter[str] = Counter()
        selected_freight: Counter[str] = Counter()
        for r in self.records:
            requested_grids += r.requested_freight_grid
            # Selection happens before downstream Clerk and conservation decisions.
            if r.selected_round is not None:
                winner = r.cover_attempts[r.selected_round]
                selected_cargo[str(winner.effective_cargo_cols)] += 1
                selected_freight[str(winner.effective_freight_cols)] += 1
                if winner.effective_freight_grid != r.requested_freight_grid:
                    mismatched_grid_requests += 1
                elif r.requested_freight_grid:
                    fulfilled_grids += 1
            total_topo_attempts += r.topo_attempts
            total_coh_attempts += r.coherence_attempts
            if r.effective_density is not None and r.requested_density != r.effective_density:
                density_relaxed += 1
            for attempt in r.cover_attempts:
                attempt_counts.update(attempt.hard_reject_reasons)
                attempt_errors += bool(attempt.error)
                draw_count += len(attempt.topology_draws)
                for draw in attempt.topology_draws:
                    draw_reasons.update(draw.reject_reasons)
                if attempt.freight_originals_above_route:
                    observed_pairs += 1
                    chosen_pairs += r.selected_round == attempt.round_index
            for hr in r.hard_reject_reasons:
                hard_counts[hr] += 1
            for sw in r.soft_warnings:
                soft_counts[sw] += 1
        n = len(self.records)
        return {
            "total_packets": n,
            "dispositions": dict(disp_counts),
            "topology_modes": dict(mode_counts),
            "density_relaxed_packets": density_relaxed,
            "mean_topo_attempts": round(total_topo_attempts / max(1, n), 3),
            "mean_coherence_attempts": round(total_coh_attempts / max(1, n), 3),
            "hard_reject_reasons": dict(hard_counts.most_common()),
            "attempt_hard_reject_reasons": dict(attempt_counts.most_common()),
            "attempt_topology_errors": attempt_errors,
            "topology_draws": draw_count,
            "topology_draw_reject_reasons": dict(draw_reasons.most_common()),
            "attempts_freight_originals_above_route": observed_pairs,
            "selected_freight_originals_above_route": chosen_pairs,
            "requested_freight_grids": requested_grids,
            "fulfilled_freight_grids": fulfilled_grids,
            "selected_freight_grid_mismatches": mismatched_grid_requests,
            "selected_cargo_columns": dict(sorted(selected_cargo.items())),
            "selected_freight_columns": dict(sorted(selected_freight.items())),
            "soft_warnings": dict(soft_counts.most_common()),
        }


__all__ = [
    "FLOW_V8_CONTRACT_VERSION",
    "KNOWN_FLOW_BUNDLES",
    "BundleVersion",
    "CoverAttempt",
    "DispositionStatus",
    "PacketDispositionRecord",
    "PacketDispositionTrace",
    "PinnedFlowBundle",
    "TopologyDraw",
    "derive_sub_rng",
    "resolve_pinned_flow_bundle",
    "sha256_dataset_dir",
    "sha256_file",
]
