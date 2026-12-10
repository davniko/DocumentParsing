"""Sequential runner, per-run breakdown reporter, and post-RL merge gate for R34 v2i RL runs.

Workflow:
  1. Preflight-validates both v2i deployment configs (`Span-DPO b64-v2i` and `GRPO b64-v2i`).
  2. Runs each training config sequentially via `document_ocr.training.cli grpo` with live
     terminal streaming and prints an immediate step-progression + peak-per-metric breakdown
     right after each run finishes.
  3. Prints a side-by-side comparison table and writes the combined JSON summary.
  4. Runs the formalized SFT-anchored Task-Vector SLERP / Orthogonal Additive merge audit
     (`scripts/evaluate_r34_rl_merge.py`) across the two best checkpoints and exports the
     merged checkpoint automatically if it passes the fail-closed promotion gate.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import run_r34_v2h_rl_shootout as _runner  # noqa: E402

DEFAULT_V2I_CONFIGS: tuple[str, ...] = (
    "configs/training/deployment/r34_dr_grpo_span_dpo_v2i_unseen_local.yaml",
    "configs/training/deployment/r34_dr_grpo_greedy_rlvr_v2i_unseen_local.yaml",
)
DEFAULT_V2I_SUMMARY_OUT = "artifacts/kie-training/r34-v2i-rl-shootout-summary.json"
DEFAULT_V2I_MERGE_REPORT = "artifacts/kie-training/r34-v2i-rl-merge-report.json"
DEFAULT_V2I_MERGE_EXPORT = "artifacts/kie-training/r34-v2i-rl-merge-best"


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _read_sft_adapter_path(config_path: Path) -> Path:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}")
    raw_sft = str((payload.get("init") or {}).get("sft_adapter_path") or "").strip()
    if not raw_sft:
        raise ValueError(f"Missing init.sft_adapter_path in {config_path}")
    return _resolve_path(raw_sft)


def _run_post_rl_merge(
    *,
    summary_path: Path,
    eval_config_path: Path,
    report_out: Path,
    export_dir: Path,
    full_grid: bool,
) -> int:
    if not summary_path.is_file():
        raise FileNotFoundError(f"Expected shootout summary JSON at {summary_path}")
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    runs: list[dict[str, Any]] = list(summary.get("runs") or [])
    if len(runs) < 2:
        print(
            f"[post-merge] skipping merge: expected >=2 completed runs, found {len(runs)}.",
            flush=True,
        )
        return 0

    run_a, run_b = runs[0], runs[1]
    ckpt_a = str(run_a.get("best_checkpoint") or "").strip()
    ckpt_b = str(run_b.get("best_checkpoint") or "").strip()
    if not ckpt_a or not ckpt_b:
        raise RuntimeError(
            f"Cannot run post-RL merge: missing best_checkpoint ({ckpt_a!r}, {ckpt_b!r})"
        )

    sft_adapter = _read_sft_adapter_path(eval_config_path)
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts/evaluate_r34_rl_merge.py"),
        "--eval-config",
        str(eval_config_path),
        "--sft-adapter",
        str(sft_adapter),
        "--parent-a",
        ckpt_a,
        "--parent-b",
        ckpt_b,
        "--label-a",
        str(run_a.get("run_id") or "RunA")[:24],
        "--label-b",
        str(run_b.get("run_id") or "RunB")[:24],
        "--report-out",
        str(report_out),
        "--export-best-dir",
        str(export_dir),
    ]
    if full_grid:
        cmd.append("--full-grid")

    env = _runner._build_subprocess_env()
    print(
        f"\n>>> [POST-RL MERGE] evaluating SLERP & 0.7+0.7 on {ckpt_a} + {ckpt_b} <<<",
        flush=True,
    )
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
    return int(res.returncode)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run R34 v2i RL configs sequentially with breakdowns and post-RL merge gate."
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=list(DEFAULT_V2I_CONFIGS),
        help="Ordered list of v2i Span-DPO / GRPO YAML configs to execute sequentially.",
    )
    parser.add_argument(
        "--summary-out",
        default=DEFAULT_V2I_SUMMARY_OUT,
        help="Output path for the combined JSON summary report.",
    )
    parser.add_argument(
        "--merge-report-out",
        default=DEFAULT_V2I_MERGE_REPORT,
        help="Output path for the post-RL merge evaluation JSON report.",
    )
    parser.add_argument(
        "--merge-export-dir",
        default=DEFAULT_V2I_MERGE_EXPORT,
        help="Directory to export the winning merged checkpoint if the fail-closed gate passes.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Skip training and print breakdowns from existing completed manifest.json files.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate all configs via `cli validate-grpo-config` and exit without training.",
    )
    parser.add_argument(
        "--skip-merge",
        action="store_true",
        help="Skip the post-RL task-vector merge evaluation after both training runs finish.",
    )
    parser.add_argument(
        "--full-merge-grid",
        action="store_true",
        help="Evaluate asymmetric SLERP tilts (t=0.35, 0.65) in addition to SLERP(0.5) & 0.7+0.7.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="If a run exits non-zero, record the error and continue to remaining configs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    forwarded = ["--configs", *args.configs, "--summary-out", args.summary_out]
    if args.summary_only:
        forwarded.append("--summary-only")
    if args.validate_only:
        forwarded.append("--validate-only")
    if args.continue_on_error:
        forwarded.append("--continue-on-error")

    rc = _runner.main(forwarded)
    if rc != 0 or args.validate_only or args.skip_merge:
        return rc

    # Use the second config (GRPO, trainable spatial) as the evaluation harness for merging.
    eval_cfg = _resolve_path(args.configs[-1])
    return _run_post_rl_merge(
        summary_path=_resolve_path(args.summary_out),
        eval_config_path=eval_cfg,
        report_out=_resolve_path(args.merge_report_out),
        export_dir=_resolve_path(args.merge_export_dir),
        full_grid=args.full_merge_grid,
    )


if __name__ == "__main__":
    raise SystemExit(main())
