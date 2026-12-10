"""Sequential runner, per-run breakdown reporter, and post-RL merge gate for R34 v2j proof runs.

Workflow:
  1. Preflight-validates both v2j deployment configs (`Span-DPO r16 b64-v2j` and
     `GRPO r16 b64-v2j`).
  2. Runs each training config sequentially via `document_ocr.training.cli grpo` with live
     terminal streaming and prints an immediate step-progression + peak-per-metric breakdown
     right after each run finishes.
  3. Prints a side-by-side comparison table and writes the combined JSON summary.
  4. Runs the formalized exact full-matrix SFT-anchored Task-Vector SLERP / Orthogonal Additive
     merge audit (`scripts/evaluate_r34_rl_merge.py`) across the two best fresh-r16 checkpoints
     and exports a lossless fused single serving PEFT adapter (`r=96`) + `spatial-encoder/`
     automatically if it passes the fail-closed promotion gate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import run_r34_v2h_rl_shootout as _runner  # noqa: E402
from scripts import run_r34_v2i_rl_shootout as _v2i_runner  # noqa: E402

DEFAULT_V2J_CONFIGS: tuple[str, ...] = (
    "configs/training/deployment/r34_dr_grpo_span_dpo_v2j_unseen_local.yaml",
    "configs/training/deployment/r34_dr_grpo_greedy_rlvr_v2j_unseen_local.yaml",
)
DEFAULT_V2J_SUMMARY_OUT = "artifacts/kie-training/r34-v2j-rl-shootout-summary.json"
DEFAULT_V2J_MERGE_REPORT = "artifacts/kie-training/r34-v2j-rl-merge-report.json"
DEFAULT_V2J_MERGE_EXPORT = "artifacts/kie-training/r34-v2j-rl-merge-best"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run R34 v2j RL proof-run configs sequentially with breakdowns and merge gate."
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=list(DEFAULT_V2J_CONFIGS),
        help="Ordered list of v2j Span-DPO / GRPO YAML configs to execute sequentially.",
    )
    parser.add_argument(
        "--summary-out",
        default=DEFAULT_V2J_SUMMARY_OUT,
        help="Output path for the combined JSON summary report.",
    )
    parser.add_argument(
        "--merge-report-out",
        default=DEFAULT_V2J_MERGE_REPORT,
        help="Output path for the post-RL merge evaluation JSON report.",
    )
    parser.add_argument(
        "--merge-export-dir",
        default=DEFAULT_V2J_MERGE_EXPORT,
        help="Directory to export the winning lossless fused serving adapter if gate passes.",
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
        help="Skip the post-RL exact task-vector merge evaluation after both runs finish.",
    )
    parser.add_argument(
        "--full-merge-grid",
        action="store_true",
        help="Evaluate asymmetric SLERP tilts (t=0.35, 0.65) alongside SLERP(0.5) & 0.7+0.7.",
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

    eval_cfg = _v2i_runner._resolve_path(args.configs[-1])
    return _v2i_runner._run_post_rl_merge(
        summary_path=_v2i_runner._resolve_path(args.summary_out),
        eval_config_path=eval_cfg,
        report_out=_v2i_runner._resolve_path(args.merge_report_out),
        export_dir=_v2i_runner._resolve_path(args.merge_export_dir),
        full_grid=args.full_merge_grid,
    )


if __name__ == "__main__":
    raise SystemExit(main())
