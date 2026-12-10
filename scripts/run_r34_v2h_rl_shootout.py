"""Sequential runner & metric breakdown reporter for R34 v2h RL runs (Span-DPO + Greedy Dr. GRPO).

Validates every config upfront, runs each config sequentially via `document_ocr.training.cli grpo`
with live terminal streaming, prints an immediate per-run breakdown (step progression + best
checkpoint + peak per-metric table) after each run finishes, and writes a final side-by-side
comparison summary after all runs complete.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS: tuple[str, ...] = (
    "configs/training/deployment/r34_dr_grpo_span_dpo_v2h_unseen_local.yaml",
    "configs/training/deployment/r34_dr_grpo_greedy_rlvr_v2h_unseen_local.yaml",
)
DEFAULT_SUMMARY_OUT = "artifacts/kie-training/r34-v2h-rl-shootout-summary.json"

TRACKED_METRICS: tuple[tuple[str, str], ...] = (
    ("extraction_composite_f1", "CompF1"),
    ("field_value_f1", "FieldF1"),
    ("field_value_precision", "FieldP"),
    ("field_value_recall", "FieldR"),
    ("cargo_relation_f1", "RelF1"),
    ("cargo_relation_exact_match", "RelEM"),
    ("category_value_f1", "CatF1"),
    ("canonical_exact_match", "ExactEM"),
    ("json_valid", "JSON"),
    ("schema_valid", "Schm"),
)


@dataclass(frozen=True, slots=True)
class RunSpec:
    """Resolved config path and expected manifest output location for one GRPO/DPO run."""

    config_path: Path
    run_id: str
    output_dir: Path
    best_metric_name: str

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / self.run_id / "manifest.json"


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _load_run_spec(raw_config_path: str) -> RunSpec:
    config_path = _resolve_path(raw_config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"GRPO config not found: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}")
    run_block = payload.get("run") or {}
    eval_block = payload.get("evaluation") or {}
    run_id = str(run_block.get("run_id") or "").strip()
    output_dir_raw = str(run_block.get("output_dir") or "").strip()
    if not run_id or not output_dir_raw:
        raise ValueError(f"Missing run.run_id or run.output_dir in {config_path}")
    best_metric_name = str(eval_block.get("metric_for_best_model") or "extraction_composite_f1")
    return RunSpec(
        config_path=config_path,
        run_id=run_id,
        output_dir=_resolve_path(output_dir_raw),
        best_metric_name=best_metric_name,
    )


def _format_duration(seconds: float) -> str:
    total_s = max(0, round(seconds))
    hours, rem = divmod(total_s, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes > 0:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _build_subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    src_dir = str(PROJECT_ROOT / "src")
    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p]
    if src_dir not in parts:
        env["PYTHONPATH"] = os.pathsep.join([src_dir, *parts]) if parts else src_dir
    return env


def _validate_config(spec: RunSpec, env: dict[str, str]) -> None:
    cmd = [
        sys.executable,
        "-m",
        "document_ocr.training.cli",
        "validate-grpo-config",
        "--config",
        str(spec.config_path),
    ]
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Config validation failed for {spec.config_path} (rc={res.returncode}):\n"
            f"{res.stdout}\n{res.stderr}"
        )


def _extract_run_summary(spec: RunSpec) -> dict[str, Any]:
    if not spec.manifest_path.is_file():
        raise FileNotFoundError(
            f"Expected completed manifest at {spec.manifest_path}, but file does not exist."
        )
    manifest = json.loads(spec.manifest_path.read_text(encoding="utf-8"))
    eval_history: list[dict[str, Any]] = list(manifest.get("eval_history") or [])
    if not eval_history:
        raise ValueError(f"Manifest {spec.manifest_path} contains an empty eval_history.")

    baseline_entry = next((row for row in eval_history if int(row.get("step", -1)) == 0), None)
    trained_entries = [row for row in eval_history if int(row.get("step", -1)) > 0]
    candidate_entries = trained_entries if trained_entries else eval_history

    metric_key = str(manifest.get("best_metric_name") or spec.best_metric_name)
    best_entry = max(
        candidate_entries,
        key=lambda row: float((row.get("metrics") or {}).get(metric_key, float("-inf"))),
    )
    best_step = int(best_entry["step"])
    best_metrics = dict(best_entry.get("metrics") or {})
    baseline_metrics = dict(baseline_entry.get("metrics") or {}) if baseline_entry else {}

    peak_by_metric: dict[str, dict[str, Any]] = {}
    for m_key, m_label in TRACKED_METRICS:
        valid_rows = [
            row for row in candidate_entries if m_key in (row.get("metrics") or {})
        ]
        if not valid_rows:
            continue
        top_row = max(valid_rows, key=lambda r: float(r["metrics"][m_key]))
        top_val = float(top_row["metrics"][m_key])
        base_val = (
            float(baseline_metrics[m_key]) if m_key in baseline_metrics else None
        )
        peak_by_metric[m_key] = {
            "label": m_label,
            "best_value": round(top_val, 6),
            "best_step": int(top_row["step"]),
            "baseline_value": round(base_val, 6) if base_val is not None else None,
            "delta_vs_baseline": (
                round(top_val - base_val, 6) if base_val is not None else None
            ),
        }

    return {
        "run_id": str(manifest.get("run_id") or spec.run_id),
        "config_path": str(spec.config_path),
        "manifest_path": str(spec.manifest_path),
        "status": str(manifest.get("status") or "unknown"),
        "duration_seconds": float(manifest.get("duration_seconds") or 0.0),
        "global_steps": int(manifest.get("global_steps") or 0),
        "total_rollouts": int(manifest.get("total_rollouts") or 0),
        "skipped_zero_variance_groups": int(manifest.get("skipped_zero_variance_groups") or 0),
        "loop_stopped_rollouts": int(manifest.get("loop_stopped_rollouts") or 0),
        "best_metric_name": metric_key,
        "best_step": best_step,
        "best_metric_value": float(best_metrics.get(metric_key, 0.0)),
        "best_checkpoint": manifest.get("best_checkpoint"),
        "baseline_metrics": baseline_metrics,
        "best_step_metrics": best_metrics,
        "peak_by_metric": peak_by_metric,
        "eval_history": eval_history,
    }


def _print_run_breakdown(summary: dict[str, Any], index: int, total: int) -> None:
    banner = "=" * 96
    dur_str = _format_duration(summary["duration_seconds"])
    print(f"\n{banner}")
    print(
        f"[RUN {index}/{total} BREAKDOWN] {summary['run_id']} | status={summary['status']} | "
        f"steps={summary['global_steps']} | duration={dur_str}"
    )
    print(
        f"  best_step={summary['best_step']} | "
        f"{summary['best_metric_name']}={summary['best_metric_value']:.4f} | "
        f"rollouts={summary['total_rollouts']} | skip={summary['skipped_zero_variance_groups']} | "
        f"loops={summary['loop_stopped_rollouts']}"
    )
    print(f"  best_checkpoint: {summary['best_checkpoint']}")
    print(banner)

    base = summary["baseline_metrics"]
    base_comp = (
        float(base["extraction_composite_f1"]) if "extraction_composite_f1" in base else None
    )

    print("  Eval Progression:")
    print(
        "   Step |  CompF1 ( dComp ) | FieldF1 |  RelF1  |  RelEM  |  CatF1  "
        "| ExactEM |  JSON  |  Schm "
    )
    print("   " + "-" * 90)
    for row in summary["eval_history"]:
        step = int(row["step"])
        m = row.get("metrics") or {}
        comp = float(m.get("extraction_composite_f1", 0.0))
        dcomp_str = f"{comp - base_comp:+.4f}" if base_comp is not None else "   n/a "
        marker = " *BEST*" if step == summary["best_step"] else ""
        print(
            f"   {step:4d} | {comp:7.4f} ({dcomp_str}) | "
            f"{float(m.get('field_value_f1', 0.0)):7.4f} | "
            f"{float(m.get('cargo_relation_f1', 0.0)):7.4f} | "
            f"{float(m.get('cargo_relation_exact_match', 0.0)):7.4f} | "
            f"{float(m.get('category_value_f1', 0.0)):7.4f} | "
            f"{float(m.get('canonical_exact_match', 0.0)):7.4f} | "
            f"{float(m.get('json_valid', 0.0)):6.4f} | "
            f"{float(m.get('schema_valid', 0.0)):6.4f}{marker}"
        )

    print("\n  Best Observed Value Per Individual Metric (trained steps > 0):")
    print("   Metric  |  Peak   | @Step | Baseline |  Delta ")
    print("   " + "-" * 48)
    for m_key, _ in TRACKED_METRICS:
        info = summary["peak_by_metric"].get(m_key)
        if not info:
            continue
        b_val = info["baseline_value"]
        b_str = f"{b_val:8.4f}" if b_val is not None else "     n/a"
        d_str = (
            f"{info['delta_vs_baseline']:+7.4f}"
            if info["delta_vs_baseline"] is not None
            else "    n/a"
        )
        print(
            f"   {info['label']:7s} | {info['best_value']:7.4f} | {info['best_step']:5d} | "
            f"{b_str} | {d_str}"
        )
    print(banner, flush=True)


def _print_final_comparison(summaries: list[dict[str, Any]], total_wall_s: float) -> None:
    banner = "#" * 104
    print(f"\n{banner}")
    print(
        f"[ALL RUNS COMPLETE] {len(summaries)} runs finished | "
        f"total_wall={_format_duration(total_wall_s)}"
    )
    print(banner)
    print(
        f"{'Run ID':42s} | {'Best@':5s} | {'CompF1':7s} | {'dComp':7s} | "
        f"{'FieldF1':7s} | {'RelF1':7s} | {'CatF1':7s} | {'Wall':8s}"
    )
    print("-" * 104)
    ranked = sorted(summaries, key=lambda s: float(s["best_metric_value"]), reverse=True)
    for idx, s in enumerate(ranked):
        m = s["best_step_metrics"]
        base = s["baseline_metrics"]
        comp = float(m.get("extraction_composite_f1", 0.0))
        dcomp = (
            f"{comp - float(base['extraction_composite_f1']):+.4f}"
            if "extraction_composite_f1" in base
            else "   n/a "
        )
        tag = " <#1" if idx == 0 else ""
        print(
            f"{s['run_id'][:42]:42s} | s{s['best_step']:<4d} | {comp:7.4f} | {dcomp:>7s} | "
            f"{float(m.get('field_value_f1', 0.0)):7.4f} | "
            f"{float(m.get('cargo_relation_f1', 0.0)):7.4f} | "
            f"{float(m.get('category_value_f1', 0.0)):7.4f} | "
            f"{_format_duration(s['duration_seconds']):>8s}{tag}"
        )
    print("\nBest Checkpoints:")
    for s in ranked:
        print(
            f"  - {s['run_id']} (s{s['best_step']}, CompF1={s['best_metric_value']:.4f}): "
            f"{s['best_checkpoint']}"
        )
    print(banner, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run R34 v2h RL configs sequentially with per-run & comparative breakdowns."
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=list(DEFAULT_CONFIGS),
        help="Ordered list of GRPO/Span-DPO YAML configs to execute sequentially.",
    )
    parser.add_argument(
        "--summary-out",
        default=DEFAULT_SUMMARY_OUT,
        help="Output path for the combined JSON summary report.",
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
        "--continue-on-error",
        action="store_true",
        help="If a run exits non-zero, record the error and continue to remaining configs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    specs = [_load_run_spec(cfg) for cfg in args.configs]
    env = _build_subprocess_env()

    if not args.summary_only:
        print(f"[preflight] validating {len(specs)} configs before launch...", flush=True)
        for spec in specs:
            _validate_config(spec, env)
            print(f"  OK: {spec.run_id} ({spec.config_path})", flush=True)
        if args.validate_only:
            print("[preflight] all configs valid (--validate-only exiting 0).", flush=True)
            return 0

    started_all = time.perf_counter()
    summaries: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for idx, spec in enumerate(specs, start=1):
        if not args.summary_only:
            print(
                f"\n>>> [LAUNCH {idx}/{len(specs)}] {spec.run_id} "
                f"({spec.config_path}) <<<",
                flush=True,
            )
            cmd = [
                sys.executable,
                "-m",
                "document_ocr.training.cli",
                "grpo",
                "--config",
                str(spec.config_path),
            ]
            run_res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
            if run_res.returncode != 0:
                msg = f"Run {spec.run_id!r} failed with exit code {run_res.returncode}."
                failures.append({"run_id": spec.run_id, "exit_code": run_res.returncode})
                print(f"[ERROR] {msg}", file=sys.stderr, flush=True)
                if not args.continue_on_error:
                    return int(run_res.returncode)
                continue

        summary = _extract_run_summary(spec)
        summaries.append(summary)
        _print_run_breakdown(summary, index=idx, total=len(specs))

    total_wall = time.perf_counter() - started_all
    if summaries:
        _print_final_comparison(summaries, total_wall_s=total_wall)
        summary_out = _resolve_path(args.summary_out)
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "total_wall_seconds": round(total_wall, 2),
            "runs": summaries,
            "failures": failures,
        }
        summary_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[saved] combined summary -> {summary_out}", flush=True)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
