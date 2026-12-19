"""CLI runner for two-pass cross-model R35 real-validation gold labeling & auditing."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from document_ocr.labeling_agents.r35_validation_gold import (  # noqa: E402
    DEFAULT_ADJUDICATOR_MODEL,
    DEFAULT_PASS1_MODEL,
    DEFAULT_PASS2_MODEL,
    DEFAULT_REASONING_EFFORT,
    run_validation_gold_batch_async,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Cross-model Vision+OCR R35 gold labeling & auditing for real validation B/Ls."
        )
    )
    parser.add_argument(
        "--inputs-jsonl", required=True, help="Canonical Paddle spatial input JSONL."
    )
    parser.add_argument(
        "--out-dir", required=True, help="Directory for bundles, gold-r35.jsonl, and summary.json."
    )
    parser.add_argument(
        "--pipeline-mode",
        choices=("guided_audit", "single_pass", "blind_dual_escalate"),
        default="blind_dual_escalate",
    )
    parser.add_argument("--pass1-model", default=DEFAULT_PASS1_MODEL)
    parser.add_argument("--pass2-model", default=DEFAULT_PASS2_MODEL)
    parser.add_argument("--adjudicator-model", default=DEFAULT_ADJUDICATOR_MODEL)
    parser.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    parser.add_argument("--pass1-reasoning-effort", default=None)
    parser.add_argument("--pass2-reasoning-effort", default=None)
    parser.add_argument("--adjudicator-reasoning-effort", default="high")
    parser.add_argument("--no-bbox-coords", action="store_true")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-image-dim", type=int, default=1600)
    parser.add_argument(
        "--slots",
        default="",
        help="Optional comma-separated slot filter (e.g. P01,P02) for targeted testing.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    in_path = Path(args.inputs_jsonl).resolve()
    out_dir = Path(args.out_dir).resolve()
    records: list[dict[str, Any]] = [
        json.loads(line)
        for line in in_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.slots.strip():
        wanted = {s.strip() for s in args.slots.split(",") if s.strip()}
        records = [r for r in records if str(r.get("slot") or "") in wanted]
    if not records:
        raise ValueError(f"No matching input records found in {in_path}")

    p1_eff = args.pass1_reasoning_effort or args.reasoning_effort
    p2_eff = args.pass2_reasoning_effort or args.reasoning_effort
    print(
        f"[R35-VAL-GOLD] Starting {len(records)} docs | mode={args.pipeline_mode} | "
        f"pass1={args.pass1_model}({p1_eff}) | pass2={args.pass2_model}({p2_eff}) | "
        f"adj={args.adjudicator_model}({args.adjudicator_reasoning_effort}) | "
        f"bbox={not args.no_bbox_coords} | conc={args.concurrency}",
        flush=True,
    )
    asyncio.run(
        run_validation_gold_batch_async(
            records,
            repo_root=REPO_ROOT,
            out_dir=out_dir,
            pass1_model=args.pass1_model,
            pass2_model=args.pass2_model,
            reasoning_effort=args.reasoning_effort,
            pass1_reasoning_effort=p1_eff,
            pass2_reasoning_effort=p2_eff,
            pipeline_mode=args.pipeline_mode,
            adjudicator_model=args.adjudicator_model,
            adjudicator_reasoning_effort=args.adjudicator_reasoning_effort,
            include_bbox_coords=not args.no_bbox_coords,
            concurrency=args.concurrency,
            max_image_dim=args.max_image_dim,
        )
    )
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    print("\n=== R35 REAL VALIDATION GOLD SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
