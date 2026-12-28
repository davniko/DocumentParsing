"""CLI for building or extending an offline Layer 1C Arm 2+ Carrier Stationery Bank.

Example:
  python scripts/build_flow_v8_stationery_bank.py \
      --out-path artifacts/flow_v8/layer1c_stationery_bank_v2.jsonl \
      --n-profiles 150 --base-seed 20261227 --concurrency 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from document_ocr.synthesis.flow_v8.stationery_bank import (
    DEFAULT_STATIONERY_MODEL,
    build_arm2plus_stationery_bank,
    reprocess_arm2plus_stationery_bank,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REAL_TRAIN_PATH = (
    REPO_ROOT / "data" / "curated" / "mpci-bl-r34-paddle-spatial-v1" / "real-train.jsonl"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build or extend an offline Layer 1C Arm 2+ DeepSeek stationery bank"
    )
    parser.add_argument(
        "--out-path",
        type=Path,
        default=REPO_ROOT / "artifacts" / "flow_v8" / "layer1c_stationery_bank_v2.jsonl",
    )
    parser.add_argument(
        "--reprocess-from",
        type=Path,
        help="Rebuild the pinned 500-profile archive locally without a model call",
    )
    parser.add_argument("--n-profiles", type=int, default=150)
    parser.add_argument("--base-seed", type=int, default=20261227)
    parser.add_argument("--real-train-path", type=Path, default=DEFAULT_REAL_TRAIN_PATH)
    parser.add_argument("--model", type=str, default=DEFAULT_STATIONERY_MODEL)
    parser.add_argument("--reasoning", type=str, default="none")
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--max-jaccard", type=float, default=0.72)
    args = parser.parse_args()

    if args.reprocess_from is not None:
        manifest = reprocess_arm2plus_stationery_bank(
            args.reprocess_from, args.out_path, seed=args.base_seed
        )
        print(json.dumps(manifest, indent=2), flush=True)
        return
    res = build_arm2plus_stationery_bank(
        out_path=args.out_path,
        n_profiles=args.n_profiles,
        base_seed=args.base_seed,
        real_train_path=args.real_train_path,
        repo_root=REPO_ROOT,
        model=args.model,
        reasoning_effort=args.reasoning,
        concurrency=args.concurrency,
        max_jaccard=args.max_jaccard,
    )
    print(json.dumps(res.to_dict(), indent=2), flush=True)


if __name__ == "__main__":
    main()
