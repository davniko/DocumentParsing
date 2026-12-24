"""CLI to compile the leak-free Flow v6.1 Cell-Wall Guillotine Partition corpus on CPU."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from document_ocr.synthesis.flow_v6.corpus_compiler_v61 import (  # noqa: E402
    compile_flow_v61_guillotine_corpus,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile the leak-free Flow v6.1 Cell-Wall Guillotine Partition dataset."
    )
    parser.add_argument(
        "--structure-root",
        type=Path,
        default=REPO_ROOT / "artifacts/r37-structure-20261220",
    )
    parser.add_argument(
        "--generator-data-root",
        type=Path,
        default=REPO_ROOT / "artifacts/r37-generator-data-20261220",
    )
    parser.add_argument(
        "--v5-p0-blueprints",
        type=Path,
        default=REPO_ROOT / "artifacts/macro-layout-flow-v5/page0-blueprints-v4.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "artifacts/flow-v61-guillotine-data",
    )
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=4206)
    args = parser.parse_args()

    t0 = time.perf_counter()
    manifest = compile_flow_v61_guillotine_corpus(
        structure_root=args.structure_root,
        generator_data_root=args.generator_data_root,
        v5_p0_blueprints_path=args.v5_p0_blueprints,
        out_dir=args.out_dir,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(f"[DONE Flow v6.1 Guillotine Corpus in {time.perf_counter() - t0:.1f}s]")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
