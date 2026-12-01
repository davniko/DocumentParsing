"""CPU-only generator for the stratified 200-doc Gate D hybrid template evaluation panel.

Uses `HybridTemplatePool` across pre-jitter synthetic templates AND un-templatized `real-train`
donors, builds a balanced Zone-Mix v2.3 + Quadrant-Mix v1 + Boutique-Elastic ensemble, runs the
Gate B automated forensic purity audit, and writes `gate-d-hybrids.jsonl` + `gate-d-manifest.json`
ready for `scripts/eval_gate_d_hybrids.py` once GPU training finishes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from document_ocr.spatial_inputs.paddle_layout_jitter import PaddleLayoutJitterPolicy  # noqa: E402
from document_ocr.synthesis.direct_layout.hybrid_pool import (  # noqa: E402
    HybridTemplatePool,
    MixMode,
)
from document_ocr.synthesis.direct_layout.pretrain_validation import (  # noqa: E402
    run_forensic_purity_audit,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate stratified Gate D hybrid panel on CPU.")
    parser.add_argument("--synthetic-jsonl", nargs="+", required=True)
    parser.add_argument("--real-train-jsonl", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-zone-mix-templates", type=int, default=50)
    parser.add_argument("--n-quadrant-mix-templates", type=int, default=25)
    parser.add_argument("--n-elastic-templates", type=int, default=25)
    parser.add_argument("--descendants-per-template", type=int, default=2)
    parser.add_argument("--max-descendants-per-template", type=int, default=10)
    parser.add_argument("--seed", type=int, default=3501)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    synth_paths = [Path(p).resolve() for p in args.synthetic_jsonl]
    real_path = Path(args.real_train_jsonl).resolve() if args.real_train_jsonl else None

    t0 = time.perf_counter()
    pool = HybridTemplatePool.from_jsonl_sources(
        synthetic_paths=synth_paths,
        real_train_path=real_path,
        max_descendants_per_template=args.max_descendants_per_template,
    )
    index_s = round(time.perf_counter() - t0, 2)
    jitter_pol = PaddleLayoutJitterPolicy(seed=args.seed)

    mode_counts: list[tuple[MixMode, int]] = [
        ("zone_mix", args.n_zone_mix_templates),
        ("quadrant_mix", args.n_quadrant_mix_templates),
        ("boutique_elastic", args.n_elastic_templates),
    ]
    all_docs: list[dict[str, Any]] = []
    mode_stats: dict[str, Any] = {}
    for offset, (mode, n_tpl) in enumerate(mode_counts):
        if n_tpl <= 0:
            continue
        ctr_weights = (
            {"0_ctr": 0.30, "1_ctr": 0.45, "2_4_ctr": 0.17, "5plus_ctr": 0.08}
            if mode == "boutique_elastic"
            else None
        )
        page_weights = (
            {"1_page": 0.35, "2_page": 0.40, "3plus_page": 0.25}
            if mode == "boutique_elastic"
            else None
        )
        docs, st = pool.sample_batch(
            n_templates=n_tpl,
            mode=mode,
            descendants_per_template=args.descendants_per_template,
            container_bucket_weights=ctr_weights,
            page_bucket_weights=page_weights,
            jitter_policy=jitter_pol,
            seed=args.seed + offset * 101,
        )
        all_docs.extend(docs)
        mode_stats[mode] = st

    forensic = run_forensic_purity_audit(all_docs)
    jsonl_path = out_dir / "gate-d-hybrids.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for doc in all_docs:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")

    manifest = {
        "pool_index_seconds": index_s,
        "pool_summary": pool.summary(),
        "total_docs": len(all_docs),
        "mode_stats": mode_stats,
        "gate_b_forensic_purity": forensic,
        "hybrids_jsonl": str(jsonl_path),
    }
    (out_dir / "gate-d-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
