"""CLI to label R34 extension fields (`bookingNumber`, `numberOfOriginals`, `serviceMode`).

Supports:
  - `--mode probe`: labels a stratified 20-doc diagnostic panel covering every tricky edge case
    (booking==BL, booking!=BL, blank booking, ZERO/THREE/1-of-THREE/EXPRESS/witness originals,
    FCL/FCL + CY/CY, CY-FO, SD/CY, LCL/LCL, PORT TO PORT title boilerplate, Breakbulk) and prints
    every single output for manual audit BEFORE running the full dataset.
  - `--mode full`: labels all 600 real-train + 60 validation + 47 extra R32 catalog parents
    (707 total parent B/Ls) resumably into `artifacts/r34-field-labeling/parent-r34-labels.jsonl`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from document_ocr.labeling_agents.r34_fields import (  # noqa: E402
    DEFAULT_R34_LABEL_MODEL,
    label_documents_batch,
)
from document_ocr.spatial_inputs.paddle import pages_from_record, serialize  # noqa: E402

R34_DIR = _PROJECT_ROOT / "data/curated/mpci-bl-r34-paddle-spatial-v1"
R32_CATALOG = _PROJECT_ROOT / "artifacts/synthesis-campaigns/r32-20261128/catalog.json"

# 20 diverse real docs covering every known edge case from our empirical probe
PROBE_DOC_PREFIXES: tuple[str, ...] = (
    "doc_1f166783ba",  # distinct booking != BL (CTL6284173RTM vs FPS62841739)
    "doc_bbbb29ef36",  # booking == BL (527936184)
    "doc_b3aeb7ab7b",  # BOOKING REF. distinct (PNRV06382917 vs MEDUPN638291)
    "doc_a7697f7b5c",  # BOOKING REF. blank / (or)
    "doc_01c3694f",  # 3 (THREE) negotiable
    "doc_06a7c8b2",  # THREE (3) negotiable + non-containerized boilerplate
    "doc_09e085c6",  # IN WITNESS whereof TWO (2) original Bs/L
    "doc_0a696f2a",  # 0 / ZERO
    "doc_0abced73",  # NUMBER OF ORIGINAL WAYBILLS -> ZERO (0)
    "doc_0b217756",  # No. of Original B(s)/L -> EXPRESS (non-numeric -> null!)
    "doc_05fd9e37",  # blank Number & Sequence of Original B(s)/L
    "doc_00388da5",  # blank No.of original B/L(s)
    "doc_01d86535",  # NUMBER OF ORIGINAL B(s)/L: ... 3
    "doc_049ad12d",  # Number of Original B(s)/L -> 3
    "doc_2c6f0452",  # Breakbulk!
    "doc_30ef57fe",  # "For goods received break bulk, Carrier's limitation..." (boilerplate!)
    "doc_3dc8551d",  # 3 (Three) + non_negotiable
    "doc_f98e6989",  # distinct booking + Number of Original Bill(s)
    "doc_751f068c",  # booking == BL + Number of Original B(s)/L = 3
    "doc_30ad41fb",  # SEA WAYBILL + witness boilerplate without number
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def load_all_parent_records() -> list[dict[str, Any]]:
    """Load all 600 real-train + 60 validation + 47 extra R32 catalog parents (707 unique)."""
    real_train = _load_jsonl(R34_DIR / "real-train.jsonl")
    val = _load_jsonl(R34_DIR / "validation.jsonl")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for split_name, rows in (("real-train", real_train), ("validation", val)):
        for rec in rows:
            did = str(rec["documentId"])
            if did not in seen:
                seen.add(did)
                records.append({**rec, "_parentSplit": split_name})

    # Load any extra synthetic parent templates outside real-train/validation from R32 catalog.
    synth_pids = {
        str(rec["sourceDocumentId"])
        for rec in _load_jsonl(R34_DIR / "synthetic-train.jsonl")
        if rec.get("sourceDocumentId")
    }
    extra_pids = sorted(synth_pids - seen)
    if extra_pids:
        cat = json.loads(R32_CATALOG.read_text(encoding="utf-8"))
        templates = cat["templates"]
        for pid in extra_pids:
            if pid not in templates:
                raise KeyError(f"Synthetic parent {pid} missing from R32 catalog {R32_CATALOG}")
            tpl_path = _PROJECT_ROOT / templates[pid]["template"]["path"]
            tpl_meta = json.loads(tpl_path.read_text(encoding="utf-8"))
            src_path = _PROJECT_ROOT / tpl_meta["source"]["path"]
            src_rec = json.loads(src_path.read_text(encoding="utf-8"))
            pages = pages_from_record(src_rec)
            joined_raw = src_rec.get("joinedRawText") or serialize(pages, geometry="none")
            positioned = src_rec.get("positionedText") or serialize(pages, geometry="centroid")
            records.append(
                {
                    "documentId": pid,
                    "joinedRawText": joined_raw,
                    "positionedText": positioned,
                    "target": src_rec.get("target") or {},
                    "_parentSplit": "catalog-extra",
                }
            )
            seen.add(pid)
    return records


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Label R34 extension fields using PydanticAI + OpenRouter."
    )
    p.add_argument("--mode", choices=("probe", "full"), required=True)
    p.add_argument("--model", default=DEFAULT_R34_LABEL_MODEL)
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument(
        "--out-jsonl",
        default="",
        help="Output JSONL path (defaults to artifacts/r34-field-labeling/<mode>.jsonl).",
    )
    args = p.parse_args(argv)

    all_parents = load_all_parent_records()
    if args.mode == "probe":
        selected: list[dict[str, Any]] = []
        used: set[str] = set()
        for pref in PROBE_DOC_PREFIXES:
            match = next(
                (
                    r
                    for r in all_parents
                    if str(r["documentId"]).startswith(pref) and r["documentId"] not in used
                ),
                None,
            )
            if match is not None:
                selected.append(match)
                used.add(match["documentId"])
        out_path = (
            Path(args.out_jsonl)
            if args.out_jsonl
            else _PROJECT_ROOT / "artifacts/r34-field-labeling/probe-20-labels.jsonl"
        )
    else:
        selected = all_parents
        out_path = (
            Path(args.out_jsonl)
            if args.out_jsonl
            else _PROJECT_ROOT / "artifacts/r34-field-labeling/parent-707-labels.jsonl"
        )

    print(
        f"[R34 Field Labeler] mode={args.mode} | docs={len(selected)} | "
        f"model={args.model} | concurrency={args.concurrency} -> {out_path}",
        flush=True,
    )
    summary = asyncio.run(
        label_documents_batch(
            selected,
            project_root=_PROJECT_ROOT,
            out_jsonl=out_path,
            model_id=args.model,
            concurrency=args.concurrency,
        )
    )
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)

    if args.mode == "probe":
        print("\n=== PROBE RESULTS FOR MANUAL AUDIT ===", flush=True)
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            print(
                f"{r['documentId'][:14]} | status={r['status']} | "
                f"bkg={r.get('bookingNumber')!r} ({str(r.get('bookingEvidence'))[:45]}) | "
                f"orig={r.get('numberOfOriginals')!r} ({str(r.get('originalsEvidence'))[:45]}) | "
                f"svc={r.get('serviceMode')} ({str(r.get('serviceModeEvidence'))[:45]}) | "
                f"notes={r.get('notes')}",
                flush=True,
            )
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
