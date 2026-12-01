"""Consolidate strict, relaxed partial-JSON, and optional OpenRouter layout tail recoveries.

Consumes the re-mined 306-doc rejected tail outputs (`v3-tail-*` and `v4-tail-*`) under
`artifacts/macro-layout-flow-v4/tail-recovery/`, produces:
  1. `recovered-strict-silver-v4.jsonl` — docs promoted to strict `silver_r33` after
     copy-boundary trimming.
  2. `recovered-relaxed-silver-v4.jsonl` — docs recovered at $0 cost via partial/relaxed
     JSON layout-anchor extraction (`silver_r33_relaxed`).
  3. `recovered-llm-anchors-v4.jsonl` — optional lightweight text-only OpenRouter Flash
     tagging (`llm_layout_tagged`) for only the remaining non-JSON / low-anchor tail.
  4. `tail-recovery-summary.json` — exact breakdown and API usage telemetry.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from document_ocr.spatial_inputs.paddle import (  # noqa: E402
    PaddlePage,
    PaddleRegion,
    serialize,
    validate,
)
from document_ocr.synthesis.direct_layout.macro_layout.tail_recovery import (  # noqa: E402
    DEFAULT_OPENROUTER_MODEL,
    anchor_extract_to_target,
    count_core_layout_anchors,
    extract_partial_json_object,
    load_openrouter_api_key,
    sanitize_relaxed_layout_target,
    tag_single_doc_openrouter,
)
from document_ocr.synthesis.paddle_reflow import rectangle_order  # noqa: E402

PPOCR_1918_DIR = _PROJECT_ROOT / "artifacts/paddle-ocr/filtered-bl-swb-max5-1918-ppocr6-v1"
PPOCR_UNTAPPED_DIR = _PROJECT_ROOT / "artifacts/paddle-ocr/untapped-bl-swb-v4-clipped5-ppocr6-v1"
DEFAULT_TAIL_DIR = _PROJECT_ROOT / "artifacts/macro-layout-flow-v4/tail-recovery"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_ocr_text(doc_id: str, ppocr_dir: Path, active_pages: int | None) -> str:
    doc_dir = ppocr_dir / "pages" / doc_id
    page_files = sorted(doc_dir.glob("*.json"))
    if not page_files:
        raise FileNotFoundError(f"No PaddleOCR page JSONs found for {doc_id} in {doc_dir}")
    if active_pages is not None:
        page_files = page_files[:active_pages]
    pages: list[PaddlePage] = []
    for p_idx, pfile in enumerate(page_files):
        res = json.loads(pfile.read_text(encoding="utf-8"))["result"]
        pw, ph = float(res["width"]), float(res["height"])
        regions: list[PaddleRegion] = []
        for idx, line in enumerate(res.get("lines") or []):
            txt = str(line.get("text") or "").strip()
            bbox = line.get("bbox")
            if not txt or not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in bbox)
            x1 = max(0.0, min(pw - 1.0, x1))
            y1 = max(0.0, min(ph - 1.0, y1))
            x2 = max(x1 + 1.0, min(pw, x2))
            y2 = max(y1 + 1.0, min(ph, y2))
            regions.append(PaddleRegion(idx, txt, (x1, y1, x2, y2)))
        pages.append(PaddlePage(p_idx, pw, ph, tuple(rectangle_order(regions))))
    validate(pages)
    return serialize(pages, geometry="none")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Recover layout anchors for v4 rejected tail B/Ls.")
    p.add_argument("--tail-dir", default=str(DEFAULT_TAIL_DIR))
    p.add_argument("--min-core-anchors", type=int, default=3)
    p.add_argument("--tag-remaining-openrouter", action="store_true")
    p.add_argument("--openrouter-model", default=DEFAULT_OPENROUTER_MODEL)
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--resume-llm", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    t0 = time.perf_counter()
    tail_dir = Path(args.tail_dir).resolve()

    v3_splits = json.loads((tail_dir / "v3-rejected-158-splits.json").read_text(encoding="utf-8"))
    v4_splits = json.loads((tail_dir / "v4-rejected-148-splits.json").read_text(encoding="utf-8"))
    v3_active: dict[str, int] = {
        str(k): int(v) for k, v in (v3_splits.get("active_pages_by_pdf_id") or {}).items()
    }
    v4_active: dict[str, int] = {
        str(k): int(v) for k, v in (v4_splits.get("active_pages_by_pdf_id") or {}).items()
    }
    v3_id_set = set(v3_splits["leak_free_mining_pdf_ids"])
    v4_id_set = set(v4_splits["leak_free_mining_pdf_ids"])

    # 1. Strict silver promotions from copy-trimmed re-mining.
    strict_v3 = _load_jsonl(tail_dir / "v3-tail-promoted-silver.jsonl")
    strict_v4 = _load_jsonl(tail_dir / "v4-tail-promoted-silver.jsonl")
    strict_all = strict_v3 + strict_v4
    strict_ids = {str(r["documentId"]) for r in strict_all}

    strict_out = tail_dir / "recovered-strict-silver-v4.jsonl"
    strict_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in strict_all)
        + ("\n" if strict_all else ""),
        encoding="utf-8",
    )

    # 2. $0 Relaxed partial-JSON layout-anchor recovery.
    raw_rej_all = _load_jsonl(tail_dir / "v3-tail-rejected-raw.jsonl") + _load_jsonl(
        tail_dir / "v4-tail-rejected-raw.jsonl"
    )
    relaxed_records: list[dict[str, Any]] = []
    relaxed_ids: set[str] = set()
    relaxed_from_full_json = 0
    relaxed_from_truncated = 0
    still_unresolved: list[dict[str, Any]] = []

    for row in raw_rej_all:
        did = str(row["documentId"])
        if did in strict_ids:
            continue
        parsed_obj = row.get("parsedJson")
        from_full = isinstance(parsed_obj, dict)
        if not from_full:
            parsed_obj = extract_partial_json_object(str(row.get("rawPrediction") or ""))

        sanitized = (
            sanitize_relaxed_layout_target(parsed_obj, min_core_anchors=args.min_core_anchors)
            if isinstance(parsed_obj, dict)
            else None
        )
        if sanitized is not None:
            relaxed_records.append(
                {
                    "documentId": did,
                    "labelSource": "silver_r33_relaxed",
                    "recoveryMode": "full_json_relaxed" if from_full else "truncated_prefix_json",
                    "origRejectReason": row.get("reason"),
                    "coreAnchorCount": count_core_layout_anchors(sanitized),
                    "target": sanitized,
                }
            )
            relaxed_ids.add(did)
            if from_full:
                relaxed_from_full_json += 1
            else:
                relaxed_from_truncated += 1
        else:
            still_unresolved.append(row)

    relaxed_out = tail_dir / "recovered-relaxed-silver-v4.jsonl"
    relaxed_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in relaxed_records)
        + ("\n" if relaxed_records else ""),
        encoding="utf-8",
    )

    print(
        f"[Tail Recovery] Strict promoted={len(strict_all)} "
        f"(v3={len(strict_v3)}, v4={len(strict_v4)}) | "
        f"Relaxed JSON=$0 recovered={len(relaxed_records)} "
        f"(full={relaxed_from_full_json}, truncated_prefix={relaxed_from_truncated}) | "
        f"Remaining unresolved={len(still_unresolved)}",
        flush=True,
    )

    # 3. Optional lightweight OpenRouter Flash layout-anchor tagging on remaining tail.
    llm_out = tail_dir / "recovered-llm-anchors-v4.jsonl"
    llm_records: list[dict[str, Any]] = []
    llm_done_ids: set[str] = set()
    if args.resume_llm and llm_out.is_file():
        llm_records = _load_jsonl(llm_out)
        llm_done_ids = {str(r["documentId"]) for r in llm_records}

    llm_errors: list[dict[str, str]] = []
    prompt_tokens_total = 0
    completion_tokens_total = 0

    if args.tag_remaining_openrouter and still_unresolved:
        api_key = load_openrouter_api_key(_PROJECT_ROOT / ".env")
        todo_rows = [r for r in still_unresolved if str(r["documentId"]) not in llm_done_ids]
        print(
            f"[OpenRouter Layout Tag] Tagging {len(todo_rows)} remaining docs "
            f"(already_done={len(llm_done_ids)}, model={args.openrouter_model}, "
            f"workers={args.max_workers})...",
            flush=True,
        )

        def _tag_one(row: dict[str, Any]) -> dict[str, Any]:
            did = str(row["documentId"])
            if did in v3_id_set:
                ocr_txt = _load_ocr_text(did, PPOCR_1918_DIR, v3_active.get(did))
            elif did in v4_id_set:
                ocr_txt = _load_ocr_text(did, PPOCR_UNTAPPED_DIR, v4_active.get(did))
            else:
                raise KeyError(f"Unknown corpus for tail doc {did}")
            anchor, usage = tag_single_doc_openrouter(
                ocr_text=ocr_txt,
                api_key=api_key,
                model=args.openrouter_model,
            )
            target = anchor_extract_to_target(anchor)
            return {
                "documentId": did,
                "labelSource": "llm_layout_tagged",
                "model": args.openrouter_model,
                "coreAnchorCount": count_core_layout_anchors(target),
                "usage": usage,
                "target": target,
            }

        mode = "a" if (args.resume_llm and llm_out.is_file()) else "w"
        with (
            llm_out.open(mode, encoding="utf-8") as fh,
            ThreadPoolExecutor(max_workers=args.max_workers) as pool,
        ):
            futs = {pool.submit(_tag_one, r): str(r["documentId"]) for r in todo_rows}
            for fut in as_completed(futs):
                did = futs[fut]
                try:
                    rec = fut.result()
                except Exception as err:
                    llm_errors.append({"documentId": did, "error": str(err)})
                    continue
                usage = rec.get("usage") or {}
                prompt_tokens_total += int(usage.get("prompt_tokens") or 0)
                completion_tokens_total += int(usage.get("completion_tokens") or 0)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                llm_records.append(rec)
                llm_done_ids.add(did)

        print(
            f"[OpenRouter Layout Tag] Done: tagged={len(llm_records)} errors={len(llm_errors)} "
            f"prompt_toks={prompt_tokens_total:,} completion_toks={completion_tokens_total:,}",
            flush=True,
        )

    final_unlabeled = len(
        [
            r
            for r in still_unresolved
            if str(r["documentId"]) not in llm_done_ids
        ]
    )
    summary = {
        "n_tail_input": len(v3_id_set) + len(v4_id_set),
        "n_strict_promoted": len(strict_all),
        "n_strict_promoted_v3": len(strict_v3),
        "n_strict_promoted_v4": len(strict_v4),
        "n_relaxed_json_recovered": len(relaxed_records),
        "n_relaxed_from_full_json": relaxed_from_full_json,
        "n_relaxed_from_truncated_prefix": relaxed_from_truncated,
        "n_llm_layout_tagged": len(llm_records),
        "n_llm_errors": len(llm_errors),
        "llm_errors": llm_errors[:10],
        "llm_prompt_tokens": prompt_tokens_total,
        "llm_completion_tokens": completion_tokens_total,
        "n_remaining_visual_caption_unlabeled": final_unlabeled,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    summary_path = tail_dir / "tail-recovery-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
