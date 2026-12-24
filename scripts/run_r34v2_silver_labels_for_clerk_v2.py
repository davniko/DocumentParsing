"""GPU Spatial-2D R34v2 Silver Labeling for Full-Parity ClerkGPT v2 Corpus.

Runs our local 0.91+ F1 `r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2` model
(with its exact `spatial-encoder/` sidecar & 2D bbox alignment) over:
  1. Every doc in `flow_v61_train_docs.jsonl` + `flow_v61_val_docs.jsonl` that does NOT
     already have gold labels in `data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl`.
  2. Every clean, leak-free new doc kept by `catalog-new296-clipped4-ppocr6-v1/firewall_audit.json`.

Writes resumable JSONL to `artifacts/flow-v61-clerk-v2-data/r34v2_silver_labels.jsonl`.
Zero external API spend ($0).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from document_ocr.training.t5gemma2_inference import (  # noqa: E402
    build_repetition_loop_stopping_criteria,
    configure_cuda_allocator_for_inference,
    load_merged_t5gemma2_for_inference,
    plan_token_budget_batches,
)

_CUDA_ALLOC_CONF = configure_cuda_allocator_for_inference()

import torch  # noqa: E402
from transformers import StoppingCriteriaList  # noqa: E402

from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion, validate  # noqa: E402
from document_ocr.synthesis.paddle_reflow import rectangle_order  # noqa: E402
from document_ocr.training.spatial_alignment import (  # noqa: E402
    SPATIAL_FEATURE_DIM,
    align_paddle_pages_to_tokens,
    prompt_document_affixes,
)
from document_ocr.training.spatial_embeddings import (  # noqa: E402
    SpatialBBoxEncoder,
    install_spatial_encoder,
)

PPOCR_CACHE_DIRS = (
    REPO_ROOT / "artifacts/paddle-ocr/filtered-bl-swb-max5-1918-ppocr6-v1/pages",
    REPO_ROOT / "artifacts/paddle-ocr/untapped-bl-swb-v4-clipped5-ppocr6-v1/pages",
    REPO_ROOT / "artifacts/paddle-ocr/catalog-new296-clipped4-ppocr6-v1/pages",
)


def _find_ppocr_doc_dir(pdf_id: str) -> Path | None:
    for root in PPOCR_CACHE_DIRS:
        cand = root / pdf_id
        if cand.is_dir() and any(cand.glob("*.json")):
            return cand
    return None


def _load_paddle_pages(pdf_id: str, max_pages: int | None = None) -> tuple[PaddlePage, ...] | None:
    doc_dir = _find_ppocr_doc_dir(pdf_id)
    if doc_dir is None:
        return None
    pfiles = sorted(doc_dir.glob("*.json"))
    if max_pages is not None and max_pages > 0:
        pfiles = pfiles[:max_pages]
    if not pfiles:
        return None
    pages: list[PaddlePage] = []
    for p_idx, pf in enumerate(pfiles):
        payload = json.loads(pf.read_text(encoding="utf-8"))
        res = payload["result"]
        pw, ph = float(res["width"]), float(res["height"])
        raw_regions: list[PaddleRegion] = []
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
            raw_regions.append(PaddleRegion(idx, txt, (x1, y1, x2, y2)))
        ordered = rectangle_order(raw_regions)
        pages.append(PaddlePage(p_idx, pw, ph, tuple(ordered)))
    validate(pages)
    return tuple(pages)


def _collect_target_docs(
    *,
    guillotine_dir: Path,
    gold_real_path: Path,
    new297_audit_path: Path,
) -> list[dict[str, Any]]:
    """Collect every doc not yet covered by existing gold or R33/R34 silver JSONLs."""
    existing_ids: set[str] = set()
    existing_sources = [
        gold_real_path,
        REPO_ROOT / "artifacts/macro-layout-pilot-v1/silver-mining-885.jsonl",
        REPO_ROOT / "artifacts/macro-layout-flow-v4/untapped-silver-r33.jsonl",
        *sorted((REPO_ROOT / "artifacts/macro-layout-flow-v4/tail-recovery").glob("*silver*.jsonl")),
    ]
    for src_p in existing_sources:
        if not src_p.exists():
            continue
        for ln in src_p.open(encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                if isinstance(r.get("target"), dict):
                    for k in ("pdf_id", "documentId", "sourceDocumentId"):
                        if r.get(k):
                            existing_ids.add(str(r[k]))

    docs: list[dict[str, Any]] = []
    seen_pdfs: set[str] = set()
    for fname in ("flow_v61_train_docs.jsonl", "flow_v61_val_docs.jsonl"):
        p = guillotine_dir / fname
        for ln in p.open(encoding="utf-8"):
            if not ln.strip():
                continue
            d = json.loads(ln)
            pid = str(d["pdf_id"])
            sid = str(d.get("source_document_id") or pid)
            if pid in seen_pdfs or sid in existing_ids or pid in existing_ids:
                continue
            seen_pdfs.add(pid)
            docs.append(
                {
                    "pdf_id": pid,
                    "source_document_id": sid,
                    "split": str(d.get("split", "train")),
                    "max_pages": len(d.get("pages") or []) or None,
                    "origin": "existing_ledger",
                }
            )

    if new297_audit_path.exists():
        aud = json.loads(new297_audit_path.read_text(encoding="utf-8"))
        for item in aud.get("kept") or []:
            pid = str(item["pdf_id"])
            if pid in seen_pdfs or pid in existing_ids:
                continue
            seen_pdfs.add(pid)
            docs.append(
                {
                    "pdf_id": pid,
                    "source_document_id": pid,
                    "split": "train",
                    "max_pages": int(item.get("active_pages") or item.get("max_pages_to_ocr") or 4),
                    "origin": "new297",
                }
            )
    return docs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=REPO_ROOT / "artifacts/kie-training/r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2",
    )
    ap.add_argument(
        "--guillotine-dir",
        type=Path,
        default=REPO_ROOT / "artifacts/flow-v61-guillotine-data",
    )
    ap.add_argument(
        "--gold-real-jsonl",
        type=Path,
        default=REPO_ROOT / "data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl",
    )
    ap.add_argument(
        "--new297-audit",
        type=Path,
        default=REPO_ROOT / "artifacts/paddle-ocr/catalog-new296-clipped4-ppocr6-v1/firewall_audit.json",
    )
    ap.add_argument(
        "--out-jsonl",
        type=Path,
        default=REPO_ROOT / "artifacts/flow-v61-clerk-v2-data/r34v2_silver_labels.jsonl",
    )
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-batch-tokens", type=int, default=48_000)
    ap.add_argument("--max-new-tokens", type=int, default=2200)
    ap.add_argument("--resume", action="store_true", default=True)
    args = ap.parse_args()

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    all_docs = _collect_target_docs(
        guillotine_dir=args.guillotine_dir,
        gold_real_path=args.gold_real_jsonl,
        new297_audit_path=args.new297_audit,
    )
    done_ids: set[str] = set()
    if args.resume and args.out_jsonl.exists():
        for ln in args.out_jsonl.open(encoding="utf-8"):
            if ln.strip():
                done_ids.add(str(json.loads(ln)["pdf_id"]))
    todo = [d for d in all_docs if d["pdf_id"] not in done_ids]
    print(
        f"[R34v2 Silver] total_needed={len(all_docs)} already_done={len(done_ids)} todo={len(todo)} "
        f"(alloc={_CUDA_ALLOC_CONF})",
        flush=True,
    )
    if not todo:
        print("[R34v2 Silver] Nothing left to label!", flush=True)
        return

    resolved_cfg = json.loads((args.run_dir / "resolved-config.json").read_text(encoding="utf-8"))
    prompt_text = (args.run_dir / "prompt.txt").read_text(encoding="utf-8")
    placeholder = str(resolved_cfg["prompt"]["placeholder"])
    prefix, suffix = prompt_document_affixes(rendered_template=prompt_text, placeholder=placeholder)
    max_source_len = min(8192, int(resolved_cfg["dataset"]["preprocessing"]["max_source_length"]))
    adapter_dir = args.run_dir / "final-adapter"
    spatial_dir = adapter_dir / "spatial-encoder"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, hf_tok, offloaded = load_merged_t5gemma2_for_inference(
        resolved_cfg=resolved_cfg, adapter_dir=adapter_dir, device=device
    )
    sp_enc = SpatialBBoxEncoder.from_pretrained(spatial_dir, device=device, dtype=torch.float32)
    install_spatial_encoder(model, sp_enc.config, pretrained=sp_enc)
    model.eval()
    print(
        f"[R34v2 Silver] Loaded merged T5Gemma2 + spatial-encoder ({sp_enc.config.projection_type}) "
        f"on {device}, vision_offloaded={offloaded / 1e6:.1f}M",
        flush=True,
    )

    # Align all todo docs up-front for descending token-budget batching
    t_prep = time.perf_counter()
    aligned_items: list[tuple[dict[str, Any], Any]] = []
    skipped = 0
    for d in todo:
        pages = _load_paddle_pages(d["pdf_id"], max_pages=d["max_pages"])
        if not pages:
            skipped += 1
            continue
        aligned = align_paddle_pages_to_tokens(
            pages,
            tokenizer=hf_tok,
            config=sp_enc.config,
            prompt_prefix=prefix,
            prompt_suffix=suffix,
            add_special_tokens=True,
            max_length=max_source_len,
            truncation=True,
            max_page_tokens=max_source_len - 128,
        )
        aligned_items.append((d, aligned))

    tok_counts = [len(a.input_ids) for _, a in aligned_items]
    plans = plan_token_budget_batches(
        tok_counts,
        max_batch_size=args.batch_size,
        max_batch_tokens=args.max_batch_tokens,
        sort_descending=True,
    )
    print(
        f"[R34v2 Silver] Prepared {len(aligned_items)} docs (skipped={skipped}) in {time.perf_counter()-t_prep:.1f}s "
        f"-> {len(plans)} batches",
        flush=True,
    )

    pad_id = int(hf_tok.pad_token_id if hf_tok.pad_token_id is not None else 0)
    t0 = time.perf_counter()
    n_ok = 0
    n_err = 0
    n_loops = 0
    done_n = 0

    mode = "a" if (args.resume and args.out_jsonl.exists()) else "w"
    with args.out_jsonl.open(mode, encoding="utf-8") as out_fh:
        for plan in plans:
            idxs = plan.indices
            bsz = len(idxs)
            max_l = max(len(aligned_items[i][1].input_ids) for i in idxs)
            # Pad to multiple of 8 for clean TensorCore alignment
            max_l = ((max_l + 7) // 8) * 8

            input_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
            sp_feats = torch.zeros((bsz, max_l, SPATIAL_FEATURE_DIM), dtype=torch.float32, device=device)
            sp_pages = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
            sp_roles = torch.zeros((bsz, max_l), dtype=torch.long, device=device)

            for r_i, item_i in enumerate(idxs):
                al = aligned_items[item_i][1]
                sl = len(al.input_ids)
                input_ids[r_i, :sl] = torch.as_tensor(al.input_ids, dtype=torch.long, device=device)
                attn_mask[r_i, :sl] = torch.as_tensor(al.attention_mask, dtype=torch.long, device=device)
                sp_feats[r_i, :sl] = torch.as_tensor(al.spatial_features, dtype=torch.float32, device=device)
                sp_pages[r_i, :sl] = torch.as_tensor(al.spatial_pages, dtype=torch.long, device=device)
                sp_roles[r_i, :sl] = torch.as_tensor(al.spatial_roles, dtype=torch.long, device=device)

            watchdog = build_repetition_loop_stopping_criteria(
                eos_token_ids=model.generation_config.eos_token_id,
                pad_token_id=pad_id,
                batch_size=bsz,
                prompt_length=1,
            )
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    spatial_features=sp_feats,
                    spatial_pages=sp_pages,
                    spatial_roles=sp_roles,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    use_cache=True,
                    stopping_criteria=StoppingCriteriaList([watchdog]),
                )
            decoded = hf_tok.batch_decode(generated, skip_special_tokens=True)
            n_loops += watchdog.loop_detected_count

            for r_i, (item_i, pred_s) in enumerate(zip(idxs, decoded, strict=True)):
                dmeta = aligned_items[item_i][0]
                parsed = None
                parse_ok = False
                try:
                    obj = json.loads(pred_s.strip())
                    if isinstance(obj, dict):
                        parsed = obj
                        parse_ok = True
                except json.JSONDecodeError:
                    # Attempt clean repair if trailing repetition or missing final brace
                    s_trim = pred_s.strip()
                    last_b = s_trim.rfind("}")
                    if last_b > 20:
                        try:
                            obj = json.loads(s_trim[: last_b + 1])
                            if isinstance(obj, dict):
                                parsed = obj
                                parse_ok = True
                        except json.JSONDecodeError:
                            pass
                if parse_ok:
                    n_ok += 1
                else:
                    n_err += 1
                out_fh.write(
                    json.dumps(
                        {
                            "pdf_id": dmeta["pdf_id"],
                            "source_document_id": dmeta["source_document_id"],
                            "origin": dmeta["origin"],
                            "parse_ok": parse_ok,
                            "loop_stopped": bool(watchdog.loop_detected[r_i]),
                            "target": parsed,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            out_fh.flush()
            done_n += bsz
            if done_n % 64 < bsz or done_n == len(aligned_items):
                el = time.perf_counter() - t0
                rate = done_n / max(el, 1e-3)
                eta = (len(aligned_items) - done_n) / max(rate, 1e-3)
                print(
                    f"  [{done_n:4d}/{len(aligned_items)}] ok={n_ok} err={n_err} loops={n_loops} | "
                    f"{rate:.2f} doc/s ETA={eta / 60:.1f}m",
                    flush=True,
                )

    print(
        f"[R34v2 Silver DONE in {(time.perf_counter()-t0)/60:.1f}m] "
        f"total={len(aligned_items)} ok={n_ok} ({100.0*n_ok/max(1,len(aligned_items)):.1f}%) "
        f"err={n_err} loops={n_loops} -> {args.out_jsonl}",
        flush=True,
    )


if __name__ == "__main__":
    main()
