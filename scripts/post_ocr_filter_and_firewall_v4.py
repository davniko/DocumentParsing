"""Post-OCR Forensic Gate, Scanned Multi-Copy Boundary Trimmer & Eval/Gate-2 Leakage Firewall (v4).

Runs after GPU PaddleOCR completes `artifacts/paddle-ocr/untapped-bl-swb-v4-clipped5-ppocr6-v1/`:
  1. Inspects PaddleOCR text of ALL newly OCR'd untapped PDFs (especially the 317 scanned PDFs):
     - Rejects blank/corrupt (< 10 Page-0 OCR lines), Arabic/non-English road waybills, confirmed
       non-BL documents (Commercial Invoice, Packing List, Certificate of Analysis, Customs
       Declaration, Truck Waybill), and docs with zero B/L keyword signal.
     - Detects post-OCR triplicate / multi-copy boundaries (`Jaccard(p0, pk) >= 0.65`, or
       `>= 0.52` with a repeated B/L title banner) on scanned multi-page PDFs (and ALSO audits
       the existing 1,369 v3 docs!) so duplicate covers are NEVER treated as continuation pages.
  2. Runs a strict ZERO-LEAKAGE TEMPLATE-SIMILARITY FIREWALL matching `dataset_eda.py`:
     - Exact `32x32` grayscale visual-layout L2-normalized cosine similarity on Page-0 rasters
       (`000001.png`) + Page-0 OCR anchor heading SequenceMatcher similarity against EVERY ONE of
       the 170 eval docs AND EVERY ONE of the 150 Gate-2 unseen docs (320 protected holdout docs!).
     - Excludes any candidate breaching `visual >= 0.90 and ocr >= 0.72 and combined >= 0.84`
       (OR `visual >= 0.965` alone, OR exact SHA-256 match) so ZERO near-duplicate templates from
       eval or Gate-2 can leak into v4 training!
  3. Writes:
     - `artifacts/macro-layout-flow-v4/untapped-leak-free-splits-v4.json` (ready for
       `scripts/infer_r33_silver_mining_pool.py --splits-json ...`)
     - `artifacts/macro-layout-flow-v4/post-ocr-firewall-audit-v4.json` (full provenance & trim map
       covering BOTH `untapped-v4` and existing `v3` multi-page copy-boundary trims!).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from document_ocr.synthesis.direct_layout.macro_layout.extractor import (  # noqa: E402
    build_doc_to_raster_id_map,
)

PPOCR_1918_DIR = _PROJECT_ROOT / "artifacts/paddle-ocr/filtered-bl-swb-max5-1918-ppocr6-v1"
PPOCR_UNTAPPED_DIR = _PROJECT_ROOT / "artifacts/paddle-ocr/untapped-bl-swb-v4-clipped5-ppocr6-v1"
R30_SOURCES_DIR = _PROJECT_ROOT / "artifacts/paddle-migration/r30-full-rebase-20261102/sources"
PILOT_EVAL_STRATA = _PROJECT_ROOT / "data/curated/staging/template-pilot-v1/eval-strata.json"
CORPUS_SPLITS = _PROJECT_ROOT / "data/curated/staging/macro-layout-pilot-v1/corpus-splits.json"
OUT_DIR = _PROJECT_ROOT / "artifacts/macro-layout-flow-v4"

BL_WORDS_BROAD = re.compile(
    r"(bill\s+of\s+lading|sea\s+waybill|seaway\s*bill|waybill|shipper|consignee|notify\s+party|"
    r"port\s+of\s+loading|port\s+of\s+discharge|ocean\s+vessel|vessel\s+and\s+voyage|"
    r"b/l\s*no|bl\s*no|bol\s*no|laden\s+on\s+board|shipped\s+on\s+board|"
    r"freight\s+prepaid|freight\s+collect|container\s+no|place\s+of\s+receipt|"
    r"place\s+of\s+delivery|marks\s*(?:&|and)\s*no|gross\s+weight|"
    r"maersk|hapag|msc|cma\s+cgm|evergreen|cosco|oocl|yang\s+ming|zim|hmm|kuehne|dhl)",
    re.I,
)
BL_TITLE_RE = re.compile(
    r"(bill\s+of\s+lading|sea\s+waybill|seaway\s*bill|express\s+release|"
    r"non-negotiable\s+waybill|combined\s+transport\s+bill|multimodal\s+transport\s+document)",
    re.I,
)
NON_BL_STRONG = re.compile(
    r"\b(commercial\s+invoice|tax\s+invoice|proforma\s+invoice|packing\s+list|"
    r"certificate\s+of\s+origin|certificate\s+of\s+analysis|"
    r"phytosanitary\s+certificate|fumigation\s+certificate|insurance\s+certificate|"
    r"customs\s+declaration|delivery\s+order|arrival\s+notice|debit\s+note|credit\s+note|"
    r"statement\s+of\s+account|purchase\s+order|road\s+consignment|truck\s+way\s*bill|"
    r"cmr\s+consignment|ausfuhrzollstelle)\b",
    re.I,
)
AR_RE = re.compile(r"[\u0600-\u06FF]")
ANCHOR_RE = re.compile(
    r"(bill\s+of\s+lading|sea\s+waybill|shipper|consignee|notify|delivery\s+agent|"
    r"forwarding\s+agent|pre[- ]?carriage|place\s+of\s+receipt|ocean\s+vessel|vessel|"
    r"voyage|port\s+of\s+loading|port\s+of\s+discharge|place\s+of\s+delivery|"
    r"final\s+destination|marks|packages|description\s+of\s+goods|gross\s+weight|"
    r"measurement|freight|place\s+and\s+date\s+of\s+issue|shipped\s+on\s+board|"
    r"signed\s+for|number\s+of\s+original|b/l\s*no|booking\s*no)",
    re.I,
)


def _load_ppocr_page_texts(ppocr_dir: Path, pdf_id: str) -> list[tuple[int, str]]:
    doc_dir = ppocr_dir / "pages" / pdf_id
    if not doc_dir.is_dir():
        return []
    out: list[tuple[int, str]] = []
    for pf in sorted(doc_dir.glob("*.json")):
        payload = json.loads(pf.read_text(encoding="utf-8"))
        lines = payload.get("result", {}).get("lines") or []
        texts = [
            str(ln.get("text") or "").strip() for ln in lines if str(ln.get("text") or "").strip()
        ]
        out.append((len(texts), "\n".join(texts)))
    return out


def _tokens(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9]{3,}", text.lower())
        if t not in {"the", "and", "for", "page", "copy", "original", "first", "second", "third"}
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _detect_ocr_copy_boundary(page_texts: list[tuple[int, str]]) -> tuple[int, str]:
    """Return `(valid_page_count, reason)` trimming duplicate copies or stapled non-BL pages."""
    n = len(page_texts)
    if n <= 1:
        return n, "single_page"
    toks = [_tokens(txt) for _, txt in page_texts]
    if len(toks[0]) < 12:
        return n, "low_tok_p0"

    for k in range(1, n):
        if len(toks[k]) < 12:
            continue
        sim = _jaccard(toks[0], toks[k])
        is_repeat = sim >= 0.65 or (sim >= 0.52 and bool(BL_TITLE_RE.search(page_texts[k][1])))
        if is_repeat:
            return k, f"trimmed_repeat_cover_at_p{k}_sim{sim:.2f}"
        if (
            NON_BL_STRONG.search(page_texts[k][1])
            and not BL_TITLE_RE.search(page_texts[k][1])
            and len(BL_WORDS_BROAD.findall(page_texts[k][1])) < 3
        ):
            return k, f"trimmed_non_bl_at_p{k}"

    # Also drop trailing completely blank pages (< 3 OCR lines)
    valid_n = n
    while valid_n > 1 and page_texts[valid_n - 1][0] < 3:
        valid_n -= 1
    if valid_n < n:
        return valid_n, f"trimmed_trailing_blank_to_{valid_n}p"
    return n, "continuous_single_bl"


def _visual_vector_32(png_path: Path) -> np.ndarray | None:
    """Compute L2-normalized 32x32 grayscale ink density vector (matches `dataset_eda.py`)."""
    if not png_path.exists():
        return None
    with Image.open(png_path) as img:
        gray = ImageOps.grayscale(img).resize((32, 32), Image.Resampling.BILINEAR)
        arr = (255.0 - np.asarray(gray, dtype=np.float32)) / 255.0
    vec = arr.reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return np.zeros_like(vec)
    return vec / norm


def _anchor_sequence(p0_text: str) -> tuple[str, ...]:
    """Extract ordered normalized B/L heading anchor tokens from Page 0 OCR."""
    anchors: list[str] = []
    for line in p0_text.splitlines():
        for m in ANCHOR_RE.finditer(line):
            tok = re.sub(r"\s+", "_", m.group(0).lower().strip())
            if not anchors or anchors[-1] != tok:
                anchors.append(tok)
    return tuple(anchors[:40])


def _load_fingerprint(args: tuple[str, Path]) -> tuple[str, np.ndarray | None, tuple[str, ...]]:
    pid, ppocr_dir = args
    vvec = _visual_vector_32(ppocr_dir / "rasters" / pid / "000001.png")
    p_texts = _load_ppocr_page_texts(ppocr_dir, pid)
    anchors = _anchor_sequence(p_texts[0][1]) if p_texts else ()
    return pid, vvec, anchors


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (PPOCR_UNTAPPED_DIR / "pages").is_dir():
        raise FileNotFoundError(
            f"Untapped PaddleOCR output not found yet: {PPOCR_UNTAPPED_DIR / 'pages'}"
        )

    # 1. Collect all 320 protected holdout IDs (170 Eval + 150 Gate-2) in `PPOCR_1918_DIR`.
    rmap = build_doc_to_raster_id_map(R30_SOURCES_DIR)
    strata = json.loads(PILOT_EVAL_STRATA.read_text(encoding="utf-8"))
    eval_doc_ids = [
        did
        for did, meta in strata.items()
        if isinstance(meta, dict)
        and meta.get("stratum") in ("heldout_unseen", "val_novel", "val_seen")
    ]
    eval_pdf_ids = sorted({rmap[d] for d in eval_doc_ids if d in rmap})
    splits = json.loads(CORPUS_SPLITS.read_text(encoding="utf-8"))
    gate2_pdf_ids = sorted(set(splits.get("gate2_selected_pdf_ids") or []))
    holdout_ids = sorted(set(eval_pdf_ids) | set(gate2_pdf_ids))
    holdout_set = set(holdout_ids)
    print(
        f"[Firewall] Protected holdouts: eval={len(eval_pdf_ids)}, "
        f"gate2={len(gate2_pdf_ids)}, union={len(holdout_ids)}",
        flush=True,
    )

    # Compute visual+OCR fingerprints for all protected holdout docs in parallel.
    with ThreadPoolExecutor(max_workers=8) as pool:
        holdout_fps = list(
            pool.map(_load_fingerprint, [(pid, PPOCR_1918_DIR) for pid in holdout_ids])
        )
    h_ids = [pid for pid, v, _ in holdout_fps if v is not None]
    h_mat = np.stack([v for _, v, _ in holdout_fps if v is not None], axis=0)  # [H, 1024]
    h_anchors = {pid: anc for pid, _, anc in holdout_fps}
    h_role = {pid: ("eval_170" if pid in set(eval_pdf_ids) else "gate2_150") for pid in h_ids}

    # 2. Audit ALL newly OCR'd untapped PDFs.
    untapped_ids = sorted(d.name for d in (PPOCR_UNTAPPED_DIR / "pages").iterdir() if d.is_dir())
    print(
        f"[Post-OCR Audit] Inspecting {len(untapped_ids)} newly OCR'd untapped PDFs...",
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=8) as pool:
        cand_fps = list(
            pool.map(_load_fingerprint, [(pid, PPOCR_UNTAPPED_DIR) for pid in untapped_ids])
        )
    cand_fp_map = {pid: (v, anc) for pid, v, anc in cand_fps}

    verdict_counts: Counter[str] = Counter()
    trim_counts: Counter[str] = Counter()
    keep_ids: list[str] = []
    untapped_active_pages: dict[str, int] = {}
    excluded_details: list[dict[str, Any]] = []
    trimmed_details: list[dict[str, Any]] = []

    for pid in untapped_ids:
        if pid in holdout_set:
            verdict_counts["EXCLUDE_exact_holdout_sha"] += 1
            excluded_details.append({"pdf_id": pid, "reason": "exact_holdout_sha"})
            continue

        page_texts = _load_ppocr_page_texts(PPOCR_UNTAPPED_DIR, pid)
        if not page_texts:
            verdict_counts["EXCLUDE_no_pages"] += 1
            continue
        p0_lines, p0_text = page_texts[0]
        if p0_lines < 10 or len(p0_text.strip()) < 80:
            verdict_counts["EXCLUDE_blank_or_sparse_p0"] += 1
            excluded_details.append(
                {"pdf_id": pid, "reason": f"sparse_p0_lines={p0_lines}", "snippet": p0_text[:100]}
            )
            continue

        n_ar = len(AR_RE.findall(p0_text))
        n_latin = len(re.findall(r"[A-Za-z]", p0_text))
        if n_ar >= 15 and n_ar > n_latin * 0.4:
            verdict_counts["EXCLUDE_arabic_road_waybill"] += 1
            excluded_details.append({"pdf_id": pid, "reason": "arabic_road_waybill"})
            continue

        bl_hits = len(BL_WORDS_BROAD.findall(p0_text))
        has_title = bool(BL_TITLE_RE.search(p0_text))
        non_bl = NON_BL_STRONG.search(p0_text)
        if non_bl and not has_title and bl_hits < 3:
            verdict_counts["EXCLUDE_post_ocr_non_bl"] += 1
            excluded_details.append(
                {
                    "pdf_id": pid,
                    "reason": f"non_bl:{non_bl.group(0)}",
                    "snippet": re.sub(r"\s+", " ", p0_text)[:120],
                }
            )
            continue
        if bl_hits < 2 and not has_title:
            verdict_counts["EXCLUDE_post_ocr_no_bl_signal"] += 1
            excluded_details.append(
                {
                    "pdf_id": pid,
                    "reason": f"low_bl_hits={bl_hits}",
                    "snippet": re.sub(r"\s+", " ", p0_text)[:120],
                }
            )
            continue

        # Template-similarity firewall against ALL 320 protected eval + Gate-2 docs!
        c_vec, c_anc = cand_fp_map[pid]
        if c_vec is not None and len(h_ids) > 0:
            vis_sims = h_mat @ c_vec
            top_idx = int(np.argmax(vis_sims))
            max_vis = float(vis_sims[top_idx])
            matched_hid = h_ids[top_idx]
            ocr_sim = (
                SequenceMatcher(a=c_anc, b=h_anchors[matched_hid], autojunk=False).ratio()
                if (c_anc and h_anchors[matched_hid])
                else 0.0
            )
            combined = 0.65 * max_vis + 0.35 * ocr_sim
            # Conservative leakage block (blocks any near-identical visual template OR dual match)
            if max_vis >= 0.965 or (max_vis >= 0.90 and ocr_sim >= 0.72 and combined >= 0.84):
                role = h_role[matched_hid]
                verdict_counts[f"EXCLUDE_template_leak_{role}"] += 1
                excluded_details.append(
                    {
                        "pdf_id": pid,
                        "reason": f"template_leak_{role}",
                        "matched_holdout": matched_hid,
                        "visual_sim": round(max_vis, 4),
                        "ocr_sim": round(ocr_sim, 4),
                        "combined_sim": round(combined, 4),
                    }
                )
                continue

        valid_pages, trim_reason = _detect_ocr_copy_boundary(page_texts)
        trim_counts[trim_reason.split("_sim")[0]] += 1
        if valid_pages < len(page_texts):
            trimmed_details.append(
                {
                    "pdf_id": pid,
                    "ocr_pages": len(page_texts),
                    "active_pages": valid_pages,
                    "reason": trim_reason,
                }
            )
        verdict_counts["KEEP_clean_leak_free"] += 1
        keep_ids.append(pid)
        untapped_active_pages[pid] = valid_pages

    # 3. Also audit existing v3 multi-page docs in `PPOCR_1918_DIR` for any triplicate copy sets!
    v3_bp_path = _PROJECT_ROOT / "artifacts/macro-layout-flow-v3/extracted-blueprints.jsonl"
    v3_active_pages: dict[str, int] = {}
    v3_trimmed: list[dict[str, Any]] = []
    if v3_bp_path.exists():
        v3_bps = [
            json.loads(line)
            for line in v3_bp_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for b in v3_bps:
            doc_id = str(b["source_document_id"])
            pdf_id = rmap.get(doc_id, doc_id)
            p_texts = _load_ppocr_page_texts(PPOCR_1918_DIR, pdf_id)
            if len(p_texts) >= 2:
                valid_n, reason = _detect_ocr_copy_boundary(p_texts)
                if valid_n < len(p_texts):
                    v3_active_pages[doc_id] = valid_n
                    v3_trimmed.append(
                        {
                            "document_id": doc_id,
                            "pdf_id": pdf_id,
                            "ocr_pages": len(p_texts),
                            "active_pages": valid_n,
                            "reason": reason,
                        }
                    )

    page_hist = Counter(untapped_active_pages.values())
    tot_pages = sum(untapped_active_pages.values())
    tot_cont = sum(n - 1 for n in untapped_active_pages.values())

    print("\n=== Post-OCR Forensic & Leakage Firewall Verdicts ===")
    for k, v in verdict_counts.most_common():
        print(f"  {k:38s}: {v}")
    print("\n=== Clean Leak-Free Untapped Active Page Distribution ===")
    for k in sorted(page_hist):
        print(f"  {k}p: {page_hist[k]} docs")
    print(
        f"  TOTAL CLEAN LEAK-FREE UNTAPPED: {len(keep_ids)} docs | "
        f"{tot_pages} pages | {tot_cont} p2..p5 continuation pages"
    )
    print(f"  Untapped post-OCR copy-boundary trims applied: {len(trimmed_details)}")
    print(f"  Existing v3 multi-page copy-boundary trims detected: {len(v3_trimmed)}")

    splits_out = OUT_DIR / "untapped-leak-free-splits-v4.json"
    splits_out.write_text(
        json.dumps(
            {
                "leak_free_mining_pdf_ids": keep_ids,
                "active_pages_by_pdf_id": untapped_active_pages,
                "v3_trimmed_active_pages": v3_active_pages,
                "protected_eval_count": len(eval_pdf_ids),
                "protected_gate2_count": len(gate2_pdf_ids),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    audit_out = OUT_DIR / "post-ocr-firewall-audit-v4.json"
    audit_out.write_text(
        json.dumps(
            {
                "verdict_counts": dict(verdict_counts.most_common()),
                "trim_counts": dict(trim_counts.most_common()),
                "clean_page_distribution": {str(k): v for k, v in sorted(page_hist.items())},
                "clean_docs": len(keep_ids),
                "clean_pages": tot_pages,
                "clean_continuation_pages": tot_cont,
                "untapped_trimmed_docs": trimmed_details,
                "v3_trimmed_docs": v3_trimmed,
                "excluded_details": excluded_details,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote splits: {splits_out}")
    print(f"Wrote audit : {audit_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
