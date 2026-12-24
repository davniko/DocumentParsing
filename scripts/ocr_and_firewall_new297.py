"""GPU PP-OCRv6 + Post-OCR Forensic Filter + 351-Protected-Doc Leakage Firewall for 297 New Retained Catalog BLC+SWB PDFs."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
os.environ.setdefault("FLAGS_fraction_of_gpu_memory_to_use", "0.05")
os.environ.setdefault("FLAGS_eager_delete_tensor_gb", "0.0")
os.environ.setdefault("FLAGS_fast_eager_deletion_mode", "1")
os.environ.setdefault("FLAGS_gpu_memory_limit_mb", "7500")

import pypdfium2 as pdfium  # noqa: E402
from run_pillar1_validation_batch import _build_paddle_settings  # noqa: E402

from document_ocr.hashing import sha256_file  # noqa: E402
from document_ocr.paddle_ocr.backend import PaddleBackend, normalize_result  # noqa: E402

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


def _tokens(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9]{3,}", text.lower())
        if t not in {"the", "and", "for", "page", "copy", "original", "first", "second", "third"}
    }


def _detect_ocr_copy_boundary(page_texts: list[tuple[int, str]]) -> tuple[int, str]:
    n = len(page_texts)
    if n <= 1:
        return n, "single_page"
    toks = [_tokens(txt) for _, txt in page_texts]
    if len(toks[0]) < 12:
        return n, "low_tok_p0"
    for k in range(1, n):
        if len(toks[k]) < 12:
            continue
        u = len(toks[0] | toks[k])
        sim = len(toks[0] & toks[k]) / u if u else 0.0
        if sim >= 0.65 or (sim >= 0.52 and bool(BL_TITLE_RE.search(page_texts[k][1]))):
            return k, f"trimmed_repeat_cover_at_p{k}_sim{sim:.2f}"
        if (
            NON_BL_STRONG.search(page_texts[k][1])
            and not BL_TITLE_RE.search(page_texts[k][1])
            and len(BL_WORDS_BROAD.findall(page_texts[k][1])) < 3
        ):
            return k, f"trimmed_non_bl_at_p{k}"
    valid_n = n
    while valid_n > 1 and page_texts[valid_n - 1][0] < 3:
        valid_n -= 1
    return (valid_n, f"trimmed_trailing_blank_to_{valid_n}p") if valid_n < n else (n, "continuous_single_bl")

OUT_DIR = REPO_ROOT / "artifacts/paddle-ocr/catalog-new296-clipped4-ppocr6-v1"
PROTECTED_CACHE_DIRS = (
    REPO_ROOT / "artifacts/paddle-ocr/filtered-bl-swb-max5-1918-ppocr6-v1",
    REPO_ROOT / "artifacts/paddle-ocr/untapped-bl-swb-v4-clipped5-ppocr6-v1",
)


def _visual_vec32_pil(img: Image.Image) -> np.ndarray:
    gray = ImageOps.grayscale(img).resize((32, 32), Image.Resampling.BILINEAR)
    arr = 255.0 - np.asarray(gray, dtype=np.float32).reshape(-1)
    nrm = float(np.linalg.norm(arr))
    return arr / nrm if nrm > 1e-6 else arr


def _anchor_sig(text: str) -> str:
    hits = [m.group(0).lower().strip() for m in ANCHOR_RE.finditer(text)]
    return " ".join(hits[:40])


def _load_protected_signatures() -> list[tuple[str, np.ndarray | None, str]]:
    """Load visual 32x32 + OCR anchor signatures for all 351 protected Val/Ext/Pilot/Gate2 docs."""
    src_j = json.loads((REPO_ROOT / "artifacts/r37-structure-20261220/sources.json").read_text(encoding="utf-8"))
    prot_pdfs: set[str] = set()
    for pv in (src_j.get("protected_panels") or {}).values():
        if isinstance(pv, dict):
            for v in pv.values():
                prot_pdfs.add(str(v).removeprefix("pdf_").removeprefix("doc_"))

    sigs: list[tuple[str, np.ndarray | None, str]] = []
    seen: set[str] = set()
    for cdir in PROTECTED_CACHE_DIRS:
        for pid in sorted(prot_pdfs):
            if pid in seen:
                continue
            p_key = f"pdf_{pid}"
            pg_dir = cdir / "pages" / p_key
            if not pg_dir.is_dir():
                continue
            p0_files = sorted(pg_dir.glob("*.json"))
            if not p0_files:
                continue
            payload = json.loads(p0_files[0].read_text(encoding="utf-8"))
            lines = payload.get("result", {}).get("lines") or []
            txt = "\n".join(str(ln.get("text") or "").strip() for ln in lines if str(ln.get("text") or "").strip())
            anc = _anchor_sig(txt)
            # Optional raster thumbnail if present
            vec = None
            for rp in (cdir / "rasters" / p_key / "000001.png", cdir / "renders" / p_key / "000001.png"):
                if rp.exists():
                    with Image.open(rp) as im:
                        vec = _visual_vec32_pil(im)
                    break
            sigs.append((pid, vec, anc))
            seen.add(pid)
    # Also add Val-60 + Ext-89 directly from curated R35 jsonls so 100% of Real-149 is covered!
    for rel in (
        "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl",
        "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35.jsonl",
    ):
        for ln in (REPO_ROOT / rel).open(encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            did = str(r.get("documentId") or "").removeprefix("doc_")
            if did in seen or not r.get("pages"):
                continue
            txt = "\n".join(str(rg.get("text") or "").strip() for rg in r["pages"][0].get("regions") or [])
            sigs.append((did, None, _anchor_sig(txt)))
            seen.add(did)
    return sigs


def main() -> None:
    cands = json.loads((OUT_DIR / "candidates.json").read_text(encoding="utf-8"))
    pages_root = OUT_DIR / "pages"
    thumbs_root = OUT_DIR / "p0_thumbs"
    pages_root.mkdir(parents=True, exist_ok=True)
    thumbs_root.mkdir(parents=True, exist_ok=True)

    print(f"[New297 OCR] Starting GPU PP-OCRv6 on {len(cands)} PDFs...", flush=True)
    backend = PaddleBackend(_build_paddle_settings(device="gpu:0", cpu_threads=4))
    t0 = time.perf_counter()
    tot_pages = 0
    errors: list[dict[str, Any]] = []
    consec_errors = 0

    try:
        with tempfile.TemporaryDirectory(prefix="new297_ocr_") as td:
            tmp = Path(td)
            for idx, cand in enumerate(cands):
                pid = cand["pdf_id"]
                doc_out = pages_root / pid
                thumb_p = thumbs_root / f"{pid}_p0.png"
                if doc_out.is_dir() and thumb_p.exists() and len(list(doc_out.glob("*.json"))) >= 1:
                    tot_pages += len(list(doc_out.glob("*.json")))
                    consec_errors = 0
                    continue
                pdf_path = Path(cand["wsl_pdf_path"])
                if not pdf_path.exists():
                    errors.append({"pdf_id": pid, "error": f"missing_pdf:{pdf_path}"})
                    continue
                doc_out.mkdir(parents=True, exist_ok=True)
                try:
                    pdf = pdfium.PdfDocument(str(pdf_path))
                    n_pg = min(int(cand["max_pages_to_ocr"]), len(pdf))
                    for pi in range(n_pg):
                        pil = pdf[pi].render(scale=200.0 / 72.0).to_pil().convert("RGB")
                        # Cap extreme huge scans to max 2600px long side for consistent DPI/speed
                        if max(pil.size) > 2600:
                            sc = 2600.0 / max(pil.size)
                            pil = pil.resize((int(pil.width * sc), int(pil.height * sc)), Image.Resampling.LANCZOS)
                        if pi == 0:
                            pil.resize((256, int(256 * pil.height / max(1, pil.width))), Image.Resampling.BILINEAR).save(thumb_p)
                        img_p = tmp / f"{pid}_p{pi}.png"
                        pil.save(img_p, format="PNG", compress_level=1)
                        r_sha = sha256_file(img_p)
                        it = iter(backend.engine.predict_iter(str(img_p)))
                        res_obj = next(it, None)
                        if res_obj is None or "error" in res_obj:
                            raise RuntimeError(f"PP-OCRv6 failed: {res_obj}")
                        native = res_obj.json["res"]
                        coord_arr = res_obj["doc_preprocessor_res"]["output_img"]
                        h_img, w_img = coord_arr.shape[:2]
                        norm = normalize_result(native, w_img, h_img)
                        page_payload = {
                            "page_index": pi,
                            "raster_sha256": r_sha,
                            "result": norm,
                        }
                        (doc_out / f"{pi + 1:06d}.json").write_text(
                            json.dumps(page_payload, ensure_ascii=False), encoding="utf-8"
                        )
                        img_p.unlink(missing_ok=True)
                        tot_pages += 1
                    pdf.close()
                    consec_errors = 0
                except Exception as exc:
                    consec_errors += 1
                    errors.append({"pdf_id": pid, "error": f"{type(exc).__name__}: {exc}"})
                    print(f"  [ERR] {pid}: {type(exc).__name__}: {exc}", flush=True)
                    if consec_errors >= 5:
                        raise RuntimeError(f"Aborting after {consec_errors} consecutive OCR errors; last={exc}") from exc
                if (idx + 1) % 25 == 0 or (idx + 1) == len(cands) or idx == 0:
                    el = time.perf_counter() - t0
                    print(
                        f"  [{idx + 1:3d}/{len(cands)}] pages={tot_pages} errs={len(errors)} | {el:.1f}s ({el/max(1,tot_pages):.2f}s/pg)",
                        flush=True,
                    )
    finally:
        backend.close()

    # Step 2: Post-OCR Forensic Filter, Copy-Boundary Trimmer & 351-Protected-Doc Firewall!
    print("[New297 Firewall] Running forensic gate + copy trimmer + 351-doc leakage firewall...", flush=True)
    prot_sigs = _load_protected_signatures()
    print(f"  Loaded {len(prot_sigs)} protected reference signatures", flush=True)

    verdicts = Counter()
    kept_docs: list[dict[str, Any]] = []
    dropped_docs: list[dict[str, Any]] = []

    for cand in cands:
        pid = cand["pdf_id"]
        doc_dir = pages_root / pid
        pfiles = sorted(doc_dir.glob("*.json")) if doc_dir.is_dir() else []
        if not pfiles:
            verdicts["EXCLUDE_ocr_failed"] += 1
            dropped_docs.append({"pdf_id": pid, "reason": "ocr_failed"})
            continue

        pg_texts: list[tuple[int, str]] = []
        for pf in pfiles:
            pl = json.loads(pf.read_text(encoding="utf-8"))
            lns = [str(x.get("text") or "").strip() for x in pl["result"]["lines"] if str(x.get("text") or "").strip()]
            pg_texts.append((len(lns), "\n".join(lns)))

        n_p0, txt_p0 = pg_texts[0]
        if n_p0 < 15:
            verdicts["EXCLUDE_blank_or_low_lines"] += 1
            dropped_docs.append({"pdf_id": pid, "reason": f"low_lines:{n_p0}"})
            continue
        ar_chars = len(AR_RE.findall(txt_p0))
        if ar_chars > 25 and ar_chars / max(1, len(txt_p0)) > 0.12:
            verdicts["EXCLUDE_arabic_or_non_english"] += 1
            dropped_docs.append({"pdf_id": pid, "reason": "arabic_heavy"})
            continue
        bl_hits = len(BL_WORDS_BROAD.findall(txt_p0))
        if bl_hits < 3 or (NON_BL_STRONG.search(txt_p0) and not BL_TITLE_RE.search(txt_p0) and bl_hits < 5):
            verdicts["EXCLUDE_non_bl_signal"] += 1
            dropped_docs.append({"pdf_id": pid, "reason": f"non_bl_signal:hits={bl_hits}"})
            continue

        # Template-leakage firewall against all 351 protected Val/Ext/Pilot/Gate2 docs!
        anc_c = _anchor_sig(txt_p0)
        thumb_p = thumbs_root / f"{pid}_p0.png"
        vec_c = None
        if thumb_p.exists():
            with Image.open(thumb_p) as im:
                vec_c = _visual_vec32_pil(im)

        leaked_match = None
        for p_id, p_vec, p_anc in prot_sigs:
            v_sim = float(np.dot(vec_c, p_vec)) if (vec_c is not None and p_vec is not None) else 0.0
            o_sim = SequenceMatcher(None, anc_c, p_anc).ratio() if (anc_c and p_anc) else 0.0
            comb = 0.5 * v_sim + 0.5 * o_sim
            if v_sim >= 0.965 or (v_sim >= 0.90 and o_sim >= 0.72 and comb >= 0.84) or o_sim >= 0.90:
                leaked_match = f"{p_id}(v={v_sim:.3f},o={o_sim:.3f})"
                break
        if leaked_match:
            verdicts["EXCLUDE_template_leak_protected"] += 1
            dropped_docs.append({"pdf_id": pid, "reason": f"template_leak:{leaked_match}"})
            continue

        valid_n, trim_rsn = _detect_ocr_copy_boundary(pg_texts)
        verdicts["KEEP_clean_leak_free"] += 1
        kept_docs.append(
            {
                **cand,
                "active_pages": valid_n,
                "trim_reason": trim_rsn,
                "p0_lines": n_p0,
            }
        )

    audit = {
        "total_candidates": len(cands),
        "ocr_errors": len(errors),
        "verdict_counts": dict(verdicts),
        "kept_docs": len(kept_docs),
        "kept_pages": sum(d["active_pages"] for d in kept_docs),
        "kept": kept_docs,
        "dropped": dropped_docs,
    }
    (OUT_DIR / "firewall_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[New297 DONE in {time.perf_counter() - t0:.1f}s] verdicts={dict(verdicts)} | kept_docs={len(kept_docs)} kept_pages={audit['kept_pages']}", flush=True)


if __name__ == "__main__":
    main()
