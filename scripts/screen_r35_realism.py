"""Tier 2 surface realism, spatial/lexical discriminator & giveaway audit for R35 corpora.

Computes:
  1. True Spatial/Box/Reading-Order 5-fold CV AUC (Real Val-60 + Ext-89 vs candidate)
  2. Corridor+Number-Masked Text 5-fold CV AUC + top synthetic-betraying & missing real phrases
     (strictly diagnostic giveaway finder per Audit §8.2 — never a standalone scale-up criterion!)
  3. Targeted OCR surface rates: bare unlabeled seals, container-to-seal OCR region distance,
     3-hyphen phone strings, post-country address tails, UUID/short party IDs, and Bank/TO-ORDER
     cargo-body IMPORTER ID routing.

Usage:
    PYTHONPATH=src python scripts/screen_r35_realism.py \
        --cand artifacts/r37-v3-decoupled-verify-200/clean_records.jsonl \
        --out artifacts/r37-v3-realism-screen.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VAL60 = ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl"
DEFAULT_EXT89 = ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35.jsonl"

_GEO_TOKENS: tuple[str, ...] = (
    "EGYPT",
    "EGYPTIAN",
    "ALEXANDRIA",
    "CAIRO",
    "DAMIETTA",
    "SOKHNA",
    "PORT SAID",
    "ACID",
    "DUBAI",
    "ABU DHABI",
    "JEBEL ALI",
    "SHARJAH",
    "EMIRATES",
    "UNITED ARAB",
    "UAE",
)
_ALNUM_RE = re.compile(r"[^A-Z0-9]+")
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


def _load_jsonl(paths: list[Path], limit: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit > 0 and len(rows) >= limit:
                return rows
    return rows


def _box_from_reg(rg: dict[str, Any]) -> list[float] | None:
    b = rg.get("box") or rg.get("bbox")
    if isinstance(b, (list, tuple)) and len(b) >= 4:
        return [float(v) for v in b[:4]]
    return None


def extract_spatial_features(rec: dict[str, Any]) -> dict[str, float]:
    """Extract 16 true page-0 spatial geometry & reading-order features."""
    pages = rec.get("pages") or []
    p0 = pages[0] if pages else {}
    regs0 = p0.get("regions") or p0.get("lines") or []
    pw = float(p0.get("width") or 1000.0) or 1000.0
    ph = float(p0.get("height") or 1000.0) or 1000.0
    xs, ys, ws, hs, x2s, y2s, lens = [], [], [], [], [], [], []
    same_y, back_y, x1_bins = 0, 0, set()
    prev_y = -1.0
    for rg in regs0:
        lens.append(len(str(rg.get("text") or "").strip()))
        bb = _box_from_reg(rg)
        if not bb:
            continue
        x1, y1, x2, y2 = bb
        if x2 > 1.5 or y2 > 1.5:
            x1, x2 = x1 / pw, x2 / pw
            y1, y2 = y1 / ph, y2 / ph
        xs.append(x1)
        ys.append(y1)
        x2s.append(x2)
        y2s.append(y2)
        ws.append(max(0.0, x2 - x1))
        hs.append(max(0.0, y2 - y1))
        x1_bins.add(round(x1 * 40))
        if prev_y >= 0:
            if abs(y1 - prev_y) < 0.008:
                same_y += 1
            if y1 < prev_y - 0.015:
                back_y += 1
        prev_y = y1
    n = max(1, len(xs))
    raw = str(rec.get("joinedRawText") or "")
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    upper_frac = sum(1 for ln in lines if ln == ln.upper() and any(c.isalpha() for c in ln)) / max(
        1, len(lines)
    )
    return {
        "n_pages": float(len(pages)),
        "p0_regs": float(len(regs0)),
        "x1_bins_40": float(len(x1_bins)),
        "mean_w": statistics.mean(ws) if ws else 0.0,
        "p90_w": sorted(ws)[int(0.9 * len(ws))] if ws else 0.0,
        "mean_h": statistics.mean(hs) if hs else 0.0,
        "std_h": statistics.pstdev(hs) if len(hs) > 1 else 0.0,
        "min_x1": min(xs, default=0.0),
        "max_x2": max(x2s, default=0.0),
        "min_y1": min(ys, default=0.0),
        "max_y2": max(y2s, default=0.0),
        "same_y_frac": same_y / n,
        "back_y_frac": back_y / n,
        "mean_chars": statistics.mean(lens) if lens else 0.0,
        "p90_chars": sorted(lens)[int(0.9 * len(lens))] if lens else 0.0,
        "upper_frac": upper_frac,
    }


def _mask_corridor_and_ids(raw: str) -> str:
    s = raw.upper()
    s = re.sub(r"\b[A-Z]{4}\d{7}\b", " CTRID ", s)
    s = re.sub(r"\b\d[\d.,/-]*\b", " NUM ", s)
    for geo in _GEO_TOKENS:
        s = s.replace(geo, " GEO ")
    return s


def surface_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure key OCR surface realism distributions on a corpus."""
    bare_seals, total_seals = 0, 0
    seal_dists: list[int] = []
    phones_tot, phones_3hy = 0, 0
    addr_with_c, addr_after_c = 0, 0
    pids_tot, pids_rare = 0, 0
    for r in rows:
        t = r.get("target") or {}
        raw = str(r.get("joinedRawText") or "")
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        reg_alnums = [
            _ALNUM_RE.sub("", str(rg.get("text") or "").upper())
            for pg in (r.get("pages") or [])
            for rg in (pg.get("regions") or pg.get("lines") or [])
        ]
        for c in t.get("containerInformation") or []:
            seals = [
                s for s in (c.get("seals") or []) if isinstance(s, dict) and s.get("sealNumber")
            ]
            if not seals:
                continue
            s0 = str(seals[0]["sealNumber"]).upper()
            hit_ln = next((ln for ln in lines if s0 in ln.upper()), "")
            if hit_ln:
                total_seals += 1
                hu = hit_ln.upper()
                if not any(tok in hu for tok in ("SEAL", "S/N", "SL:", "C.S.NO", "A.S.NO")):
                    bare_seals += 1
            cid_n = _ALNUM_RE.sub("", str(c.get("equipmentIdentifier") or "").upper())
            s0_n = _ALNUM_RE.sub("", s0)
            ci = [i for i, x in enumerate(reg_alnums) if cid_n and cid_n in x]
            si = [i for i, x in enumerate(reg_alnums) if s0_n and s0_n in x]
            if ci and si:
                seal_dists.append(min(abs(a - b) for a in ci for b in si))
        for p in (t.get("parties") or {}).values():
            ps = p if isinstance(p, list) else ([p] if isinstance(p, dict) else [])
            for obj in ps:
                for ph in (obj.get("contactDetails") or {}).get("phoneNumbers") or []:
                    phones_tot += 1
                    if str(ph).count("-") >= 3:
                        phones_3hy += 1
                ad = str(obj.get("addressLine") or "").strip()
                ct = str(obj.get("country") or "").strip().upper()
                if ad and ct and ct in ad.upper():
                    addr_with_c += 1
                    pos = ad.upper().rfind(ct)
                    if len(ad[pos + len(ct) :].strip(" .,;-")) >= 2:
                        addr_after_c += 1
                for pid in obj.get("partyIdentifiers") or []:
                    pids_tot += 1
                    v = str(pid.get("value") or "").strip()
                    if _UUID_RE.fullmatch(v) or (len(v) <= 6 and v.isdigit()):
                        pids_rare += 1
    return {
        "n_docs": len(rows),
        "bare_seals_pct": round(100.0 * bare_seals / max(1, total_seals), 1),
        "bare_seals": [bare_seals, total_seals],
        "ctr_seal_dist_gt2_pct": round(
            100.0 * sum(1 for d in seal_dists if d > 2) / max(1, len(seal_dists)), 1
        ),
        "ctr_seal_dist_max_mean": round(statistics.mean(seal_dists), 2) if seal_dists else 0.0,
        "phones_ge3_hyphens_pct": round(100.0 * phones_3hy / max(1, phones_tot), 1),
        "addr_after_country_pct": round(100.0 * addr_after_c / max(1, addr_with_c), 1),
        "uuid_or_short_pids_pct": round(100.0 * pids_rare / max(1, pids_tot), 1),
    }


def evaluate_realism(
    cand_rows: list[dict[str, Any]], real_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Run dual spatial + corridor-masked lexical discriminators and surface diagnostics."""
    rf = [extract_spatial_features(r) for r in real_rows]
    sf = [extract_spatial_features(r) for r in cand_rows]
    keys = list(rf[0].keys())

    X_sp = np.array([[x[k] for k in keys] for x in rf] + [[x[k] for k in keys] for x in sf])
    y = np.array([1] * len(rf) + [0] * len(sf))
    sp_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5))
    sp_aucs = cross_val_score(sp_clf, X_sp, y, cv=5, scoring="roc_auc")
    sp_clf.fit(X_sp, y)
    sp_coefs = sorted(
        zip(sp_clf.named_steps["logisticregression"].coef_[0], keys, strict=True),
        key=lambda t: abs(t[0]),
        reverse=True,
    )

    texts = [_mask_corridor_and_ids(str(r.get("joinedRawText") or "")) for r in real_rows] + [
        _mask_corridor_and_ids(str(r.get("joinedRawText") or "")) for r in cand_rows
    ]
    txt_clf = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=3000),
        LogisticRegression(max_iter=1000, C=1.0),
    )
    txt_aucs = cross_val_score(txt_clf, texts, y, cv=5, scoring="roc_auc")
    txt_clf.fit(texts, y)
    feats = txt_clf.named_steps["tfidfvectorizer"].get_feature_names_out()
    w = txt_clf.named_steps["logisticregression"].coef_[0]
    top_syn_phrases = [
        [str(f), round(float(c), 3)] for c, f in sorted(zip(w, feats, strict=True))[:15]
    ]
    top_real_phrases = [
        [str(f), round(float(c), 3)]
        for c, f in sorted(zip(w, feats, strict=True), reverse=True)[:15]
    ]

    # Top overrepresented unigram/bigram giveaways
    def _doc_toks(r: dict[str, Any]) -> set[str]:
        s = re.sub(r"\b[A-Z]{4}\d{7}\b", " <CTRID> ", str(r.get("joinedRawText") or "").upper())
        s = re.sub(r"\d+", "<NUM>", s)
        toks = re.findall(r"[A-Z<][A-Z<>/_'-]{2,}", s)
        return set(toks) | {f"{toks[i]} {toks[i + 1]}" for i in range(len(toks) - 1)}

    cr, cs = Counter(), Counter()
    for r in real_rows:
        cr.update(_doc_toks(r))
    for r in cand_rows:
        cs.update(_doc_toks(r))
    nr, ns = len(real_rows), len(cand_rows)
    giveaways = []
    for tok, cnt_s in cs.items():
        if cnt_s < max(10, int(0.10 * ns)):
            continue
        ps = (cnt_s + 0.5) / (ns + 1.0)
        pr = (cr[tok] + 0.5) / (nr + 1.0)
        if ps / pr >= 3.0:
            giveaways.append(
                [
                    round(ps - pr, 3),
                    round(100.0 * cnt_s / ns, 1),
                    round(100.0 * cr[tok] / nr, 1),
                    tok,
                ]
            )
    giveaways.sort(reverse=True)

    return {
        "spatial_only_cv_auc_mean": round(float(sp_aucs.mean()), 4),
        "spatial_only_cv_auc_std": round(float(sp_aucs.std()), 4),
        "spatial_top_giveaways": [
            {
                "feature": k,
                "coef": round(float(c), 3),
                "real_mean": round(statistics.mean(x[k] for x in rf), 4),
                "cand_mean": round(statistics.mean(x[k] for x in sf), 4),
            }
            for c, k in sp_coefs[:8]
        ],
        "masked_text_cv_auc_mean": round(float(txt_aucs.mean()), 4),
        "masked_text_cv_auc_std": round(float(txt_aucs.std()), 4),
        "top_synthetic_phrases": top_syn_phrases,
        "top_real_phrases": top_real_phrases,
        "top_overrepresented_tokens": giveaways[:15],
        "cand_surface": surface_diagnostics(cand_rows),
        "real_surface": surface_diagnostics(real_rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Tier 2 surface realism & discriminator screen.")
    ap.add_argument("--cand", type=Path, nargs="+", required=True, help="Candidate JSONL path(s)")
    ap.add_argument(
        "--real",
        type=Path,
        nargs="+",
        default=[DEFAULT_VAL60, DEFAULT_EXT89],
        help="Real reference JSONL path(s)",
    )
    ap.add_argument("--limit", type=int, default=400, help="Max candidate docs to sample (0=all)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    cand_rows = _load_jsonl(args.cand, limit=args.limit)
    real_rows = _load_jsonl(args.real)
    rep = evaluate_realism(cand_rows, real_rows)
    elapsed = time.perf_counter() - t0
    rep["elapsed_seconds"] = round(elapsed, 2)

    print(f"=== R35 TIER-2 SURFACE REALISM SCREEN ({elapsed:.2f}s) ===")
    print(
        f"  Spatial-Only 5-Fold AUC   : {rep['spatial_only_cv_auc_mean']:.4f}"
        f" +/- {rep['spatial_only_cv_auc_std']:.4f} (target <0.75)"
    )
    print(
        f"  Masked-Text 5-Fold AUC    : {rep['masked_text_cv_auc_mean']:.4f}"
        f" +/- {rep['masked_text_cv_auc_std']:.4f} (diagnostic <0.85)"
    )
    cs, rs = rep["cand_surface"], rep["real_surface"]
    print(
        f"  Bare unlabeled seals      : cand={cs['bare_seals_pct']}% {cs['bare_seals']}"
        f" | real={rs['bare_seals_pct']}% {rs['bare_seals']}"
    )
    print(
        f"  Ctr-seal dist >2 regs     : cand={cs['ctr_seal_dist_gt2_pct']}%"
        f" (mean={cs['ctr_seal_dist_max_mean']})"
        f" | real={rs['ctr_seal_dist_gt2_pct']}% (mean={rs['ctr_seal_dist_max_mean']})"
    )
    print(
        f"  Phones >=3 hyphens        : cand={cs['phones_ge3_hyphens_pct']}%"
        f" | real={rs['phones_ge3_hyphens_pct']}%"
    )
    print(
        f"  Addr text AFTER country   : cand={cs['addr_after_country_pct']}%"
        f" | real={rs['addr_after_country_pct']}%"
    )
    print(
        f"  UUID / <=6-digit partyIDs : cand={cs['uuid_or_short_pids_pct']}%"
        f" | real={rs['uuid_or_short_pids_pct']}%"
    )
    print("  Top spatial giveaways:")
    for g in rep["spatial_top_giveaways"][:5]:
        print(
            f"    {g['feature']:14s}: coef={g['coef']:+.3f}"
            f" (real={g['real_mean']:.3f}, cand={g['cand_mean']:.3f})"
        )
    print("  Top overrepresented OCR tokens (>=3x):")
    for _, sp, rp, tok in rep["top_overrepresented_tokens"][:8]:
        print(f"    cand={sp:5.1f}% | real={rp:5.1f}% | {tok}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
