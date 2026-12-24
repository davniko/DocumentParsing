"""Compile Clean 1,557-Doc Train / 169-Doc Val Decoupled Blank-Form + BlockClerkFlow Corpus.

Reuses all existing leak-free Flow v6.1 Guillotine trees (`1,468 + 89 = 1,557` train docs,
`169` untouched val docs), raw PP-OCRv6 caches, native PDF font binaries (from structural ledger
when present), and full-parity R35/R34v2 target groundings (`$0` API spend, `< 45s`).

Outputs:
  - `artifacts/flow-v62-decoupled-data/decoupled_train_pages.jsonl`
  - `artifacts/flow-v62-decoupled-data/decoupled_val_pages.jsonl`
  - `artifacts/flow-v62-decoupled-data/decoupled_corpus_audit.json`
"""

from __future__ import annotations

import collections
import gzip
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from document_ocr.synthesis.flow_v6.clerk_atom_extractor import (
    canonicalize_semantic_atom_type,
    extract_primary_instance_index,
)
from document_ocr.synthesis.flow_v6.clerk_v2_target_grounder import ground_r35_target_to_ocr_pages
from document_ocr.synthesis.flow_v6.decoupled_block_extractor import extract_decoupled_page_blocks
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    GuillotineDocumentRecord,
    resolve_flat_tree_boxes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PPOCR_CACHE_DIRS = (
    REPO_ROOT / "artifacts/paddle-ocr/filtered-bl-swb-max5-1918-ppocr6-v1/pages",
    REPO_ROOT / "artifacts/paddle-ocr/untapped-bl-swb-v4-clipped5-ppocr6-v1/pages",
    REPO_ROOT / "artifacts/paddle-ocr/catalog-new296-clipped4-ppocr6-v1/pages",
)


def _load_ppocr_pages_raw(pdf_id: str, max_pages: int | None = None) -> tuple[list[list[dict[str, Any]]], list[tuple[float, float]]]:
    doc_dir = next((root / pdf_id for root in PPOCR_CACHE_DIRS if (root / pdf_id).is_dir() and any((root / pdf_id).glob("*.json"))), None)
    if doc_dir is None:
        return [], []
    pfiles = sorted(doc_dir.glob("*.json"))
    if max_pages is not None and max_pages > 0:
        pfiles = pfiles[:max_pages]
    pages_regs: list[list[dict[str, Any]]] = []
    pages_dims: list[tuple[float, float]] = []
    for pf in pfiles:
        res = json.loads(pf.read_text(encoding="utf-8"))["result"]
        pw, ph = float(res["width"]), float(res["height"])
        regs = [
            {
                "index": int(ln.get("index", idx)),
                "text": str(ln.get("text") or "").strip(),
                "box": [float(v) for v in ln["bbox"]],
            }
            for idx, ln in enumerate(res.get("lines") or [])
            if ln.get("bbox") and len(ln["bbox"]) == 4
        ]
        pages_regs.append(regs)
        pages_dims.append((pw, ph))
    return pages_regs, pages_dims


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.open(encoding="utf-8") if ln.strip()]


def _load_obs_fonts_and_ledger_atoms(
    obs_path: Path,
    pp_pages: list[list[dict[str, Any]]],
    pp_dims: list[tuple[float, float]],
) -> tuple[dict[int, dict[int, str]], dict[tuple[int, int], list[tuple[str, int]]]]:
    """Extract BOTH per-page PDF `font_sha256` (from `obs_pg.physical.anchors`) AND exact ledger
    `graph.by_path` semantic bindings aligned to `pp_pages` `(page_idx, region_pos)` indices!
    """
    if not obs_path.exists():
        return {}, {}
    obs = json.loads(gzip.decompress(obs_path.read_bytes()).decode("utf-8"))

    # 1. Decode ledger graph.by_path -> (orig_pi_or_pi, obs_region_index) -> [(atom_type, inst_idx)]
    graph = obs.get("graph") or {}
    by_path = graph.get("by_path") or {}
    occurrences = graph.get("occurrences") or []
    pieces = graph.get("pieces") or []
    obs_atoms: dict[tuple[int, int], list[tuple[str, int]]] = collections.defaultdict(list)
    for path_key, occ_idxs in by_path.items():
        atom_t = canonicalize_semantic_atom_type(path_key)
        inst_i = extract_primary_instance_index(path_key)
        pair = (atom_t, inst_i)
        for oi in occ_idxs:
            if not (0 <= oi < len(occurrences)):
                continue
            for pi_idx in occurrences[oi].get("pieces") or []:
                if not (0 <= pi_idx < len(pieces)):
                    continue
                sp = pieces[pi_idx].get("span")
                if isinstance(sp, list) and len(sp) >= 2:
                    key = (int(sp[0]), int(sp[1]))
                    if pair not in obs_atoms[key]:
                        obs_atoms[key].append(pair)

    font_out: dict[int, dict[int, str]] = {}
    atoms_out: dict[tuple[int, int], list[tuple[str, int]]] = collections.defaultdict(list)

    for pi, obs_pg in enumerate(obs.get("pages") or []):
        orig_pi = int(obs_pg.get("original_page_index", pi))
        src_pi = orig_pi if orig_pi < len(pp_pages) else (pi if pi < len(pp_pages) else -1)
        if src_pi < 0:
            continue
        frame = obs_pg.get("frame") or {}
        pw_o = max(1.0, float(frame.get("width") or pp_dims[src_pi][0]))
        ph_o = max(1.0, float(frame.get("height") or pp_dims[src_pi][1]))
        pw_p = max(1.0, float(pp_dims[src_pi][0]))
        ph_p = max(1.0, float(pp_dims[src_pi][1]))

        # Map obs region index -> font_sha256 from page-level `physical.anchors`
        reg_sha: dict[int, str] = {}
        for anc in (obs_pg.get("physical") or {}).get("anchors") or []:
            ari = anc.get("region")
            sha = str(anc.get("font_sha256") or "")
            if ari is not None and sha and int(ari) not in reg_sha:
                reg_sha[int(ari)] = sha

        # Index obs regions by region index + normalized bbox center
        obs_by_idx: dict[int, dict[str, Any]] = {}
        obs_pts: list[tuple[float, float, int]] = []
        for reg in obs_pg.get("regions") or []:
            if reg.get("blank"):
                continue
            ori = int(reg["index"])
            bx = reg.get("box")
            obs_by_idx[ori] = reg
            if bx and len(bx) == 4:
                obs_pts.append((0.5 * (bx[0] + bx[2]) / pw_o, 0.5 * (bx[1] + bx[3]) / ph_o, ori))

        pg_fonts: dict[int, str] = {}
        for pos, prg in enumerate(pp_pages[src_pi]):
            pri = int(prg.get("index", pos))
            bx = prg["box"]
            cx, cy = 0.5 * (bx[0] + bx[2]) / pw_p, 0.5 * (bx[1] + bx[3]) / ph_p
            matched_ori = pri if pri in obs_by_idx else -1
            if matched_ori < 0 and obs_pts:
                best_d = 0.018
                for ox, oy, ori in obs_pts:
                    d = abs(cx - ox) + abs(cy - oy)
                    if d < best_d:
                        best_d = d
                        matched_ori = ori
            if matched_ori >= 0:
                if matched_ori in reg_sha:
                    pg_fonts[pos] = reg_sha[matched_ori]
                for pair in obs_atoms.get((orig_pi, matched_ori)) or obs_atoms.get((pi, matched_ori)) or ():
                    if pair not in atoms_out[(src_pi, pos)]:
                        atoms_out[(src_pi, pos)].append(pair)
        if pg_fonts:
            font_out[src_pi] = pg_fonts

    return font_out, atoms_out


def main() -> None:
    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "artifacts/flow-v62-decoupled-data"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load ALL gold + parent-707 + R33/R34v2 silver pools (identical to compile_clerk_v2_corpus.py!)
    gold_by_id: dict[str, dict[str, Any]] = {}
    gold_p = REPO_ROOT / "data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl"
    if gold_p.exists():
        for r in _load_jsonl(gold_p):
            tgt = r.get("target")
            if isinstance(tgt, dict):
                for k in ("documentId", "sourceDocumentId"):
                    if r.get(k):
                        gold_by_id[str(r[k])] = dict(tgt)

    p707_by_id: dict[str, dict[str, Any]] = {}
    p707_p = REPO_ROOT / "artifacts/r34-field-labeling/parent-707-labels.jsonl"
    if p707_p.exists():
        for r in _load_jsonl(p707_p):
            if r.get("status") == "ok" and r.get("documentId"):
                p707_by_id[str(r["documentId"])] = r

    silver_by_pdf: dict[str, dict[str, Any]] = {}
    r33_silver_sources = [
        *sorted((REPO_ROOT / "artifacts/macro-layout-flow-v4/tail-recovery").glob("*silver*.jsonl")),
        REPO_ROOT / "artifacts/macro-layout-flow-v4/untapped-silver-r33.jsonl",
        REPO_ROOT / "artifacts/macro-layout-pilot-v1/silver-mining-885.jsonl",
    ]
    for sp_path in r33_silver_sources:
        if not sp_path.exists():
            continue
        for r in _load_jsonl(sp_path):
            tgt = r.get("target")
            if isinstance(tgt, dict):
                for k in ("pdf_id", "documentId", "sourceDocumentId"):
                    if r.get(k):
                        silver_by_pdf[str(r[k])] = tgt

    sil_p = REPO_ROOT / "artifacts/flow-v61-clerk-v2-data/r34v2_silver_labels.jsonl"
    if sil_p.exists():
        for r in _load_jsonl(sil_p):
            if r.get("parse_ok") and isinstance(r.get("target"), dict) and r.get("pdf_id"):
                silver_by_pdf[str(r["pdf_id"])] = r["target"]

    print(
        f"[Decoupled Compile] Loaded gold={len(gold_by_id)} parent707={len(p707_by_id)} silver={len(silver_by_pdf)}",
        flush=True,
    )

    def _lookup_target(pdf_id: str, src_doc_id: str) -> tuple[dict[str, Any] | None, str]:
        tgt = None
        src = "none"
        if src_doc_id in gold_by_id:
            tgt, src = dict(gold_by_id[src_doc_id]), "gold_real"
        elif pdf_id in gold_by_id:
            tgt, src = dict(gold_by_id[pdf_id]), "gold_real"
        elif pdf_id in silver_by_pdf:
            tgt, src = dict(silver_by_pdf[pdf_id]), "r34v2_silver"
        if tgt is not None:
            p7 = p707_by_id.get(src_doc_id) or p707_by_id.get(pdf_id)
            if p7:
                for k in ("bookingNumber", "numberOfOriginals", "serviceMode"):
                    if tgt.get(k) is None and p7.get(k) is not None:
                        tgt[k] = p7[k]
        return tgt, src

    # Load all leak-free Guillotine docs (1,468 train + 89 new297 train = 1,557 train; 169 val)
    g_dir = REPO_ROOT / "artifacts/flow-v61-guillotine-data"
    train_gdocs = [GuillotineDocumentRecord.from_dict(d) for d in _load_jsonl(g_dir / "flow_v61_train_docs.jsonl")]
    new297_p = REPO_ROOT / "artifacts/flow-v61-clerk-v2-data/new297_guillotine_train_docs.jsonl"
    if new297_p.exists():
        seen_ids = {d.pdf_id for d in train_gdocs}
        for d in _load_jsonl(new297_p):
            gd = GuillotineDocumentRecord.from_dict(d)
            if gd.pdf_id not in seen_ids:
                train_gdocs.append(gd)
                seen_ids.add(gd.pdf_id)
    val_gdocs = [GuillotineDocumentRecord.from_dict(d) for d in _load_jsonl(g_dir / "flow_v61_val_docs.jsonl")]

    obs_dir = REPO_ROOT / "artifacts/r37-structure-20261220/ledger/observations"
    obs_by_pdf: dict[str, Path] = {
        "pdf_" + p.name[: -len(".json.gz")]: p
        for p in obs_dir.rglob("*.json.gz")
    }
    audit: dict[str, Any] = {}

    for split, gdocs in (("train", train_gdocs), ("val", val_gdocs)):
        out_p = out_dir / f"decoupled_{split}_pages.jsonl"
        docs_ok = pages_ok = 0
        p0_blank_lns, p0_clerk_lns = [], []
        p0_leaf_caps, p0_macro_cnts, p0_clerk_blks = [], [], []
        macro_presence: collections.Counter[str] = collections.Counter()
        clerk_role_presence: collections.Counter[str] = collections.Counter()
        style_hists: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        label_srcs: collections.Counter[str] = collections.Counter()
        p0_count = 0

        with out_p.open("w", encoding="utf-8") as fh:
            for gd in gdocs:
                pp_pages, pp_dims = _load_ppocr_pages_raw(gd.pdf_id, max_pages=len(gd.pages))
                if not pp_pages:
                    continue
                tgt, lsrc = _lookup_target(gd.pdf_id, gd.source_document_id)
                label_srcs[lsrc] += 1

                # Build leaf_roles_by_page_region for high-precision party-ID grounding
                leaf_roles_map: dict[tuple[int, int], str] = {}
                g_by_pi = {p.page_index: p for p in gd.pages}
                for pi, regs in enumerate(pp_pages):
                    g_pg = g_by_pi.get(pi)
                    if g_pg is None:
                        continue
                    pw, ph = pp_dims[pi]
                    res_bxs = resolve_flat_tree_boxes(g_pg.global_frame, g_pg.nodes)
                    lfs = [(nd.leaf_role, res_bxs[ni]) for ni, nd in enumerate(g_pg.nodes) if nd.node_kind == "leaf"]
                    for ri, rg in enumerate(regs):
                        bx = rg["box"]
                        cx, cy = 0.5 * (bx[0] + bx[2]) / max(1.0, pw), 0.5 * (bx[1] + bx[3]) / max(1.0, ph)
                        for lr, lbx in lfs:
                            if lbx[0] - 0.005 <= cx <= lbx[2] + 0.005 and lbx[1] - 0.005 <= cy <= lbx[3] + 0.005:
                                leaf_roles_map[(pi, ri)] = lr
                                break

                grounded_all = (
                    ground_r35_target_to_ocr_pages(
                        target=tgt,
                        pages_regions=pp_pages,
                        pages_dims=pp_dims,
                        leaf_roles_by_page_region=leaf_roles_map,
                        detect_party_ids_in_leaves=True,
                    )
                    if tgt is not None
                    else {}
                )
                obs_p = obs_by_pdf.get(gd.pdf_id)
                font_shas, ledger_atoms = (
                    _load_obs_fonts_and_ledger_atoms(obs_p, pp_pages, pp_dims) if obs_p else ({}, {})
                )
                merged_grounded: dict[tuple[int, int], list[tuple[str, int]]] = collections.defaultdict(list)
                for key_g, pairs_g in ledger_atoms.items():
                    for p_g in pairs_g:
                        if p_g not in merged_grounded[key_g]:
                            merged_grounded[key_g].append(p_g)
                for key_g, pairs_g in grounded_all.items():
                    for p_g in pairs_g:
                        if p_g not in merged_grounded[key_g]:
                            merged_grounded[key_g].append(p_g)

                doc_emitted = False
                for pi, regs in enumerate(pp_pages):
                    g_pg = g_by_pi.get(pi)
                    if g_pg is None:
                        continue
                    pw, ph = pp_dims[pi]
                    g_ri = {ri: pairs for (p_i, ri), pairs in merged_grounded.items() if p_i == pi}
                    lcaps, mblks, cstyle, cblks, meta = extract_decoupled_page_blocks(
                        g_page=g_pg,
                        regions=regs,
                        page_width=pw,
                        page_height=ph,
                        grounded_atoms_by_ri=g_ri,
                        font_sha_by_ri=font_shas.get(pi),
                    )
                    rec = {
                        "pdf_id": gd.pdf_id,
                        "source_document_id": gd.source_document_id,
                        "split": split,
                        "label_source": lsrc,
                        "page_index": g_pg.page_index,
                        "total_pages": g_pg.total_pages,
                        "page_archetype": g_pg.page_archetype,
                        "style": gd.style.to_dict(),
                        "guillotine_page": g_pg.to_dict(),
                        "leaf_captions": [c.to_dict() for c in lcaps],
                        "macro_static_blocks": [m.to_dict() for m in mblks],
                        "clerk_style": cstyle.to_dict(),
                        "clerk_blocks": [b.to_dict() for b in cblks],
                        "meta": meta,
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    pages_ok += 1
                    doc_emitted = True
                    if g_pg.page_index == 0:
                        p0_count += 1
                        p0_blank_lns.append(meta["n_blank_form_lines"])
                        p0_clerk_lns.append(meta["n_clerk_typed_lines"])
                        p0_leaf_caps.append(meta["n_active_leaf_captions"])
                        p0_macro_cnts.append(meta["n_active_macro_static"])
                        p0_clerk_blks.append(meta["n_active_clerk_blocks"])
                        for m in mblks:
                            if m.exists:
                                macro_presence[m.role] += 1
                        for b in cblks:
                            clerk_role_presence[b.role] += 1
                        for k_s, v_s in cstyle.to_dict().items():
                            style_hists[k_s][str(v_s)] += 1
                if doc_emitted:
                    docs_ok += 1

        audit[split] = {
            "docs": docs_ok,
            "pages": pages_ok,
            "label_sources": dict(label_srcs),
            "p0_blank_lines_mean": round(float(np.mean(p0_blank_lns)), 2) if p0_blank_lns else 0.0,
            "p0_clerk_lines_mean": round(float(np.mean(p0_clerk_lns)), 2) if p0_clerk_lns else 0.0,
            "p0_active_leaf_captions_mean": round(float(np.mean(p0_leaf_caps)), 2) if p0_leaf_caps else 0.0,
            "p0_active_macro_static_mean": round(float(np.mean(p0_macro_cnts)), 2) if p0_macro_cnts else 0.0,
            "p0_active_clerk_blocks_mean": round(float(np.mean(p0_clerk_blks)), 2) if p0_clerk_blks else 0.0,
            "p0_macro_static_presence_pct": {k: round(100.0 * v / max(1, p0_count), 1) for k, v in macro_presence.most_common()},
            "p0_clerk_role_presence_pct": {k: round(100.0 * v / max(1, p0_count), 1) for k, v in clerk_role_presence.most_common(25)},
            "p0_clerk_style_distributions": {k: dict(v) for k, v in style_hists.items()},
        }

    audit["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    (out_dir / "decoupled_corpus_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
