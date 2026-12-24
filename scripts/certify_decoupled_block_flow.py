"""Phase 3 Gate B Certification Generator for Decoupled Blank-Form + BlockClerkFlow (`Flow v6.2`).

Runs the complete 4-model Decoupled Pipeline on `N = 120` paired R35 shipments (`base_seed=9850000`,
identical targets & scan profiles to `Option B` and `ClerkGPT v2`):
  - Stage 1A: `CompositionalGuillotinePlanner6A` + `FlowV61PartitionDiT` (`48` Heun steps)
  - Stage 1B: `BlankFormFurnitureFlow` (`40` Heun steps) -> `LeafCaptionBlock[]` + `MacroStaticBlock[]`
  - Stage 2A: `ClerkStylePlanner` -> coherent document-wide `ClerkStylePlan`
  - Stage 2B: `BlockClerkFlow` (`40` Heun steps) -> `ClerkBlockSpec[]` (`100%` completeness!)
  - Stage 3:  `block_realizer.render_decoupled_block_document_html` (calibrated PP-OCRv6 affine font law!)

Emits `batch_manifest.json` cleanly compatible with `certify_clerk_gpt.py --phase ocr` and `--phase audit`!
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from document_ocr.synthesis.direct_layout.html_realizer import load_carrier_phrase_bank
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec
from document_ocr.synthesis.flow_v6.blank_form_flow_model import (
    load_blank_form_flow_checkpoint,
    sample_blank_form_heun,
)
from document_ocr.synthesis.flow_v6.block_clerk_flow_model import (
    load_block_clerk_flow_checkpoint,
    sample_block_clerk_heun,
)
from document_ocr.synthesis.flow_v6.block_realizer import render_decoupled_block_document_html
from document_ocr.synthesis.flow_v6.clerk_canvas_renderer import _fmt_date
from document_ocr.synthesis.flow_v6.clerk_style_planner import (
    build_planner_context_vector,
    demand_summary_from_r35_target,
    load_clerk_style_planner_checkpoint,
)
from document_ocr.synthesis.flow_v6.decoupled_block_schema import (
    build_clerk_block_demands_from_r35_target,
)
from document_ocr.synthesis.flow_v6.flow_dit_v61 import (
    collate_guillotine_pages,
    load_flow_v61_checkpoint,
    sample_flow_v61_heun,
)
from document_ocr.synthesis.flow_v6.planner_6a_v61 import (
    CompositionalGuillotinePlanner6A,
    PlannedGuillotineDocument,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext
from document_ocr.synthesis.flow_v6.surface_profile import DocSurfaceProfile
from document_ocr.training.tasks import get_training_task

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/flow-v62-decoupled-cert-120")
    ap.add_argument("--dit-ckpt", type=Path, default=REPO_ROOT / "artifacts/flow-v61-models/stage6b-partition-dit-v2-1500ep/flow_v61_dit.pt")
    ap.add_argument("--planner-path", type=Path, default=REPO_ROOT / "artifacts/flow-v61-models/stage6a-compositional-v1/planner_6a_v61.json")
    ap.add_argument("--blank-ckpt", type=Path, default=REPO_ROOT / "artifacts/flow-v62-models/stage1b-blank-form-flow-v1/blank_form_flow_v1.pt")
    ap.add_argument("--style-ckpt", type=Path, default=REPO_ROOT / "artifacts/flow-v62-models/stage2-block-clerk-flow-v1/clerk_style_planner_v1.pt")
    ap.add_argument("--block-ckpt", type=Path, default=REPO_ROOT / "artifacts/flow-v62-models/stage2-block-clerk-flow-v1/block_clerk_flow_v1.pt")
    ap.add_argument("--n-docs", type=int, default=120)
    ap.add_argument("--base-seed", type=int, default=9850000)
    ap.add_argument("--blank-cfg", type=float, default=1.15)
    ap.add_argument("--block-cfg", type=float, default=1.15)
    ap.add_argument("--style-temp", type=float, default=0.95)
    ap.add_argument("--realistic-form-style", action="store_true", default=True)
    args = ap.parse_args()

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from certify_flow_v61 import _apply_flow_outputs_to_page

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    html_dir = args.out_dir / "html"
    html_dir.mkdir(parents=True, exist_ok=True)

    planner = CompositionalGuillotinePlanner6A.load(args.planner_path)
    pb = load_carrier_phrase_bank()
    r35_task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")
    scan_rng = random.Random(args.base_seed + 999)
    dt_map = {
        "BILL_OF_LADING": "BILL_OF_LADING",
        "SEA_WAYBILL": "SEA_WAYBILL",
        "HOUSE_BILL_OF_LADING": "HBL",
        "MASTER_BILL_OF_LADING": "MBL",
        "MULTIMODAL_TRANSPORT_DOCUMENT": "MULTIMODAL",
    }

    planned_docs: list[dict[str, Any]] = []
    all_flow_inputs: list[tuple[StyleContext, Any]] = []
    doc_slices: list[tuple[int, int]] = []

    for idx in range(args.n_docs):
        doc_seed = args.base_seed + idx * 17
        cond, scenario, render_meta = sample_r35_document_spec(seed=doc_seed, phrase_bank=pb)
        target = r35_task.canonicalize(scenario["target"])
        raw_dt = str(target.get("documentType") or "BILL_OF_LADING")
        f_style = cond.form_style
        if args.realistic_form_style:
            f_style = random.Random(doc_seed + 777).choices(
                ["ruled_grid", "semi_ruled", "open_text"],
                weights=[0.85, 0.10, 0.05],
                k=1,
            )[0]
        style = StyleContext(
            form_style=f_style,
            carrier_tier=cond.carrier_tier,
            document_type=dt_map[raw_dt],
            negotiability=cond.negotiability,
            has_logo=bool((target.get("transport") or {}).get("carrierName")),
            has_stamp=bool(idx % 2 == 0),
        )
        plan = planner.plan_document(target=target, style=style, seed=doc_seed, compositional_prob=0.70)
        sp = len(all_flow_inputs)
        for pg in plan.pages:
            all_flow_inputs.append((plan.style, pg))
        doc_slices.append((sp, len(all_flow_inputs)))
        scan_profile = scan_rng.choices(["digital", "scan", "photocopy", "noisy_scan_fax"], weights=[0.50, 0.25, 0.15, 0.10], k=1)[0]
        dpi = scan_rng.choice([175, 190, 200, 210]) if scan_profile != "digital" else 200
        planned_docs.append(
            {
                "idx": idx,
                "seed": doc_seed,
                "target": target,
                "plan": plan,
                "render_meta": {**render_meta, "scan_profile": scan_profile, "dpi": dpi},
            }
        )

    # 1. Stage 1A: Flow v6.1 DiT (48 steps)
    dit = load_flow_v61_checkpoint(args.dit_ckpt, device=dev)
    dit.eval()
    flow_pages: list[Any] = []
    for s in range(0, len(all_flow_inputs), 48):
        chunk = all_flow_inputs[s : s + 48]
        fb = collate_guillotine_pages(chunk).to(dev)
        g_out, x_out = sample_flow_v61_heun(dit, fb, n_steps=48, cfg_scale=1.15, seed=args.base_seed + s)
        g_np, x_np = g_out.cpu().numpy(), x_out.cpu().numpy()
        for bi, (_st, pg_rec) in enumerate(chunk):
            flow_pages.append(_apply_flow_outputs_to_page(pg_rec, g_np[bi], x_np[bi, : len(pg_rec.nodes)]))
    del dit

    # 2. Stage 1B: BlankFormFurnitureFlow (40 steps)
    blank_model = load_blank_form_flow_checkpoint(args.blank_ckpt, device=dev)
    blank_outputs: list[tuple[list[Any], list[Any]]] = []
    for s in range(0, len(all_flow_inputs), 48):
        chunk_bf = [(all_flow_inputs[i][0], flow_pages[i]) for i in range(s, min(len(flow_pages), s + 48))]
        blank_outputs.extend(sample_blank_form_heun(blank_model, chunk_bf, n_steps=40, cfg_scale=args.blank_cfg, seed=args.base_seed + 1000 + s))
    del blank_model

    # 3. Stage 2A: ClerkStylePlanner on Page 0 of every document
    style_planner = load_clerk_style_planner_checkpoint(args.style_ckpt, device=dev)
    p0_ctxs = []
    p0_has_ctrs = []
    p0_has_rider = []
    doc_ctr_splits: list[tuple[list[dict[str, Any]], list[dict[str, Any]], list[int]]] = []
    for dinfo, (sp, ep) in zip(planned_docs, doc_slices, strict=True):
        p_orig: PlannedGuillotineDocument = dinfo["plan"]
        doc_pgs = flow_pages[sp:ep]
        tgt = dinfo["target"]
        all_ctrs = [c for c in (tgt.get("containerInformation") or []) if isinstance(c, dict)]
        rider_pgs = [pg.page_index for pg in doc_pgs[1:] if pg.page_archetype in ("rider_table", "rider_inline")]
        if not rider_pgs:
            n_p0 = len(all_ctrs)
        elif p_orig.n_ctrs_on_p0 > 0:
            n_p0 = min(len(all_ctrs), p_orig.n_ctrs_on_p0)
        elif len(all_ctrs) >= 2 and random.Random(dinfo["seed"] + 404).random() < 0.72:
            # Match real corpus (~8% pure rider_deferred vs ~92% showing 1-3 lead containers on P0 + overflow on rider!)
            n_p0 = min(len(all_ctrs) - 1, random.Random(dinfo["seed"] + 405).choice((1, 2, 2, 3)))
        else:
            n_p0 = 0
        p0_ctrs, rem_ctrs = all_ctrs[:n_p0], all_ctrs[n_p0:]
        doc_ctr_splits.append((p0_ctrs, rem_ctrs, rider_pgs))
        p0_has_ctrs.append(bool(p0_ctrs))
        p0_has_rider.append(bool(rider_pgs))
        p0_ctxs.append(
            build_planner_context_vector(
                style=p_orig.style,
                g_page=doc_pgs[0],
                macro_blocks=blank_outputs[sp][1],
                demand_summary=demand_summary_from_r35_target(tgt, has_rider_pages=bool(rider_pgs)),
            )
        )
    doc_clerk_styles = style_planner.sample(
        torch.from_numpy(np.vstack(p0_ctxs)),
        has_p0_ctrs=p0_has_ctrs,
        has_rider_pages=p0_has_rider,
        temperature=args.style_temp,
        seed=args.base_seed + 2000,
    )
    del style_planner

    # 4. Build exact R35 ClerkBlockSpec demand tokens per page and run Stage 2B BlockClerkFlow
    block_inputs: list[tuple[Any, Any, Any, Any, Any, list[Any]]] = []
    page_has_blocks: list[bool] = []
    for dinfo, (sp, ep), cstyle, (p0_ctrs, rem_ctrs, rider_pgs) in zip(
        planned_docs, doc_slices, doc_clerk_styles, doc_ctr_splits, strict=True
    ):
        p_orig = dinfo["plan"]
        doc_rng = random.Random(dinfo["seed"])
        surf = DocSurfaceProfile.sample(doc_rng)
        date_st = doc_rng.choice(("iso", "dmy_slash", "dmy_dot", "d_mon_y", "mon_d_y", "d_mon_short"))
        tgt = dinfo["target"]
        for gi in range(sp, ep):
            pg = flow_pages[gi]
            lcaps, mblks = blank_outputs[gi]
            if pg.page_index == 0:
                pg_ctrs = p0_ctrs
            elif pg.page_index in rider_pgs and rem_ctrs:
                rpos = rider_pgs.index(pg.page_index)
                per = (len(rem_ctrs) + len(rider_pgs) - 1) // len(rider_pgs)
                pg_ctrs = rem_ctrs[rpos * per : (rpos + 1) * per]
            else:
                pg_ctrs = []
            demands = build_clerk_block_demands_from_r35_target(
                g_page=pg,
                target=tgt,
                surf=surf,
                clerk_style=cstyle,
                page_ctrs=pg_ctrs,
                date_fmt_fn=lambda iso, ds=date_st: _fmt_date(iso, ds),
                rng=doc_rng,
            )
            page_has_blocks.append(len(demands) > 0)
            block_inputs.append((p_orig.style, pg, lcaps, mblks, cstyle, demands))

    block_model = load_block_clerk_flow_checkpoint(args.block_ckpt, device=dev)
    active_idxs = [i for i, hb in enumerate(page_has_blocks) if hb]
    placed_by_gi: dict[int, list[Any]] = {}
    for s in range(0, len(active_idxs), 48):
        sub_idxs = active_idxs[s : s + 48]
        sub_in = [block_inputs[i] for i in sub_idxs]
        sub_out = sample_block_clerk_heun(block_model, sub_in, n_steps=40, cfg_scale=args.block_cfg, seed=args.base_seed + 3000 + s)
        for gi, blks in zip(sub_idxs, sub_out, strict=True):
            placed_by_gi[gi] = blks
    del block_model

    # 5. Stage 3: Render every document via Calibrated Block Realizer
    manifest_docs: list[dict[str, Any]] = []
    mode_counts: collections.Counter[str] = collections.Counter()
    for dinfo, (sp, ep), cstyle in zip(planned_docs, doc_slices, doc_clerk_styles, strict=True):
        idx = dinfo["idx"]
        doc_id = f"DEC62_{idx:04d}_{dinfo['plan'].style.form_style}_{ep - sp}p_{dinfo['render_meta']['scan_profile']}"
        pages_data = [
            (flow_pages[gi], blank_outputs[gi][0], blank_outputs[gi][1], placed_by_gi.get(gi, []))
            for gi in range(sp, ep)
        ]
        html_str, hmeta = render_decoupled_block_document_html(
            style=dinfo["plan"].style,
            pages_data=pages_data,
            clerk_style=cstyle,
            target=dinfo["target"],
            seed=dinfo["seed"],
            blank_only=False,
        )
        html_rel = f"html/{doc_id}.html"
        (args.out_dir / html_rel).write_text(html_str, encoding="utf-8")
        mode_counts[cstyle.cargo_layout_mode] += 1
        manifest_docs.append(
            {
                "documentId": doc_id,
                "html_rel": html_rel,
                "expected_pages": ep - sp,
                "seed": dinfo["seed"],
                "target": dinfo["target"],
                "render_meta": {**dinfo["render_meta"], **hmeta},
            }
        )

    (args.out_dir / "batch_manifest.json").write_text(
        json.dumps({"documents": manifest_docs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[Flow v6.2 Decoupled Generate DONE in {time.perf_counter()-t0:.1f}s] docs={len(manifest_docs)} "
        f"pages={len(flow_pages)} | cargo_modes={dict(mode_counts)} -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
