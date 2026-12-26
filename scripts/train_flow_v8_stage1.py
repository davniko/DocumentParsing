"""Stage 1 GPU Training & Hard Exit Gate 1 Verification for Flow V8 Topology Generators.

Trains Mode A (`TreeTopologyLM` across all 4 page roles with visual-template cluster balancing
and unseen-val early stopping) and benchmarks BOTH Mode A and Mode B (`Compositional 4-Band`)
against real held-out validation covers on:
- Exact pre-training syntax reachability (`>= 98%` covers, `100%` canonicalized multi-page corpus),
- Clean parse & explicit `<EOS>`, core3 cover presence, port presence, cargo attachment,
- Zero mixed vessel contradictions, exact `has_freight_grid` obedience (including freight panels
  when `has_freight_grid == False`),
- Unseen whole-page novelty (`>= 95%`) and `>=5`-leaf subtree motif reuse rate vs real val!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from document_ocr.synthesis.flow_v8.compiler import DEFAULT_OUTPUT_DIR, load_compiled_v8_split
from document_ocr.synthesis.flow_v8.compositional import Compositional4BandGenerator
from document_ocr.synthesis.flow_v8.grammar import (
    DecodedTopology,
    canonical_tree_signature,
    decode_tokens_to_topology,
    encode_record_to_tokens,
    extract_subtree_motifs,
    has_attached_cargo_header,
    validate_generated_topology,
    verify_syntax_reachability,
)
from document_ocr.synthesis.flow_v8.schema import CompiledPageRecord
from document_ocr.synthesis.flow_v8.topo_lm import (
    TreeTopologyLMConfig,
    load_tree_topology_lm,
    sample_topology_lm,
    train_tree_topology_lm,
)


def _evaluate_topology_set(
    topos: list[DecodedTopology],
    train_whole_sigs: set[str],
    train_motifs_5: set[str],
    *,
    label: str,
    first_try_valid_count: int | None = None,
    total_attempts: int | None = None,
) -> dict[str, Any]:
    n = len(topos)
    if n == 0:
        return {"label": label, "n": 0}

    whole_sigs = [canonical_tree_signature(t.tree) for t in topos]
    unseen_sigs = [s for s in whole_sigs if s not in train_whole_sigs]
    distinct_unseen = set(unseen_sigs)

    total_motifs = 0
    reused_motifs = 0
    pages_with_reused_motif = 0
    core3_ok = 0
    ports_ok = 0
    cargo_attach_ok = 0
    cargo_pair_total = 0
    vessel_contra = 0
    freight_panel_when_false = 0
    freight_false_total = 0
    cargo_col_dist: Counter[int] = Counter()
    freight_col_dist: Counter[int] = Counter()

    for t in topos:
        rc = Counter(t.leaf_roles)
        if {"shipper", "consignee", "cargo_canvas"} <= set(rc):
            core3_ok += 1
        if "port_loading" in rc and "port_discharge" in rc:
            ports_ok += 1
        if rc["cargo_header"] >= 1 and rc["cargo_canvas"] >= 1:
            cargo_pair_total += 1
            if has_attached_cargo_header(t.tree):
                cargo_attach_ok += 1
        if rc["vessel_voyage"] > 0 and (rc["vessel_only"] > 0 or rc["voyage_only"] > 0):
            vessel_contra += 1
        if t.has_freight_grid is False:
            freight_false_total += 1
            if rc["freight_charges"] > 0:
                freight_panel_when_false += 1
        if t.cargo_cols is not None:
            cargo_col_dist[t.cargo_cols] += 1
        if t.freight_cols is not None:
            freight_col_dist[t.freight_cols] += 1

        motifs = extract_subtree_motifs(t.tree, min_leaves=5)
        total_motifs += len(motifs)
        hits = sum(1 for m in motifs if m in train_motifs_5)
        reused_motifs += hits
        if hits > 0:
            pages_with_reused_motif += 1

    out: dict[str, Any] = {
        "label": label,
        "n": n,
        "unseen_whole_page_rate": round(len(unseen_sigs) / n, 4),
        "distinct_unseen_rate": round(len(distinct_unseen) / n, 4),
        "distinct_whole_signatures": len(set(whole_sigs)),
        "motif5_total": total_motifs,
        "motif5_reuse_rate": round(reused_motifs / max(1, total_motifs), 4),
        "pages_with_reused_motif5_rate": round(pages_with_reused_motif / n, 4),
        "core3_rate": round(core3_ok / n, 4),
        "both_ports_rate": round(ports_ok / n, 4),
        "cargo_attach_rate": round(cargo_attach_ok / max(1, cargo_pair_total), 4),
        "cargo_pair_count": cargo_pair_total,
        "vessel_contradictions": vessel_contra,
        "freight_panel_when_grid_false": f"{freight_panel_when_false}/{freight_false_total}",
        "cargo_col_dist": dict(sorted(cargo_col_dist.items())),
        "freight_col_dist": dict(sorted(freight_col_dist.items())),
    }
    if first_try_valid_count is not None:
        out["first_try_valid_rate"] = round(first_try_valid_count / n, 4)
    if total_attempts is not None:
        out["mean_attempts"] = round(total_attempts / n, 3)
    return out


def _records_to_topos(records: list[CompiledPageRecord]) -> list[DecodedTopology]:
    return [decode_tokens_to_topology(encode_record_to_tokens(r)) for r in records]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Flow V8 Stage 1 TreeTopologyLM & run Gate 1"
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/flow_v8/stage1_topo_lm"))
    parser.add_argument("--max-steps", type=int, default=3600)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-cover-samples", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    train_recs = load_compiled_v8_split(args.dataset_dir, "train")
    val_recs = load_compiled_v8_split(args.dataset_dir, "val")
    all_recs = [*train_recs, *val_recs]
    covers_all = [r for r in all_recs if r.staged_role == "F"]
    val_covers = [r for r in val_recs if r.staged_role == "F"]
    train_covers = [r for r in train_recs if r.staged_role == "F"]

    # 1. Pre-training Grammar Reachability Proof on ALL 3,299 canonicalized real trees!
    ok_all = 0
    ok_covers = 0
    for rec in all_recs:
        toks = encode_record_to_tokens(rec)
        ok, err = verify_syntax_reachability(toks)
        if not ok:
            raise AssertionError(f"Pre-training reachability failed on {rec.page_key}: {err}")
        dec = decode_tokens_to_topology(toks)
        if canonical_tree_signature(dec.tree) != canonical_tree_signature(rec.tree):
            raise AssertionError(f"Lossless tree roundtrip mismatch on {rec.page_key}")
        ok_all += 1
        if rec.staged_role == "F":
            ok_covers += 1

    reachability_report = {
        "all_pages_reachable": f"{ok_all}/{len(all_recs)}",
        "all_pages_rate": round(ok_all / len(all_recs), 6),
        "covers_reachable": f"{ok_covers}/{len(covers_all)}",
        "covers_rate": round(ok_covers / len(covers_all), 6),
    }
    print(f"[Stage 1 Pre-Check] Grammar reachability: {reachability_report}")
    assert ok_covers / len(covers_all) >= 0.98

    # Build train signature & >=5-leaf motif reference sets strictly from training pages
    train_cover_sigs = {canonical_tree_signature(r.tree) for r in train_covers}
    train_all_sigs = {canonical_tree_signature(r.tree) for r in train_recs}
    train_cover_motifs5 = {
        m for r in train_covers for m in extract_subtree_motifs(r.tree, min_leaves=5)
    }
    train_all_motifs5 = {
        m for r in train_recs for m in extract_subtree_motifs(r.tree, min_leaves=5)
    }

    real_val_cover_eval = _evaluate_topology_set(
        _records_to_topos(val_covers),
        train_cover_sigs,
        train_cover_motifs5,
        label="real_val_covers",
    )
    print(
        f"[Stage 1 Reference] Real val covers ({len(val_covers)}): "
        f"unseen={real_val_cover_eval['unseen_whole_page_rate']:.4f}, "
        f"motif5_reuse={real_val_cover_eval['motif5_reuse_rate']:.4f}, "
        f"core3={real_val_cover_eval['core3_rate']:.4f}, "
        f"ports={real_val_cover_eval['both_ports_rate']:.4f}"
    )

    # 2. Train Mode A (`TreeTopologyLM`) across ALL 3,130 multi-page training trees!
    cfg = TreeTopologyLMConfig(
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        eval_every=100,
        patience_evals=10,
    )
    ckpt_path = args.out_dir / "best_topo_lm.pt"
    if args.eval_only and ckpt_path.exists():
        print(f"[Stage 1 Eval] Loading saved checkpoint from {ckpt_path} ...")
        model, train_summary = load_tree_topology_lm(ckpt_path, device=args.device)
    else:
        print(
            f"[Stage 1 Train] Training TreeTopologyLM on {args.device} "
            f"({len(train_recs)} train, {len(val_recs)} val)..."
        )
        model, train_summary = train_tree_topology_lm(
            train_recs,
            val_recs,
            cfg,
            device=args.device,
            checkpoint_path=ckpt_path,
        )
    print(
        f"[Stage 1 Train] Finished in {time.perf_counter() - t0:.1f}s | "
        f"params={train_summary['n_params']:,} | best_step={train_summary['best_step']} | "
        f"best_val_nll={train_summary['best_val_nll']} (ppl={train_summary['best_val_ppl']})"
    )

    # 3. Sample & Evaluate Mode A (`TreeTopologyLM`) across covers + all 3 secondary page roles!
    lm_covers: list[DecodedTopology] = []
    lm_cover_first_ok = 0
    lm_cover_attempts = 0
    styles_cycle = ("full_ruled", "full_ruled", "semi_ruled_horiz", "borderless_overlay")
    dens_cycle = ("sparse", "medium", "dense")
    for i in range(args.n_cover_samples):
        st = styles_cycle[i % len(styles_cycle)]
        has_fr = ((i // len(styles_cycle)) % 2) == 0
        dn = dens_cycle[(i // (len(styles_cycle) * 2)) % len(dens_cycle)]
        res = sample_topology_lm(
            model,
            page_role="cover_bl",
            form_style=st,
            has_freight_grid=has_fr,
            density_bucket=dn,
            temperature=args.temperature,
            top_p=args.top_p,
            max_attempts=12,
            seed=10000 + i,
        )
        ok, errs = validate_generated_topology(
            res.topology, expected_page_role="cover_bl", expected_has_freight_grid=has_fr
        )
        assert ok, f"Accepted Mode A cover failed validation: {errs}"
        lm_covers.append(res.topology)
        lm_cover_first_ok += int(res.first_try_valid)
        lm_cover_attempts += res.attempts_used

    mode_a_cover_eval = _evaluate_topology_set(
        lm_covers,
        train_cover_sigs,
        train_cover_motifs5,
        label="mode_a_lm_covers",
        first_try_valid_count=lm_cover_first_ok,
        total_attempts=lm_cover_attempts,
    )
    print(f"[Stage 1 Mode A Covers] {json.dumps(mode_a_cover_eval, indent=2)}")

    # Evaluate secondary page roles (continuation_rider, hybrid_rider, legal_terms)
    mode_a_secondary: dict[str, Any] = {}
    for sec_role in ("continuation_rider", "hybrid_rider", "legal_terms"):
        sec_topos: list[DecodedTopology] = []
        sec_first = 0
        sec_att = 0
        for i in range(40):
            res = sample_topology_lm(
                model,
                page_role=sec_role,
                form_style="full_ruled" if i % 3 != 0 else "semi_ruled_horiz",
                has_freight_grid=False,
                density_bucket="medium",
                temperature=args.temperature,
                top_p=args.top_p,
                max_attempts=12,
                seed=20000 + i,
            )
            sec_topos.append(res.topology)
            sec_first += int(res.first_try_valid)
            sec_att += res.attempts_used
        mode_a_secondary[sec_role] = _evaluate_topology_set(
            sec_topos,
            train_all_sigs,
            train_all_motifs5,
            label=f"mode_a_lm_{sec_role}",
            first_try_valid_count=sec_first,
            total_attempts=sec_att,
        )
        print(
            f"[Stage 1 Mode A {sec_role}] n=40 | first_try={sec_first / 40:.3f} | "
            f"unseen={mode_a_secondary[sec_role]['unseen_whole_page_rate']:.3f} | "
            f"motif5_reuse={mode_a_secondary[sec_role]['motif5_reuse_rate']:.3f}"
        )

    # 4. Evaluate Mode B (`Compositional 4-Band` Control)!
    comp_gen = Compositional4BandGenerator(train_recs)
    comp_covers: list[DecodedTopology] = []
    for i in range(args.n_cover_samples):
        st = styles_cycle[i % len(styles_cycle)]
        has_fr = (i % 2) == 0
        topo = comp_gen.sample(form_style=st, has_freight_grid=has_fr, seed=30000 + i)
        ok, errs = validate_generated_topology(
            topo, expected_page_role="cover_bl", expected_has_freight_grid=has_fr
        )
        assert ok, f"Mode B cover failed validation: {errs}"
        comp_covers.append(topo)

    mode_b_cover_eval = _evaluate_topology_set(
        comp_covers,
        train_cover_sigs,
        train_cover_motifs5,
        label="mode_b_compositional_covers",
    )
    mode_b_cover_eval["bank_sizes"] = {
        "top": len(comp_gen.top_bank),
        "route": len(comp_gen.route_bank),
        "cargo": len(comp_gen.cargo_bank),
        "footer_grid": len(comp_gen.footer_grid_bank),
        "footer_nogrid": len(comp_gen.footer_nogrid_bank),
        "theoretical_combinations": comp_gen.theoretical_combinations,
    }
    print(f"[Stage 1 Mode B Covers] {json.dumps(mode_b_cover_eval, indent=2)}")

    report = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "pre_training_reachability": reachability_report,
        "train_summary": {k: v for k, v in train_summary.items() if k != "history"},
        "train_history_tail": train_summary["history"][-10:],
        "real_val_covers_reference": real_val_cover_eval,
        "mode_a_lm_covers": mode_a_cover_eval,
        "mode_a_lm_secondary_roles": mode_a_secondary,
        "mode_b_compositional_covers": mode_b_cover_eval,
    }
    report_path = args.out_dir / "stage1_gate_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[DONE] Saved Stage 1 Gate report to {report_path}")

    # Hard Exit Gate 1 Assertions!
    assert reachability_report["covers_rate"] >= 0.98
    assert mode_a_cover_eval["core3_rate"] >= 0.98
    assert mode_a_cover_eval["cargo_attach_rate"] >= 0.98
    assert mode_a_cover_eval["vessel_contradictions"] == 0
    assert mode_a_cover_eval["distinct_unseen_rate"] >= 0.95
    assert mode_b_cover_eval["core3_rate"] >= 0.98
    assert mode_b_cover_eval["cargo_attach_rate"] >= 0.98
    assert mode_b_cover_eval["vessel_contradictions"] == 0
    assert mode_b_cover_eval["distinct_unseen_rate"] >= 0.95
    print("[ALL STAGE 1 HARD GATES PASSED!]")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[STAGE 1 GATE FAILURE] {exc}", file=sys.stderr)
        raise
