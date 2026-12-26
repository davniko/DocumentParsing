"""Comprehensive contract, invariance, NaN-gradient, and end-to-end tests for Flow V7 (`r38_v2`)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

from document_ocr.synthesis.direct_layout.macro_layout.optimizers import (
    validate_flow_optimizer_args,
)
from document_ocr.synthesis.flow_v7 import (
    ALL_ARCHETYPES,
    CAPTION_PLACEMENTS,
    FORM_STYLES,
    KIND_FAMILIES,
    ORIENTATIONS,
    PAGE_ROLES,
    REGION_KINDS,
    ROLE_FAMILIES,
    SEMANTIC_ROLES,
    STATIC_CHROME_KINDS,
    STATIC_LINE_BUCKETS,
    TABLE_SLOTS,
    TABLES,
    FlowV7Config,
    FlowV7Trainer,
    GeneratedBlankForm,
    GeneratedRegion,
    GeneratedTableTrack,
    RoleConditionedFlowV7DiT,
    RoleSetBlueprintSampler,
    blank_form_to_vector_page,
    blueprints_to_conditioning_tensors,
    build_group_disjoint_split,
    collate_flow_v7_pages,
    compute_flow_v7_loss,
    compute_raw_geometry_diagnostics,
    evaluate_flow_v7_checkpoint,
    load_flow_v7_checkpoint,
    load_v2_pages,
    project_blank_form_lace,
    project_boxes_lace,
    render_form_triptych_png,
    sample_flow_v7_heun,
)
from document_ocr.synthesis.flow_v7.schema import DEFAULT_V2_DIR, DEFAULT_V2_SUMMARY_SHA256
from document_ocr.synthesis.flow_v7.trainer import _pair_batch_noise_masked_ot
from scripts.r38_refine import masks as v2_masks
from scripts.r38_v2 import contract as v2_contract
from scripts.r38_v2 import reader as v2_reader

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_DATA_DIR = REPO_ROOT / DEFAULT_V2_DIR
CONFIGS_DIR = REPO_ROOT / "configs" / "training" / "flow_v7"


def test_vocabularies_match_r38_v2_contract_exactly() -> None:
    """Guard against any silent drift between FlowV7 schema and certified V2 contract."""
    assert set(SEMANTIC_ROLES) == v2_contract.REGION["semantic_role"]
    assert set(ROLE_FAMILIES) == v2_contract.REGION["role_family"]
    assert set(REGION_KINDS) == v2_contract.REGION["region_kind"]
    assert set(KIND_FAMILIES) == v2_contract.REGION["kind_family"]
    assert set(PAGE_ROLES) == v2_contract.CONTROL["page_role"]
    assert set(FORM_STYLES) == v2_contract.CONTROL["form_style"]
    assert set(STATIC_CHROME_KINDS) == v2_contract.REGION["static_chrome_kind"]
    assert set(CAPTION_PLACEMENTS) == v2_contract.REGION["caption_placement"]
    assert set(STATIC_LINE_BUCKETS) == v2_contract.REGION["n_static_lines_bucket"]
    assert set(ORIENTATIONS) == v2_contract.REGION["orientation"]
    assert TABLES == v2_contract.TABLES
    assert TABLE_SLOTS == v2_masks.TRACK_COUNT


def test_yaml_configs_parse_cleanly() -> None:
    """All three experiment YAMLs must parse cleanly with identical unseen val split settings."""
    cfg_files = (
        "exp1_dev_geometry_baseline.yaml",
        "exp2_dev_full_v2.yaml",
        "exp3_full_group_balanced_v2.yaml",
    )
    configs = [
        FlowV7Config.from_dict(yaml.safe_load((CONFIGS_DIR / name).read_text(encoding="utf-8")))
        for name in cfg_files
    ]
    assert configs[0].mode == "geometry_only"
    assert configs[1].mode == "full_v2"
    assert configs[2].mode == "full_v2"
    assert configs[0].lanes == ("development",)
    assert configs[1].lanes == ("development",)
    assert configs[2].lanes == ("development", "known_form")
    # Identical split seed & val fraction guarantee the exact same unseen val fold across all 3 runs
    assert len({c.split_seed for c in configs}) == 1
    assert len({c.val_group_fraction for c in configs}) == 1
    assert all(c.max_epochs >= 2000 and c.early_stop_patience_evals >= 20 for c in configs)
    for cfg in configs:
        validate_flow_optimizer_args(
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            epochs=cfg.max_epochs,
            total_steps=cfg.max_epochs * 10,
            config=cfg.optimizer,
        )


@pytest.mark.skipif(not V2_DATA_DIR.exists(), reason="Local R38 V2 corpus not present")
def test_v2_dataset_loader_matches_official_reader_and_split_is_identical_across_lanes() -> None:
    """Verify SHA-256 loading, official `reader` parity, and identical unseen val fold."""
    dev_pages = load_v2_pages(
        V2_DATA_DIR, DEFAULT_V2_SUMMARY_SHA256, lanes=frozenset({"development"})
    )
    all_pages = load_v2_pages(
        V2_DATA_DIR, DEFAULT_V2_SUMMARY_SHA256, lanes=frozenset({"development", "known_form"})
    )
    assert len(dev_pages) >= 540
    assert len(all_pages) >= 2400

    # Cross-check count parity with official POSIX reader when running on Linux/WSL
    official_dev = [
        r
        for r in v2_reader.records(
            V2_DATA_DIR, DEFAULT_V2_SUMMARY_SHA256, lanes=frozenset({"development"})
        )
        if r["scope"] != "types_only"
    ]
    assert len(dev_pages) <= len(official_dev)
    assert len(dev_pages) >= len(official_dev) - 35

    tr_dev, va_dev, st_dev = build_group_disjoint_split(dev_pages)
    tr_all, va_all, st_all = build_group_disjoint_split(all_pages)

    # Exact same unseen val fold hash & page list whether known_form is included or not!
    assert st_dev["val_group_ids_sha256"] == st_all["val_group_ids_sha256"]
    assert [(p.sha256, p.page_index) for p in va_dev] == [(p.sha256, p.page_index) for p in va_all]
    assert len(tr_all) > len(tr_dev) + 1500
    assert st_dev["val_isolation_groups"] >= 40


@pytest.mark.skipif(not V2_DATA_DIR.exists(), reason="Local R38 V2 corpus not present")
def test_nan_in_hidden_targets_produces_exact_zero_gradient_and_finite_loss() -> None:
    """Every masked continuous target can hold NaN with ZERO leak into loss or model gradients."""
    dev_pages = load_v2_pages(
        V2_DATA_DIR, DEFAULT_V2_SUMMARY_SHA256, lanes=frozenset({"development"})
    )
    # Pick pages guaranteed to have partially masked coordinates, bounds, and variable lengths
    sample_pages = [p for p in dev_pages if any(not all(r.box_mask) for r in p.regions)][:8]
    assert len(sample_pages) >= 4

    batch_nan = collate_flow_v7_pages(sample_pages, fill_hidden_with_nan=True)
    batch_zero = collate_flow_v7_pages(sample_pages, fill_hidden_with_nan=False)
    assert torch.isnan(batch_nan.box_x1[~batch_nan.box_mask]).all()

    cfg = FlowV7Config(
        mode="full_v2", d_model=64, n_heads=4, n_layers=2, dropout=0.0, cond_drop_prob=0.0
    )
    torch.manual_seed(42)
    model_a = RoleConditionedFlowV7DiT(cfg)
    model_b = RoleConditionedFlowV7DiT(cfg)
    model_b.load_state_dict(model_a.state_dict())

    bsz, max_m = batch_nan.active_mask.shape
    gen = torch.Generator().manual_seed(123)
    t = torch.rand((bsz,), generator=gen) * 0.8 + 0.1
    z_box = torch.randn((bsz, max_m, 4), generator=gen)
    z_asp = torch.randn((bsz, 1), generator=gen)
    z_cap = torch.randn((bsz, max_m), generator=gen)
    z_tab = torch.randn((bsz, 2, TABLE_SLOTS), generator=gen)

    # Also prove masked OT pairing handles NaN hidden targets identically to zeros!
    z_ot_nan = _pair_batch_noise_masked_ot(batch_nan, z_box)
    z_ot_zero = _pair_batch_noise_masked_ot(batch_zero, z_box)
    assert torch.equal(z_ot_nan, z_ot_zero)

    # Compare exact loss & parameter gradients between NaN-masked and zero-masked targets
    g_a = torch.Generator().manual_seed(999)
    g_b = torch.Generator().manual_seed(999)
    loss_nan, _ = compute_flow_v7_loss(
        model_a,
        batch_nan,
        t=t,
        z_box=z_ot_nan,
        z_aspect=z_asp,
        z_cap_h=z_cap,
        z_table_x=z_tab,
        training=True,
        generator=g_a,
    )
    loss_zero, _ = compute_flow_v7_loss(
        model_b,
        batch_zero,
        t=t,
        z_box=z_ot_zero,
        z_aspect=z_asp,
        z_cap_h=z_cap,
        z_table_x=z_tab,
        training=True,
        generator=g_b,
    )
    assert torch.isfinite(loss_nan)
    assert torch.allclose(loss_nan, loss_zero, atol=1e-6)

    loss_nan.backward()
    loss_zero.backward()
    for (name, pa), (_, pb) in zip(
        model_a.named_parameters(), model_b.named_parameters(), strict=True
    ):
        if pa.grad is not None:
            assert torch.isfinite(pa.grad).all(), f"Non-finite gradient in {name}"
            assert torch.allclose(pa.grad, pb.grad, atol=1e-5), (
                f"NaN-target gradient drift in {name}"
            )


@pytest.mark.skipif(not V2_DATA_DIR.exists(), reason="Local R38 V2 corpus not present")
def test_strict_slot_permutation_equivariance_and_masked_ot_batch_order_invariance() -> None:
    """Permuting active regions must permute model outputs identically (zero slot-index bias)."""
    dev_pages = load_v2_pages(
        V2_DATA_DIR, DEFAULT_V2_SUMMARY_SHA256, lanes=frozenset({"development"})
    )
    p0 = next(p for p in dev_pages if p.n_regions >= 12)
    perm = list(reversed(range(p0.n_regions)))
    p0_perm = replace(p0, regions=tuple(p0.regions[i] for i in perm))

    b_orig = collate_flow_v7_pages([p0])
    b_perm = collate_flow_v7_pages([p0_perm])

    cfg = FlowV7Config(mode="full_v2", d_model=64, n_heads=4, n_layers=2, dropout=0.0)
    torch.manual_seed(7)
    model = RoleConditionedFlowV7DiT(cfg).eval()

    max_m = p0.n_regions
    t = torch.tensor([0.55])
    box_t = torch.randn((1, max_m, 4))
    cap_t = torch.randn((1, max_m))
    asp_t = torch.randn((1, 1))
    tab_t = torch.randn((1, 2, TABLE_SLOTS))
    zero_sc = torch.zeros((1, max_m, 4))
    zero_tab = torch.zeros((1, 2, TABLE_SLOTS))
    perm_idx = torch.tensor(perm, dtype=torch.long)

    with torch.no_grad():
        out_o = model(
            t=t,
            active_mask=b_orig.active_mask,
            role_ids=b_orig.role_ids,
            role_family_ids=b_orig.role_family_ids,
            kind_ids=b_orig.kind_ids,
            role_mult=b_orig.role_mult,
            page_role_ids=b_orig.page_role_ids,
            form_style_ids=b_orig.form_style_ids,
            has_freight_ctrl_ids=b_orig.has_freight_ctrl_ids,
            box_t=box_t,
            box_obs_flag=b_orig.box_mask.float(),
            aspect_t=asp_t,
            aspect_obs_flag=b_orig.aspect_mask.float(),
            cap_h_t=cap_t,
            cap_h_obs_flag=b_orig.caption_h_mask.float(),
            border_sc=zero_sc,
            border_sc_flag=zero_sc,
            table_x_t=tab_t,
            table_x_obs_flag=b_orig.table_x_mask.float(),
            table_used_cond=zero_tab,
            table_used_flag=zero_tab,
        )
        out_p = model(
            t=t,
            active_mask=b_perm.active_mask,
            role_ids=b_perm.role_ids,
            role_family_ids=b_perm.role_family_ids,
            kind_ids=b_perm.kind_ids,
            role_mult=b_perm.role_mult,
            page_role_ids=b_perm.page_role_ids,
            form_style_ids=b_perm.form_style_ids,
            has_freight_ctrl_ids=b_perm.has_freight_ctrl_ids,
            box_t=box_t[:, perm_idx],
            box_obs_flag=b_perm.box_mask.float(),
            aspect_t=asp_t,
            aspect_obs_flag=b_perm.aspect_mask.float(),
            cap_h_t=cap_t[:, perm_idx],
            cap_h_obs_flag=b_perm.caption_h_mask.float(),
            border_sc=zero_sc,
            border_sc_flag=zero_sc,
            table_x_t=tab_t,
            table_x_obs_flag=b_perm.table_x_mask.float(),
            table_used_cond=zero_tab,
            table_used_flag=zero_tab,
        )

    assert torch.allclose(out_o.v_box[:, perm_idx], out_p.v_box, atol=1e-5)
    assert torch.allclose(out_o.border_logits[:, perm_idx], out_p.border_logits, atol=1e-5)
    assert torch.allclose(out_o.v_aspect, out_p.v_aspect, atol=1e-5)
    assert torch.allclose(out_o.v_table_x, out_p.v_table_x, atol=1e-5)

    # Batch-order invariance of `_pair_batch_noise_masked_ot`
    batch_pages = dev_pages[:6]
    b1 = collate_flow_v7_pages(batch_pages)
    # Also verify prepacked `select_rows` matches direct collation bit-for-bit!
    subset_idx = torch.tensor([1, 4, 2], dtype=torch.long)
    b_sel = b1.select_rows(subset_idx)
    b_dir = collate_flow_v7_pages([batch_pages[i] for i in (1, 4, 2)])
    for fname in b_sel.__dataclass_fields__:
        assert torch.equal(getattr(b_sel, fname), getattr(b_dir, fname)), (
            f"select_rows drift in {fname}"
        )
    rev = list(reversed(range(len(batch_pages))))
    b2 = collate_flow_v7_pages([batch_pages[i] for i in rev])
    z = torch.randn((len(batch_pages), b1.active_mask.shape[1], 4))
    p1 = _pair_batch_noise_masked_ot(b1, z)
    p2 = _pair_batch_noise_masked_ot(b2, z[rev])
    assert torch.allclose(p1[rev], p2, atol=1e-6)


@pytest.mark.skipif(not V2_DATA_DIR.exists(), reason="Local R38 V2 corpus not present")
def test_exact_masked_inpainting_and_end_to_end_smoke_with_fair_clerking(tmp_path: Path) -> None:
    """Verify exact ODE inpainting, training + early stopping, Vector PDF & Fair Clerking."""
    dev_pages = load_v2_pages(
        V2_DATA_DIR, DEFAULT_V2_SUMMARY_SHA256, lanes=frozenset({"development"})
    )
    train_pages, val_pages, split_stats = build_group_disjoint_split(dev_pages)

    tiny_cfg = FlowV7Config(
        experiment_name="pytest_smoke_full_v2",
        mode="full_v2",
        d_model=64,
        n_heads=4,
        n_layers=2,
        batch_size=16,
        max_epochs=3,
        min_epochs=1,
        eval_every_epochs=1,
        sample_eval_every_epochs=3,
        early_stop_patience_evals=10,
        ode_steps=8,
        val_t_grid=(0.25, 0.75),
    )
    trainer = FlowV7Trainer(
        tiny_cfg,
        train_pages[:48],
        val_pages[:16],
        split_stats,
        tmp_path / "run",
        device="cpu",
    )
    res = trainer.train()
    assert res.best_checkpoint_path.exists()
    assert res.last_checkpoint_path.exists()
    assert np.isfinite(res.best_val_loss)

    reloaded, payload = load_flow_v7_checkpoint(res.best_checkpoint_path, device="cpu")
    assert payload["epoch"] == res.best_epoch

    # Exact masked inpainting check (`pin_box_mask`)
    sampler = RoleSetBlueprintSampler(train_pages)
    bps = sampler.sample_stratified_suite(n_total=5, seed=11)
    assert {bp.archetype for bp in bps} == set(ALL_ARCHETYPES)
    cond = blueprints_to_conditioning_tensors(bps, device="cpu")
    bsz, max_m = cond["active_mask"].shape
    pin_mask = torch.zeros((bsz, max_m, 4), dtype=torch.bool)
    pin_vals = torch.zeros((bsz, max_m, 4), dtype=torch.float32)
    pin_mask[:, 0, :] = True
    pin_vals[:, 0, :] = torch.tensor([0.05, 0.08, 0.48, 0.22])

    inpainted = sample_flow_v7_heun(
        reloaded,
        **cond,
        steps=8,
        pin_box_mask=pin_mask,
        pin_box_values=pin_vals,
        seed=55,
    )
    for form in inpainted:
        err = np.max(np.abs(np.array(form.regions[0].box) - np.array([0.05, 0.08, 0.48, 0.22])))
        assert err < 1e-5

    # Vector PDF + Fair Clerking + Triptych PNG rendering + full Gates 1-4 evaluator
    page_spec, clerk_rep = blank_form_to_vector_page(
        inpainted[0], seed=1, include_clerk_entries=True, clerk_scenario_idx=0
    )
    assert page_spec.rects
    assert clerk_rep.clerk_enabled
    png_out = tmp_path / "triptych.png"
    render_form_triptych_png(inpainted[0], png_out, seed=1, dpi=96)
    assert png_out.exists() and png_out.stat().st_size > 5_000

    eval_out = evaluate_flow_v7_checkpoint(
        reloaded,
        train_pages[:64],
        val_pages[:16],
        tmp_path / "eval_out",
        device=torch.device("cpu"),
        n_donor_free=10,
        n_gallery=5,
        steps=6,
        seed=77,
        render_gallery=True,
    )
    assert (tmp_path / "eval_out" / "eval_report.json").exists()
    assert (tmp_path / "eval_out" / "gallery.md").exists()
    assert eval_out["gallery_count"] == 5
    assert "gate1a_heldout_unseen_val" in eval_out
    assert "gate4_anti_memorization_and_diversity" in eval_out


@pytest.mark.skipif(not V2_DATA_DIR.exists(), reason="Local R38 V2 corpus not present")
def test_geometry_only_masked_ot_and_early_stopping_trigger(tmp_path: Path) -> None:
    """Verify `geometry_only` + `masked_ot` mode and confirm validation early stopping triggers."""
    dev_pages = load_v2_pages(
        V2_DATA_DIR, DEFAULT_V2_SUMMARY_SHA256, lanes=frozenset({"development"})
    )
    train_pages, val_pages, split_stats = build_group_disjoint_split(dev_pages)

    # Set a large min_delta so patience triggers deterministically right after min_epochs
    cfg = FlowV7Config(
        experiment_name="pytest_geom_early_stop",
        mode="geometry_only",
        ot_mode="masked_ot",
        d_model=64,
        n_heads=4,
        n_layers=2,
        batch_size=16,
        max_epochs=10,
        min_epochs=2,
        eval_every_epochs=1,
        sample_eval_every_epochs=0,
        early_stop_patience_evals=2,
        early_stop_min_delta=100.0,
        val_t_grid=(0.50,),
    )
    trainer = FlowV7Trainer(
        cfg,
        train_pages[:32],
        val_pages[:12],
        split_stats,
        tmp_path / "geom_run",
        device="cpu",
    )
    res = trainer.train()
    assert res.early_stopped is True
    assert res.stopped_epoch < cfg.max_epochs
    assert res.best_epoch == 1
    assert (tmp_path / "geom_run" / "metrics_history.jsonl").exists()
    assert (tmp_path / "geom_run" / "run_summary.json").exists()


def test_matched_kind_conditioning_experiment():
    def read(name):
        return FlowV7Config.from_dict(yaml.safe_load((CONFIGS_DIR / name).read_text()))

    base = read("exp3_full_group_balanced_v2.yaml")
    alternate = read("exp4_full_group_balanced_v2_kinds.yaml")
    assert base.summary_sha256 == DEFAULT_V2_SUMMARY_SHA256
    assert not base.use_region_kind_cond
    assert alternate.experiment_name != base.experiment_name
    assert (
        replace(base, experiment_name=alternate.experiment_name, use_region_kind_cond=True)
        == alternate
    )


@pytest.mark.parametrize("damage", ["trace", "group", "permission", "weight", "lane"])
def test_loader_refuses_misbound_labels_even_with_new_file_hashes(tmp_path, damage):
    from document_ocr.synthesis.flow_v7.dataset import INDEX_IDENTITY, iter_v2_records_checked
    from scripts.r38_supervision.store import encode, sha

    assert INDEX_IDENTITY == v2_contract.INDEX_FIELDS
    identity = dict.fromkeys(INDEX_IDENTITY, "record")
    identity.update(
        sha256="0" * 64, page_index=0, logical_index=0, split="train", annotation_lane="development"
    )
    permit = dict(
        protocol=v2_contract.PROTOCOL,
        field_supervision_approved=True,
        **dict.fromkeys(v2_contract.DENIED, False),
    )
    row = dict(
        **identity, **permit, scope_sha256="b" * 64, loss_weight=1, missing_state="[UNLABELED]"
    )
    item = dict(**identity, training_approved=False, trace=dict(sha256=row["scope_sha256"]))

    def read():
        raw = encode(row)
        key = encode(dict(item, target=dict(offset=0, length=len(raw), sha256=sha(raw))))
        files = {"index.jsonl": sha(key), "fields.jsonl": sha(raw)}
        summary = encode(
            dict(**permit, files=files, use="observed_fields_only", counts=dict(pages=1))
        )
        for name, value in (("summary.json", summary), ("index.jsonl", key), ("fields.jsonl", raw)):
            (tmp_path / name).write_bytes(value)
        return iter_v2_records_checked(tmp_path, sha(summary), lanes=frozenset({"development"}))

    assert read() == [row]
    if damage == "trace":
        row["scope_sha256"] = "c" * 64
    elif damage == "group":
        row["isolation_group_id"] = "another"
    elif damage == "permission":
        item["training_approved"] = True
    elif damage == "weight":
        row["loss_weight"] = True
    else:
        row["annotation_lane"] = "known_form"
    with pytest.raises(ValueError):
        read()


def test_edm_rf_preconditioning_identity_and_singularity_free_velocity() -> None:
    """EDM RF preconditioning matches (u1_hat - u_t)/(1-t) identically and tracks u_t at t->1."""
    from document_ocr.synthesis.flow_v7.model import _apply_edm_head, _edm_rf_coeffs

    boxes = torch.tensor([[[0.04, 0.06, 0.48, 0.18], [0.48, 0.06, 0.96, 0.18]]])
    u_clean = 2.0 * boxes - 1.0
    obs = torch.ones_like(boxes)

    # Exact identity at t=1.0 and exact velocity identity for any interior t
    _, cs1, co1, csv1, cov1 = _edm_rf_coeffs(torch.tensor([[[1.0]]]))
    x1_id, v_at_1 = _apply_edm_head(torch.zeros_like(u_clean), u_clean, obs, cs1, co1, csv1, cov1)
    assert torch.allclose(x1_id, boxes, atol=1e-6)
    assert torch.isfinite(v_at_1).all()

    t_mid = torch.tensor([[[0.73]]])
    _, cs, co, csv, cov = _edm_rf_coeffs(t_mid)
    f_rand = torch.randn_like(u_clean)
    u_t = 0.27 * torch.randn_like(u_clean) + 0.73 * u_clean
    x1_hat, v_u = _apply_edm_head(f_rand, u_t, obs, cs, co, csv, cov)
    v_direct = ((2.0 * x1_hat - 1.0) - u_t) / (1.0 - t_mid)
    assert torch.allclose(v_u, v_direct, atol=1e-5)

    # Zero-initialized DiT at t=0.99 must track clean u_t to <0.005 MAE (no bottleneck blur!)
    cfg = FlowV7Config(mode="geometry_only", d_model=32, n_heads=4, n_layers=2, dropout=0.0)
    model = RoleConditionedFlowV7DiT(cfg).eval()
    with torch.no_grad():
        out = model(
            t=torch.tensor([0.99]),
            active_mask=torch.ones((1, 2), dtype=torch.bool),
            role_ids=torch.tensor([[1, 2]]),
            role_family_ids=torch.zeros((1, 2), dtype=torch.long),
            kind_ids=torch.zeros((1, 2), dtype=torch.long),
            role_mult=torch.ones((1, 2), dtype=torch.long),
            page_role_ids=torch.tensor([1]),
            form_style_ids=torch.tensor([1]),
            has_freight_ctrl_ids=torch.tensor([2]),
            box_t=u_clean,
            box_obs_flag=obs,
            aspect_t=torch.zeros((1, 1)),
            aspect_obs_flag=torch.ones((1, 1)),
            cap_h_t=torch.zeros((1, 2)),
            cap_h_obs_flag=torch.zeros((1, 2)),
            border_sc=torch.zeros((1, 2, 4)),
            border_sc_flag=torch.zeros((1, 2, 4)),
            table_x_t=torch.zeros((1, 2, TABLE_SLOTS)),
            table_x_obs_flag=torch.zeros((1, 2, TABLE_SLOTS)),
            table_used_cond=torch.zeros((1, 2, TABLE_SLOTS)),
            table_used_flag=torch.zeros((1, 2, TABLE_SLOTS)),
        )
    assert float((out.v_box - boxes).abs().mean()) < 0.005


def test_pairwise_geo_attn_and_box_self_cond_permutation_equivariance() -> None:
    """Pairwise geometric attention + box self-cond must be strictly permutation-equivariant."""
    torch.manual_seed(11)
    cfg = FlowV7Config(
        mode="full_v2",
        d_model=48,
        n_heads=4,
        n_layers=2,
        dropout=0.0,
        use_region_kind_cond=True,
        use_pairwise_geo_attn=True,
        geo_edge_dim=24,
        box_self_cond_prob=0.5,
    )
    model = RoleConditionedFlowV7DiT(cfg).eval()
    # Non-zero initialize edge output heads so bias + message paths actively fire
    for blk in model.blocks:
        assert blk.edge_to_bias is not None and blk.edge_msg_out is not None
        nn.init.normal_(blk.edge_to_bias.weight, std=0.2)
        nn.init.normal_(blk.edge_msg_out.weight, std=0.2)

    m = 5
    perm = torch.tensor([3, 0, 4, 1, 2], dtype=torch.long)
    active = torch.tensor([[True, True, True, True, False]])
    roles = torch.tensor([[1, 2, 1, 5, 0]])
    fams = torch.tensor([[1, 1, 1, 2, 0]])
    kinds = torch.tensor([[1, 2, 1, 3, 0]])
    mult = torch.tensor([[2, 1, 2, 1, 1]])
    box_t = torch.randn((1, m, 4))
    box_obs = active.unsqueeze(-1).expand(-1, -1, 4).float()
    box_sc = torch.rand((1, m, 4))
    box_sc_f = active.unsqueeze(-1).float()
    cap_h = torch.randn((1, m))
    cap_f = active.float()
    b_sc = torch.zeros((1, m, 4))
    t_x = torch.randn((1, 2, TABLE_SLOTS))
    t_f = torch.ones((1, 2, TABLE_SLOTS))
    z_t = torch.zeros((1, 2, TABLE_SLOTS))

    with torch.no_grad():
        o1 = model(
            t=torch.tensor([0.65]),
            active_mask=active,
            role_ids=roles,
            role_family_ids=fams,
            kind_ids=kinds,
            role_mult=mult,
            page_role_ids=torch.tensor([1]),
            form_style_ids=torch.tensor([1]),
            has_freight_ctrl_ids=torch.tensor([2]),
            box_t=box_t,
            box_obs_flag=box_obs,
            aspect_t=torch.zeros((1, 1)),
            aspect_obs_flag=torch.ones((1, 1)),
            cap_h_t=cap_h,
            cap_h_obs_flag=cap_f,
            border_sc=b_sc,
            border_sc_flag=b_sc,
            table_x_t=t_x,
            table_x_obs_flag=t_f,
            table_used_cond=z_t,
            table_used_flag=z_t,
            box_sc=box_sc,
            box_sc_flag=box_sc_f,
        )
        o2 = model(
            t=torch.tensor([0.65]),
            active_mask=active[:, perm],
            role_ids=roles[:, perm],
            role_family_ids=fams[:, perm],
            kind_ids=kinds[:, perm],
            role_mult=mult[:, perm],
            page_role_ids=torch.tensor([1]),
            form_style_ids=torch.tensor([1]),
            has_freight_ctrl_ids=torch.tensor([2]),
            box_t=box_t[:, perm],
            box_obs_flag=box_obs[:, perm],
            aspect_t=torch.zeros((1, 1)),
            aspect_obs_flag=torch.ones((1, 1)),
            cap_h_t=cap_h[:, perm],
            cap_h_obs_flag=cap_f[:, perm],
            border_sc=b_sc[:, perm],
            border_sc_flag=b_sc[:, perm],
            table_x_t=t_x,
            table_x_obs_flag=t_f,
            table_used_cond=z_t,
            table_used_flag=z_t,
            box_sc=box_sc[:, perm],
            box_sc_flag=box_sc_f[:, perm],
        )

    assert torch.allclose(o1.v_box[:, perm], o2.v_box, atol=1e-5)
    assert torch.allclose(o1.v_box_vel[:, perm], o2.v_box_vel, atol=1e-5)
    assert torch.allclose(o1.border_logits[:, perm], o2.border_logits, atol=1e-5)
    assert torch.allclose(o1.v_aspect, o2.v_aspect, atol=1e-5)


@pytest.mark.skipif(not V2_DATA_DIR.exists(), reason="Local R38 V2 corpus not present")
def test_v71_nan_safe_hidden_targets_and_tstop_inpainting() -> None:
    """Flow V7.1 (geo attn, self-cond, EDM weight, containment overlap, t_stop) stays NaN-safe."""
    torch.manual_seed(23)
    exp5_cfg = FlowV7Config.from_dict(
        yaml.safe_load(
            (CONFIGS_DIR / "exp5_geo_selfcond_v2_kinds.yaml").read_text(encoding="utf-8")
        )
    )
    assert exp5_cfg.use_pairwise_geo_attn is True
    assert exp5_cfg.box_self_cond_prob == 0.5
    assert exp5_cfg.edm_unit_var_vel_weight is True
    assert exp5_cfg.overlap_containment_mode is True
    assert exp5_cfg.ode_t_stop == 0.92
    validate_flow_optimizer_args(
        learning_rate=exp5_cfg.learning_rate,
        weight_decay=exp5_cfg.weight_decay,
        epochs=exp5_cfg.max_epochs,
        total_steps=exp5_cfg.max_epochs * 10,
        config=exp5_cfg.optimizer,
    )

    cfg = replace(
        exp5_cfg,
        d_model=48,
        n_heads=4,
        n_layers=2,
        dropout=0.0,
        geo_edge_dim=24,
        box_self_cond_prob=1.0,
        relative_size_loss=True,
    )
    dev_pages = load_v2_pages(
        V2_DATA_DIR, DEFAULT_V2_SUMMARY_SHA256, lanes=frozenset({"development"})
    )
    sample_pages = [p for p in dev_pages if any(not all(r.box_mask) for r in p.regions)][:4]
    batch = collate_flow_v7_pages(sample_pages, fill_hidden_with_nan=True)
    assert torch.isnan(batch.box_x1[~batch.box_mask]).all()

    model = RoleConditionedFlowV7DiT(cfg)
    bsz, max_m = batch.active_mask.shape
    loss, metrics = compute_flow_v7_loss(
        model,
        batch,
        t=torch.linspace(0.25, 0.85, bsz),
        z_box=torch.randn((bsz, max_m, 4)),
        z_aspect=torch.randn((bsz, 1)),
        z_cap_h=torch.randn((bsz, max_m)),
        z_table_x=torch.randn((bsz, 2, TABLE_SLOTS)),
        training=True,
    )
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
    assert all(math.isfinite(v) for v in metrics.values())

    # End-to-end sampling with t_stop=0.92 + self-conditioning + exact masked inpainting
    pin_mask = torch.zeros((bsz, max_m, 4), dtype=torch.bool)
    pin_mask[0, 0, :] = True
    pin_vals = torch.zeros((bsz, max_m, 4))
    pin_vals[0, 0, :] = torch.tensor([0.05, 0.05, 0.45, 0.18])
    forms = sample_flow_v7_heun(
        model,
        role_ids=batch.role_ids,
        role_family_ids=batch.role_family_ids,
        kind_ids=batch.kind_ids,
        role_mult=batch.role_mult,
        active_mask=batch.active_mask,
        page_role_ids=batch.page_role_ids,
        form_style_ids=batch.form_style_ids,
        has_freight_ctrl_ids=batch.has_freight_ctrl_ids,
        pin_box_mask=pin_mask,
        pin_box_values=pin_vals,
        steps=6,
        seed=99,
    )
    assert len(forms) == bsz
    assert np.allclose(forms[0].regions[0].box, (0.05, 0.05, 0.45, 0.18), atol=1e-5)


def test_lace_projection_resolves_overlaps_snaps_grid_and_locks_table_tracks() -> None:
    """LACE projection removes overlaps, snaps near-aligned walls, and keeps tracks inside boxes."""
    # Deliberately colliding + slightly misaligned boxes plus a left margin sidebar
    boxes = [
        (0.048, 0.050, 0.480, 0.175),  # shipper
        (0.054, 0.165, 0.485, 0.280),  # consignee (overlaps shipper & misaligned x1/x2)
        (0.472, 0.053, 0.945, 0.178),  # bl_number (overlaps shipper right wall)
        (0.050, 0.350, 0.940, 0.720),  # cargo_canvas
        (0.016, 0.100, 0.036, 0.800),  # margin_sidebar (must remain untouched)
    ]
    is_sb = [False, False, False, False, True]
    proj = project_boxes_lace(boxes, is_sb)
    assert len(proj) == len(boxes)
    # Sidebar unchanged
    assert np.allclose(proj[4], boxes[4], atol=1e-5)
    # Non-sidebar boxes strictly inside [0, 1] and zero overlaps!
    rv, ov, _, oob = compute_raw_geometry_diagnostics(proj, is_sb)
    assert rv is True and ov == 0 and oob == 0
    # Shipper & consignee left edges snapped within 0.002!
    assert abs(proj[0][0] - proj[1][0]) < 0.002

    # Form-level track rescaling keeps cargo_track strictly inside projected cargo_canvas
    regs = tuple(
        GeneratedRegion(
            region_id=f"R{i + 1:02d}",
            semantic_role=role,
            region_kind=None,
            box=bx,
            border_present=(True, True, True, True),
            border_probs=(0.9, 0.9, 0.9, 0.9),
            static_chrome_kind="caption_only",
            caption_placement="above",
            n_static_lines_bucket="1",
            orientation="horizontal",
            caption_h_norm=0.009,
        )
        for i, (role, bx) in enumerate(
            zip(
                ("shipper", "consignee", "bl_number", "cargo_canvas", "margin_sidebar"),
                boxes,
                strict=True,
            )
        )
    )
    form = GeneratedBlankForm(
        form_id="test_lace",
        aspect_ratio=0.707,
        page_role="cover_bl",
        form_style="full_ruled",
        has_freight_table=False,
        regions=regs,
        cargo_track=GeneratedTableTrack(
            "cargo", (0.05, 0.25, 0.45, 0.75, 0.85), (True,) * 4, (True,) * 4
        ),
        freight_track=GeneratedTableTrack("freight", (), (), ()),
        raw_valid=False,
        raw_overlap_pairs=2,
        raw_max_overlap_frac=0.1,
        raw_out_of_bounds_count=0,
    )
    projected = project_blank_form_lace(form)
    assert projected.raw_valid is True and projected.raw_overlap_pairs == 0
    cx1, _, cx2, _ = projected.regions[3].box
    assert all(cx1 - 1e-4 <= xv <= cx2 + 1e-4 for xv in projected.cargo_track.x_starts)
