"""Unit tests for warm-started mask-conditioned Flow Inpainting (Stage 1 + Stage 2b)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from document_ocr.synthesis.direct_layout.macro_layout.continuation_flow import (
    _CONT_GLOBAL_GROUP_SLICES,
    CONT_INPAINT_BAND_GROUPS,
    ContinuationDiTConfig,
    ContinuationPageDiTFlow,
    inpaint_continuation_blueprints,
    load_continuation_dit_checkpoint,
    save_continuation_dit_checkpoint,
    train_continuation_dit_flow,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    CONT_CONDITION_DIM,
    CONT_DIT_FLOW_DIM,
    CONT_GLOBAL_DIM,
    CONT_SLOT_INDEX,
    CONT_SLOT_NAMES,
    CONT_SLOT_TOKEN_DIM,
    NUM_CONT_SLOTS,
    ContinuationPageBlueprint,
    ContinuationPageCondition,
    Page0StyleSummary,
    PrevPageSummary,
)
from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (
    _PAGE0_GLOBAL_GROUP_SLICES,
    PAGE0_INPAINT_BAND_GROUPS,
    InpaintMaskConfig,
    MacroLayoutDiTConfig,
    MacroLayoutDiTFlow,
    _differentiable_fine_overlap_penalty,
    _resolve_band_index_groups,
    build_fixed_inpaint_val_grid,
    inpaint_dit_flow_blueprints,
    load_macro_dit_flow_checkpoint,
    sample_inpaint_pin_masks,
    save_macro_dit_flow_checkpoint,
    train_macro_dit_flow,
    warm_start_inpaint_dit_from_base,
)
from document_ocr.synthesis.direct_layout.macro_layout.optimizers import FlowOptimizerConfig
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    CONDITION_DIM,
    DIT_FLOW_DIM,
    FINE_SLOT_INDEX,
    FINE_SLOT_TOKEN_DIM,
    GLOBAL_TOKEN_DIM,
    NUM_FINE_SLOTS,
    LayoutCondition,
    MacroLayoutBlueprint,
    MacroZoneBox,
    project_fine_slots,
)


def _make_p0_blueprints(n: int = 12) -> list[MacroLayoutBlueprint]:
    rng = np.random.default_rng(1771)
    out: list[MacroLayoutBlueprint] = []
    for i in range(n):
        vec = np.clip(0.5 + 0.12 * rng.standard_normal(DIT_FLOW_DIM), 0.02, 0.98).astype(
            np.float32
        )
        cond = LayoutCondition()
        bp = MacroLayoutBlueprint.from_dit_flow_vector(
            vec,
            blueprint_id=f"test_p0_{i:02d}",
            condition=cond,
            source_document_id=f"doc_p0_{i:02d}",
            label_source="gold_real",
            project=True,
        )
        out.append(bp)
    return out


def _make_cont_blueprints(n: int = 12) -> list[ContinuationPageBlueprint]:
    rng = np.random.default_rng(1881)
    p0s = _make_p0_blueprints(n)
    out: list[ContinuationPageBlueprint] = []
    for i in range(n):
        vec = np.clip(0.5 + 0.12 * rng.standard_normal(CONT_DIT_FLOW_DIM), 0.02, 0.98).astype(
            np.float32
        )
        cond = ContinuationPageCondition(
            doc_condition=p0s[i].condition,
            archetype="goods_desc_cont" if i % 2 == 0 else "legal_terms",
            page_index=1,
            total_pages=2,
            p0_style=Page0StyleSummary.from_page0_blueprint(p0s[i]),
            prev_summary=PrevPageSummary.from_page0_blueprint(p0s[i]),
        )
        cbp = ContinuationPageBlueprint.from_dit_flow_vector(
            vec,
            blueprint_id=f"test_cont_{i:02d}_p1",
            condition=cond,
            source_document_id=f"doc_cont_{i:02d}",
            label_source="gold_real",
            apply_projection=True,
        )
        out.append(cbp)
    return out


def test_zero_init_warm_start_equivalence_stage1_and_stage2b() -> None:
    torch.manual_seed(77)
    base_p0 = MacroLayoutDiTFlow(d_model=48, n_heads=4, n_layers=2, dropout=0.0)
    base_p0.eval()
    inp_p0 = warm_start_inpaint_dit_from_base(base_p0, dropout=0.0)
    inp_p0.eval()

    x = torch.rand(4, DIT_FLOW_DIM)
    t = torch.linspace(0.1, 0.9, 4)
    c = torch.rand(4, CONDITION_DIM)
    zeros = torch.zeros_like(x)
    with torch.inference_mode():
        v_base = base_p0(x, t, c)
        v_inp_none = inp_p0(x, t, c)
        v_inp_zero = inp_p0(x, t, c, pin_mask=zeros, x1_context=x)
    assert torch.allclose(v_base, v_inp_none, atol=1e-6)
    assert torch.allclose(v_base, v_inp_zero, atol=1e-6)

    base_cont = ContinuationPageDiTFlow(d_model=48, n_heads=4, n_layers=2, dropout=0.0)
    base_cont.eval()
    inp_cont = warm_start_inpaint_dit_from_base(base_cont, dropout=0.0)
    inp_cont.eval()
    assert isinstance(inp_cont, ContinuationPageDiTFlow)
    assert inp_cont.inpaint_conditioning is True

    xc = torch.rand(4, CONT_DIT_FLOW_DIM)
    cc = torch.rand(4, CONT_CONDITION_DIM)
    with torch.inference_mode():
        vc_base = base_cont(xc, t, cc)
        vc_inp = inp_cont(xc, t, cc, pin_mask=torch.zeros_like(xc), x1_context=xc)
    assert torch.allclose(vc_base, vc_inp, atol=1e-6)


def test_mask_sampler_invariants_and_fixed_val_grid_determinism() -> None:
    bps = _make_p0_blueprints(10)
    x1 = torch.from_numpy(np.stack([b.to_dit_flow_vector() for b in bps], axis=0))
    bands = _resolve_band_index_groups(PAGE0_INPAINT_BAND_GROUPS, FINE_SLOT_INDEX)
    cfg = InpaintMaskConfig()

    for mode in ("empty", "band", "random", "local"):
        gen = torch.Generator(device="cpu").manual_seed(99)
        m = sample_inpaint_pin_masks(
            x1,
            n_slots=NUM_FINE_SLOTS,
            slot_dim=FINE_SLOT_TOKEN_DIM,
            global_dim=GLOBAL_TOKEN_DIM,
            band_index_groups=bands,
            global_group_slices=_PAGE0_GLOBAL_GROUP_SLICES,
            mask_cfg=cfg,
            forced_mode=mode,
            generator=gen,
        )
        assert m.shape == x1.shape
        slot_pins = m[:, : NUM_FINE_SLOTS * FINE_SLOT_TOKEN_DIM].view(
            len(bps), NUM_FINE_SLOTS, FINE_SLOT_TOKEN_DIM
        )
        if mode == "empty":
            assert float(m.sum()) == 0.0
        else:
            # Every non-empty mask must leave at least one slot unpinned.
            assert bool((slot_pins[:, :, 0].sum(dim=-1) < NUM_FINE_SLOTS).all())

    g1 = build_fixed_inpaint_val_grid(
        x1,
        n_t_steps=8,
        seed=555,
        n_slots=NUM_FINE_SLOTS,
        slot_dim=FINE_SLOT_TOKEN_DIM,
        global_dim=GLOBAL_TOKEN_DIM,
        band_index_groups=bands,
        global_group_slices=_PAGE0_GLOBAL_GROUP_SLICES,
        mask_cfg=cfg,
    )
    g2 = build_fixed_inpaint_val_grid(
        x1,
        n_t_steps=8,
        seed=555,
        n_slots=NUM_FINE_SLOTS,
        slot_dim=FINE_SLOT_TOKEN_DIM,
        global_dim=GLOBAL_TOKEN_DIM,
        band_index_groups=bands,
        global_group_slices=_PAGE0_GLOBAL_GROUP_SLICES,
        mask_cfg=cfg,
    )
    assert torch.equal(g1[0], g2[0])
    assert g1[1] == g2[1]
    assert torch.equal(g1[2], g2[2])
    # Palindromic mode ordering ensures every mask regime is centered at exact mean t = 0.50.
    assert g1[3] == ("empty", "band", "random", "local", "local", "random", "band", "empty")
    for mode in ("empty", "band", "random", "local"):
        mode_ts = [tv for tv, m in zip(g1[1], g1[3], strict=True) if m == mode]
        assert float(np.mean(mode_ts)) == pytest.approx(0.5, abs=1e-6)


def test_warm_start_inpaint_train_save_load_and_native_pinning_stage1(tmp_path: Path) -> None:
    bps = _make_p0_blueprints(14)
    base_cfg = MacroLayoutDiTConfig(
        d_model=48,
        n_heads=4,
        n_layers=2,
        epochs=4,
        batch_size=8,
        val_t_grid_size=4,
        optimizer=FlowOptimizerConfig(name="schedule_free_adamw"),
        seed=101,
    )
    base_model, base_rep = train_macro_dit_flow(bps, config=base_cfg, device="cpu")
    base_ckpt = save_macro_dit_flow_checkpoint(base_model, base_rep, tmp_path / "base_p0")

    inp_cfg = MacroLayoutDiTConfig(
        d_model=48,
        n_heads=4,
        n_layers=2,
        epochs=6,
        batch_size=8,
        learning_rate=3.0e-4,
        val_t_grid_size=4,
        inpaint_conditioning=True,
        warm_start_checkpoint=str(base_ckpt),
        optimizer=FlowOptimizerConfig(name="schedule_free_adamw"),
        seed=202,
    )
    inp_model, inp_rep = train_macro_dit_flow(bps, config=inp_cfg, device="cpu")
    assert inp_model.inpaint_conditioning is True
    assert inp_rep["inpaint_conditioning"] is True
    assert inp_rep["best_epoch"] >= 1
    assert "best_val_base_vel_mse" in inp_rep
    assert "best_val_inpaint_vel_mse" in inp_rep

    inp_ckpt = save_macro_dit_flow_checkpoint(inp_model, inp_rep, tmp_path / "inp_p0")
    reloaded = load_macro_dit_flow_checkpoint(inp_ckpt, device="cpu")
    assert reloaded.inpaint_conditioning is True

    # Native mask-conditioned inpainting preserves pinned slots exactly (project=False proves raw).
    pinned = ["shipper", "consignee", "port_of_loading"]
    out_bps = inpaint_dit_flow_blueprints(
        reloaded,
        bps[:2],
        pinned,
        n_per_seed=2,
        n_steps=8,
        cfg_scale=1.2,
        project=False,
        seed=303,
        device="cpu",
    )
    assert len(out_bps) == 4
    for i, seed_bp in enumerate(bps[:2]):
        for k in range(2):
            gen_bp = out_bps[i * 2 + k]
            for sname in pinned:
                a, b = seed_bp.fine_slots[sname], gen_bp.fine_slots[sname]
                assert a.present == b.present
                if a.present:
                    assert abs(a.x1 - b.x1) < 1e-4
                    assert abs(a.y1 - b.y1) < 1e-4


def test_warm_start_inpaint_train_save_load_and_native_pinning_stage2b(tmp_path: Path) -> None:
    cbps = _make_cont_blueprints(14)
    base_cfg = ContinuationDiTConfig(
        d_model=48,
        n_heads=4,
        n_layers=2,
        epochs=4,
        batch_size=8,
        val_t_grid_size=4,
        optimizer=FlowOptimizerConfig(name="schedule_free_adamw"),
        seed=301,
    )
    base_model, base_rep = train_continuation_dit_flow(cbps, config=base_cfg, device="cpu")
    base_ckpt = save_continuation_dit_checkpoint(base_model, base_rep, tmp_path / "base_cont")

    inp_cfg = ContinuationDiTConfig(
        d_model=48,
        n_heads=4,
        n_layers=2,
        epochs=6,
        batch_size=8,
        learning_rate=3.0e-4,
        val_t_grid_size=4,
        inpaint_conditioning=True,
        warm_start_checkpoint=str(base_ckpt),
        optimizer=FlowOptimizerConfig(name="schedule_free_adamw"),
        seed=402,
    )
    inp_model, inp_rep = train_continuation_dit_flow(cbps, config=inp_cfg, device="cpu")
    assert inp_model.inpaint_conditioning is True
    assert inp_rep["best_epoch"] >= 1
    assert "best_val_base_vel_mse" in inp_rep
    assert "best_val_inpaint_vel_mse" in inp_rep

    inp_ckpt = save_continuation_dit_checkpoint(inp_model, inp_rep, tmp_path / "inp_cont")
    reloaded = load_continuation_dit_checkpoint(inp_ckpt, device="cpu")
    assert reloaded.inpaint_conditioning is True

    pinned_cont = [CONT_SLOT_NAMES[0], CONT_SLOT_NAMES[2]]
    out_cbps = inpaint_continuation_blueprints(
        reloaded,
        cbps[:2],
        pinned_slots=pinned_cont,
        n_per_seed=2,
        n_steps=8,
        cfg_scale=1.2,
        seed=503,
        device="cpu",
    )
    assert len(out_cbps) == 4
    # Projection must lock pinned continuation slots exact without shifting them.
    for i, seed_cbp in enumerate(cbps[:2]):
        for k in range(2):
            gen_cbp = out_cbps[i * 2 + k]
            for sname in pinned_cont:
                a, b = seed_cbp.slots[sname], gen_cbp.slots[sname]
                assert a.present == b.present
                if a.present:
                    assert abs(a.x1 - b.x1) < 1e-4
                    assert abs(a.y1 - b.y1) < 1e-4
                    assert abs(a.x2 - b.x2) < 1e-4
                    assert abs(a.y2 - b.y2) < 1e-4

    # Verify continuation mask band helper resolves cleanly.
    c_bands = _resolve_band_index_groups(CONT_INPAINT_BAND_GROUPS, CONT_SLOT_INDEX)
    assert len(c_bands) == len(CONT_INPAINT_BAND_GROUPS)
    assert len(_CONT_GLOBAL_GROUP_SLICES) == 3
    assert NUM_CONT_SLOTS == 14 and CONT_SLOT_TOKEN_DIM == 10 and CONT_GLOBAL_DIM == 22


def test_active_overlap_penalty_excludes_pinned_vs_pinned_constants() -> None:
    # Two identical overlapping boxes: [present=1, cx=0.5, cy=0.5, w=0.4, h=0.2].
    toks = torch.zeros((1, 3, FINE_SLOT_TOKEN_DIM), dtype=torch.float32)
    toks[0, 0, :5] = torch.tensor([1.0, 0.5, 0.5, 0.4, 0.2])
    toks[0, 1, :5] = torch.tensor([1.0, 0.5, 0.5, 0.4, 0.2])
    pres = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)

    both_pinned = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)
    one_free = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
    assert float(_differentiable_fine_overlap_penalty(toks, pres, slot_pin_mask=both_pinned)) == 0.0
    assert float(_differentiable_fine_overlap_penalty(toks, pres, slot_pin_mask=one_free)) > 0.05


def test_project_fine_slots_separates_cross_group_unpinned_from_pinned() -> None:
    base_bp = _make_p0_blueprints(1)[0]
    fine = dict(base_bp.fine_slots)
    # Wide pinned `shipper` spanning across upper-right where unpinned `delivery_agent` sits.
    fine["shipper"] = MacroZoneBox(present=True, x1=0.04, y1=0.08, x2=0.92, y2=0.24)
    fine["delivery_agent"] = MacroZoneBox(present=True, x1=0.58, y1=0.14, x2=0.86, y2=0.20)
    bp_in = base_bp.model_copy(update={"fine_slots": fine})
    bp_out = project_fine_slots(bp_in, pinned_slots=frozenset({"shipper"}))

    # Pinned `shipper` stays exact, while cross-group `delivery_agent` is pushed cleanly outside.
    sh = bp_out.fine_slots["shipper"]
    da = bp_out.fine_slots["delivery_agent"]
    assert (sh.x1, sh.y1, sh.x2, sh.y2) == (0.04, 0.08, 0.92, 0.24)
    inter_w = max(0.0, min(sh.x2, da.x2) - max(sh.x1, da.x1))
    inter_h = max(0.0, min(sh.y2, da.y2) - max(sh.y1, da.y1))
    assert inter_w * inter_h == 0.0


def test_yaml_inpaint_config_parses_cleanly() -> None:
    from scripts.train_multipage_flow_v4 import _parse_args_with_yaml

    cfg_path = Path("configs/flow/inpaint_multipage_flow_v4_schedulefree.yaml")
    assert cfg_path.exists()
    args, yaml_cfg = _parse_args_with_yaml(["--config", str(cfg_path), "--p0-epochs", "12"])
    assert args.inpaint_mode is True
    assert args.optimizer == "schedule_free_adamw"
    assert args.p0_epochs == 12  # CLI overrides YAML
    assert yaml_cfg["p0_epochs"] == 1500
    assert args.cont_epochs == 1000  # YAML generous budget preserved
    assert args.p0_seed == 3741  # Exact split alignment with base trained-v4-xl
    assert args.cont_seed == 3811  # Exact split alignment with base trained-v4-long
    assert args.sf_warmup_steps == 500
    assert args.val_t_grid_size == 8
    assert InpaintMaskConfig(**yaml_cfg["inpaint_mask"]).empty_mask_prob == pytest.approx(0.20)


def test_corridor_free_flow_v51_invariance_and_unified_split(tmp_path: Path) -> None:
    """Corridor-free Flow v5.1 uses 17-D/54-D conditions and is bit-invariant to corridor."""
    from document_ocr.synthesis.direct_layout.macro_layout.continuation_flow import (
        sample_continuation_blueprints,
    )
    from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
        CONT_CONDITION_DIM_NO_CORRIDOR,
        ContinuationPageCondition,
    )
    from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (
        sample_dit_flow_blueprints,
    )
    from document_ocr.synthesis.direct_layout.macro_layout.schema import (
        CONDITION_DIM_NO_CORRIDOR,
        LayoutCondition,
    )

    c_uae = LayoutCondition(corridor="uae", form_style="ruled_grid", container_bucket="2_4_ctr")
    c_eg = LayoutCondition(corridor="egypt_acid", form_style="ruled_grid", container_bucket="2_4_ctr")
    c_oth = LayoutCondition(corridor="other", form_style="ruled_grid", container_bucket="2_4_ctr")
    v_uae = c_uae.to_vector(include_corridor=False)
    v_eg = c_eg.to_vector(include_corridor=False)
    assert v_uae.shape == (CONDITION_DIM_NO_CORRIDOR,) == (17,)
    assert torch.equal(torch.from_numpy(v_uae), torch.from_numpy(v_eg))
    assert (
        ContinuationPageCondition(doc_condition=c_uae).to_vector(include_corridor=False).shape
        == (CONT_CONDITION_DIM_NO_CORRIDOR,)
        == (54,)
    )

    bps = _make_p0_blueprints(14)
    cbps = _make_cont_blueprints(14)
    val_ids = frozenset({bps[0].source_document_id, bps[1].source_document_id})

    p0_cfg = MacroLayoutDiTConfig(
        d_model=48,
        n_heads=4,
        n_layers=2,
        epochs=4,
        batch_size=8,
        val_t_grid_size=4,
        inpaint_conditioning=True,
        include_corridor=False,
        optimizer=FlowOptimizerConfig(name="schedule_free_adamw"),
        seed=501,
    )
    p0_model, p0_rep = train_macro_dit_flow(
        bps, config=p0_cfg, device="cpu", val_doc_ids=val_ids
    )
    assert p0_model.cond_dim == 17 and p0_model.include_corridor is False
    assert p0_rep["n_val"] == 2 and p0_rep["include_corridor"] is False
    p0_ckpt = save_macro_dit_flow_checkpoint(p0_model, p0_rep, tmp_path / "p0_nocorr")
    p0_reloaded = load_macro_dit_flow_checkpoint(p0_ckpt, device="cpu")
    assert p0_reloaded.cond_dim == 17 and p0_reloaded.include_corridor is False

    # Same noise seed with different corridors MUST produce exact identical Page-0 geometry!
    s_uae = sample_dit_flow_blueprints(p0_reloaded, [c_uae], n_steps=6, cfg_scale=1.2, seed=99)[0]
    s_eg = sample_dit_flow_blueprints(p0_reloaded, [c_eg], n_steps=6, cfg_scale=1.2, seed=99)[0]
    s_oth = sample_dit_flow_blueprints(p0_reloaded, [c_oth], n_steps=6, cfg_scale=1.2, seed=99)[0]
    assert torch.allclose(
        torch.from_numpy(s_uae.to_dit_flow_vector()),
        torch.from_numpy(s_eg.to_dit_flow_vector()),
        atol=1e-6,
    )
    assert torch.allclose(
        torch.from_numpy(s_uae.to_dit_flow_vector()),
        torch.from_numpy(s_oth.to_dit_flow_vector()),
        atol=1e-6,
    )

    c_val_ids = frozenset({cbps[0].source_document_id, cbps[1].source_document_id})
    cont_cfg = ContinuationDiTConfig(
        d_model=48,
        n_heads=4,
        n_layers=2,
        epochs=4,
        batch_size=8,
        val_t_grid_size=4,
        inpaint_conditioning=True,
        include_corridor=False,
        optimizer=FlowOptimizerConfig(name="schedule_free_adamw"),
        seed=502,
    )
    c_model, c_rep = train_continuation_dit_flow(
        cbps, config=cont_cfg, device="cpu", val_doc_ids=c_val_ids
    )
    assert c_model.cond_dim == 54 and c_model.include_corridor is False
    c_ckpt = save_continuation_dit_checkpoint(c_model, c_rep, tmp_path / "cont_nocorr")
    c_reloaded = load_continuation_dit_checkpoint(c_ckpt, device="cpu")
    assert c_reloaded.cond_dim == 54 and c_reloaded.include_corridor is False

    cc_uae = ContinuationPageCondition(doc_condition=c_uae)
    cc_eg = ContinuationPageCondition(doc_condition=c_eg)
    g_uae = sample_continuation_blueprints(c_reloaded, [cc_uae], n_steps=6, cfg_scale=1.2, seed=77)[0]
    g_eg = sample_continuation_blueprints(c_reloaded, [cc_eg], n_steps=6, cfg_scale=1.2, seed=77)[0]
    assert torch.allclose(
        torch.from_numpy(g_uae.to_dit_flow_vector()),
        torch.from_numpy(g_eg.to_dit_flow_vector()),
        atol=1e-6,
    )

