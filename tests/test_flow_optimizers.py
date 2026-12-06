"""Unit tests for configurable Flow Matching optimizers and Schedule-Free AdamW lifecycle."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from schedulefree import AdamWScheduleFree

from document_ocr.synthesis.direct_layout.macro_layout.continuation_extractor import (
    extract_document_continuation_blueprints,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_flow import (
    ContinuationDiTConfig,
    train_continuation_dit_flow,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    ContinuationPageBlueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.extractor import extract_macro_blueprint
from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (
    MacroLayoutDiTConfig,
    MacroLayoutFlowConfig,
    _build_dit_global_weights,
    build_fixed_val_grid,
    compute_dit_flow_loss,
    train_macro_dit_flow,
    train_macro_layout_flow,
)
from document_ocr.synthesis.direct_layout.macro_layout.optimizers import (
    FlowOptimizerConfig,
    build_flow_optimizer,
    resolve_schedule_free_warmup_steps,
    set_optimizer_eval_mode,
    set_optimizer_train_mode,
)
from scripts.train_and_eval_macro_flow import _build_parser as build_v3_parser
from scripts.train_multipage_flow_v4 import _build_parser as build_v4_parser


def _sample_multipage_record(doc_id: str = "sf_lifecycle_doc") -> dict[str, Any]:
    """Minimal self-contained 2-page B/L record for optimizer lifecycle smoke tests."""
    pw, ph = 1654.0, 2339.0

    def _regs(rows: list[tuple[str, float, float, float, float]]) -> list[dict[str, Any]]:
        return [
            {
                "index": i,
                "text": txt,
                "box": [round(x1 * pw, 1), round(y1 * ph, 1), round(x2 * pw, 1), round(y2 * ph, 1)],
            }
            for i, (txt, x1, y1, x2, y2) in enumerate(rows)
        ]

    p0 = _regs(
        [
            ("BILL OF LADING", 0.04, 0.02, 0.34, 0.045),
            ("B/L NO. HBL202699001", 0.60, 0.025, 0.94, 0.048),
            ("SHIPPER", 0.04, 0.075, 0.16, 0.090),
            ("ACME EXPORTS GMBH", 0.04, 0.095, 0.36, 0.112),
            ("CONSIGNEE", 0.04, 0.165, 0.18, 0.180),
            ("DELTA IMPORTS LLC", 0.04, 0.185, 0.34, 0.202),
            ("OCEAN VESSEL: MV HORIZON STAR", 0.04, 0.340, 0.44, 0.358),
            ("PORT OF LOADING: HAMBURG", 0.04, 0.368, 0.42, 0.386),
            ("PORT OF DISCHARGE: JEBEL ALI", 0.54, 0.368, 0.92, 0.386),
            ("DESCRIPTION OF GOODS", 0.38, 0.458, 0.64, 0.472),
            ("MSCU1234567", 0.04, 0.500, 0.20, 0.518),
            ("120 CARTONS", 0.24, 0.500, 0.35, 0.518),
            ("INDUSTRIAL PUMPS AND VALVES", 0.38, 0.500, 0.68, 0.518),
            ("14500.00 KGS", 0.74, 0.500, 0.85, 0.518),
            ("FREIGHT PREPAID", 0.04, 0.790, 0.26, 0.806),
            ("PLACE AND DATE OF ISSUE: HAMBURG 2026-09-14", 0.04, 0.835, 0.56, 0.852),
        ]
    )
    p1 = _regs(
        [
            ("TERMS AND CONDITIONS OF CARRIAGE", 0.22, 0.025, 0.76, 0.045),
            ("PAGE 2 OF 2", 0.82, 0.025, 0.95, 0.042),
            ("1. DEFINITIONS: CARRIER SHALL NOT BE LIABLE FOR DELAY.", 0.04, 0.10, 0.46, 0.12),
            ("2. CLAUSE PARAMOUNT AND HAGUE-VISBY RULES APPLICATION.", 0.04, 0.18, 0.46, 0.20),
            ("3. GENERAL AVERAGE ADJUSTED UNDER YORK-ANTWERP RULES.", 0.53, 0.10, 0.95, 0.12),
            ("4. JURISDICTION AND ARBITRATION OF MARITIME DISPUTES.", 0.53, 0.18, 0.95, 0.20),
        ]
    )
    return {
        "documentId": doc_id,
        "pages": [
            {"index": 0, "width": pw, "height": ph, "regions": p0},
            {"index": 1, "width": pw, "height": ph, "regions": p1},
        ],
        "target": {
            "billOfLadingNumber": "HBL202699001",
            "negotiability": "non_negotiable",
            "parties": {
                "shipper": {"name": "ACME EXPORTS GMBH"},
                "consignee": {"name": "DELTA IMPORTS LLC"},
            },
            "transport": {"vesselName": "MV HORIZON STAR"},
            "route": {
                "portOfLoading": {"name": "HAMBURG"},
                "portOfDischarge": {"name": "JEBEL ALI"},
            },
            "containerInformation": [{"equipmentIdentifier": "MSCU1234567"}],
            "goodsItemDetails": [{"description": "INDUSTRIAL PUMPS AND VALVES"}],
            "freight": {"paymentArrangement": "prepaid"},
            "placeOfIssue": {"name": "HAMBURG"},
            "issueDate": "2026-09-14",
        },
    }


def test_flow_configs_default_to_schedule_free_adamw_with_unchanged_lrs() -> None:
    dit_cfg = MacroLayoutDiTConfig()
    cont_cfg = ContinuationDiTConfig()
    mlp_cfg = MacroLayoutFlowConfig()

    for cfg, expected_lr in (
        (dit_cfg, 1.0e-3),
        (cont_cfg, 8.0e-4),
        (mlp_cfg, 1.2e-3),
    ):
        assert cfg.optimizer.name == "schedule_free_adamw"
        assert cfg.optimizer.warmup_steps is None
        assert cfg.optimizer.warmup_fraction == 0.05
        assert cfg.optimizer.r == 0.0
        assert cfg.optimizer.weight_lr_power == 2.0
        assert cfg.learning_rate == expected_lr
        assert cfg.weight_decay == 1.0e-4


def test_build_flow_optimizer_contract_and_validation() -> None:
    model = nn.Linear(4, 2)

    # Schedule-Free default: AdamWScheduleFree, NO external scheduler, 5% warmup.
    sf_built = build_flow_optimizer(
        model,
        learning_rate=8.0e-4,
        weight_decay=1.0e-4,
        epochs=500,
        total_steps=14000,
        config=FlowOptimizerConfig(),
    )
    assert isinstance(sf_built.optimizer, AdamWScheduleFree)
    assert sf_built.scheduler is None
    assert sf_built.uses_train_eval_modes is True
    assert sf_built.optimizer.param_groups[0]["warmup_steps"] == 700
    assert sf_built.optimizer.param_groups[0]["lr"] == pytest.approx(8.0e-4)
    assert sf_built.optimizer.param_groups[0]["weight_decay"] == pytest.approx(1.0e-4)
    assert sf_built.resolved_summary["scheduler"] == "none"
    assert sf_built.resolved_summary["warmup_steps"] == 700

    # Explicit warmup_steps overrides fraction (including 0).
    sf_zero = build_flow_optimizer(
        model,
        learning_rate=8.0e-4,
        weight_decay=0.0,
        epochs=10,
        total_steps=100,
        config=FlowOptimizerConfig(name="schedule_free_adamw", warmup_steps=0),
    )
    assert sf_zero.optimizer.param_groups[0]["warmup_steps"] == 0

    # AdamW fallback option: torch.optim.AdamW + CosineAnnealingLR.
    adamw_built = build_flow_optimizer(
        model,
        learning_rate=8.0e-4,
        weight_decay=1.0e-4,
        epochs=200,
        total_steps=4000,
        config=FlowOptimizerConfig(name="adamw"),
    )
    assert isinstance(adamw_built.optimizer, torch.optim.AdamW)
    assert isinstance(adamw_built.scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
    assert adamw_built.uses_train_eval_modes is False
    assert adamw_built.resolved_summary["scheduler"] == "cosine_annealing"

    # Fail loudly on invalid settings.
    with pytest.raises(ValueError, match="Unsupported flow optimizer"):
        build_flow_optimizer(
            model,
            learning_rate=8.0e-4,
            weight_decay=1.0e-4,
            epochs=10,
            total_steps=10,
            config=FlowOptimizerConfig(name="sgd"),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="learning_rate"):
        build_flow_optimizer(model, learning_rate=0.0, weight_decay=1e-4, epochs=10, total_steps=10)
    with pytest.raises(ValueError, match="warmup_steps"):
        resolve_schedule_free_warmup_steps(warmup_steps=-1, warmup_fraction=0.05, total_steps=10)
    with pytest.raises(ValueError, match="warmup_fraction"):
        resolve_schedule_free_warmup_steps(warmup_steps=None, warmup_fraction=1.0, total_steps=10)


def test_schedule_free_train_eval_mode_swaps_y_and_averaged_x() -> None:
    torch.manual_seed(7)
    model = nn.Linear(4, 2)
    built = build_flow_optimizer(
        model,
        learning_rate=0.05,
        weight_decay=1.0e-4,
        epochs=4,
        total_steps=8,
        config=FlowOptimizerConfig(name="schedule_free_adamw", warmup_steps=2),
    )

    # Stepping before set_optimizer_train_mode must fail loudly (schedulefree invariant).
    x_in = torch.randn(4, 4)
    model(x_in).pow(2).mean().backward()
    with pytest.raises(Exception, match="not in train mode"):
        built.optimizer.step()

    set_optimizer_train_mode(built)
    assert built.optimizer.param_groups[0]["train_mode"] is True
    for _ in range(5):
        built.optimizer.zero_grad(set_to_none=True)
        model(torch.randn(4, 4)).pow(2).mean().backward()
        built.optimizer.step()

    y_weight = model.weight.detach().clone()
    set_optimizer_eval_mode(built)
    assert built.optimizer.param_groups[0]["train_mode"] is False
    x_weight = model.weight.detach().clone()

    # Averaged iterate x must genuinely differ from raw training iterate y after multiple steps.
    assert not torch.allclose(y_weight, x_weight)

    # Switching back to train mode must restore y cleanly.
    set_optimizer_train_mode(built)
    torch.testing.assert_close(model.weight.detach(), y_weight, atol=1e-6, rtol=1e-5)


def test_dit_and_continuation_trainers_enforce_schedule_free_lifecycle_and_support_adamw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_rec = _sample_multipage_record("sf_lifecycle_doc")
    base_p0 = extract_macro_blueprint(base_rec, label_source="gold_real")
    base_conts = extract_document_continuation_blueprints(
        base_rec, base_p0, label_source="gold_real"
    )
    rng = random.Random(101)

    p0_bps = []
    cont_bps = []
    for i in range(10):
        v0 = np.clip(base_p0.to_dit_flow_vector() + rng.uniform(-0.015, 0.015), 0.01, 0.99)
        p0_bps.append(
            type(base_p0).from_dit_flow_vector(
                v0,
                blueprint_id=f"sf_p0_{i}",
                source_document_id=f"sf_doc_{i}",
                condition=base_p0.condition,
                label_source="gold_real",
            )
        )
        for c in base_conts:
            vc = np.clip(c.to_dit_flow_vector() + rng.uniform(-0.015, 0.015), 0.01, 0.99)
            cont_bps.append(
                ContinuationPageBlueprint.from_dit_flow_vector(
                    vc,
                    blueprint_id=f"sf_c_{i}_p{c.page_index}",
                    source_document_id=f"sf_doc_{i}",
                    condition=c.condition,
                    label_source="gold_real",
                )
            )

    events: list[str] = []
    orig_train = AdamWScheduleFree.train
    orig_eval = AdamWScheduleFree.eval

    def tracked_train(self: Any) -> None:
        events.append("train")
        orig_train(self)

    def tracked_eval(self: Any) -> None:
        events.append("eval")
        orig_eval(self)

    monkeypatch.setattr(AdamWScheduleFree, "train", tracked_train)
    monkeypatch.setattr(AdamWScheduleFree, "eval", tracked_eval)

    # 1. Stage 1 Page-0 DiT with default Schedule-Free AdamW
    _, p0_rep = train_macro_dit_flow(
        p0_bps,
        config=MacroLayoutDiTConfig(
            d_model=48, n_heads=4, n_layers=2, epochs=8, batch_size=6, seed=19
        ),
        device="cpu",
    )
    assert p0_rep["optimizer"]["name"] == "schedule_free_adamw"
    assert p0_rep["optimizer"]["scheduler"] == "none"
    assert p0_rep["history"][-1]["train_loss"] < p0_rep["history"][0]["train_loss"]
    assert events.count("train") == 8
    assert events.count("eval") >= 8
    assert events[-1] == "eval"

    # 2. Stage 2b Continuation DiT with default Schedule-Free AdamW
    events.clear()
    _, cont_rep = train_continuation_dit_flow(
        cont_bps,
        config=ContinuationDiTConfig(
            d_model=48, n_heads=4, n_layers=2, epochs=8, batch_size=8, seed=23
        ),
        device="cpu",
    )
    assert cont_rep["optimizer"]["name"] == "schedule_free_adamw"
    assert cont_rep["optimizer"]["scheduler"] == "none"
    assert cont_rep["history"][-1]["train_loss"] < cont_rep["history"][0]["train_loss"]
    assert events.count("train") == 8
    assert events.count("eval") >= 8
    assert events[-1] == "eval"

    # 3. Explicit AdamW + CosineAnnealingLR remains cleanly selectable.
    _, adamw_rep = train_macro_dit_flow(
        p0_bps,
        config=MacroLayoutDiTConfig(
            d_model=48,
            n_heads=4,
            n_layers=2,
            epochs=6,
            batch_size=6,
            optimizer=FlowOptimizerConfig(name="adamw"),
            seed=19,
        ),
        device="cpu",
    )
    assert adamw_rep["optimizer"]["name"] == "adamw"
    assert adamw_rep["optimizer"]["scheduler"] == "cosine_annealing"


def test_flow_cli_parsers_expose_optimizer_flags_with_schedule_free_defaults() -> None:
    v4_defaults = build_v4_parser().parse_args([])
    assert v4_defaults.optimizer == "schedule_free_adamw"
    assert v4_defaults.p0_optimizer is None
    assert v4_defaults.cont_optimizer is None
    assert v4_defaults.p0_lr == 8.0e-4
    assert v4_defaults.cont_lr == 8.0e-4
    assert v4_defaults.sf_warmup_steps is None
    assert v4_defaults.sf_warmup_fraction == 0.05

    v4_override = build_v4_parser().parse_args(
        [
            "--p0-optimizer",
            "adamw",
            "--cont-optimizer",
            "schedule_free_adamw",
            "--sf-warmup-steps",
            "250",
        ]
    )
    assert v4_override.p0_optimizer == "adamw"
    assert v4_override.cont_optimizer == "schedule_free_adamw"
    assert v4_override.sf_warmup_steps == 250

    v3_defaults = build_v3_parser().parse_args([])
    assert v3_defaults.optimizer == "schedule_free_adamw"
    assert v3_defaults.lr is None


def test_fixed_val_grid_determinism_and_best_epoch_checkpoint_selection() -> None:
    x_dummy = torch.zeros((4, 16), dtype=torch.float32)
    with pytest.raises(ValueError, match="val_t_grid_size"):
        build_fixed_val_grid(x_dummy, n_t_steps=0, seed=42)

    # Stratified midpoints, deterministic across calls, and isolated from global torch RNG.
    torch.manual_seed(1234)
    before_state = torch.get_rng_state()
    x0_a, t_a = build_fixed_val_grid(x_dummy, n_t_steps=4, seed=99)
    after_state = torch.get_rng_state()
    assert torch.equal(before_state, after_state)
    assert t_a == (0.125, 0.375, 0.625, 0.875)
    assert x0_a.shape == (4, 4, 16)

    x0_b, t_b = build_fixed_val_grid(x_dummy, n_t_steps=4, seed=99)
    assert t_b == t_a
    torch.testing.assert_close(x0_a, x0_b)

    # Verify all 3 trainers report valid best_epoch & val_grid and restore exact best checkpoint.
    base_rec = _sample_multipage_record("val_grid_doc")
    base_p0 = extract_macro_blueprint(base_rec, label_source="gold_real")
    base_conts = extract_document_continuation_blueprints(
        base_rec, base_p0, label_source="gold_real"
    )
    rng = random.Random(303)
    p0_bps = []
    cont_bps = []
    for i in range(10):
        v0 = np.clip(base_p0.to_dit_flow_vector() + rng.uniform(-0.015, 0.015), 0.01, 0.99)
        p0_bps.append(
            type(base_p0).from_dit_flow_vector(
                v0,
                blueprint_id=f"vg_p0_{i}",
                source_document_id=f"vg_doc_{i}",
                condition=base_p0.condition,
                label_source="gold_real",
            )
        )
        for c in base_conts:
            vc = np.clip(c.to_dit_flow_vector() + rng.uniform(-0.015, 0.015), 0.01, 0.99)
            cont_bps.append(
                ContinuationPageBlueprint.from_dit_flow_vector(
                    vc,
                    blueprint_id=f"vg_c_{i}_p{c.page_index}",
                    source_document_id=f"vg_doc_{i}",
                    condition=c.condition,
                    label_source="gold_real",
                )
            )

    _, mlp_rep = train_macro_layout_flow(
        p0_bps,
        config=MacroLayoutFlowConfig(
            hidden_dim=64, n_blocks=2, epochs=6, batch_size=6, val_t_grid_size=4, seed=31
        ),
        device="cpu",
    )
    assert 5 <= mlp_rep["best_epoch"] <= 6
    assert mlp_rep["val_grid"]["n_t_steps"] == 4
    assert mlp_rep["best_val_vel_mse"] <= mlp_rep["final_val_vel_mse"] + 1e-5

    dit_model, dit_rep = train_macro_dit_flow(
        p0_bps,
        config=MacroLayoutDiTConfig(
            d_model=48, n_heads=4, n_layers=2, epochs=6, batch_size=6, val_t_grid_size=4, seed=37
        ),
        device="cpu",
    )
    assert 5 <= dit_rep["best_epoch"] <= 6
    assert dit_rep["val_grid"]["n_t_steps"] == 4
    assert dit_rep["val_grid"]["seed"] == 37 + 9973
    assert dit_rep["best_val_vel_mse"] <= dit_rep["final_val_vel_mse"] + 1e-5

    # Re-evaluating the returned best model on the exact fixed validation grid must match reported!
    x_np = np.stack([bp.to_dit_flow_vector() for bp in p0_bps], axis=0)
    c_np = np.stack([bp.condition.to_vector() for bp in p0_bps], axis=0)
    n_val = max(2, round(0.10 * len(p0_bps)))
    val_idx = np.random.default_rng(37).permutation(len(p0_bps))[:n_val]
    x_va = torch.from_numpy(x_np[val_idx])
    c_va = torch.from_numpy(c_np[val_idx])
    w_va = torch.ones((len(val_idx),), dtype=torch.float32)
    x0_g, t_g = build_fixed_val_grid(x_va, n_t_steps=4, seed=37 + 9973)
    global_w = _build_dit_global_weights(torch.device("cpu"))
    with torch.inference_mode():
        mses = [
            compute_dit_flow_loss(
                dit_model,
                x_va,
                c_va,
                w_va,
                global_w,
                cond_drop_prob=0.0,
                use_minibatch_ot=False,
                overlap_weight=3.5,
                hierarchy_weight=1.5,
                col_order_weight=2.5,
                training=False,
                fixed_x0=x0_g[k],
                fixed_t=torch.full((x_va.shape[0],), tv, dtype=x_va.dtype),
            )[1]["vel_mse"]
            for k, tv in enumerate(t_g)
        ]
    assert abs(float(np.mean(mses)) - dit_rep["best_val_vel_mse"]) < 2e-5

    _, cont_rep = train_continuation_dit_flow(
        cont_bps,
        config=ContinuationDiTConfig(
            d_model=48, n_heads=4, n_layers=2, epochs=6, batch_size=8, val_t_grid_size=4, seed=41
        ),
        device="cpu",
    )
    assert 5 <= cont_rep["best_epoch"] <= 6
    assert cont_rep["val_grid"]["n_t_steps"] == 4
    assert cont_rep["best_val_vel_mse"] <= cont_rep["final_val_vel_mse"] + 1e-5

    v4_args = build_v4_parser().parse_args(["--val-t-grid-size", "12"])
    assert v4_args.val_t_grid_size == 12
