"""Regression tests for the independent Stage C curriculum comparisons."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from document_ocr.synthesis.flow_v8.flow_model import (
    SubtreeFlowDiTConfig,
    SubtreeGuillotineFlowDiT,
)
from document_ocr.synthesis.flow_v8.schema import GuillotineNode
from scripts.flow_v8_curriculum import (
    B_HASHES,
    BATCH,
    digest,
    draw_indices,
    geometry_loss,
    load_public,
    pack_geometry,
    read_split_pair,
)
from scripts.flow_v8_curriculum_eval import energy_l1, rectangle_iou


def tree():
    return GuillotineNode(
        "H",
        (0.25, 0.75),
        (
            GuillotineNode("leaf", leaf_idx=1, role="shipper"),
            GuillotineNode(
                "V",
                (0.5, 0.2, 0.3),
                (
                    GuillotineNode("leaf", leaf_idx=0, role="consignee"),
                    GuillotineNode("spacer"),
                    GuillotineNode("leaf", leaf_idx=2, role="cargo_canvas"),
                ),
            ),
        ),
    )


def test_anonymous_permutation():
    form = tree()

    def scramble(node):
        if node.kind == "leaf":
            return replace(
                node, role="a_different_role", region_id="private", leaf_idx=2 - node.leaf_idx
            )
        return replace(node, children=tuple(scramble(k) for k in node.children))

    one = pack_geometry([form], 1, "cpu")
    other = pack_geometry([scramble(form)], 1, "cpu")
    for k in one:
        assert torch.equal(one[k], other[k])
    assert not one["subtree_feats"][..., 3:9].any()
    assert one["node_mask"].sum() == 6
    assert not one["target"][0, 6:].any()
    assert one["target"][0, 0] == 0
    for key in (
        "node_role",
        "page_role_id",
        "form_style_id",
        "cargo_col_mask",
        "freight_col_mask",
        "cargo_col_ctrl_id",
        "freight_col_ctrl_id",
        "freight_ctrl_id",
    ):
        assert not one[key].any()
    target = one["target"][0]
    assert torch.allclose(target[1:3].softmax(0), torch.tensor([0.25, 0.75]))
    assert torch.allclose(target[3:6].softmax(0), torch.tensor([0.5, 0.2, 0.3]))


def test_velocity_loss_has_no_semantic_or_frame_supervision():
    net = SubtreeGuillotineFlowDiT(SubtreeFlowDiTConfig(d_model=32, n_heads=4, n_layers=1, d_ff=64))
    pack = pack_geometry([tree()], 1, "cpu")
    loss = geometry_loss(net, pack, torch.tensor([0]))
    assert torch.isfinite(loss)
    loss.backward()
    grads = [(name, p.grad) for name, p in net.named_parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(grad).all() for _, grad in grads)
    assert not any(
        "border" in name or "caption" in name or "count" in name or "kind_head" in name
        for name, _ in grads
    )


def test_invalid_tree_corpus():
    with pytest.raises(ValueError, match="Empty"):
        pack_geometry([], 0, "cpu")
    with pytest.raises(ValueError):
        pack_geometry([tree()], 2, "cpu")
    with pytest.raises(ValueError, match="indices"):
        pack_geometry([GuillotineNode("leaf", leaf_idx=2)], 1, "cpu")


def test_pinned_inputs(tmp_path):
    with pytest.raises(ValueError, match="frozen"):
        (tmp_path / "train_pages.jsonl").write_text("wrong")
        read_split_pair(tmp_path, B_HASHES)
    path = tmp_path / "trees.jsonl"
    path.write_text(json.dumps({"tree": tree().to_dict()}) + "\n")
    (tmp_path / "manifest.json").write_text(json.dumps({"n_trees": 1, "sha256": digest(path)}))
    data, signature = load_public(tmp_path, "cpu")
    assert signature == digest(path)
    assert data["node_mask"].sum() == 6
    path.write_text("\n")
    with pytest.raises(ValueError, match="digest"):
        load_public(tmp_path, "cpu")


def test_paired_sampling():
    probs = np.array([0.1, 0.2, 0.7])
    assert np.array_equal(draw_indices(5, 41, probs), draw_indices(8, 41, probs)[:5])
    indices = draw_indices(4, 41, probs, 2 * BATCH + 1).flatten()
    assert len(set(indices[: 2 * BATCH + 1])) == 2 * BATCH + 1
    assert len(set(indices[2 * BATCH + 1 :])) == 2 * BATCH - 1
    assert np.array_equal(indices, draw_indices(4, 41, probs, 2 * BATCH + 1).flatten())
    with pytest.raises(ValueError):
        draw_indices(1, 41, probs, 0)


def test_paired_scores():
    b = np.array([0.0, 0.0, 1.0, 1.0])
    shifted = b + 0.5
    assert rectangle_iou(b, b) == 1
    assert rectangle_iou(b, shifted) == pytest.approx(0.25 / 1.75)
    d = np.stack([b, b, shifted])
    np.testing.assert_allclose(energy_l1(d, b), np.zeros(4), atol=1e-8)
    np.testing.assert_allclose(energy_l1(d, shifted), np.full(4, 1 / 6))
    with pytest.raises(ValueError):
        energy_l1(d[:1], b)


def test_warmstart_preserves_random_stream_and_rejects_bad_state(monkeypatch):
    from types import SimpleNamespace

    from document_ocr.synthesis.flow_v8 import trainer

    cfg = SubtreeFlowDiTConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64)
    torch.manual_seed(8)
    weights = SubtreeGuillotineFlowDiT(cfg).state_dict()
    recorded = []

    def loss(model, _batch, **_kwargs):
        weight = next(model.parameters())
        recorded.append((weight.detach().clone(), torch.rand(1)))
        return weight.sum(), {"total": 1.0, "box_l1": 1.0}

    monkeypatch.setattr(trainer, "compute_flow_v8_losses", loss)
    monkeypatch.setattr(
        trainer,
        "evaluate_model_on_val_dataset",
        lambda *_a, **_kw: dict(
            all_leaf_iou=1.0,
            core3_iou=1.0,
            contact_f1_core=1.0,
            coord_l1=0.0,
            v2_border_acc=1.0,
            v2_kind_acc=1.0,
        ),
    )
    ds = trainer.FlowV8GpuDataset(
        {"node_kind": torch.zeros(1, 1)}, np.array([1.0]), [SimpleNamespace()], 1
    )

    def run(state):
        return trainer.train_subtree_flow_dit(
            ds, ds, cfg, max_steps=1, batch_size=1, eval_every=1, seed=8, initial_state=state
        )[0]

    direct = run(None)
    warm = run(weights)
    for k, v in warm.state_dict().items():
        torch.testing.assert_close(v, direct.state_dict()[k], rtol=0, atol=0)
    assert torch.equal(recorded[0][1], recorded[1][1])
    other = run({key: value + 1.0 for key, value in weights.items()})
    assert not torch.equal(next(other.parameters()), next(warm.parameters()))
    with pytest.raises(RuntimeError, match="Missing key"):
        run({})


def test_permutation_and_mixture_preserve_target_marginals():
    from scripts.flow_v8_curriculum import AUX_STEPS, blended_indices, permuted_geometry

    pool = pack_geometry([replace(tree(), ratios=(i, 6)) for i in range(1, 9)], 8, "cpu")
    altered = permuted_geometry(pool, 41)
    assert not torch.equal(pool["target"], altered["target"])
    assert torch.equal(pool["target"].sort(0).values, altered["target"].sort(0).values)
    for k in pool.keys() - {"target"}:
        assert torch.equal(pool[k], altered[k])
    assert torch.allclose(altered["target"][:, 1:3].sum(1), torch.zeros(8))
    probs = np.array([0.1, 0.2, 0.7])
    n = AUX_STEPS * BATCH + 1
    draws = np.concatenate([blended_indices(41, i, probs, n) for i in [0, 1]])
    assert np.array_equal(draws[draws < n], draw_indices(AUX_STEPS, 41 + 666, probs, n).ravel())
    assert np.array_equal(draws[draws >= n] - n, draw_indices(AUX_STEPS, 41 + 333, probs).ravel())


def test_bootstrap_whole_sources_and_phase_identity():
    from scripts.flow_v8_curriculum import AUX_STEPS, PUBLIC_DIGEST
    from scripts.flow_v8_curriculum_summary import check_run, group_weights

    w = group_weights(["a", "a", "b"])
    assert np.array_equal(w[:, 0], w[:, 1])
    assert np.allclose(w.sum(1), 1)
    assert set(w[:, 2]) == {0, 1 / 3, 1}
    assert np.array_equal(w, group_weights(["a", "a", "b"]))
    info = dict(
        arm="public-local",
        initialization=42,
        public=PUBLIC_DIGEST,
        data=B_HASHES,
        batch=BATCH,
        prefix=[dict(kind=k, step=AUX_STEPS) for k in ("public", "local")],
        end=dict(step=600, kind="supervised", seed=42),
    )
    check_run(info, "public-local", 42, "600")
    with pytest.raises(ValueError, match="Wrong supervised"):
        check_run(info, "public-local", 42, "400")
    with pytest.raises(ValueError, match="Inconsistent"):
        check_run({**info, "prefix": info["prefix"][::-1]}, "public-local", 42, "600")
    with pytest.raises(ValueError, match="Inconsistent"):
        check_run(info, "public-local", 42, "best")
