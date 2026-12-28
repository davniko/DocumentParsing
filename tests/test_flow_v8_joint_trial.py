import torch

from scripts.flow_v8_joint_trial import DualModeTransformer, parent_counts


def test_matched_initialization_and_sharing():
    torch.manual_seed(5)
    net = DualModeTransformer(shared=True)
    torch.manual_seed(5)
    baseline = DualModeTransformer(shared=False)
    for k, v in net.state_dict().items():
        torch.testing.assert_close(v, baseline.state_dict()[k], atol=0, rtol=0)
    assert not set(baseline.topology.parameters()) & set(baseline.flow.parameters())
    shared = set(net.topology.parameters()) & set(net.flow.parameters())
    assert len(shared) == 4 * 4 * 2
    s = sum(p.square().sum() for p in shared)
    t = sum(p.square().sum() for p in net.flow.parameters())
    a, b, c = net.coupling(s, t)
    assert a == b and abs(c - 1) < 1e-4
    (s + t).backward()
    for p in shared:
        torch.testing.assert_close(p.grad, 4 * p)


def test_equal_length_hides_parent_choice():
    assert parent_counts(
        {
            "node_parent": torch.tensor([[-1, 0, 0], [-1, 0, 1], [-1, 0, 0]]),
            "node_mask": torch.ones((3, 3), dtype=torch.bool),
        }
    ) == {
        "distinct_lengths": 1,
        "distinct_indices": 2,
        "pages_with_ambiguous_length": 3,
        "best_same_sample_length_only": 2,
        "min_nodes": 3,
        "max_nodes": 3,
    }


def test_geometry_noise_invariant_under_reorder_and_padding():
    from scripts.flow_v8_stage_c_placement import noise

    row = dict(seed=39)
    combo = noise([dict(seed=324), row], 102, 128, "cpu")
    alone = noise([row], 48, 128, "cpu")
    for k, t in alone.items():
        torch.testing.assert_close(t[0], combo[k][1, : t.shape[1]], rtol=0, atol=0)


@torch.inference_mode()
def test_incremental_agrees_with_shared_trunk_prefix():
    from scripts.flow_v8_count_sample import Incremental

    torch.manual_seed(48)
    lm = DualModeTransformer(shared=True).eval().topology
    ids = torch.randint(0, lm.cfg.vocab_size, (9, 30))
    cache = Incremental(lm, torch.full((9, 1), 30))
    preds = torch.stack([cache.advance(x) for x in ids.split(1, dim=1)], dim=1)
    torch.testing.assert_close(preds, lm(ids), atol=3e-6, rtol=1e-5)


def test_norm_matched_shared_gradient_with_closed_gate():
    import pytest

    from scripts.flow_v8_joint_trial import equal_angle

    a = torch.tensor([5.0, 6.0, 0.0])
    b = torch.tensor([-10.0, 80.0, -4.0])
    c = equal_angle(a, b)
    torch.testing.assert_close(c.norm(), (a + b).norm())
    torch.testing.assert_close(c.dot(a / a.norm()), c.dot(b / b.norm()))
    torch.testing.assert_close(equal_angle(a, 0 * b), a)
    torch.testing.assert_close(equal_angle(0 * a, b), b)
    torch.testing.assert_close(equal_angle(0 * a, 0 * b), 0 * a)
    with pytest.raises(ValueError, match="Opposite"):
        equal_angle(a, -a)


def test_balancing_preserves_heads_and_global_clip():
    from scripts.flow_v8_joint_trial import balanced_backward

    lm = torch.tensor(1.0, requires_grad=True)
    flow = torch.tensor(2.0, requires_grad=True)
    trunk = [torch.randn(2, 2, requires_grad=True), torch.randn(2, requires_grad=True)]
    left = torch.tensor([3.0, 0.0, 1.0, 0.0, 2.0, 0.0])
    right = torch.tensor([0.0, 6.0, 0.0, 3.0, 5.0, 4.0])
    a, b = trunk
    balanced_backward(
        3 * a[0, 0] + a[1, 0] + 2 * b[0] + lm**2,
        6 * a[0, 1] + 3 * a[1, 1] + 5 * b[0] + 4 * b[1] + flow**2,
        trunk,
    )
    torch.testing.assert_close(lm.grad, torch.tensor(2.0))
    torch.testing.assert_close(flow.grad, torch.tensor(4.0))
    norm = torch.nn.utils.clip_grad_norm_([*trunk, lm, flow], 1.0)
    torch.testing.assert_close(norm, (20 + (left + right).square().sum()).sqrt())
    torch.testing.assert_close(lm.grad / flow.grad, torch.tensor(0.5))


def test_unexpected_disconnection_fails():
    import pytest

    from scripts.flow_v8_joint_trial import balanced_backward

    a = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(2.0, requires_grad=True)
    with pytest.raises(ValueError, match="Topology did not use"):
        balanced_backward(a * 2, b * 2, [a, b])
    a.grad = None
    with pytest.raises(ValueError, match="Geometry did not use"):
        balanced_backward(a * 2 + b * 4, b * 2, [a, b])
