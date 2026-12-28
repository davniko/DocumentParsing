"""Contract checks for the experimental count-aware causal decoder."""

import numpy as np
import pytest
import torch

from document_ocr.synthesis.flow_v8 import grammar as g
from document_ocr.synthesis.flow_v8.topo_lm import (
    TopologyTensors,
    TreeTopologyLM,
    TreeTopologyLMConfig,
    _validation_nll,
)
from scripts.flow_v8_count_sample import Incremental, nucleus
from scripts.flow_v8_count_trial import BudgetLM, evaluate, is_field, logits


def ids():
    header = g.build_conditioning_prefix("cover_bl", "full_ruled", False, "sparse")
    return torch.tensor(
        [
            [
                *header,
                g.CCOL_TOKEN_IDS[2],
                g.FCOL_TOKEN_IDS[0],
                g.OPEN_V_ID,
                g.LEAF_UNK_ID,
                g.LEAF_KNOWN_IDS[1],
                g.CLOSE_ID,
                g.EOS_ID,
            ],
            [
                *header,
                g.CCOL_TOKEN_IDS[4],
                g.FCOL_TOKEN_IDS[0],
                g.OPEN_H_ID,
                g.SPACER_ID,
                g.LEAF_KNOWN_IDS[0],
                g.CLOSE_ID,
                g.EOS_ID,
            ],
        ]
    )


def model(cls):
    torch.manual_seed(7)
    return cls(TreeTopologyLMConfig(d_model=16, d_ff=32, n_heads=2, n_layers=2)).eval()


def test_real_budget_ignores_spacers_counts_conflicted_leaves():
    seq = ids()
    assert torch.equal(is_field(seq), torch.isin(seq, torch.tensor(g.LEAF_ALL_IDS)))
    assert is_field(seq).sum(1).tolist() == [2, 1]
    net = model(BudgetLM)
    with pytest.raises(ValueError, match="explicit field count"):
        net(seq, torch.tensor([1, 1]))
    k = torch.tensor([[1], [2]])
    exhausted = net.budget(k, k)
    assert torch.equal(exhausted, net.budget(k, k + 1))
    assert not torch.equal(exhausted, net.budget(k, k - 1))


@pytest.mark.parametrize("cls", [TreeTopologyLM, BudgetLM])
@torch.no_grad()
def test_incremental_logits_match_full_prefix_including_singleton(cls):
    seq = ids()
    net = model(cls)
    expected = logits(net, seq)
    decoder = Incremental(net, is_field(seq).sum(1, keepdim=True))
    incremental = torch.cat([decoder.advance(t)[:, None] for t in seq[:, :-1].split(1, 1)], dim=1)
    torch.testing.assert_close(incremental, expected, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="eval mode"):
        Incremental(net.train(), torch.tensor([[2]]))


def test_validation_reductions_and_matching_base():
    seq = ids()
    direct = model(TreeTopologyLM)
    count = model(BudgetLM)
    for k, v in direct.state_dict().items():
        assert torch.equal(v, count.state_dict()[k])
    data = TopologyTensors(seq, torch.tensor([[0, -1], [3, 0]]), np.ones(2) / 2)
    result = evaluate(direct, data, np.array([True, False]))
    baseline = _validation_nll(direct, seq, data.count_constraints, batch_size=2)
    assert result.event_nll == pytest.approx(baseline)
    assert result.page_nll != pytest.approx(result.event_nll)


def test_nucleus_excludes_forbidden_and_tail():
    scores = np.array([[0, 15, 2, -30], [15, 0, -15, 2]], dtype=np.float32)
    allowed = np.array([[True, False, True, True], [False, False, True, True]])
    assert nucleus(scores, allowed, np.array([0.5, 0.999])).tolist() == [2, 3]
    assert nucleus(scores, allowed, np.array([0.99, 0.1])).tolist() == [0, 3]
    scores[0, 2] = np.nan
    with pytest.raises(ValueError, match="Invalid next-token"):
        nucleus(scores, allowed, np.array([0.3, 0.5]))


def test_root_witness_needs_enough_slots_and_tokens():
    from scripts.flow_v8_count_sample import can_extend_root, lower_edge

    seq = ids()[1, :-2].tolist()
    f = g.CanonicalTreeSyntaxFSM(enforce_generation_policy=True)
    for t in seq:
        f.step_token(t)
    choices = f.allowed_next_tokens()
    assert g.CLOSE_ID in choices
    # One existing field. To reach the dense interval needs a nested group.
    f.max_seq_len = f.step + (lower_edge("dense") - 1) + 2 + 2
    assert can_extend_root(f, choices, "dense")
    assert not can_extend_root(f, choices, "sparse")
    f.max_seq_len -= 1
    assert not can_extend_root(f, choices, "dense")
    f.max_seq_len += 1
    f.max_depth = 1
    assert not can_extend_root(f, choices, "dense")
    f.max_depth = 8
    f.max_branch = 2
    assert not can_extend_root(f, choices, "dense")
    with pytest.raises(ValueError, match="lower edge"):
        lower_edge("other")


@torch.no_grad()
def test_stack_depth_features_causal_and_cached():
    from scripts.flow_v8_count_trial import depth_delta, make_model

    seq = ids()
    assert depth_delta(seq).cumsum(1)[0].tolist() == [0] * 7 + [1, 1, 1, 0, 0]
    cfg = TreeTopologyLMConfig(d_model=16, d_ff=32, n_heads=2, n_layers=2)
    net = make_model(cfg, "depth").eval()
    decoder = Incremental(net, is_field(seq).sum(1, keepdim=True))
    incremental = torch.cat([decoder.advance(t)[:, None] for t in seq[:, :-1].split(1, 1)], dim=1)
    torch.testing.assert_close(incremental, logits(net, seq), rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="Unknown topology"):
        make_model(cfg, "other")


def test_packet_prose_cap_is_exactly_existing_policy():
    from dataclasses import replace

    from document_ocr.synthesis.flow_v8.packets import _cover_compartment_errors
    from scripts.flow_v8_count_sample import cap_legal_text

    legal = g.TOKEN_TO_ID["LEAF:legal_prose"]
    base = g.decode_tokens_to_topology(ids()[0].tolist())
    for count in range(g.GENERATION_ROLE_CAPS["legal_prose"]):
        f = g.CanonicalTreeSyntaxFSM(enforce_generation_policy=True)
        f.role_counts["legal_prose"] = count
        choices = [g.CLOSE_ID, legal]
        cap_legal_text(f, choices)
        topo = replace(base, leaf_roles=("legal_prose",) * (count + 1))
        assert (legal not in choices) == (
            "too_many_legal_prose" in _cover_compartment_errors(topo, False)
        )
        assert g.CLOSE_ID in choices
    f.page_role = "legal_terms"
    with pytest.raises(ValueError, match="cover-specific"):
        cap_legal_text(f, choices)


def test_metrics_preserve_attempt_denominator_and_unknown_links():
    from types import SimpleNamespace

    from scripts.flow_v8_count_metrics import sibling_links, summarize

    seq = ids()[0].tolist()
    t = g.decode_tokens_to_topology(seq)
    assert not list(sibling_links(t.tree))
    ref = SimpleNamespace(
        oracle={"p": t},
        bodies=set(),
        links=set(),
        motifs=set(),
        named={role: 1 for role in t.leaf_roles},
    )
    row = dict(
        panel="oracle",
        id="p",
        density="sparse",
        grid=False,
        style="full_ruled",
        k=2,
        support=0,
        attempt=1,
        tokens=seq[:-1],
        errors=["parse_error:test"],
    )
    valid = dict(row, attempt=2, tokens=seq, errors=[])
    metrics = summarize(ref, [row, valid])["oracle"]
    assert metrics["first"]["real_roles"] == 1
    assert metrics["first"]["valid"] == 0
    assert metrics["first_valid"]["joint"] == 1
    assert metrics["all"]["n"] == 2
    with pytest.raises(ValueError, match="Both attempts"):
        summarize(ref, [row])
    with pytest.raises(ValueError, match="Duplicate draw"):
        summarize(ref, [row, row])


def test_support_is_disjoint_and_extensions_are_observed():
    from scripts.flow_v8_count_metrics import Reference, extensions

    ref = Reference([], [])
    ref.trained_counts = {17, 18, 19}
    ref.front_counts = {18, 19}
    ref.conditions = {("full_ruled", False, 18)}
    row = dict(
        id="p",
        seed=3,
        style="full_ruled",
        grid=False,
        panel="replay",
        density="medium",
        attempt=1,
        errors=[],
        k=18,
        tokens=ids()[0].tolist(),
    )
    assert [ref.support(dict(row, k=k)) for k in (18, 19, 17, 42)] == [
        "joint",
        "front",
        "secondary",
        "unobserved",
    ]
    patched = dict(
        row,
        tokens=[*row["tokens"][:-2], g.TOKEN_TO_ID["LEAF:other_static_box"], g.CLOSE_ID, g.EOS_ID],
    )
    assert extensions([row], [patched])["ancillary_only"] == 1
    assert extensions([row], [dict(patched, errors=["no"])])["extra_roles"] == {}
    with pytest.raises(ValueError, match="Unpaired"):
        extensions([row], [dict(patched, seed=4)])


def test_partial_checkpoint_is_never_overwritten(monkeypatch, tmp_path):
    import sys

    from scripts.flow_v8_count_trial import main

    path = tmp_path / "count-42-1200.pt"
    path.write_text("interrupted")
    monkeypatch.setattr(sys, "argv", ["trial", "--dataset", "missing", "--out", str(tmp_path)])
    with pytest.raises(FileExistsError):
        main()
    assert path.read_text() == "interrupted"


def test_pending_owner_semantics_only_use_emitted_names():
    from document_ocr.synthesis.flow_v8.packets import _REQUIRED_COMPARTMENTS
    from scripts.flow_v8_count_trial import CoverOwners

    owner = CoverOwners(8)
    assert set(_REQUIRED_COMPARTMENTS) >= g.CORE_COVER_ROLES
    for page in g.PAGE_ROLES:
        for grid in (True, False, None):
            seq = g.build_conditioning_prefix(page, None, grid, "medium")
            seq += [g.CCOL_UNK_ID, g.FCOL_UNK_ID, g.OPEN_H_ID, g.SPACER_ID, g.LEAF_UNK_ID]
            seq += [g.TOKEN_TO_ID["LEAF:bl_number"], g.TOKEN_TO_ID["LEAF:bl_number"]]
            seq += [g.TOKEN_TO_ID[f"LEAF:{s}"] for s in owner.roles]
            pending = owner.pending(owner.events[seq].cumsum(0))
            expected = set()
            for tk, flags in zip(seq, pending, strict=True):
                if tk == g.TOKEN_TO_ID["PR:cover_bl"]:
                    expected.update(_REQUIRED_COMPARTMENTS)
                if tk == g.TOKEN_TO_ID["FRGRID:1"] and page == "cover_bl":
                    expected.add("freight_charges")
                expected.discard(g.ID_TO_LEAF_ROLE.get(tk))
                assert {r for r, f in zip(owner.roles, flags, strict=True) if f} == expected
            assert not expected


def test_pending_owner_intervention_starts_neutral_and_remains_causal():
    from scripts.flow_v8_count_trial import make_model

    cfg = TreeTopologyLMConfig(d_model=16, d_ff=32, n_heads=2, n_layers=2)
    torch.manual_seed(7)
    depth = make_model(cfg, "depth").eval()
    torch.manual_seed(7)
    net = make_model(cfg, "owners").eval()
    seq = ids()
    seq[1, 3] = g.TOKEN_TO_ID["FRGRID:1"]
    seq[1, 6] = g.TOKEN_TO_ID["FCOL:3"]
    seq[1, -3] = g.TOKEN_TO_ID["LEAF:freight_charges"]
    output = logits(net, seq)
    assert torch.equal(output, logits(depth, seq))
    output.square().sum().backward()
    assert net.owners.projection.weight.grad.abs().sum() > 0
    with torch.no_grad():
        net.owners.projection.weight.normal_(0, 0.02)
        expected = logits(net, seq)
        assert not torch.equal(expected, output)
        decoder = Incremental(net, is_field(seq).sum(1, keepdim=True))
        actual = torch.stack([decoder.advance(t) for t in seq[:, :-1].split(1, 1)], dim=1)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        alternate = seq.clone()
        alternate[1, -3] = g.TOKEN_TO_ID["LEAF:notify"]
        assert torch.equal(expected[:, :-2], logits(net, alternate)[:, :-2])
