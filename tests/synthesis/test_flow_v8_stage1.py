"""Targeted unit tests for Stage 1: Reversible Grammar, TreeTopologyLM & Compositional 4-Band."""

from __future__ import annotations

import pytest
import torch

from document_ocr.synthesis.flow_v8.compiler import DEFAULT_OUTPUT_DIR, load_compiled_v8_split
from document_ocr.synthesis.flow_v8.compositional import Compositional4BandGenerator
from document_ocr.synthesis.flow_v8.grammar import (
    HEADER_LEN,
    TOKEN_TO_ID,
    CanonicalTreeSyntaxFSM,
    build_conditioning_prefix,
    canonical_tree_signature,
    decode_tokens_to_topology,
    encode_record_to_tokens,
    extract_subtree_motifs,
    validate_generated_topology,
    verify_syntax_reachability,
)
from document_ocr.synthesis.flow_v8.topo_lm import TreeTopologyLM, TreeTopologyLMConfig


def test_grammar_achieves_near_100pct_exact_reachability_on_real_corpus() -> None:
    """Gate 1 pre-training proof: >= 98% of canonicalized real covers roundtrip cleanly."""
    if not (DEFAULT_OUTPUT_DIR / "manifest.json").exists():
        pytest.skip("Compiled Stage-0 dataset not built yet")

    train_recs = load_compiled_v8_split(DEFAULT_OUTPUT_DIR, "train")
    val_recs = load_compiled_v8_split(DEFAULT_OUTPUT_DIR, "val")
    all_recs = [*train_recs, *val_recs]
    covers = [r for r in all_recs if r.staged_role == "F"]

    n_ok_all = 0
    n_ok_covers = 0
    for rec in all_recs:
        toks = encode_record_to_tokens(rec)
        ok, err = verify_syntax_reachability(toks)
        assert ok, f"Syntax FSM rejected real canonical tree {rec.page_key}: {err}"
        decoded = decode_tokens_to_topology(toks)
        # Lossless structural roundtrip check (ignoring ratios)
        assert canonical_tree_signature(decoded.tree) == canonical_tree_signature(rec.tree)
        assert len(decoded.leaf_roles) == len(rec.leaves)
        n_ok_all += 1
        if rec.staged_role == "F":
            n_ok_covers += 1

    assert n_ok_covers / len(covers) >= 0.98
    assert n_ok_all == len(all_recs)


def test_generation_fsm_enforces_vessel_exclusion_and_allows_freight_panel() -> None:
    """Policy FSM forbids mixed vessels and enforces FCOL=0 on no-grid, while allowing panels."""
    fsm = CanonicalTreeSyntaxFSM(
        page_role="cover_bl", has_freight_grid=False, enforce_generation_policy=True
    )

    for tid in build_conditioning_prefix("cover_bl", "full_ruled", False, "medium"):
        fsm.step_token(tid)
    # Step 5: cargo cols 2..7 (including 3-col!)
    assert TOKEN_TO_ID["CCOL:3"] in fsm.allowed_next_tokens()
    fsm.step_token(TOKEN_TO_ID["CCOL:3"])
    # Step 6: FCOL must be strictly 0 when has_freight_grid is False
    assert fsm.allowed_next_tokens() == [TOKEN_TO_ID["FCOL:0"]]
    fsm.step_token(TOKEN_TO_ID["FCOL:0"])
    # Open V root -> freight_charges payment panel MUST still be allowed!
    fsm.step_token(TOKEN_TO_ID["OPEN_V"])
    assert TOKEN_TO_ID["LEAF:freight_charges"] in fsm.allowed_next_tokens()
    # Add vessel_voyage -> vessel_only & voyage_only MUST now be blocked!
    fsm.step_token(TOKEN_TO_ID["LEAF:vessel_voyage"])
    nxt = fsm.allowed_next_tokens()
    assert TOKEN_TO_ID["LEAF:vessel_only"] not in nxt
    assert TOKEN_TO_ID["LEAF:voyage_only"] not in nxt
    assert TOKEN_TO_ID["LEAF:freight_charges"] in nxt


def test_tree_topology_lm_forward_and_masked_loss_no_nan_in_eval() -> None:
    """TreeTopologyLM forward/loss stays finite in train and eval+no_grad (PyTorch 2.13)."""
    cfg = TreeTopologyLMConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, max_seq_len=32)
    model = TreeTopologyLM(cfg)
    seq = torch.randint(0, cfg.vocab_size, (4, 24))
    seq[:, 0] = 1
    loss = model.compute_masked_loss(seq, count_constraints=torch.full((4, 2), -1))
    assert torch.isfinite(loss)
    loss.backward()

    model.eval()
    with torch.no_grad():
        logits = model(seq[:, : HEADER_LEN + 4])
        assert torch.isfinite(logits).all()


def test_compositional_4band_enforces_post_footer_vessel_and_singleton_hygiene() -> None:
    """Mode B compositional generator has clean banks, >=1 bl_number, 0 vessel/singleton bugs."""
    if not (DEFAULT_OUTPUT_DIR / "manifest.json").exists():
        pytest.skip("Compiled Stage-0 dataset not built yet")

    train_recs = load_compiled_v8_split(DEFAULT_OUTPUT_DIR, "train")
    gen = Compositional4BandGenerator(train_recs)
    assert gen.theoretical_combinations > 1_000_000
    # V8.3 hygiene: route_bank must NEVER smuggle notify/legal_prose/bl_number/freight_payable
    for entry in gen.route_bank:
        assert not (set(entry.roles) & {"notify", "legal_prose", "bl_number", "freight_payable"})

    for seed in range(20):
        has_fr = (seed % 2) == 0
        topo = gen.sample(form_style="full_ruled", has_freight_grid=has_fr, seed=seed)
        ok, errs = validate_generated_topology(
            topo, expected_page_role="cover_bl", expected_has_freight_grid=has_fr
        )
        assert ok, f"Compositional sample seed={seed} failed: {errs}"
        assert "bl_number" in topo.leaf_roles
        motifs = extract_subtree_motifs(topo.tree, min_leaves=5)
        assert isinstance(motifs, list)


def test_v8_2_grammar_caps_brand_logo_and_carrier_header_to_one() -> None:
    """Flow V8.2: policy FSM allows at most 1 brand_logo and 1 carrier_header_info per cover."""
    fsm = CanonicalTreeSyntaxFSM(
        page_role="cover_bl", has_freight_grid=False, enforce_generation_policy=True
    )
    for tid in build_conditioning_prefix("cover_bl", "full_ruled", False, "medium"):
        fsm.step_token(tid)
    fsm.step_token(TOKEN_TO_ID["CCOL:5"])
    fsm.step_token(TOKEN_TO_ID["FCOL:0"])
    fsm.step_token(TOKEN_TO_ID["OPEN_V"])
    assert TOKEN_TO_ID["LEAF:brand_logo"] in fsm.allowed_next_tokens()
    fsm.step_token(TOKEN_TO_ID["LEAF:brand_logo"])
    assert TOKEN_TO_ID["LEAF:brand_logo"] not in fsm.allowed_next_tokens()
    assert TOKEN_TO_ID["LEAF:carrier_header_info"] in fsm.allowed_next_tokens()
    fsm.step_token(TOKEN_TO_ID["LEAF:carrier_header_info"])
    assert TOKEN_TO_ID["LEAF:carrier_header_info"] not in fsm.allowed_next_tokens()
