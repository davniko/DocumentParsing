"""Regression guards for the CPU freight ownership controls."""

import pytest
import torch

from document_ocr.synthesis.flow_v8 import grammar as g
from document_ocr.synthesis.flow_v8.packets import _REQUIRED_COMPARTMENTS
from document_ocr.synthesis.flow_v8.topo_lm import TreeTopologyLMConfig
from scripts.flow_v8_count_sample import generate
from scripts.flow_v8_count_trial import BudgetLM
from scripts.flow_v8_freight_owner import describe, dimensions, partition, placement, summarize
from scripts.flow_v8_freight_redraw import challenge


def seq(role="freight_charges", grid=True):
    return [
        *g.build_conditioning_prefix("cover_bl", "full_ruled", grid, "sparse"),
        g.CCOL_TOKEN_IDS[4],
        g.FCOL_TOKEN_IDS[3 if grid else 0],
        g.OPEN_V_ID,
        *(
            g.TOKEN_TO_ID[f"LEAF:{name}"]
            for name in _REQUIRED_COMPARTMENTS
            if name != "cargo_canvas"
        ),
        g.TOKEN_TO_ID["LEAF:cargo_canvas"],
        g.OPEN_H_ID,
        g.TOKEN_TO_ID[f"LEAF:{role}"],
        g.SPACER_ID,
        g.TOKEN_TO_ID["LEAF:signature"],
        g.CLOSE_ID,
        g.CLOSE_ID,
        g.EOS_ID,
    ]


def test_exact_owner_footer_and_nongrid_semantics():
    good = describe(seq())
    assert good["valid"] and good["below"] and good["left"] and good["footer"]
    bad = describe(seq("freight_payable"))
    assert not bad["owner"] and bad["payable"] and not bad["valid"]
    nongrid = describe(seq("freight_totals", grid=False))
    assert nongrid["valid"] and not nongrid["owner"]
    counts = summarize([good, bad, nongrid])
    assert counts["only_missing"] == 1 and counts["joint"] == 2
    assert counts["unique_shape"] == 1


def test_source_and_placement_alignment():
    source = dict(describe(seq()), grid=True, style="full_ruled")
    row = dict(tokens=seq(), k=source["fields"], style="full_ruled", support=1, errors=[])
    parts = partition([row], [source])
    assert parts["supported"]["n"] == 1 and parts["missing"]["n"] == 0
    with pytest.raises(ValueError, match="validity"):
        partition([dict(row, errors=["unexpected"])], [source])
    box = ["freight_charges", [0.1, 0.7, 0.5, 0.9]]
    first = dict(
        row,
        attempt=1,
        hard=[],
        soft=["weak"],
        match=True,
        boxes=[box],
        clerk=dict(conserved=True, contradictions=0),
    )
    second = dict(first, attempt=2, soft=[], match=False)
    assert placement([[first, second]])["final"]["n"] == 0
    result = placement([[first, dict(second, hard=["failure"])]])
    assert result["geometry"]["2-4"]["median_xywh"] == [0.1, 0.7, 0.4, 0.2]
    assert dimensions([dict(single=False)]) == {}


def test_paired_second_attempt_keeps_k_and_changes_seed():
    first = dict(
        tokens=seq("freight_totals"),
        id="one",
        panel="replay",
        attempt=1,
        seed=42,
        k=19,
        errors=["missing_freight_charges_owner_when_grid_true"],
    )
    second = dict(first, attempt=2, k=22, seed=89)
    prompt, prefix, alter = next(challenge([first, second]))
    assert prompt["k"] == 19 and prompt["seed"] == 89 and alter["k"] == 22
    assert prefix[-1] == g.TOKEN_TO_ID["LEAF:cargo_canvas"]
    r = dict(first, tokens=[i for i in first["tokens"] if i != prefix[-1]])
    assert next(challenge([r, second]))[1] is None


@pytest.fixture
def net():
    torch.manual_seed(7)
    return BudgetLM(
        TreeTopologyLMConfig(d_model=16, d_ff=32, n_heads=2, n_layers=2), stack_depth=True
    ).eval()


def rows():
    return [dict(k=20, style="full_ruled", density="sparse", grid=True, seed=i) for i in [3, 9]]


def test_legal_conditioning_preserves_preceding_tokens_and_matching_stream(net):
    originals = [r["tokens"] for r in generate(net, rows())]
    updated = [r["tokens"] for r in generate(net, rows(), freight_cols=3)]
    for a, b in zip(originals, updated, strict=True):
        assert a[:6] == b[:6] and b[6] == g.FCOL_TOKEN_IDS[3]
    partial = [originals[0][:7], originals[1][:-1]]
    assert [r["tokens"] for r in generate(net, rows(), continuations=partial)] == originals
    with pytest.raises(ValueError, match="contradicts"):
        list(generate(net, rows(), freight_cols=0))
    with pytest.raises(ValueError, match="Unknown"):
        list(generate(net, rows(), freight_cols=8))
    with pytest.raises(ValueError, match="unfinished"):
        list(generate(net, rows(), continuations=originals))
    with pytest.raises(ValueError, match="Ineligible"):
        list(generate(net, rows(), continuations=[seq()[:7]] * 2, freight_cols=4))
