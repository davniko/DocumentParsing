"""Generate paired one- and two-draw panels with the existing V8 syntax and packet policy."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from document_ocr.synthesis.flow_v8 import grammar as g
from document_ocr.synthesis.flow_v8.compiler import load_compiled_v8_split
from document_ocr.synthesis.flow_v8.packets import _cover_compartment_errors
from document_ocr.synthesis.flow_v8.topo_lm import (
    TreeTopologyLMConfig,
    load_tree_topology_lm,
)
from scripts.flow_v8_count_trial import BudgetLM, depth_delta, is_field, make_model


def requests(train, val, traces):
    """No tree or cargo counts are provided by the held-out pages."""
    by_density = {d: Counter() for d in g.DENSITY_BUCKETS}
    support = Counter()
    for rec in train:
        if rec.staged_role != "F":
            continue
        prompt = g.resolve_record_conditions(rec)
        k = len(rec.leaves)
        density = g.density_bucket_for_leaf_count(k, "cover_bl")
        by_density[density][k] += rec.cluster_sampling_weight
        support[(prompt.form_style, prompt.has_freight_grid, density)] += 1
    panel = []
    for path in traces:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["topology_mode"] == "mode_a_lm":
                panel.append(
                    (
                        "replay",
                        row["packet_id"],
                        row["requested_form_style"],
                        row["requested_freight_grid"],
                        row["requested_density"],
                        None,
                    )
                )
    # A balanced challenge. Include rare borderless prompts, report support separately.
    for i in range(144):
        panel.append(
            (
                "stress",
                f"stress-{i}",
                g.FORM_STYLES[i // 2 % len(g.FORM_STYLES)],
                bool(i % 2),
                g.DENSITY_BUCKETS[i // (2 * len(g.FORM_STYLES)) % len(g.DENSITY_BUCKETS)],
                None,
            )
        )
    for rec in val:
        if rec.staged_role != "F":
            continue
        obs = g.resolve_record_conditions(rec)
        k = len(rec.leaves)
        density = g.density_bucket_for_leaf_count(k, "cover_bl")
        panel.append(("oracle", rec.page_key, obs.form_style, obs.has_freight_grid, density, k))
    if len(set((a, b) for a, b, *_ in panel)) != len(panel):
        raise ValueError("Duplicate request")
    rng = np.random.default_rng(713919)
    out = []
    for name, key, style, grid, density, known in panel:
        ks, weights = zip(*sorted(by_density[density].items()), strict=True)
        for attempt in (1, 2):
            k = (
                known
                if known is not None
                else int(rng.choice(ks, p=np.array(weights) / sum(weights)))
            )
            out.append(
                dict(
                    panel=name,
                    id=key,
                    style=style,
                    grid=grid,
                    density=density,
                    k=k,
                    support=support[(style, grid, density)],
                    attempt=attempt,
                    seed=int(rng.integers(2**32)),
                )
            )
    return out


class Incremental:
    """One exact causal step per position, using the layer's trained attention weights."""

    def __init__(self, model, totals):
        if model.training:
            raise ValueError("Incremental decoding requires eval mode")
        self.model = model
        self.total = totals
        self.used = torch.zeros_like(totals)
        self.depth = torch.zeros_like(totals)
        self.owners_seen = None
        if isinstance(model, BudgetLM) and model.owners is not None:
            self.owners_seen = model.owners.events.new_zeros(
                (*totals.shape, model.owners.events.shape[-1])
            )
        cfg = model.cfg
        self.step = 0
        self.cache = next(model.parameters()).new_empty(
            (cfg.n_layers, 2, len(totals), cfg.n_heads, cfg.max_seq_len, cfg.d_model // cfg.n_heads)
        )

    def advance(self, tokens):
        m = self.model
        i = self.step
        self.step += 1
        x = m.tok_emb(tokens) + m.pos_emb.weight[i]
        if isinstance(m, BudgetLM):
            self.used += is_field(tokens)
            x = x + m.budget(self.total, self.used)
            if m.depth is not None:
                self.depth += depth_delta(tokens)
                x = x + m.depth(self.depth)
            if m.owners is not None:
                self.owners_seen += m.owners.events[tokens]
                x = x + m.owners(self.owners_seen)
        for layer, bank in zip(m.blocks, self.cache, strict=True):
            z = layer.norm1(x)
            q, k, v = layer.qkv(z).view(len(x), 1, 3, layer.n_heads, layer.head_dim).unbind(2)
            bank[0, :, :, i] = k[:, 0]
            bank[1, :, :, i] = v[:, 0]
            attn = F.scaled_dot_product_attention(
                q.transpose(1, 2), bank[0, :, :, : i + 1], bank[1, :, :, : i + 1]
            )
            x = x + layer.proj(attn.reshape(len(x), 1, -1))
            x = x + layer.ffn(layer.norm2(x))
        return m.lm_head(m.final_norm(x))[:, 0]


def nucleus(logits, allowed, uniform):
    """Identical temperature and nucleus rule to packets, shared uniform per position."""
    masked = np.where(allowed, logits / 0.92, -np.inf)
    order = np.argsort(-masked, axis=1, kind="stable")
    sorted_logits = np.take_along_axis(masked, order, axis=1).astype(np.float64)
    p = np.exp(sorted_logits - sorted_logits[:, 0:1])
    p /= p.sum(1, keepdims=True)
    p[p.cumsum(1) - p > 0.95] = 0
    cdf = p.cumsum(1)
    if not np.isfinite(cdf).all():
        raise ValueError("Invalid next-token distribution")
    chosen = (cdf <= uniform[:, None] * cdf[:, -1:]).sum(1)
    return order[np.arange(len(order)), chosen]


@lru_cache
def lower_edge(density: str) -> int:
    """Derive the requested interval from the same bucket definition as the packet path."""
    for k in range(1, g.MAX_SEQ_LEN):
        if g.density_bucket_for_leaf_count(k, "cover_bl") == density:
            return k
    raise ValueError(f"No reachable lower edge for {density}")


def can_extend_root(fsm, allowed, density):
    """Is there a concrete syntax-valid path to the lower edge instead of closing now?

    With s spare root slots and branch limit b, q new nested groups allow at most
    s + q*(b-1) new fields. A chain witnessing that bound costs two extra tokens per
    group plus the root close and EOS. Count only distinct non-vessel choices to
    prove the path without assuming repetition or compatibility of vessel variants.
    No witness is used as output. Ownership and all packet gates remain independent.
    """
    if len(fsm.stack) != 1 or g.CLOSE_ID not in allowed:
        return False
    missing = lower_edge(density) - sum(fsm.role_counts.values())
    slots = fsm.max_branch - fsm.stack[0].n_children
    if missing <= 0 or slots <= 0:
        return False
    extra = max(0, missing - slots)
    opens = (extra + fsm.max_branch - 2) // (fsm.max_branch - 1)
    if opens >= fsm.max_depth or fsm.max_seq_len - fsm.step < missing + 2 * opens + 2:
        return False
    safe = sum(
        tid in g.ID_TO_LEAF_ROLE
        and g.ID_TO_LEAF_ROLE[tid] not in ("vessel_voyage", "vessel_only", "voyage_only")
        for tid in allowed
    )
    return safe >= missing


def cap_legal_text(fsm, choices):
    """Cover packet acceptance rejects over three legal paragraphs even on valid trees."""
    legal = g.TOKEN_TO_ID["LEAF:legal_prose"]
    if fsm.page_role != "cover_bl":
        raise ValueError("This ablation tests the cover-specific packet policy")
    if fsm.role_counts["legal_prose"] >= 3 and legal in choices:
        choices.remove(legal)
        if not choices:
            raise ValueError("Packet prose limit exhausted the grammar")


@torch.inference_mode()
def generate(
    model,
    rows,
    *,
    root_mask=False,
    legal_mask=False,
    freight_cols: int | None = None,
    continuations: list[list[int]] | None = None,
):
    """Optionally condition on a known column count or replay legal unfinished prefixes."""
    column = None
    if freight_cols is not None:
        if type(freight_cols) is not int or f"FCOL:{freight_cols}" not in g.TOKEN_TO_ID:
            raise ValueError(f"Unknown freight column count {freight_cols!r}")
        column = g.TOKEN_TO_ID[f"FCOL:{freight_cols}"]
    device = next(model.parameters()).device
    cache = Incremental(model, torch.tensor([[r["k"]] for r in rows], device=device))
    rng = np.array([np.random.default_rng(r["seed"]).random(model.cfg.max_seq_len) for r in rows])
    seqs = [
        g.build_conditioning_prefix("cover_bl", r["style"], r["grid"], r["density"]) for r in rows
    ]
    if continuations is not None:
        for prefix, saved in zip(seqs, continuations, strict=True):
            if saved[: g.PREFIX_LEN] != prefix or g.EOS_ID in saved or g.PAD_ID in saved:
                raise ValueError("An unfinished prefix matching the original prompt is required")
            if len(saved) >= model.cfg.max_seq_len:
                raise ValueError("No room left for continuation")
    fsms = [
        g.CanonicalTreeSyntaxFSM(
            page_role="cover_bl", has_freight_grid=r["grid"], enforce_generation_policy=True
        )
        for r in rows
    ]
    for f, seq in zip(fsms, seqs, strict=True):
        for token in seq:
            f.step_token(token)
    prefix = torch.tensor(seqs, device=device)
    for i in range(g.PREFIX_LEN - 1):
        cache.advance(prefix[:, i : i + 1])
    current = prefix[:, -1:]
    masks = [0] * len(rows)
    for i in range(g.PREFIX_LEN, model.cfg.max_seq_len):
        pred = cache.advance(current).cpu().numpy()
        allowed = np.zeros_like(pred, dtype=bool)
        for j, f in enumerate(fsms):
            choices = [g.PAD_ID] if f.eos_seen else f.allowed_next_tokens()
            if column is not None and i == g.HEADER_LEN - 1:
                if column not in choices:
                    raise ValueError("Freight column count contradicts the grid prompt")
                choices = [column]
            if legal_mask:
                cap_legal_text(f, choices)
            if root_mask and can_extend_root(f, choices, rows[j]["density"]):
                choices.remove(g.CLOSE_ID)
                masks[j] += 1
            if continuations is not None and i < len(continuations[j]):
                fixed = continuations[j][i]
                if fixed not in choices:
                    raise ValueError(f"Ineligible prefix token {fixed} at position {i}")
                choices = [fixed]
            allowed[j, choices] = True
        tokens = nucleus(pred, allowed, rng[:, i])
        for token, f, seq in zip(tokens.tolist(), fsms, seqs, strict=True):
            if not f.eos_seen:
                f.step_token(token)
                seq.append(token)
        if all(f.eos_seen for f in fsms):
            break
        current = torch.from_numpy(tokens[:, None]).to(device)
    for r, seq, n in zip(rows, seqs, masks, strict=True):
        try:
            topo = g.decode_tokens_to_topology(seq)
        except ValueError as exc:
            errors = [f"parse_error:{exc}"]
        else:
            ok, errors = g.validate_generated_topology(
                topo, expected_page_role="cover_bl", expected_has_freight_grid=r["grid"]
            )
            if ok:
                errors = _cover_compartment_errors(topo, r["grid"])
        yield dict(**r, tokens=seq, errors=errors, root_masks=n)


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = TreeTopologyLMConfig(**ckpt["config"])
    model = make_model(cfg, ckpt["arm"])
    model.load_state_dict(ckpt["model_state"])
    return model.eval().to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--traces", type=Path, nargs="+", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--root-mask", action="store_true")
    parser.add_argument("--legal-mask", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    panel = requests(
        *(load_compiled_v8_split(args.dataset, s) for s in ("train", "val")), args.traces
    )
    for name in args.models:
        if name == "release":
            if args.release is None:
                parser.error("Missing --release path")
            net = load_tree_topology_lm(args.release, device=args.device)[0]
        else:
            net = load_model(args.out / f"{name}.pt", args.device)
        suffix = ("-root" if args.root_mask else "") + ("-legal" if args.legal_mask else "")
        path = args.out / f"{name}{suffix}.jsonl"
        if path.exists():
            raise FileExistsError(path)
        tic = time.perf_counter()
        data = []
        # KV memory for 128 rows of the current production LM is 336 MiB.
        for i in range(0, len(panel), 128):
            data.extend(
                generate(
                    net, panel[i : i + 128], root_mask=args.root_mask, legal_mask=args.legal_mask
                )
            )
        elapsed = time.perf_counter() - tic
        path.write_text("".join(json.dumps(row) + "\n" for row in data))
        valid = [x for x in data if not x["errors"]]
        matched = sum(
            g.density_bucket_for_leaf_count(
                sum(v in g.LEAF_ALL_IDS for v in x["tokens"]), "cover_bl"
            )
            == x["density"]
            for x in valid
        )
        print(
            name,
            len(data),
            len(valid),
            matched,
            elapsed,
            torch.cuda.max_memory_allocated(),
            flush=True,
        )


if __name__ == "__main__":
    main()
