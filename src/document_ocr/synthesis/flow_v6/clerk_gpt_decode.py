"""Batched Zone-Scoped Constrained Completeness Decoder & Gate-A CPU Evaluator for ClerkGPT."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from document_ocr.synthesis.flow_v6.clerk_atom_extractor import (
    AUX_FILLER_SUBTYPES,
    FONT_ROLE_NAMES,
    STATIC_FORM_SUBTYPES,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_model import (
    _DOC_TYPE_IDX,
    _FORM_STYLE_IDX,
    _NEG_IDX,
    _TIER_IDX,
    OUT_LAYER_TO_FULL_ID,
    ClerkGPT,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_schema import (
    ALIGN_NAMES,
    ATOM_TYPE_TO_ID,
    EVENT_LAYER_TO_ID,
    GROUP_KIND_TO_ID,
    H_BIN_CENTERS,
    MAX_FORM_LEAVES,
    MAX_GROUPS,
    MAX_INSTANCE_IDX,
    MAX_INVENTORY_SLOTS,
    MAX_SEQ_LEN,
    MULTILINE_ATOM_TYPES,
    N_XYW_BINS,
    NON_TARGET_SUBTYPE_TO_ID,
    NON_TARGET_SUBTYPES,
    PAGE_ARCHETYPE_INDEX,
    FormGroupSpec,
    InventorySlot,
    build_deterministic_form_groups,
    decode_chars_bin,
    decode_h_bin,
    decode_xyw_bin,
    eligible_group_indices_for_atom,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    LEAF_ROLE_INDEX,
    ZONE_TYPE_INDEX,
    GuillotinePageRecord,
    resolve_flat_tree_boxes,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext

_STATIC_SUBTYPE_IDS: tuple[int, ...] = tuple(NON_TARGET_SUBTYPE_TO_ID[s] for s in STATIC_FORM_SUBTYPES)
_AUX_SUBTYPE_IDS: tuple[int, ...] = tuple(NON_TARGET_SUBTYPE_TO_ID[s] for s in AUX_FILLER_SUBTYPES)


@dataclass(frozen=True, slots=True)
class ClerkGeneratedLine:
    """One line-level placement emitted by ClerkGPT ready for Gate A or Stage 3 Realizer."""

    group_idx: int
    group_tag: str
    layer: str  # "BLANK_FORM_STATIC" | "GROUNDED_TARGET_ATOM" | "CLERK_AUXILIARY_TYPED"
    subtype: str  # NON_TARGET_SUBTYPES name (or "target" for target lines)
    slot_indices: tuple[int, ...]
    is_continuation: bool
    chars_est: int
    box: tuple[float, float, float, float]  # (x1, y1, x2, y2) normalized in [0, 1]
    font_role: str
    align: str
    is_rotated: bool


@dataclass(frozen=True, slots=True)
class ClerkGeneratedPage:
    """Complete line-level placement plan for one B/L page."""

    page_index: int
    page_archetype: str
    groups: tuple[FormGroupSpec, ...]
    inventory: tuple[InventorySlot, ...]
    lines: tuple[ClerkGeneratedLine, ...]
    required_slots_total: int
    required_slots_placed: int


def _sample_top_p(logits: torch.Tensor, *, temperature: float = 0.85, top_p: float = 0.92) -> torch.Tensor:
    """Sample `[B]` integer indices from `[B, V]` logits using temperature + nucleus top-p."""
    if temperature <= 1e-4:
        return logits.argmax(dim=-1)
    scaled = logits / temperature
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_p = torch.cumsum(sorted_p, dim=-1)
        remove = cum_p - sorted_p > top_p
        sorted_p = sorted_p.masked_fill(remove, 0.0)
        sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        picked_in_sorted = torch.multinomial(sorted_p, num_samples=1).squeeze(-1)
        return sorted_idx.gather(-1, picked_in_sorted.unsqueeze(-1)).squeeze(-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    aa = max(1e-8, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1e-8, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-8, aa + ba - inter)


def _prepare_inference_encoder_batch(
    items: list[tuple[GuillotinePageRecord, StyleContext, list[InventorySlot]]],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], list[list[FormGroupSpec]]]:
    """Encode a list of `(g_page, style, inventory)` items into ClerkGPT encoder tensors."""
    bsz = len(items)
    all_groups: list[list[FormGroupSpec]] = []
    all_leaves: list[list[tuple[int, int, int, tuple[float, float, float, float]]]] = []

    for g_pg, _st, _inv in items:
        grps, leaf_to_grp = build_deterministic_form_groups(g_pg)
        all_groups.append(grps)
        margin_gi = grps[-1].group_idx
        resolved = resolve_flat_tree_boxes(g_pg.global_frame, g_pg.nodes)
        lfs = []
        for ni, nd in enumerate(g_pg.nodes):
            if nd.node_kind != "leaf":
                continue
            lfs.append(
                (
                    ZONE_TYPE_INDEX.get(nd.zone_type, 0),
                    LEAF_ROLE_INDEX.get(nd.leaf_role, 0),
                    leaf_to_grp.get(ni, margin_gi),
                    resolved[ni],
                )
            )
        all_leaves.append(lfs[:MAX_FORM_LEAVES])

    max_g = max(len(g) for g in all_groups)
    max_l = max(1, max(len(lf) for lf in all_leaves))
    max_i = max(1, max(len(inv) for _, _, inv in items))

    batch: dict[str, torch.Tensor] = {
        "style_ids": torch.zeros((bsz, 6), dtype=torch.long, device=device),
        "grp_kind": torch.zeros((bsz, max_g), dtype=torch.long, device=device),
        "grp_zone": torch.zeros((bsz, max_g), dtype=torch.long, device=device),
        "grp_role": torch.zeros((bsz, max_g), dtype=torch.long, device=device),
        "grp_box": torch.zeros((bsz, max_g, 4), dtype=torch.float32, device=device),
        "grp_valid": torch.zeros((bsz, max_g), dtype=torch.bool, device=device),
        "leaf_zone": torch.zeros((bsz, max_l), dtype=torch.long, device=device),
        "leaf_role": torch.zeros((bsz, max_l), dtype=torch.long, device=device),
        "leaf_grp": torch.zeros((bsz, max_l), dtype=torch.long, device=device),
        "leaf_box": torch.zeros((bsz, max_l, 4), dtype=torch.float32, device=device),
        "leaf_valid": torch.zeros((bsz, max_l), dtype=torch.bool, device=device),
        "inv_atom": torch.zeros((bsz, max_i), dtype=torch.long, device=device),
        "inv_inst": torch.zeros((bsz, max_i), dtype=torch.long, device=device),
        "inv_req": torch.zeros((bsz, max_i), dtype=torch.long, device=device),
        "inv_cont": torch.zeros((bsz, max_i, 4), dtype=torch.float32, device=device),
        "inv_valid": torch.zeros((bsz, max_i), dtype=torch.bool, device=device),
    }

    for bi, (g_pg, st, inv) in enumerate(items):
        batch["style_ids"][bi] = torch.tensor(
            [
                _FORM_STYLE_IDX.get(st.form_style, 0),
                _TIER_IDX.get(st.carrier_tier, 0),
                _DOC_TYPE_IDX.get(st.document_type, 0),
                _NEG_IDX.get(st.negotiability, 0),
                PAGE_ARCHETYPE_INDEX.get(g_pg.page_archetype, 0),
                min(7, int(g_pg.page_index)),
            ],
            dtype=torch.long,
            device=device,
        )
        for gi, g in enumerate(all_groups[bi][:MAX_GROUPS]):
            batch["grp_kind"][bi, gi] = GROUP_KIND_TO_ID[g.group_kind]
            batch["grp_zone"][bi, gi] = ZONE_TYPE_INDEX.get(g.zone_type, 0)
            batch["grp_role"][bi, gi] = LEAF_ROLE_INDEX.get(g.leaf_role, 0)
            batch["grp_box"][bi, gi] = torch.tensor(g.box, dtype=torch.float32, device=device)
            batch["grp_valid"][bi, gi] = True

        for li, (zid, rid, gidx, bx) in enumerate(all_leaves[bi]):
            batch["leaf_zone"][bi, li] = zid
            batch["leaf_role"][bi, li] = rid
            batch["leaf_grp"][bi, li] = gidx
            batch["leaf_box"][bi, li] = torch.tensor(bx, dtype=torch.float32, device=device)
            batch["leaf_valid"][bi, li] = True

        for si, s in enumerate(inv[:MAX_INVENTORY_SLOTS]):
            batch["inv_atom"][bi, si] = ATOM_TYPE_TO_ID.get(s.atom_type, 0)
            batch["inv_inst"][bi, si] = min(MAX_INSTANCE_IDX, s.instance_idx)
            batch["inv_req"][bi, si] = int(s.required)
            batch["inv_cont"][bi, si] = torch.tensor(
                [
                    math.log1p(max(1, s.total_chars)) / 5.0,
                    float(s.est_width_norm),
                    float(s.digit_frac),
                    min(1.0, float(s.est_lines) / 6.0),
                ],
                dtype=torch.float32,
                device=device,
            )
            batch["inv_valid"][bi, si] = True

    return batch, all_groups


@torch.no_grad()
def sample_clerk_pages_batched(
    model: ClerkGPT,
    items: list[tuple[GuillotinePageRecord, StyleContext, list[InventorySlot]]],
    *,
    temp_layer: float = 0.85,
    temp_coord: float = 0.80,
    top_p: float = 0.92,
    prior_temp: float = 1.0,
    enforce_completeness: bool = True,
    prevent_overlap: bool = True,
    seed: int = 42,
    z_override: torch.Tensor | None = None,
) -> list[ClerkGeneratedPage]:
    """Decode a batch of B/L pages with Zone-Scoped Constrained Completeness Masking."""
    if not items:
        return []
    device = next(model.parameters()).device
    model.eval()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    batch, all_groups = _prepare_inference_encoder_batch(items, device)
    bsz = len(items)
    max_i = batch["inv_atom"].shape[1]

    enc_out, enc_pad, grp_mem, inv_mem, form_summary = model.encode_form_and_inventory(batch)
    z = (
        z_override.to(device)
        if z_override is not None
        else model.sample_prior_z(form_summary, temperature=prior_temp)
    )
    k_ptr = model.ptr_k(inv_mem)  # [B, I, D]
    z_emb = model.z_proj(z).unsqueeze(1)  # [B, 1, D]
    mem = torch.cat([enc_out[:, :1, :] + z_emb, enc_out[:, 1:, :]], dim=1)

    # Per-page zone-scoped completeness state
    n_groups = [len(g) for g in all_groups]
    cur_grp = [0] * bsz
    grp_lines = [0] * bsz
    finished = [False] * bsz
    placed_slots: list[set[int]] = [set() for _ in range(bsz)]
    merged_slots: list[set[int]] = [set() for _ in range(bsz)]
    slot_emit_count: list[dict[int, int]] = [{} for _ in range(bsz)]
    # Track `(box_xyxy, is_target, emitted_idx)` so TARGET can evict colliding filler cleanly
    all_boxes_placed: list[list[tuple[tuple[float, float, float, float], bool, int]]] = [[] for _ in range(bsz)]
    emitted_lines: list[list[ClerkGeneratedLine | None]] = [[] for _ in range(bsz)]

    # Precompute eligible groups & last eligible group for every inventory slot
    elig_slots_by_grp: list[dict[int, list[int]]] = []
    last_elig_grp: list[dict[int, int]] = []
    required_slots: list[list[int]] = []
    for bi, (_gpg, _st, inv) in enumerate(items):
        grps = all_groups[bi]
        e_by_g: dict[int, list[int]] = {g.group_idx: [] for g in grps}
        last_g: dict[int, int] = {}
        reqs: list[int] = []
        for s in inv[:MAX_INVENTORY_SLOTS]:
            eg = eligible_group_indices_for_atom(s.atom_type, grps)
            for gi in eg:
                e_by_g[gi].append(s.slot_idx)
            last_g[s.slot_idx] = max(eg)
            if s.required:
                reqs.append(s.slot_idx)
        elig_slots_by_grp.append(e_by_g)
        last_elig_grp.append(last_g)
        required_slots.append(reqs)

    # Pre-build subtype masks for STATIC vs AUX_TYPED and bin center grids for frame constraints
    static_mask = torch.full((len(NON_TARGET_SUBTYPES),), float("-inf"), device=device)
    static_mask[list(_STATIC_SUBTYPE_IDS)] = 0.0
    aux_mask = torch.full((len(NON_TARGET_SUBTYPES),), float("-inf"), device=device)
    aux_mask[list(_AUX_SUBTYPE_IDS)] = 0.0
    xyw_centers = torch.linspace(0.5 / N_XYW_BINS, 1.0 - 0.5 / N_XYW_BINS, N_XYW_BINS, device=device)
    h_centers = torch.tensor(H_BIN_CENTERS, dtype=torch.float32, device=device)
    page_frames = [
        (
            float(g_pg.global_frame.frame_x1),
            float(g_pg.global_frame.frame_y1),
            float(g_pg.global_frame.frame_x2),
            float(g_pg.global_frame.frame_y2),
        )
        for g_pg, _st, _inv in items
    ]

    # Decoder autoregressive step buffers (preallocated up to MAX_SEQ_LEN)
    bos_id = EVENT_LAYER_TO_ID["BOS"]
    prev_layer_buf = torch.full((bsz, MAX_SEQ_LEN), bos_id, dtype=torch.long, device=device)
    prev_sub_buf = torch.zeros((bsz, MAX_SEQ_LEN), dtype=torch.long, device=device)
    prev_slot_buf = torch.zeros((bsz, MAX_SEQ_LEN, max_i), dtype=torch.float32, device=device)
    prev_cont_buf = torch.zeros((bsz, MAX_SEQ_LEN), dtype=torch.long, device=device)
    prev_chars_buf = torch.zeros((bsz, MAX_SEQ_LEN), dtype=torch.long, device=device)
    prev_box_buf = torch.zeros((bsz, MAX_SEQ_LEN, 4), dtype=torch.float32, device=device)
    prev_font_buf = torch.zeros((bsz, MAX_SEQ_LEN), dtype=torch.long, device=device)
    prev_align_buf = torch.zeros((bsz, MAX_SEQ_LEN), dtype=torch.long, device=device)
    prev_rot_buf = torch.zeros((bsz, MAX_SEQ_LEN), dtype=torch.long, device=device)
    cur_grp_buf = torch.zeros((bsz, MAX_SEQ_LEN), dtype=torch.long, device=device)

    for t in range(MAX_SEQ_LEN):
        if all(finished):
            break
        for bi in range(bsz):
            cur_grp_buf[bi, t] = min(cur_grp[bi], n_groups[bi] - 1)

        # Compute hidden state for prefix 0..t
        t1 = t + 1
        g_clamped = cur_grp_buf[:, :t1].clamp(0, grp_mem.shape[1] - 1)
        cur_grp_ctx = torch.gather(
            grp_mem, 1, g_clamped.unsqueeze(-1).expand(-1, -1, grp_mem.shape[-1])
        )
        pos_ids = torch.arange(t1, device=device).unsqueeze(0).expand(bsz, -1).clamp(0, MAX_SEQ_LEN)
        prev_emb = model._embed_step_features(
            layer_id=prev_layer_buf[:, :t1],
            subtype_id=prev_sub_buf[:, :t1],
            slot_multi=prev_slot_buf[:, :t1, :],
            inv_mem=inv_mem,
            is_cont=prev_cont_buf[:, :t1],
            chars_bin=prev_chars_buf[:, :t1],
            box=prev_box_buf[:, :t1, :],
            font_role=prev_font_buf[:, :t1],
            align=prev_align_buf[:, :t1],
            is_rot=prev_rot_buf[:, :t1],
        )
        dec_in = model.dec_in_norm(prev_emb + cur_grp_ctx + model.pos_emb(pos_ids) + z_emb)
        causal_mask = torch.triu(
            torch.ones((t1, t1), dtype=torch.bool, device=device), diagonal=1
        )
        h_all = model.dec_norm(
            model.decoder(
                tgt=dec_in,
                memory=mem,
                tgt_mask=causal_mask,
                memory_key_padding_mask=enc_pad,
            )
        )
        h_t = h_all[:, -1, :]  # [B, D]

        # 1. Layer logits with Zone-Scoped Constrained Completeness Masking
        lyr_logits = model.out_layer_head(h_t).clone()  # [B, 4]: 0=STATIC, 1=TARGET, 2=AUX, 3=END_GROUP
        mandatory_per_b: list[list[int]] = [[] for _ in range(bsz)]
        avail_per_b: list[list[int]] = [[] for _ in range(bsz)]

        for bi in range(bsz):
            if finished[bi]:
                lyr_logits[bi, :3] = float("-inf")
                continue
            g_i = cur_grp[bi]
            g_spec = all_groups[bi][g_i]
            inv = items[bi][2]
            is_big_grp = (
                g_spec.group_kind in ("cargo_canvas", "rider_canvas")
                or items[bi][0].page_archetype == "legal_terms"
            )
            max_g_lines = 115 if is_big_grp else 22

            elig = elig_slots_by_grp[bi].get(g_i, [])
            avail = [
                si
                for si in elig
                if (
                    si not in placed_slots[bi]
                    or (
                        inv[si].atom_type in MULTILINE_ATOM_TYPES
                        and inv[si].est_lines >= 2
                        and slot_emit_count[bi].get(si, 0) < inv[si].est_lines
                        and si not in merged_slots[bi]
                    )
                )
            ]
            mand = [
                si
                for si in required_slots[bi]
                if si not in placed_slots[bi] and last_elig_grp[bi].get(si, -1) == g_i
            ]
            avail_per_b[bi] = avail
            mandatory_per_b[bi] = mand

            rem_grps = max(0, n_groups[bi] - 1 - g_i)
            rem_unplaced = sum(1 for si in required_slots[bi] if si not in placed_slots[bi])
            budget_left = (MAX_SEQ_LEN - 1 - t) - rem_grps

            if not avail:
                lyr_logits[bi, 1] = float("-inf")  # No eligible target atoms here!
            if grp_lines[bi] >= max_g_lines or budget_left <= rem_unplaced:
                # Cap wandering so every remaining group gets budget
                lyr_logits[bi, :3] = float("-inf")
            if enforce_completeness and mand and (grp_lines[bi] >= max_g_lines - len(mand) or budget_left <= rem_unplaced + 2):
                # Force emitting mandatory target atoms cleanly before exhausting group/sequence budget
                lyr_logits[bi, 0] = float("-inf")
                lyr_logits[bi, 2] = float("-inf")
                lyr_logits[bi, 3] = float("-inf")

        out_lyr = _sample_top_p(lyr_logits, temperature=temp_layer, top_p=top_p)  # [B]
        forced_mand_step = [False] * bsz
        for bi in range(bsz):
            if (
                not finished[bi]
                and enforce_completeness
                and mandatory_per_b[bi]
                and int(out_lyr[bi]) == 3
            ):
                # Model is ready to close this last eligible zone while required atoms remain:
                # convert THIS step directly into TARGET (zero extra STATIC/AUX filler hallucination!).
                out_lyr[bi] = 1
                forced_mand_step[bi] = True
        full_lyr = torch.tensor([OUT_LAYER_TO_FULL_ID[int(o)] for o in out_lyr.tolist()], dtype=torch.long, device=device)

        h_lyr = h_t + model.layer_emb(full_lyr)

        # 2. Sample non-target subtype + chars_bin
        sub_logits = model.out_subtype_head(h_lyr)
        for bi in range(bsz):
            ol = int(out_lyr[bi])
            if ol == 0:
                sub_logits[bi] = sub_logits[bi] + static_mask
            elif ol == 2:
                sub_logits[bi] = sub_logits[bi] + aux_mask
        sampled_sub = _sample_top_p(sub_logits, temperature=temp_layer, top_p=top_p)
        sampled_chars = _sample_top_p(model.out_chars_head(h_lyr), temperature=temp_layer, top_p=top_p)

        # 3. Inventory pointer selection for TARGET steps
        q_ptr = model.ptr_q(h_lyr).unsqueeze(1)  # [B, 1, D]
        ptr_logits = torch.bmm(q_ptr, k_ptr.transpose(1, 2)).squeeze(1) / math.sqrt(model.cfg.d_model)  # [B, I]
        ptr_probs = torch.sigmoid(ptr_logits)
        cont_probs = torch.sigmoid(model.out_is_cont_head(h_lyr).squeeze(-1))

        chosen_slot_multi = torch.zeros((bsz, max_i), dtype=torch.float32, device=device)
        chosen_slot_lists: list[list[int]] = [[] for _ in range(bsz)]
        chosen_is_cont = torch.zeros((bsz,), dtype=torch.long, device=device)

        for bi in range(bsz):
            if finished[bi] or int(out_lyr[bi]) != 1:
                continue
            cand = (
                mandatory_per_b[bi]
                if (enforce_completeness and mandatory_per_b[bi] and (forced_mand_step[bi] or grp_lines[bi] >= 12))
                else avail_per_b[bi]
            )
            if not cand:
                # Defensive guard: convert to END_GROUP if no candidates
                out_lyr[bi] = 3
                full_lyr[bi] = OUT_LAYER_TO_FULL_ID[3]
                continue
            # Prefer unplaced slots slightly when picking primary atom
            scores = []
            for si in cand:
                p_s = float(ptr_probs[bi, si].item())
                if si not in placed_slots[bi]:
                    p_s = max(p_s, 1e-4) * 1.25
                scores.append((p_s, si))
            scores.sort(reverse=True)
            primary = scores[0][1]
            picked = [primary]
            inv = items[bi][2]
            prim_inst = inv[primary].instance_idx
            prim_at = inv[primary].atom_type
            # Allow multi-atom merges on same line ONLY for short unplaced partner slots (never merge 150-char name+addr!)
            if primary not in placed_slots[bi] and inv[primary].est_lines <= 1 and inv[primary].total_chars <= 38:
                comb_chars = inv[primary].total_chars
                for p_s, si in scores[1:]:
                    if len(picked) >= 4:
                        break
                    if p_s < 0.48 or si in placed_slots[bi]:
                        continue
                    if inv[si].est_lines > 1 or comb_chars + inv[si].total_chars + 3 > 52:
                        continue
                    at_s = inv[si].atom_type
                    if inv[si].instance_idx == prim_inst and (
                        (prim_at.startswith("ctr_") and at_s.startswith("ctr_"))
                        or ({prim_at, at_s} <= {"vessel_name", "voyage_no", "vessel_imo"})
                        or ({prim_at, at_s} <= {"issue_date", "issue_place"})
                        or (prim_at.split("_")[0] == at_s.split("_")[0])
                    ):
                        picked.append(si)
                        comb_chars += inv[si].total_chars + 3

            chosen_slot_lists[bi] = picked
            if len(picked) > 1:
                for si in picked:
                    merged_slots[bi].add(si)
            for si in picked:
                chosen_slot_multi[bi, si] = 1.0
                if si in placed_slots[bi] or (float(cont_probs[bi].item()) > 0.65 and inv[si].atom_type in MULTILINE_ATOM_TYPES and slot_emit_count[bi].get(si, 0) > 0):
                    chosen_is_cont[bi] = 1
                placed_slots[bi].add(si)
                slot_emit_count[bi][si] = slot_emit_count[bi].get(si, 0) + 1

        # 4. Cascaded Coordinate Chain: sem_ctx -> x1 -> y1 -> w -> h -> style
        #    with LayoutFormer++ domain constraints:
        #      (a) keep non-margin lines inside group box & outer page frame
        #      (b) exact non-overlap support masking against ALL previously placed lines
        is_tgt_t = out_lyr == 1
        slot_cnt = chosen_slot_multi.sum(dim=-1, keepdim=True).clamp_min(1.0)
        inv_ctx = torch.bmm((chosen_slot_multi / slot_cnt).unsqueeze(1), inv_mem).squeeze(1)
        sem_ctx = h_lyr + torch.where(
            is_tgt_t.unsqueeze(-1),
            inv_ctx + model.is_cont_emb(chosen_is_cont),
            model.subtype_emb(sampled_sub) + model.chars_emb(sampled_chars),
        )

        x1_logits = model.x1_head(sem_ctx).clone()
        for bi in range(bsz):
            if finished[bi] or int(out_lyr[bi]) == 3:
                continue
            g_spec = all_groups[bi][cur_grp[bi]]
            if g_spec.group_kind != "page_margin":
                fx1, _fy1, fx2, _fy2 = page_frames[bi]
                gx1, _gy1, gx2, _gy2 = g_spec.box
                lo_x = max(0.0, max(fx1 - 0.008, gx1 - 0.015))
                hi_x = min(0.985, min(fx2 - 0.008, gx2 - 0.006))
                if hi_x <= lo_x + 0.004:
                    lo_x, hi_x = max(0.0, fx1 - 0.008), min(0.985, fx2 - 0.008)
                valid = (xyw_centers >= lo_x) & (xyw_centers <= hi_x)
                if bool(valid.any()):
                    x1_logits[bi, ~valid] = float("-inf")
        b_x1 = _sample_top_p(x1_logits, temperature=temp_coord, top_p=top_p)
        e_x1 = model.x1_bin_emb(b_x1)

        y1_logits = model.y1_head(sem_ctx + e_x1).clone()
        skip_colliding_filler = [False] * bsz
        for bi in range(bsz):
            if finished[bi] or int(out_lyr[bi]) == 3:
                continue
            g_spec = all_groups[bi][cur_grp[bi]]
            if g_spec.group_kind != "page_margin":
                _fx1, fy1, _fx2, fy2 = page_frames[bi]
                _gx1, gy1, _gx2, gy2 = g_spec.box
                lo_y = max(0.0, max(fy1 - 0.008, gy1 - 0.010))
                hi_y = min(0.990, min(fy2 - 0.004, gy2 + 0.012))
                if hi_y <= lo_y + 0.004:
                    lo_y, hi_y = max(0.0, fy1 - 0.008), min(0.990, fy2 - 0.004)
                valid = (xyw_centers >= lo_y) & (xyw_centers <= hi_y)
                if prevent_overlap and all_boxes_placed[bi]:
                    x1_v = float(xyw_centers[int(b_x1[bi])].item())
                    ol_b = int(out_lyr[bi])
                    free = valid.clone()
                    for (px1, py1, px2, py2), p_is_tgt, _eidx in all_boxes_placed[bi]:
                        # Filler avoids ALL boxes; TARGET prioritizes avoiding TARGET boxes first
                        if ol_b == 1 and not p_is_tgt:
                            continue
                        if px1 - 0.018 <= x1_v <= px2 + 0.004:
                            free &= ~((xyw_centers >= py1 - 0.0075) & (xyw_centers <= py2 + 0.0015))
                    if ol_b == 1:
                        # For TARGET, also prefer avoiding filler if space exists
                        free_all = free.clone()
                        for (px1, py1, px2, py2), p_is_tgt, _eidx in all_boxes_placed[bi]:
                            if not p_is_tgt and px1 - 0.018 <= x1_v <= px2 + 0.004:
                                free_all &= ~((xyw_centers >= py1 - 0.0075) & (xyw_centers <= py2 + 0.0015))
                        if bool(free_all.any()):
                            valid = free_all
                        elif bool(free.any()):
                            valid = free
                    else:
                        if bool(free.any()):
                            valid = free
                        else:
                            # Group column is full: never drop filler on top of existing text!
                            skip_colliding_filler[bi] = True
                if bool(valid.any()):
                    y1_logits[bi, ~valid] = float("-inf")
        b_y1 = _sample_top_p(y1_logits, temperature=temp_coord, top_p=top_p)
        e_y1 = model.y1_bin_emb(b_y1)

        w_logits = model.w_head(sem_ctx + e_x1 + e_y1).clone()
        for bi in range(bsz):
            if finished[bi] or int(out_lyr[bi]) == 3:
                continue
            g_spec = all_groups[bi][cur_grp[bi]]
            if g_spec.group_kind != "page_margin":
                _fx1, _fy1, fx2, _fy2 = page_frames[bi]
                _gx1, _gy1, gx2, _gy2 = g_spec.box
                x1_v = float(xyw_centers[int(b_x1[bi])].item())
                y1_v = float(xyw_centers[int(b_y1[bi])].item())
                ol_b = int(out_lyr[bi])
                right_lim = min(fx2 + 0.004, gx2 + 0.015)
                if prevent_overlap and all_boxes_placed[bi]:
                    for (px1, py1, _px2, py2), p_is_tgt, _eidx in all_boxes_placed[bi]:
                        if ol_b == 1 and not p_is_tgt:
                            continue
                        if py1 - 0.0075 <= y1_v <= py2 + 0.0015 and px1 > x1_v + 0.004:
                            right_lim = min(right_lim, px1 - 0.005)
                max_w = max(0.012, right_lim - x1_v)
                min_w = 0.008
                if ol_b == 1 and chosen_slot_lists[bi]:
                    inv = items[bi][2]
                    est_line_ch = sum(
                        inv[si].total_chars / max(1, inv[si].est_lines if inv[si].atom_type in MULTILINE_ATOM_TYPES else 1)
                        for si in chosen_slot_lists[bi]
                    )
                    min_w = min(max_w * 0.92, min(0.42, max(0.025, est_line_ch * 0.0052)))
                valid = (xyw_centers >= min_w) & (xyw_centers <= max_w)
                if bool(valid.any()):
                    w_logits[bi, ~valid] = float("-inf")
        b_w = _sample_top_p(w_logits, temperature=temp_coord, top_p=top_p)
        e_w = model.w_bin_emb(b_w)

        h_logits = model.h_head(sem_ctx + e_x1 + e_y1 + e_w).clone()
        for bi in range(bsz):
            if finished[bi] or int(out_lyr[bi]) == 3:
                continue
            g_spec = all_groups[bi][cur_grp[bi]]
            if g_spec.group_kind != "page_margin":
                _fx1, _fy1, _fx2, fy2 = page_frames[bi]
                x1_v = float(xyw_centers[int(b_x1[bi])].item())
                y1_v = float(xyw_centers[int(b_y1[bi])].item())
                w_v = float(xyw_centers[int(b_w[bi])].item())
                ol_b = int(out_lyr[bi])
                bot_lim = fy2 + 0.004
                if prevent_overlap and all_boxes_placed[bi]:
                    for (px1, py1, px2, _py2), p_is_tgt, _eidx in all_boxes_placed[bi]:
                        if ol_b == 1 and not p_is_tgt:
                            continue
                        if min(x1_v + w_v, px2) - max(x1_v, px1) > 0.004 and py1 > y1_v + 0.003:
                            bot_lim = min(bot_lim, py1 - 0.001)
                max_h = max(0.005, bot_lim - y1_v)
                valid = h_centers <= max_h
                if bool(valid.any()):
                    h_logits[bi, ~valid] = float("-inf")
        b_h = _sample_top_p(h_logits, temperature=temp_coord, top_p=top_p)
        e_h = model.h_bin_emb(b_h)

        sty_ctx = sem_ctx + e_x1 + e_y1 + e_w + e_h
        b_font = _sample_top_p(model.out_font_head(sty_ctx), temperature=temp_layer, top_p=top_p)
        b_align = _sample_top_p(model.out_align_head(sty_ctx), temperature=temp_layer, top_p=top_p)
        b_rot = (torch.sigmoid(model.out_rot_head(sty_ctx).squeeze(-1)) > 0.5).long()

        # Record emitted lines & populate next-step decoder buffer t + 1
        for bi in range(bsz):
            if finished[bi]:
                continue
            ol = int(out_lyr[bi])
            g_i = cur_grp[bi]
            g_spec = all_groups[bi][g_i]

            if ol == 3:  # END_GROUP
                cur_grp[bi] += 1
                grp_lines[bi] = 0
                if cur_grp[bi] >= n_groups[bi]:
                    finished[bi] = True
                step_box = [g_spec.box[0], g_spec.box[1], 0.0, 0.0]
            else:
                x1 = min(0.990, decode_xyw_bin(int(b_x1[bi])))
                y1 = min(0.990, decode_xyw_bin(int(b_y1[bi])))
                w = max(0.008, min(1.0 - x1, decode_xyw_bin(int(b_w[bi]))))
                h = max(0.003, min(1.0 - y1, decode_h_bin(int(b_h[bi]))))
                box_xyxy = (x1, y1, min(1.0, x1 + w), min(1.0, y1 + h))
                step_box = [x1, y1, box_xyxy[2] - box_xyxy[0], box_xyxy[3] - box_xyxy[1]]
                if skip_colliding_filler[bi] and ol != 1:
                    grp_lines[bi] += 1
                else:
                    if prevent_overlap and ol == 1 and g_spec.group_kind != "page_margin":
                        # Evict any previously placed non-target filler line colliding with this TARGET box
                        kept_boxes = []
                        for pbx, p_is_tgt, eidx in all_boxes_placed[bi]:
                            if not p_is_tgt:
                                ix = max(0.0, min(box_xyxy[2], pbx[2]) - max(box_xyxy[0], pbx[0]))
                                iy = max(0.0, min(box_xyxy[3], pbx[3]) - max(box_xyxy[1], pbx[1]))
                                if ix > 0.004 and iy > 0.0015:
                                    emitted_lines[bi][eidx] = None
                                    continue
                            kept_boxes.append((pbx, p_is_tgt, eidx))
                        all_boxes_placed[bi] = kept_boxes

                    lyr_name = ("BLANK_FORM_STATIC", "GROUNDED_TARGET_ATOM", "CLERK_AUXILIARY_TYPED")[ol]
                    sub_name = "target" if ol == 1 else NON_TARGET_SUBTYPES[int(sampled_sub[bi])]
                    inv = items[bi][2]
                    if ol == 1 and chosen_slot_lists[bi]:
                        c_est = sum(inv[si].total_chars for si in chosen_slot_lists[bi])
                    else:
                        c_est = decode_chars_bin(int(sampled_chars[bi]))
                    new_eidx = len(emitted_lines[bi])
                    emitted_lines[bi].append(
                        ClerkGeneratedLine(
                            group_idx=g_i,
                            group_tag=g_spec.tag,
                            layer=lyr_name,
                            subtype=sub_name,
                            slot_indices=tuple(chosen_slot_lists[bi]),
                            is_continuation=bool(int(chosen_is_cont[bi])),
                            chars_est=c_est,
                            box=box_xyxy,
                            font_role=FONT_ROLE_NAMES[int(b_font[bi])],
                            align=ALIGN_NAMES[int(b_align[bi])],
                            is_rotated=bool(int(b_rot[bi])),
                        )
                    )
                    if g_spec.group_kind != "page_margin":
                        all_boxes_placed[bi].append((box_xyxy, ol == 1, new_eidx))
                    grp_lines[bi] += 1

            if t + 1 < MAX_SEQ_LEN:
                prev_layer_buf[bi, t + 1] = full_lyr[bi]
                prev_sub_buf[bi, t + 1] = 0 if ol in (1, 3) else sampled_sub[bi]
                prev_slot_buf[bi, t + 1] = chosen_slot_multi[bi]
                prev_cont_buf[bi, t + 1] = chosen_is_cont[bi]
                prev_chars_buf[bi, t + 1] = 0 if ol == 3 else sampled_chars[bi]
                prev_box_buf[bi, t + 1] = torch.tensor(step_box, dtype=torch.float32, device=device)
                prev_font_buf[bi, t + 1] = 0 if ol == 3 else b_font[bi]
                prev_align_buf[bi, t + 1] = 0 if ol == 3 else b_align[bi]
                prev_rot_buf[bi, t + 1] = 0 if ol == 3 else b_rot[bi]

    # Sort each page's emitted lines into natural Paddle-like row-clustered reading order
    results: list[ClerkGeneratedPage] = []
    for bi, (g_pg, _st, inv) in enumerate(items):
        by_y = sorted((ln for ln in emitted_lines[bi] if ln is not None), key=lambda ln: (ln.box[1], ln.box[0]))
        rows: list[list[ClerkGeneratedLine]] = []
        for ln in by_y:
            if not rows:
                rows.append([ln])
                continue
            ref = rows[-1][0].box
            ov = min(ref[3], ln.box[3]) - max(ref[1], ln.box[1])
            mh = max(1e-6, min(ref[3] - ref[1], ln.box[3] - ln.box[1]))
            if ov / mh >= 0.45:
                rows[-1].append(ln)
            else:
                rows.append([ln])
        lines_sorted: list[ClerkGeneratedLine] = []
        for row in rows:
            row.sort(key=lambda ln: ln.box[0])
            lines_sorted.extend(row)
        req_tot = len(required_slots[bi])
        req_hit = sum(1 for si in required_slots[bi] if si in placed_slots[bi])
        results.append(
            ClerkGeneratedPage(
                page_index=g_pg.page_index,
                page_archetype=g_pg.page_archetype,
                groups=tuple(all_groups[bi]),
                inventory=tuple(inv[:MAX_INVENTORY_SLOTS]),
                lines=tuple(lines_sorted),
                required_slots_total=req_tot,
                required_slots_placed=req_hit,
            )
        )
    return results


def clerk_pages_to_gate_a_records(
    gen_pages: list[ClerkGeneratedPage],
    *,
    pw: int = 1654,
    ph: int = 2339,
) -> list[dict[str, Any]]:
    """Convert generated ClerkGPT Page-0 plans into Gate-A OCR record format for instant CPU audit."""
    recs: list[dict[str, Any]] = []
    for i, gp in enumerate(gen_pages):
        regs = []
        for ln in gp.lines:
            x1, y1, x2, y2 = ln.box
            regs.append(
                {
                    "text": "A" * max(1, min(120, ln.chars_est)),
                    "box": [x1 * pw, y1 * ph, x2 * pw, y2 * ph],
                }
            )
        recs.append({"documentId": f"CGPT_{i:04d}", "pages": [{"width": pw, "height": ph, "regions": regs}], "target": {}})
    return recs


def evaluate_gate_a_cpu(
    *,
    gen_pages: list[ClerkGeneratedPage],
    real149_records: list[dict[str, Any]],
    train_fp_matrix: np.ndarray | None = None,
    seed: int = 3401,
) -> dict[str, Any]:
    """Run 2-second Gate-A CPU geometry, completeness, diversity, and train-memorization audit."""
    from document_ocr.synthesis.direct_layout.realism_audit import (
        FEATURE_NAMES,
        _fit_l2_logreg,
        _roc_auc,
        extract_spatial_audit_features,
    )

    cand_recs = clerk_pages_to_gate_a_records(gen_pages)
    # Filter to Page 0 only on Real-149 too so Page-0-only Gate A is strictly apples-to-apples!
    real_p0 = [{"documentId": r.get("documentId", ""), "pages": [r["pages"][0]], "target": {}} for r in real149_records if r.get("pages")]

    f_r, fp_r = map(np.vstack, zip(*(extract_spatial_audit_features(r) for r in real_p0), strict=True))
    f_c, fp_c = map(np.vstack, zip(*(extract_spatial_audit_features(r) for r in cand_recs), strict=True))

    pure_cols = [
        i
        for i, n in enumerate(FEATURE_NAMES)
        if n not in ("n_pages", "non_target_region_share", "cross_zone_merged_ratio", "stray_punct_rate", "non_ascii_frac")
    ]
    footer_cols = list(range(108, 144)) + list(range(171, 174))

    def _cv_auc(xr: np.ndarray, xc: np.ndarray, l2: float) -> float:
        rn = np.random.default_rng(seed)
        m = min(len(xr), len(xc))
        xa = np.vstack([xr[rn.choice(len(xr), m, replace=False)], xc[rn.choice(len(xc), m, replace=False)]])
        ya = np.concatenate([np.zeros(m), np.ones(m)])
        pm = rn.permutation(2 * m)
        xa, ya = xa[pm], ya[pm]
        aucs = []
        fs = len(ya) // 5
        for f in range(5):
            lo, hi = f * fs, (len(ya) if f == 4 else (f + 1) * fs)
            vm = np.zeros(len(ya), dtype=bool)
            vm[lo:hi] = True
            mu = xa[~vm].mean(0)
            sd = np.maximum(xa[~vm].std(0), 1e-6)
            w = _fit_l2_logreg((xa[~vm] - mu) / sd, ya[~vm], l2=l2)
            sc = np.hstack([(xa[vm] - mu) / sd, np.ones((vm.sum(), 1))]) @ w
            aucs.append(_roc_auc(ya[vm], sc))
        return float(np.mean(aucs))

    sim = fp_c @ fp_c.T
    n = len(fp_c)
    div_c = float(1.0 - (sim.sum() - n) / max(1, n * (n - 1)))

    req_tot = sum(gp.required_slots_total for gp in gen_pages)
    req_hit = sum(gp.required_slots_placed for gp in gen_pages)
    docs_100 = sum(1 for gp in gen_pages if gp.required_slots_placed == gp.required_slots_total)

    out: dict[str, Any] = {
        "n_pages": len(gen_pages),
        "p0_regions_mean": round(float(np.mean([len(gp.lines) for gp in gen_pages])), 2),
        "pure_geom_21d_auc": round(_cv_auc(f_r[:, pure_cols], f_c[:, pure_cols], l2=2.0), 4),
        "layout_fp_174d_auc": round(_cv_auc(fp_r, fp_c, l2=4.0), 4),
        "footer_only_auc": round(_cv_auc(fp_r[:, footer_cols], fp_c[:, footer_cols], l2=4.0), 4),
        "within_diversity": round(div_c, 4),
        "slot_completeness_pct": round(100.0 * req_hit / max(1, req_tot), 2),
        "docs_100pct_complete": f"{docs_100}/{len(gen_pages)}",
    }
    if train_fp_matrix is not None and len(train_fp_matrix) > 0:
        max_sim = (fp_c @ train_fp_matrix.T).max(axis=1)
        out["train_nn_sim_p50"] = round(float(np.percentile(max_sim, 50)), 4)
        out["train_nn_sim_p90"] = round(float(np.percentile(max_sim, 90)), 4)
        out["pct_distinct_from_train_lt_085"] = round(float(np.mean(max_sim < 0.85) * 100.0), 2)
    return out
