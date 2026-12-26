"""Stage 1 Mode B: Clean Fixed `Compositional 4-Band` Topology Generator Control.

Fixes all three defects caught in the independent cross-check of the scratch compositional arm:
1. Checks mutual vessel consistency (`vessel_voyage` vs `vessel_only`/`voyage_only`) on the
   COMPLETE assembled 4-band tree (preventing post-footer vessel contradictions!).
2. Enforces internal singleton-multiplicity hygiene across bands (no duplicate `shipper`,
   `consignee`, `cargo_canvas`, `cargo_header`, `port_loading`, `port_discharge`, etc.).
3. Enforces cross-isolation-group band mixing, single attached `cargo_header`, and exact
   `has_freight_grid` obedience (allowing ungridded `freight_charges` payment panels when
   `has_freight_grid == False`!).
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from document_ocr.synthesis.flow_v8.grammar import (
    GENERATION_ROLE_CAPS,
    OCCUPIED_UNKNOWN_ROLE,
    DecodedTopology,
    canonical_tree_signature,
    density_bucket_for_leaf_count,
    validate_generated_topology,
)
from document_ocr.synthesis.flow_v8.schema import CompiledPageRecord, GuillotineNode
from document_ocr.synthesis.flow_v8.tree_codec import canonicalize_tree

_TOP_ROLES: frozenset[str] = frozenset(
    {
        "shipper",
        "consignee",
        "notify",
        "also_notify",
        "brand_logo",
        "document_title",
        "carrier_header_info",
        "bl_number",
        "booking_ref",
        "export_refs",
        "forwarding_agent",
    }
)
_ROUTE_ROLES: frozenset[str] = frozenset(
    {
        "vessel_voyage",
        "vessel_only",
        "voyage_only",
        "port_loading",
        "port_discharge",
        "place_receipt",
        "place_delivery",
        "pre_carriage",
        "final_dest",
    }
)
_CARGO_ROLES: frozenset[str] = frozenset({"cargo_header", "cargo_canvas"})
# Roles that must NEVER leak into `route_bank` (prevents Frankenstein stitches where Donor A's
# Shipper/Consignee gets glued onto Donor B's Notify / legal_prose / Originals / Freight Payable).
_ROUTE_FORBIDDEN_ROLES: frozenset[str] = frozenset(
    {
        "shipper",
        "consignee",
        "notify",
        "also_notify",
        "legal_prose",
        "bl_number",
        "brand_logo",
        "document_title",
        "freight_payable",
        "num_originals",
        "signature",
    }
)


@dataclass(frozen=True, slots=True)
class BandEntry:
    """One extracted horizontal band slice from a training cover with exact provenance."""

    node: GuillotineNode
    roles: tuple[str, ...]
    isolation_group_id: str
    has_freight_grid: bool | None
    cargo_cols: int
    freight_cols: int
    signature: str


def _collect_node_roles(node: GuillotineNode, leaf_roles: Sequence[str]) -> list[str]:
    if node.kind == "spacer":
        return []
    if node.kind == "leaf":
        assert node.leaf_idx is not None
        return [leaf_roles[node.leaf_idx]]
    out: list[str] = []
    for child in node.children:
        out.extend(_collect_node_roles(child, leaf_roles))
    return out


def _reindex_node_leaves(
    node: GuillotineNode,
    old_leaf_roles: Sequence[str],
    new_roles_out: list[str],
) -> GuillotineNode:
    """Clone `node` with fresh contiguous leaf indices `0..M-1` and explicit roles."""
    if node.kind == "spacer":
        return GuillotineNode(kind="spacer")
    if node.kind == "leaf":
        assert node.leaf_idx is not None
        role = old_leaf_roles[node.leaf_idx]
        idx = len(new_roles_out)
        new_roles_out.append(role)
        return GuillotineNode(kind="leaf", leaf_idx=idx, region_id=f"L{idx:02d}", role=role)
    kids = tuple(_reindex_node_leaves(c, old_leaf_roles, new_roles_out) for c in node.children)
    return GuillotineNode(kind=node.kind, ratios=node.ratios, children=kids)


def _node_contains_unknown(node: GuillotineNode, leaf_roles: Sequence[str]) -> bool:
    return OCCUPIED_UNKNOWN_ROLE in _collect_node_roles(node, leaf_roles)


class Compositional4BandGenerator:
    """Cross-group 4-band compositional cover topology generator (Mode B control)."""

    def __init__(self, train_covers: Sequence[CompiledPageRecord]) -> None:
        self.top_bank: list[BandEntry] = []
        self.route_bank: list[BandEntry] = []
        self.cargo_bank: list[BandEntry] = []
        self.footer_grid_bank: list[BandEntry] = []
        self.footer_nogrid_bank: list[BandEntry] = []
        self._cargo_by_sig: list[list[BandEntry]] = []
        self._cargo_by_cols: dict[int, list[list[BandEntry]]] = {}
        self._cargo_col_keys: list[int] = []
        self.last_requested_density: str | None = None
        self.last_effective_density: str | None = None
        self.last_sample_exhausted_density: bool = False
        self._build_banks(train_covers)

    def _build_banks(self, train_covers: Sequence[CompiledPageRecord]) -> None:
        seen: dict[str, set[str]] = {
            "top": set(),
            "route": set(),
            "cargo": set(),
            "footer_grid": set(),
            "footer_nogrid": set(),
        }
        for rec in train_covers:
            if rec.staged_role != "F" or rec.assigned_split != "train":
                continue
            canon = canonicalize_tree(rec.tree)
            if canon.kind != "V" or len(canon.children) < 3:
                continue
            leaf_roles = [leaf.structural_role for leaf in rec.leaves]
            if OCCUPIED_UNKNOWN_ROLE in leaf_roles:
                continue

            # Partition root vertical children around the cargo zone!
            child_roles = [_collect_node_roles(c, leaf_roles) for c in canon.children]
            cargo_indices = [i for i, rlist in enumerate(child_roles) if _CARGO_ROLES & set(rlist)]
            if not cargo_indices:
                continue
            c_start, c_end = min(cargo_indices), max(cargo_indices)
            if c_start == 0:
                continue  # Need header/party bands above cargo

            pre_children = list(canon.children[:c_start])
            cargo_children = list(canon.children[c_start : c_end + 1])
            post_children = list(canon.children[c_end + 1 :])
            if not post_children:
                continue

            # Split `pre_children` into `top` (header + 3 core parties) vs `route` (vessel/ports).
            # Stop immediately if a band carries any party/legal/header/footer role so `route_bank`
            # stays pure routing and never splits Notify away from Shipper/Consignee!
            route_start = len(pre_children)
            for idx in range(len(pre_children) - 1, -1, -1):
                rset = set(child_roles[idx])
                if (rset & _ROUTE_ROLES) and not (rset & _ROUTE_FORBIDDEN_ROLES):
                    route_start = idx
                else:
                    break
            if route_start == 0 or route_start == len(pre_children):
                continue

            top_children = pre_children[:route_start]
            route_children = pre_children[route_start:]

            has_fr = (
                rec.has_freight_table_v2
                if rec.has_freight_table_v2 is not None
                else rec.has_freight_table_proposal
            )
            c_cols = (
                rec.cargo_table.exact_count
                or rec.cargo_table.lower_bound_count
                or rec.cargo_table.proposal_col_count
                or 5
            )
            c_cols = max(2, min(7, int(c_cols)))
            f_cols = (
                rec.freight_table.exact_count
                if rec.freight_table.exact_count is not None
                else (
                    rec.freight_table.lower_bound_count
                    or rec.freight_table.proposal_col_count
                    or (5 if has_fr else 0)
                )
            )
            f_cols = max(0, min(7, int(f_cols)))

            def _pack(
                sub_nodes: list[GuillotineNode],
                bank_name: str,
                bank: list[BandEntry],
                *,
                roles_src: list[str] = leaf_roles,
                iso_id: str = rec.isolation_group_id,
                fr_flag: bool | None = has_fr,
                cc: int = c_cols,
                fc: int = f_cols,
            ) -> None:
                if len(sub_nodes) == 1:
                    raw_sub = sub_nodes[0]
                else:
                    eq = tuple(1.0 / len(sub_nodes) for _ in sub_nodes)
                    raw_sub = GuillotineNode(kind="V", ratios=eq, children=tuple(sub_nodes))
                roles_out: list[str] = []
                reindexed = canonicalize_tree(_reindex_node_leaves(raw_sub, roles_src, roles_out))
                if not roles_out or OCCUPIED_UNKNOWN_ROLE in roles_out:
                    return
                sig = canonical_tree_signature(reindexed)
                key = f"{iso_id}|{sig}"
                if key in seen[bank_name]:
                    return
                seen[bank_name].add(key)
                bank.append(
                    BandEntry(
                        node=reindexed,
                        roles=tuple(roles_out),
                        isolation_group_id=iso_id,
                        has_freight_grid=fr_flag,
                        cargo_cols=cc,
                        freight_cols=fc,
                        signature=sig,
                    )
                )

            # Enforce single cargo_header hygiene inside cargo_bank, pure routing inside route_bank,
            # and complete core parties + bl_number inside top_bank (zero missing B/L No. slots!).
            c_roles_flat = [r for i in range(c_start, c_end + 1) for r in child_roles[i]]
            if c_roles_flat.count("cargo_canvas") == 1 and c_roles_flat.count("cargo_header") <= 1:
                _pack(cargo_children, "cargo", self.cargo_bank)
            top_roles_flat = [r for i in range(route_start) for r in child_roles[i]]
            top_rset = set(top_roles_flat)
            if {"shipper", "consignee", "notify", "bl_number"}.issubset(
                top_rset
            ) and "movement_or_service_type" not in set(child_roles[0]):
                _pack(top_children, "top", self.top_bank)
            route_roles_flat = [
                r for i in range(route_start, len(pre_children)) for r in child_roles[i]
            ]
            route_rset = set(route_roles_flat)
            if (route_rset & _ROUTE_ROLES) and not (route_rset & _ROUTE_FORBIDDEN_ROLES):
                _pack(route_children, "route", self.route_bank)
            if has_fr is True and f_cols >= 2:
                _pack(post_children, "footer_grid", self.footer_grid_bank)
            elif has_fr is False:
                _pack(post_children, "footer_nogrid", self.footer_nogrid_bank)

        # Group cargo bands BOTH by exact signature AND by `(cargo_cols, signature)` so every
        # feasible column count (including 6-column cargo tables!) receives balanced sampling mass
        # rather than starving rare column counts to ~0.3%.
        by_sig: dict[str, list[BandEntry]] = {}
        by_col_sig: dict[int, dict[str, list[BandEntry]]] = {}
        for entry in self.cargo_bank:
            by_sig.setdefault(entry.signature, []).append(entry)
            by_col_sig.setdefault(entry.cargo_cols, {}).setdefault(entry.signature, []).append(
                entry
            )
        self._cargo_by_sig = [by_sig[sig] for sig in sorted(by_sig)]
        self._cargo_by_cols = {
            cc: [sig_map[sig] for sig in sorted(sig_map)]
            for cc, sig_map in sorted(by_col_sig.items())
        }
        self._cargo_col_keys = sorted(self._cargo_by_cols)

    @property
    def theoretical_combinations(self) -> int:
        n_foot = len(self.footer_grid_bank) + len(self.footer_nogrid_bank)
        return len(self.top_bank) * len(self.route_bank) * len(self.cargo_bank) * n_foot

    @staticmethod
    def _density_leaf_bounds(density_bucket: str | None) -> tuple[int, int] | None:
        if density_bucket == "sparse":
            return (1, 22)
        if density_bucket == "medium":
            return (23, 32)
        if density_bucket == "dense":
            return (33, 128)
        return None

    def sample(
        self,
        *,
        form_style: str = "full_ruled",
        has_freight_grid: bool = True,
        density_bucket: str | None = None,
        seed: int = 0,
        max_attempts: int = 300,
        require_cross_group: bool = True,
    ) -> DecodedTopology:
        """Sample one clean cross-group 4-band cover topology verified on the COMPLETE tree.

        Pre-filters band pools by feasible leaf-count bounds for the requested `density_bucket`
        and stratifies cargo sampling across column counts (`_cargo_by_cols`) so neither sparse
        densities nor 6-column cargo structures suffer sampling starvation. Records requested vs.
        effective density explicitly on `last_requested_density`, `last_effective_density`, and
        `last_sample_exhausted_density`.
        """
        rng = random.Random(seed)
        foot_bank = self.footer_grid_bank if has_freight_grid else self.footer_nogrid_bank
        if not (self.top_bank and self.route_bank and self._cargo_by_sig and foot_bank):
            raise RuntimeError(
                f"Empty compositional band bank: top={len(self.top_bank)}, "
                f"route={len(self.route_bank)}, cargo={len(self.cargo_bank)}, foot={len(foot_bank)}"
            )

        self.last_requested_density = density_bucket
        self.last_effective_density = None
        self.last_sample_exhausted_density = False

        # Compute feasible per-bank candidate slices for the requested density bucket so sparse
        # / dense requests hit valid combinations immediately instead of burning 150 random draws.
        bounds = self._density_leaf_bounds(density_bucket)
        top_pool = self.top_bank
        route_pool = self.route_bank
        foot_pool = foot_bank
        if bounds is not None:
            lo_l, hi_l = bounds
            min_t = min(len(b.roles) for b in self.top_bank)
            min_r = min(len(b.roles) for b in self.route_bank)
            min_c = min(len(b.roles) for b in self.cargo_bank)
            min_f = min(len(b.roles) for b in foot_bank)
            max_t = max(len(b.roles) for b in self.top_bank)
            max_r = max(len(b.roles) for b in self.route_bank)
            max_c = max(len(b.roles) for b in self.cargo_bank)
            max_f = max(len(b.roles) for b in foot_bank)
            cand_top = [
                b
                for b in self.top_bank
                if (len(b.roles) + min_r + min_c + min_f <= hi_l)
                and (len(b.roles) + max_r + max_c + max_f >= lo_l)
            ]
            cand_route = [
                b
                for b in self.route_bank
                if (min_t + len(b.roles) + min_c + min_f <= hi_l)
                and (max_t + len(b.roles) + max_c + max_f >= lo_l)
            ]
            cand_foot = [
                b
                for b in foot_bank
                if (min_t + min_r + min_c + len(b.roles) <= hi_l)
                and (max_t + max_r + max_c + len(b.roles) >= lo_l)
            ]
            if cand_top and cand_route and cand_foot:
                top_pool, route_pool, foot_pool = cand_top, cand_route, cand_foot

        strict_density_cutoff = max_attempts // 2
        for attempt in range(max_attempts):
            use_strict_pools = (bounds is not None) and (attempt < strict_density_cutoff)
            t_src = top_pool if use_strict_pools else self.top_bank
            r_src = route_pool if use_strict_pools else self.route_bank
            f_src = foot_pool if use_strict_pools else foot_bank

            b_top = t_src[rng.randrange(len(t_src))]
            b_route = r_src[rng.randrange(len(r_src))]
            # Stratify cargo selection across column counts ~60% of the time (preserving rare
            # 6-column tables!) and across distinct signatures ~40% of the time.
            if self._cargo_col_keys and rng.random() < 0.60:
                col_k = self._cargo_col_keys[rng.randrange(len(self._cargo_col_keys))]
                sig_buckets = self._cargo_by_cols[col_k]
                sig_bucket = sig_buckets[rng.randrange(len(sig_buckets))]
            else:
                sig_bucket = self._cargo_by_sig[rng.randrange(len(self._cargo_by_sig))]
            b_cargo = sig_bucket[rng.randrange(len(sig_bucket))]
            if use_strict_pools and bounds is not None:
                rem_lo = bounds[0] - (len(b_top.roles) + len(b_route.roles) + len(b_cargo.roles))
                rem_hi = bounds[1] - (len(b_top.roles) + len(b_route.roles) + len(b_cargo.roles))
                f_elig = [b for b in f_src if rem_lo <= len(b.roles) <= rem_hi]
                if not f_elig:
                    continue
                b_foot = f_elig[rng.randrange(len(f_elig))]
            else:
                b_foot = f_src[rng.randrange(len(f_src))]

            if require_cross_group and (
                len(
                    {
                        b_top.isolation_group_id,
                        b_route.isolation_group_id,
                        b_cargo.isolation_group_id,
                        b_foot.isolation_group_id,
                    }
                )
                < 2
            ):
                continue

            # Pre-check complete role multiplicity, singleton hygiene & mutual vessel consistency!
            all_roles = Counter((*b_top.roles, *b_route.roles, *b_cargo.roles, *b_foot.roles))
            if any(cnt > GENERATION_ROLE_CAPS.get(role, 1) for role, cnt in all_roles.items()):
                continue
            if all_roles["brand_logo"] > 1 or all_roles["signature"] > 1:
                continue
            if all_roles["notify"] != 1 or all_roles["bl_number"] < 1:
                continue
            if has_freight_grid and all_roles["freight_charges"] == 0:
                continue
            if all_roles["vessel_voyage"] > 0 and (
                all_roles["vessel_only"] > 0 or all_roles["voyage_only"] > 0
            ):
                continue
            # Match real cover port completeness (91/91 real val covers have both ports).
            if all_roles["port_loading"] == 0 or all_roles["port_discharge"] == 0:
                continue
            eff_density = density_bucket_for_leaf_count(sum(all_roles.values()), "cover_bl")
            if (
                density_bucket is not None
                and attempt < strict_density_cutoff
                and eff_density != density_bucket
            ):
                continue

            # Assemble and reindex contiguous leaf indices 0..M-1 + lossless canonicalize!
            merged_roles: list[str] = []
            re_bands = [
                _reindex_node_leaves(b.node, b.roles, merged_roles)
                for b in (b_top, b_route, b_cargo, b_foot)
            ]
            assembled = canonicalize_tree(
                GuillotineNode(
                    kind="V",
                    ratios=(0.28, 0.14, 0.34, 0.24),
                    children=tuple(re_bands),
                )
            )
            eff_final = density_bucket_for_leaf_count(len(merged_roles), "cover_bl")
            topo = DecodedTopology(
                page_role="cover_bl",
                form_style=form_style,
                has_freight_grid=has_freight_grid,
                density_bucket=eff_final,
                cargo_cols=b_cargo.cargo_cols,
                freight_cols=b_foot.freight_cols if has_freight_grid else 0,
                tree=assembled,
                leaf_roles=tuple(merged_roles),
            )
            ok, _errs = validate_generated_topology(
                topo,
                expected_page_role="cover_bl",
                expected_has_freight_grid=has_freight_grid,
            )
            if ok:
                self.last_effective_density = eff_final
                self.last_sample_exhausted_density = bool(
                    density_bucket is not None and eff_final != density_bucket
                )
                return topo

        raise RuntimeError(
            f"Compositional4BandGenerator failed to assemble a cover in {max_attempts} attempts"
        )


__all__ = [
    "BandEntry",
    "Compositional4BandGenerator",
]
