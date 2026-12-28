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
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

from document_ocr.synthesis.flow_v8.grammar import (
    GENERATION_ROLE_CAPS,
    OCCUPIED_UNKNOWN_ROLE,
    DecodedTopology,
    canonical_tree_signature,
    density_bucket_for_leaf_count,
    resolve_count,
    validate_generated_topology,
)
from document_ocr.synthesis.flow_v8.schema import (
    CompiledPageRecord,
    GuillotineNode,
    TableTrackEvidence,
)
from document_ocr.synthesis.flow_v8.tree_codec import canonicalize_tree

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
_COVER_DENSITY_BOUNDS = {"sparse": (1, 22), "medium": (23, 32), "dense": (33, 128)}
_CARGO_ROLES: frozenset[str] = frozenset({"cargo_header", "cargo_canvas"})
# A named field in two independently drawn bands can acquire two competing
# owners. Generic boxes and legal paragraphs carry many unrelated contents.
_NAMED_REPEATS = frozenset(
    role
    for role, limit in GENERATION_ROLE_CAPS.items()
    if limit > 1
    and role not in {"other_static_box", "other_route_box", "other_ref_box", "legal_prose"}
)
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
    cargo_cols: int | None
    freight_cols: int | None
    signature: str
    cargo_cols_source: str = "unknown"
    freight_cols_source: str = "unknown"
    has_leading_spacer: bool = False


def _band_count(track: TableTrackEvidence, *, absent: bool = False) -> tuple[int | None, str]:
    """Record the source of the sampled shape separately from the training constraint."""
    condition = resolve_count(track, absent=absent)
    if track.exact_count is not None:
        return condition.count, "exact"
    if track.corroborated_count is not None:
        # A grouped count can determine the shape while the loss stays right-censored.
        return condition.count, "corroborated"
    if condition.lower_bound is not None:
        return condition.count, "lower_bound"
    if absent:
        return condition.count, "absent"
    return condition.count, condition.source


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


def _owner_pattern(role: str, bands: Sequence[Sequence[str]]) -> tuple[int, ...]:
    """Band indices in top, route, cargo, footer order, preserving multiplicity."""
    return tuple(i for i, band in enumerate(bands) for _ in range(band.count(role)))


@dataclass(frozen=True, slots=True)
class _DensityPools:
    """Ordered choices for one (freight state, density) request."""

    tops: list[BandEntry]
    routes: list[BandEntry]
    footers_by_prefix: dict[int, list[list[BandEntry]]]


class Compositional4BandGenerator:
    """Cross-group 4-band compositional cover topology generator (Mode B control)."""

    def __init__(self, train_covers: Sequence[CompiledPageRecord]) -> None:
        self.top_bank: list[BandEntry] = []
        self.route_bank: list[BandEntry] = []
        self.cargo_bank: list[BandEntry] = []
        self.footer_grid_bank: list[BandEntry] = []
        self.footer_nogrid_bank: list[BandEntry] = []
        self._repeat_owners: set[tuple[str, tuple[int, ...]]] = set()
        self._footer_nogrid_by_sig: list[list[BandEntry]] = []
        self._cargo_by_sig: list[list[BandEntry]] = []
        self._cargo_by_cols: dict[int, list[list[BandEntry]]] = {}
        self._cargo_col_keys: list[int] = []
        self.last_requested_density: str | None = None
        self.last_effective_density: str | None = None
        self.last_sample_exhausted_density: bool = False
        self._build_banks(train_covers)
        self._density_pools: dict[tuple[bool, str], _DensityPools] = {}
        for grid, footers in ((True, self.footer_grid_bank), (False, self.footer_nogrid_bank)):
            if self.top_bank and self.route_bank and self._cargo_by_sig and footers:
                for density, bounds in _COVER_DENSITY_BOUNDS.items():
                    self._density_pools[grid, density] = self._index_choices(grid, bounds)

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
            leaf_roles = [leaf.structural_role for leaf in rec.leaves]
            unresolved = OCCUPIED_UNKNOWN_ROLE in leaf_roles
            repeats = {
                role for role, n in Counter(leaf_roles).items() if n > 1 and role in _NAMED_REPEATS
            }
            if unresolved and not repeats:
                continue
            canon = canonicalize_tree(rec.tree)
            if canon.kind != "V" or len(canon.children) < 3:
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

            # A local ownership precedent needs a corroborated role at each
            # occurrence, even if an unrelated field on that page is disputed.
            # Such a page supplies no donor bands to the generator.
            if repeats:
                cuts = (0, route_start, c_start, c_end + 1, len(child_roles))
                bands = [
                    [r for child in child_roles[lo:hi] for r in child] for lo, hi in pairwise(cuts)
                ]
                for leaf, role in zip(rec.leaves, leaf_roles, strict=True):
                    if role in repeats and leaf.role_provenance_tier not in (
                        "reader_agreed",
                        "v2_granted",
                    ):
                        repeats.remove(role)
                for role in repeats:
                    self._repeat_owners.add((role, _owner_pattern(role, bands)))
            if unresolved:
                continue

            top_children = pre_children[:route_start]
            route_children = pre_children[route_start:]

            has_fr = (
                rec.has_freight_table_v2
                if rec.has_freight_table_v2 is not None
                else rec.has_freight_table_proposal
            )
            c_cols, c_src = _band_count(rec.cargo_table)
            f_cols, f_src = _band_count(rec.freight_table, absent=has_fr is False)

            def _pack(
                sub_nodes: list[GuillotineNode],
                bank_name: str,
                bank: list[BandEntry],
                *,
                roles_src: list[str] = leaf_roles,
                iso_id: str = rec.isolation_group_id,
                fr_flag: bool | None = has_fr,
                cc: int | None = c_cols,
                fc: int | None = f_cols,
                cc_src: str = c_src,
                fc_src: str = f_src,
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
                lead_sp = bool(
                    reindexed.kind in ("V", "H")
                    and reindexed.children
                    and reindexed.children[0].kind == "spacer"
                )
                bank.append(
                    BandEntry(
                        node=reindexed,
                        roles=tuple(roles_out),
                        isolation_group_id=iso_id,
                        has_freight_grid=fr_flag,
                        cargo_cols=cc,
                        freight_cols=fc,
                        signature=sig,
                        cargo_cols_source=cc_src,
                        freight_cols_source=fc_src,
                        has_leading_spacer=lead_sp,
                    )
                )

            # Enforce single cargo_header hygiene & observed column provenance inside cargo_bank,
            # pure routing inside route_bank, and complete core parties + bl_number inside top_bank.
            c_roles_flat = [r for i in range(c_start, c_end + 1) for r in child_roles[i]]
            if (
                c_roles_flat.count("cargo_canvas") == 1
                and c_roles_flat.count("cargo_header") <= 1
                and c_cols is not None
                and c_cols >= 2
            ):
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
            if has_fr is True and f_cols is not None and f_cols >= 2:
                _pack(post_children, "footer_grid", self.footer_grid_bank)
            elif has_fr is False:
                _pack(post_children, "footer_nogrid", self.footer_nogrid_bank)

        # Group cargo bands BOTH by exact signature AND by `(cargo_cols, signature)` so every
        # feasible column count (including 6-column cargo tables!) receives balanced sampling mass
        # rather than starving rare column counts to ~0.3%.
        by_sig: dict[str, list[BandEntry]] = {}
        by_col_sig: dict[int, dict[str, list[BandEntry]]] = {}
        for entry in self.cargo_bank:
            if entry.cargo_cols is None:
                continue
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

        # De-concentrate non-grid footers across distinct signatures so the 2 high-frequency
        # leading-spacer suffixes cannot swallow >50% of non-grid covers!
        fn_by_sig: dict[str, list[BandEntry]] = {}
        for entry in self.footer_nogrid_bank:
            fn_by_sig.setdefault(entry.signature, []).append(entry)
        self._footer_nogrid_by_sig = [fn_by_sig[sig] for sig in sorted(fn_by_sig)]

    @property
    def theoretical_combinations(self) -> int:
        n_foot = len(self.footer_grid_bank) + len(self.footer_nogrid_bank)
        return len(self.top_bank) * len(self.route_bank) * len(self.cargo_bank) * n_foot

    def _index_choices(self, grid: bool, bounds: tuple[int, int]) -> _DensityPools:
        """Reuse the same feasible slices across retries, preserving donor and RNG order."""
        foot = self.footer_grid_bank if grid else self.footer_nogrid_bank
        banks = (self.top_bank, self.route_bank, self.cargo_bank, foot)
        minimum = [min(len(b.roles) for b in bank) for bank in banks]
        maximum = [max(len(b.roles) for b in bank) for bank in banks]
        lo, hi = bounds

        def feasible(index: int) -> list[BandEntry]:
            need = lo - (sum(maximum) - maximum[index])
            capacity = hi - (sum(minimum) - minimum[index])
            return [b for b in banks[index] if need <= len(b.roles) <= capacity]

        # A non-grid footer is drawn first by signature, then by donor.
        # A grid footer is drawn uniformly among all length-compatible entries.
        buckets = [foot] if grid else self._footer_nogrid_by_sig
        by_prefix: dict[int, list[list[BandEntry]]] = {}
        for used in range(sum(minimum[:3]), min(hi, sum(maximum[:3])) + 1):
            groups = [[b for b in group if lo <= used + len(b.roles) <= hi] for group in buckets]
            by_prefix[used] = [group for group in groups if group]
        return _DensityPools(
            feasible(0) or self.top_bank, feasible(1) or self.route_bank, by_prefix
        )

    def sample(
        self,
        *,
        form_style: str = "full_ruled",
        has_freight_grid: bool = True,
        density_bucket: str | None = None,
        seed: int = 0,
        max_attempts: int = 300,
        require_cross_group: bool = True,
        require_vessel: bool = True,
        observe_draw: Callable[[int, DecodedTopology | None, list[str]], None] | None = None,
    ) -> DecodedTopology:
        """Sample one clean cross-group 4-band cover topology verified on the COMPLETE tree.

        Pre-filters band pools by feasible leaf-count bounds for the requested `density_bucket`
        and stratifies cargo sampling across column counts (`_cargo_by_cols`) so neither sparse
        densities nor 6-column cargo structures suffer sampling starvation. Records requested vs.
        effective density explicitly on `last_requested_density`, `last_effective_density`, and
        `last_sample_exhausted_density`. The optional observer receives one-based attempts,
        with no fabricated topology for joins rejected before assembly.
        """

        def reject(index: int, reason: str) -> None:
            if observe_draw is not None:
                observe_draw(index + 1, None, [reason])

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

        if density_bucket is not None and density_bucket not in _COVER_DENSITY_BOUNDS:
            raise ValueError(f"Unknown cover density bucket: {density_bucket!r}")
        pools = self._density_pools[has_freight_grid, density_bucket] if density_bucket else None
        all_footers = [foot_bank] if has_freight_grid else self._footer_nogrid_by_sig
        strict_density_cutoff = max_attempts // 2
        for attempt in range(max_attempts):
            strict = pools if attempt < strict_density_cutoff else None
            t_src = strict.tops if strict else self.top_bank
            r_src = strict.routes if strict else self.route_bank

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
            eligible = all_footers
            if strict:
                used = len(b_top.roles) + len(b_route.roles) + len(b_cargo.roles)
                eligible = strict.footers_by_prefix.get(used, [])
                if not eligible:
                    reject(attempt, "assembly:density_no_footer")
                    continue
            group = eligible[0] if has_freight_grid else eligible[rng.randrange(len(eligible))]
            b_foot = group[rng.randrange(len(group))]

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
                reject(attempt, "assembly:isolation_group")
                continue

            # Preserve repeated fields inside an intact donor band (for
            # example, multiple signature cells). Across seams, require the
            # same ownership pattern on an observed training cover.
            all_roles = Counter((*b_top.roles, *b_route.roles, *b_cargo.roles, *b_foot.roles))
            if any(cnt > GENERATION_ROLE_CAPS.get(role, 1) for role, cnt in all_roles.items()):
                reject(attempt, "assembly:role_cap")
                continue
            if all_roles["notify"] != 1 or all_roles["bl_number"] < 1:
                reject(attempt, "assembly:notify_or_bill")
                continue
            if has_freight_grid and all_roles["freight_charges"] == 0:
                reject(attempt, "assembly:missing_freight")
                continue
            if all_roles["vessel_voyage"] > 0 and (
                all_roles["vessel_only"] > 0 or all_roles["voyage_only"] > 0
            ):
                reject(attempt, "assembly:vessel_conflict")
                continue
            # Fix 25/256 lost Mode B vessel slots: require vessel_voyage OR vessel_only on cover!
            if require_vessel and (
                all_roles["vessel_voyage"] == 0 and all_roles["vessel_only"] == 0
            ):
                reject(attempt, "assembly:missing_vessel")
                continue
            # Match real cover port completeness (91/91 real val covers have both ports).
            if all_roles["port_loading"] == 0 or all_roles["port_discharge"] == 0:
                reject(attempt, "assembly:missing_port")
                continue
            bands = (b_top.roles, b_route.roles, b_cargo.roles, b_foot.roles)
            if not self._owners_compatible(all_roles, bands):
                reject(attempt, "assembly:cross_band_owner")
                continue
            eff_density = density_bucket_for_leaf_count(sum(all_roles.values()), "cover_bl")
            if (
                density_bucket is not None
                and attempt < strict_density_cutoff
                and eff_density != density_bucket
            ):
                reject(attempt, "assembly:density_mismatch")
                continue

            # Top starts at zero as in its bank. It is already immutable and
            # indexed in traversal order, so only later bands need offsets.
            merged_roles = list(b_top.roles)
            re_bands = [b_top.node]
            for b in (b_route, b_cargo, b_foot):
                re_bands.append(_reindex_node_leaves(b.node, b.roles, merged_roles))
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
            ok, errors = validate_generated_topology(
                topo,
                expected_page_role="cover_bl",
                expected_has_freight_grid=has_freight_grid,
            )
            if observe_draw is not None:
                observe_draw(attempt + 1, topo, errors)
            if ok:
                self.last_effective_density = eff_final
                self.last_sample_exhausted_density = bool(
                    density_bucket is not None and eff_final != density_bucket
                )
                return topo

        raise RuntimeError(
            f"Compositional4BandGenerator failed to assemble a cover in {max_attempts} attempts"
        )

    def _owners_compatible(self, counts: Counter[str], bands: Sequence[Sequence[str]]) -> bool:
        for role, n in counts.items():
            if n > 1 and role in _NAMED_REPEATS:
                pattern = _owner_pattern(role, bands)
                if pattern[0] != pattern[-1] and (role, pattern) not in self._repeat_owners:
                    return False
        return True


__all__ = [
    "BandEntry",
    "Compositional4BandGenerator",
]
