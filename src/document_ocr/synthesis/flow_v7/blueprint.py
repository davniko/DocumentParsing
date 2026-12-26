"""Stage-1 Donor-Free Role-Set Blueprint Sampler built strictly from the training split.

Generates realistic, diverse Bill of Lading role multisets across all five structural
archetypes (`cover_full_ruled_freight`, `cover_full_ruled_no_freight`, `cover_semi_ruled`,
`continuation_rider`, `legal_terms`) without ever touching validation pages or copying
training geometry.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from document_ocr.synthesis.flow_v7.dataset import compute_group_balanced_weights
from document_ocr.synthesis.flow_v7.schema import (
    FORM_STYLE_TO_ID,
    KIND_TO_ID,
    MAX_ROLE_MULTIPLICITY,
    MONETARY_GRID,
    MULTI_INSTANCE_ROLES,
    PAGE_ROLE_TO_ID,
    ROLE_FAMILY_TO_ID,
    ROLE_TO_FAMILY,
    ROLE_TO_ID,
    SEMANTIC_ROLES,
    FlowV7Page,
)

BlueprintArchetype = Literal[
    "cover_full_ruled_freight",
    "cover_full_ruled_no_freight",
    "cover_semi_ruled",
    "continuation_rider",
    "legal_terms",
]

ALL_ARCHETYPES: tuple[BlueprintArchetype, ...] = (
    "cover_full_ruled_freight",
    "cover_full_ruled_no_freight",
    "cover_semi_ruled",
    "continuation_rider",
    "legal_terms",
)

# Optional cover roles eligible for controlled compositional add/drop perturbation
_PERTURBABLE_COVER_ROLES: tuple[str, ...] = (
    "also_notify",
    "booking_ref",
    "brand_logo",
    "carrier_header_info",
    "carrier_receipt",
    "consignee_ref",
    "date_of_issue",
    "declared_value",
    "delivery_agent",
    "document_title",
    "export_refs",
    "final_dest",
    "forwarding_agent",
    "issue_place_date",
    "movement_or_service_type",
    "num_originals",
    "place_delivery",
    "place_of_issue",
    "place_receipt",
    "pre_carriage",
    "scac_code",
    "service_contract",
    "sob_stamp",
    "total_pkgs_or_ctrs_words",
)

# Core roles preserved on cover blueprints so fair clerking always has a complete B/L skeleton
_CORE_REQUIRED_COVER: tuple[str, ...] = (
    "shipper",
    "consignee",
    "notify",
    "bl_number",
    "port_loading",
    "port_discharge",
    "cargo_header",
    "cargo_canvas",
)

# Canonical fallback role lists used ONLY when a tiny unit-test split lacks an archetype bucket
_CANONICAL_ARCHETYPE_ROLES: dict[BlueprintArchetype, tuple[str, ...]] = {
    "cover_full_ruled_freight": (
        "brand_logo",
        "document_title",
        "bl_number",
        "booking_ref",
        "export_refs",
        "shipper",
        "consignee",
        "notify",
        "place_receipt",
        "vessel_voyage",
        "port_loading",
        "port_discharge",
        "place_delivery",
        "cargo_header",
        "cargo_canvas",
        "total_pkgs_or_ctrs_words",
        "freight_charges",
        "freight_payable",
        "freight_totals",
        "legal_prose",
        "num_originals",
        "issue_place_date",
        "signature",
    ),
    "cover_full_ruled_no_freight": (
        "brand_logo",
        "document_title",
        "bl_number",
        "export_refs",
        "shipper",
        "consignee",
        "notify",
        "delivery_agent",
        "vessel_voyage",
        "port_loading",
        "port_discharge",
        "place_delivery",
        "cargo_header",
        "cargo_canvas",
        "carrier_receipt",
        "legal_prose",
        "freight_payable",
        "issue_place_date",
        "signature",
    ),
    "cover_semi_ruled": (
        "brand_logo",
        "document_title",
        "bl_number",
        "shipper",
        "consignee",
        "notify",
        "vessel_voyage",
        "port_loading",
        "port_discharge",
        "place_delivery",
        "cargo_header",
        "cargo_canvas",
        "freight_payable",
        "legal_prose",
        "issue_place_date",
        "signature",
    ),
    "continuation_rider": (
        "brand_logo",
        "document_title",
        "bl_number",
        "page_number",
        "vessel_voyage",
        "cargo_header",
        "cargo_canvas",
        "signature",
    ),
    "legal_terms": (
        "document_title",
        "legal_col_1",
        "legal_col_2",
        "legal_col_3",
        "page_number",
    ),
}


@dataclass(frozen=True)
class RoleBlueprint:
    """Donor-free Stage-1 role multiset & page controls conditioning `FlowV7DiT`."""

    blueprint_id: str
    archetype: BlueprintArchetype
    roles: tuple[str, ...]
    page_role: str
    form_style: str | None
    has_freight_table: bool | None
    used_canonical_prior: bool = False
    region_kinds: tuple[str | None, ...] = ()


_Slot = tuple[str, str | None]


def _observed_slots(page: FlowV7Page) -> tuple[_Slot, ...]:
    # Keep each occurrence paired with its own local kind through edits and shuffling.
    return tuple(
        (SEMANTIC_ROLES[reg.role_id - 1], reg.region_kind)
        for reg in page.regions
        if reg.role_id > 0
    )


class RoleSetBlueprintSampler:
    """Group-balanced empirical + compositional role-set sampler fitted strictly on train pages."""

    def __init__(
        self,
        train_pages: list[FlowV7Page],
        *,
        group_balance_alpha: float = 0.75,
    ) -> None:
        if not train_pages:
            raise ValueError("RoleSetBlueprintSampler requires a non-empty train_pages list")

        self._pools: dict[BlueprintArchetype, list[tuple[_Slot, ...]]] = {
            arch: [] for arch in ALL_ARCHETYPES
        }
        self._pool_pages: dict[BlueprintArchetype, list[FlowV7Page]] = {
            arch: [] for arch in ALL_ARCHETYPES
        }
        self._optional_role_probs: dict[str, float] = {}

        cover_count = 0
        opt_hits: Counter[str] = Counter()

        for page in train_pages:
            slots = _observed_slots(page)
            if len(slots) < 3:
                continue
            role_set = {role for role, _ in slots}
            if page.logical_index == 0 or page.page_role_id == PAGE_ROLE_TO_ID["cover_bl"]:
                cover_count += 1
                for opt in _PERTURBABLE_COVER_ROLES:
                    if opt in role_set:
                        opt_hits[opt] += 1
                # Require reasonably rich covers (>= 10 observed roles) for clean Stage-1 blueprints
                if len(slots) >= 10:
                    has_fr = (
                        page.has_freight_ctrl_id == 2
                        or ("freight_charges", "freight_table") in slots
                    )
                    if page.form_style_id == FORM_STYLE_TO_ID["semi_ruled_horiz"]:
                        self._pools["cover_semi_ruled"].append(slots)
                        self._pool_pages["cover_semi_ruled"].append(page)
                    elif has_fr:
                        self._pools["cover_full_ruled_freight"].append(slots)
                        self._pool_pages["cover_full_ruled_freight"].append(page)
                    else:
                        self._pools["cover_full_ruled_no_freight"].append(slots)
                        self._pool_pages["cover_full_ruled_no_freight"].append(page)
            elif page.page_role_id == PAGE_ROLE_TO_ID["legal_terms"] or (
                {"legal_col_1", "legal_col_2"} & role_set
            ):
                self._pools["legal_terms"].append(slots)
                self._pool_pages["legal_terms"].append(page)
            else:
                self._pools["continuation_rider"].append(slots)
                self._pool_pages["continuation_rider"].append(page)

        # Backfill semi-ruled cover pool from general covers if very sparse in a tiny split
        self._pool_weights: dict[BlueprintArchetype, np.ndarray] = {}
        for arch in ALL_ARCHETYPES:
            pages_a = self._pool_pages[arch]
            if pages_a:
                self._pool_weights[arch] = compute_group_balanced_weights(
                    pages_a, alpha=group_balance_alpha
                )
            else:
                self._pool_weights[arch] = np.array([], dtype=np.float64)

        denom = max(1, cover_count)
        for opt in _PERTURBABLE_COVER_ROLES:
            self._optional_role_probs[opt] = float(opt_hits[opt]) / denom

    @property
    def pool_sizes(self) -> dict[str, int]:
        return {arch: len(self._pools[arch]) for arch in ALL_ARCHETYPES}

    def sample_one(
        self,
        archetype: BlueprintArchetype,
        *,
        rng: np.random.Generator,
        blueprint_id: str,
        perturb: bool = True,
        max_regions: int = 34,
    ) -> RoleBlueprint:
        """Draw one donor-free `RoleBlueprint` for the requested archetype."""
        pool = self._pools[archetype]
        used_canonical = False
        source_freight = 0
        if pool:
            idx = int(rng.choice(len(pool), p=self._pool_weights[archetype]))
            slots = list(pool[idx])
            source_freight = self._pool_pages[archetype][idx].has_freight_ctrl_id
        elif archetype == "cover_semi_ruled" and (
            self._pools["cover_full_ruled_no_freight"] or self._pools["cover_full_ruled_freight"]
        ):
            donor_arch: BlueprintArchetype = (
                "cover_full_ruled_no_freight"
                if self._pools["cover_full_ruled_no_freight"]
                else "cover_full_ruled_freight"
            )
            idx = int(rng.choice(len(self._pools[donor_arch]), p=self._pool_weights[donor_arch]))
            slots = list(self._pools[donor_arch][idx])
            source_freight = self._pool_pages[donor_arch][idx].has_freight_ctrl_id
        else:
            slots = [(role, None) for role in _CANONICAL_ARCHETYPE_ROLES[archetype]]
            used_canonical = True

        # A requested positive or negative grid intervention applies only to
        # that synthetic blueprint. Other archetypes retain unknown controls.
        has_freight: bool | None = (None, False, True)[source_freight]
        if archetype == "cover_full_ruled_freight":
            page_role = "cover_bl"
            form_style: str | None = "full_ruled"
            has_freight = True
        elif archetype == "cover_full_ruled_no_freight":
            page_role = "cover_bl"
            form_style = "full_ruled"
            has_freight = False
        elif archetype == "cover_semi_ruled":
            page_role = "cover_bl"
            form_style = "semi_ruled_horiz"
        elif archetype == "continuation_rider":
            page_role = "continuation_rider"
            form_style = "semi_ruled_horiz" if rng.random() < 0.45 else "full_ruled"
        else:
            page_role = "legal_terms"
            form_style = None

        role_set = {role for role, _ in slots}
        if page_role == "cover_bl":
            # Guarantee core B/L cover fields & align freight roles with has_freight_table
            for req in _CORE_REQUIRED_COVER:
                if req not in role_set:
                    slots.append((req, None))
                    role_set.add(req)
            if not ({"vessel_voyage", "vessel_only"} & role_set):
                slots.append(("vessel_voyage", None))
                role_set.add("vessel_voyage")

            if has_freight is True and not any(
                role == "freight_charges" and MONETARY_GRID.get(kind) is not False
                for role, kind in slots
            ):
                # Preserve a separate payment panel/list if one was supplied.
                slots.append(("freight_charges", "freight_table"))
                role_set.add("freight_charges")

            if perturb:
                # Compositional perturbation: 1..3 independent add/drop edits on optional roles
                n_edits = int(rng.integers(1, 4))
                candidates = list(_PERTURBABLE_COVER_ROLES)
                rng.shuffle(candidates)
                for cand in candidates[:n_edits]:
                    if cand in role_set:
                        # Drop one instance of optional role
                        slots.pop(next(i for i, (role, _) in enumerate(slots) if role == cand))
                        role_set = {role for role, _ in slots}
                    else:
                        p_add = max(0.15, min(0.85, self._optional_role_probs.get(cand, 0.25)))
                        if rng.random() < p_add and (
                            cand not in role_set or cand in MULTI_INSTANCE_ROLES
                        ):
                            slots.append((cand, None))
                            role_set.add(cand)

        elif page_role == "continuation_rider":
            for req in ("bl_number", "cargo_canvas"):
                if req not in role_set:
                    slots.append((req, None))
                    role_set.add(req)
            if "cargo_header" not in role_set and rng.random() < 0.75:
                slots.append(("cargo_header", None))

        # Cap extreme lengths cleanly & shuffle slot order (tests permutation equivariance)
        if len(slots) > max_regions:
            keep = (*_CORE_REQUIRED_COVER, "freight_charges")
            kept_core = [slot for slot in slots if slot[0] in keep]
            rest = [slot for slot in slots if slot[0] not in keep]
            rng.shuffle(rest)
            slots = kept_core + rest[: max(0, max_regions - len(kept_core))]

        rng.shuffle(slots)
        roles, kinds = zip(*slots, strict=True)
        return RoleBlueprint(
            blueprint_id=blueprint_id,
            archetype=archetype,
            roles=roles,
            region_kinds=kinds,
            page_role=page_role,
            form_style=form_style,
            has_freight_table=has_freight,
            used_canonical_prior=used_canonical,
        )

    def sample_stratified_suite(
        self,
        *,
        n_total: int = 20,
        seed: int = 7101,
        perturb: bool = True,
    ) -> list[RoleBlueprint]:
        """Sample a balanced showcase across all 5 form archetypes for Gate 1B & visual gallery."""
        if n_total <= 0:
            raise ValueError(f"n_total must be positive, got {n_total}")
        rng = np.random.default_rng(seed)
        # Proportions: 30% full_ruled+freight, 25% full_ruled_no_freight, 20% semi_ruled,
        # 15% continuation_rider, 10% legal_terms (minimum 1 of each when n_total >= 5)
        weights = [0.30, 0.25, 0.20, 0.15, 0.10]
        counts = [max(1, round(n_total * w)) for w in weights] if n_total >= 5 else [0] * 5
        if n_total < 5:
            for i in range(n_total):
                counts[i] += 1
        while sum(counts) > n_total:
            idx = int(np.argmax(counts))
            counts[idx] -= 1
        while sum(counts) < n_total:
            counts[0] += 1

        out: list[RoleBlueprint] = []
        seq = 0
        for arch, cnt in zip(ALL_ARCHETYPES, counts, strict=True):
            for k in range(cnt):
                seq += 1
                out.append(
                    self.sample_one(
                        arch,
                        rng=rng,
                        blueprint_id=f"bp_{seq:03d}_{arch}_{k + 1:02d}",
                        perturb=perturb,
                    )
                )
        return out


def blueprints_to_conditioning_tensors(
    blueprints: list[RoleBlueprint],
    *,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Convert `RoleBlueprint` items into padded conditioning tensors for `sample_flow_v7_heun`."""
    if not blueprints:
        raise ValueError("blueprints must be non-empty")
    bsz = len(blueprints)
    max_m = max(len(bp.roles) for bp in blueprints)

    # Pack all four aligned token fields before transfer, avoiding per-slot
    # device writes and one extra device transfer per blueprint for the kinds.
    tokens = np.zeros((4, bsz, max_m), dtype=np.int64)
    tokens[3].fill(1)
    controls = np.zeros((3, bsz), dtype=np.int64)

    for b, bp in enumerate(blueprints):
        controls[0, b] = PAGE_ROLE_TO_ID[bp.page_role]
        controls[1, b] = FORM_STYLE_TO_ID[bp.form_style] if bp.form_style is not None else 0
        if bp.has_freight_table is True:
            controls[2, b] = 2
        elif bp.has_freight_table is False:
            controls[2, b] = 1

        counts = Counter(bp.roles)
        kinds = bp.region_kinds or (None,) * len(bp.roles)
        if len(kinds) != len(bp.roles):
            raise ValueError("Mismatched role and kind counts in blueprint")
        for i, role_name in enumerate(bp.roles):
            if role_name not in ROLE_TO_ID:
                raise ValueError(
                    f"Unknown semantic role in blueprint {bp.blueprint_id}: {role_name}"
                )
            kind = kinds[i]
            if kind is not None and kind not in KIND_TO_ID:
                raise ValueError(f"Unknown region kind in blueprint: {kind}")
            tokens[0, b, i] = ROLE_TO_ID[role_name]
            fam = ROLE_TO_FAMILY.get(role_name)
            tokens[1, b, i] = ROLE_FAMILY_TO_ID[fam] if fam is not None else 0
            tokens[2, b, i] = KIND_TO_ID[kind] if kind is not None else 0
            tokens[3, b, i] = min(MAX_ROLE_MULTIPLICITY, counts[role_name])

    role_ids, role_family_ids, kind_ids, role_mult = torch.as_tensor(tokens, device=device)
    page_role_ids, form_style_ids, has_freight_ctrl_ids = torch.as_tensor(controls, device=device)
    return {
        "active_mask": role_ids != 0,
        "role_ids": role_ids,
        "role_family_ids": role_family_ids,
        "kind_ids": kind_ids,
        "role_mult": role_mult,
        "page_role_ids": page_role_ids,
        "form_style_ids": form_style_ids,
        "has_freight_ctrl_ids": has_freight_ctrl_ids,
    }
