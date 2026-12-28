"""Stage 3: Multi-Page Packet Assembler for Flow V8 (Guillotine-R38).

Assembles coherent multi-page Bill of Lading packets (`cover_bl` + `0..K` continuation/hybrid
riders + optional `legal_terms` reverse sheet) sharing ONE immutable `CarrierIdentity`, shared
`form_style`, consistent page paper `aspect_ratio`, and sequential `PAGE k OF N` numbering, while
allowing each continuation rider to draw its own independent Flow-V8 cargo table column geometry.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import torch

from document_ocr.synthesis.flow_v8.compiler import load_compiled_v8_split
from document_ocr.synthesis.flow_v8.compositional import Compositional4BandGenerator
from document_ocr.synthesis.flow_v8.flow_model import (
    SubtreeFlowDiTConfig,
    SubtreeGuillotineFlowDiT,
    sample_flow_v8_heun,
)
from document_ocr.synthesis.flow_v8.grammar import DecodedTopology, density_bucket_for_leaf_count
from document_ocr.synthesis.flow_v8.physical_form import (
    MIN_CARGO_CANVAS_HEIGHT,
    MIN_CARGO_CANVAS_WIDTH,
    NORMALIZED_SIZE_TOLERANCE,
    PhysicalFormPrior,
    fit_physical_form_prior,
    primary_cargo_region,
)
from document_ocr.synthesis.flow_v8.renderer import (
    RenderPageBlueprint,
    RenderRegionSpec,
    cargo_header_covers_plan,
    freight_grid_owner,
)
from document_ocr.synthesis.flow_v8.repro import (
    CoverAttempt,
    PacketDispositionRecord,
    PacketDispositionTrace,
    PinnedFlowBundle,
    TopologyDraw,
    derive_sub_rng,
    resolve_pinned_flow_bundle,
)
from document_ocr.synthesis.flow_v8.schema import CarrierIdentity
from document_ocr.synthesis.flow_v8.topo_lm import (
    TreeTopologyLM,
    load_tree_topology_lm,
    sample_topology_lm,
)
from document_ocr.synthesis.flow_v8.trainer import (
    blueprint_from_flow_sample,
    pack_topologies_to_inference_batch,
)
from document_ocr.synthesis.vector_pdf.schema import PdfFontFamily

TopologyMode = Literal["mode_a_lm", "mode_b_compositional"]
RiderRole = Literal["continuation_rider", "hybrid_rider"]

_FONT_STYLE_PAIRS: tuple[tuple[PdfFontFamily, PdfFontFamily, PdfFontFamily, PdfFontFamily], ...] = (
    ("Helvetica", "Helvetica-Bold", "Courier", "Courier-Bold"),
    ("Helvetica", "Helvetica-Bold", "Helvetica", "Helvetica-Bold"),
    ("Times-Roman", "Times-Bold", "Courier", "Courier-Bold"),
    ("Times-Roman", "Times-Bold", "Helvetica", "Helvetica-Bold"),
    ("Helvetica", "Helvetica-Bold", "Times-Roman", "Times-Bold"),
)

_ACCENT_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.07, 0.21, 0.39),
    (0.08, 0.28, 0.24),
    (0.14, 0.14, 0.18),
    (0.32, 0.11, 0.12),
    (0.10, 0.18, 0.30),
    (0.18, 0.22, 0.10),
    (0.16, 0.16, 0.16),
    (0.05, 0.15, 0.28),
)


@dataclass(frozen=True, slots=True)
class PacketRequest:
    """Typed specification for one multi-page Flow V8 blank packet."""

    packet_id: str
    carrier: CarrierIdentity
    form_style: str = "full_ruled"
    has_freight_grid: bool = True
    density_bucket: str = "medium"
    n_riders: int = 0
    rider_role: RiderRole = "continuation_rider"
    include_legal: bool = False
    n_legal_pages: int = 0
    duplex_legal_after_cover: bool = False
    populate_planned_riders: bool = False
    topology_mode: TopologyMode = "mode_a_lm"
    seed: int = 0

    def effective_n_legal(self) -> int:
        return self.n_legal_pages if self.n_legal_pages > 0 else (1 if self.include_legal else 0)


@dataclass(frozen=True, slots=True)
class MultiPagePacketBlueprint:
    """Coherent multi-page Bill of Lading blueprint sharing identity, style, and paper geometry."""

    packet_id: str
    carrier: CarrierIdentity
    form_style: str
    has_freight_grid: bool
    aspect_ratio: float
    topology_mode: TopologyMode
    cover: RenderPageBlueprint
    riders: tuple[RenderPageBlueprint, ...] = ()
    legal_page: RenderPageBlueprint | None = None
    extra_legal_pages: tuple[RenderPageBlueprint, ...] = ()
    duplex_legal_after_cover: bool = False
    populate_planned_riders: bool = False

    def legal_pages(self) -> tuple[RenderPageBlueprint, ...]:
        if self.legal_page is None:
            return self.extra_legal_pages
        return (self.legal_page, *self.extra_legal_pages)

    @property
    def total_pages(self) -> int:
        return 1 + len(self.riders) + len(self.legal_pages())

    def all_pages(self) -> tuple[RenderPageBlueprint, ...]:
        """Return ordered pages with exact sequential `page_number` and `total_pages`.

        Supports authentic real-B/L duplex reverse-sheet interleaving (`[cover, legal_1, rider_1,
        legal_2, rider_2, ...]`) when `duplex_legal_after_cover=True`.
        """
        legals = list(self.legal_pages())
        riders = list(self.riders)
        pages: list[RenderPageBlueprint] = [self.cover]
        if self.duplex_legal_after_cover and legals:
            # Interleave reverse-side T&C sheets after cover and subsequent sheets (Real-149 duplex)
            pages.append(legals.pop(0))
            for r_pg in riders:
                pages.append(r_pg)
                if legals:
                    pages.append(legals.pop(0))
            pages.extend(legals)
        else:
            pages.extend(riders)
            pages.extend(legals)
        total = len(pages)
        return tuple(
            replace(
                pg,
                page_number=idx + 1,
                total_pages=total,
                aspect_ratio=self.aspect_ratio,
                form_style=self.form_style if pg.page_role != "legal_terms" else pg.form_style,
            )
            for idx, pg in enumerate(pages)
        )

    def with_appended_rider(self, rider: RenderPageBlueprint) -> MultiPagePacketBlueprint:
        """Return a new packet with an additional rider page inserted cleanly."""
        aligned_rider = replace(rider, aspect_ratio=self.aspect_ratio)
        new_riders = (*self.riders, aligned_rider)
        legals = self.legal_pages()
        total = 1 + len(new_riders) + len(legals)
        cover_upd = replace(self.cover, page_number=1, total_pages=total)
        riders_upd = tuple(
            replace(r, page_number=idx + 2, total_pages=total, aspect_ratio=self.aspect_ratio)
            for idx, r in enumerate(new_riders)
        )
        legal_upd = (
            replace(
                self.legal_page,
                page_number=total,
                total_pages=total,
                aspect_ratio=self.aspect_ratio,
            )
            if self.legal_page is not None
            else None
        )
        extra_leg_upd = tuple(
            replace(lp, page_number=total, total_pages=total, aspect_ratio=self.aspect_ratio)
            for lp in self.extra_legal_pages
        )
        return MultiPagePacketBlueprint(
            packet_id=self.packet_id,
            carrier=self.carrier,
            form_style=self.form_style,
            has_freight_grid=self.has_freight_grid,
            aspect_ratio=self.aspect_ratio,
            topology_mode=self.topology_mode,
            cover=cover_upd,
            riders=riders_upd,
            legal_page=legal_upd,
            extra_legal_pages=extra_leg_upd,
            duplex_legal_after_cover=self.duplex_legal_after_cover,
            populate_planned_riders=self.populate_planned_riders,
        )


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:36] or "carrier"


def carrier_identity_from_r35_scenario(
    target: Mapping[str, Any],
    render_options: Mapping[str, Any],
    render_meta: Mapping[str, Any],
    *,
    seed: int,
) -> CarrierIdentity:
    """Derive ONE packet-immutable `CarrierIdentity` strictly coherent with the R35 scenario.

    Guarantees ZERO `carrier_null_contradiction` failures: when `target["transport"]["carrierName"]`
    is absent or None, produces an explicit `is_unbranded=True` identity emitting zero carrier
    branding, logos, headers, or branded sidebars on Page 0.
    """
    rng = random.Random(seed ^ 0x51A7E3)
    cap_f, cap_b, ent_f, ent_b = _FONT_STYLE_PAIRS[rng.randrange(len(_FONT_STYLE_PAIRS))]
    accent = _ACCENT_PALETTE[rng.randrange(len(_ACCENT_PALETTE))]
    form_rev = str(render_options.get("form_version_footer") or "").strip() or (
        f"FORM BL-2026-R{rng.randint(1, 9)}"
    )

    transport = target.get("transport") or {}
    carrier_name_raw = transport.get("carrierName") if isinstance(transport, Mapping) else None
    carrier_name = str(carrier_name_raw).strip() if carrier_name_raw else ""
    carrier_code_raw = transport.get("carrierCode") if isinstance(transport, Mapping) else None
    scac = str(carrier_code_raw).strip().upper() if carrier_code_raw else ""

    if not carrier_name:
        return CarrierIdentity(
            carrier_id=f"unbranded_{seed % 997}",
            carrier_name="",
            short_brand="",
            scac=scac,
            hq_line1="",
            hq_line2="",
            agent_name="AS AGENT",
            form_rev_code=form_rev,
            sidebar_notice="",
            accent_rgb=accent,
            caption_font=cap_f,
            caption_bold_font=cap_b,
            entry_font=ent_f,
            entry_bold_font=ent_b,
            is_unbranded=True,
        )

    unbranded_logo = bool(render_options.get("unbranded_logo_only"))
    carrier_placement_style = str(render_options.get("carrier_placement_style") or "").strip()
    if not carrier_placement_style:
        carrier_placement_style = (
            "signature_only"
            if bool(render_options.get("carrier_in_signature_only"))
            else "header_and_sig"
        )
    hq_line = (
        str(render_options.get("carrier_hq_line") or "").strip()
        if render_options.get("show_carrier_hq_distractor")
        else ""
    )
    footer_contact = str(render_options.get("footer_carrier_contact") or "").strip()
    words = carrier_name.split()

    # Honor sampler's `carrier_placement_style` faithfully so top banner vs footer legal entity
    # distribution matches real maritime B/Ls (brand_logo_plus_sig_legal, signature_only,
    # header_only, header_and_sig) without ever mutating the target carrierName!
    _legal_suffixes = frozenset(
        {
            "LTD",
            "LTD.",
            "LIMITED",
            "LLC",
            "L.L.C.",
            "INC",
            "INC.",
            "CORP",
            "CORP.",
            "GMBH",
            "AG",
            "AB",
            "OY",
            "NV",
            "N.V.",
            "BV",
            "B.V.",
            "SA",
            "S.A.",
            "S.A.S.",
            "S.A.E.",
            "S.R.L.",
            "S.P.A.",
            "PTE",
            "PVT",
            "PVT.",
            "SDN",
            "SDN.",
            "BHD",
            "BHD.",
            "CO",
            "CO.",
            "PLC",
            "A/S",
            "AS",
            "K.K.",
            "DMCC",
            "FZE",
            "FZCO",
            "AKTIENGESELLSCHAFT",
            "DE",
            "C.V.",
        }
    )
    if carrier_placement_style == "signature_only" or unbranded_logo:
        # Omit legal carrier text from top letterhead; carrier identity lives in footer signature!
        short_brand = ""
        sidebar = form_rev
    elif carrier_placement_style == "brand_logo_plus_sig_legal":
        # Abbreviated brand mark at top (distinct from full legal entity printed in signature)
        brand_core = [w for w in words if w.rstrip(",.").upper() not in _legal_suffixes]
        if len(brand_core) >= 2:
            short_brand = " ".join(brand_core[:2])
        elif brand_core:
            short_brand = brand_core[0]
        else:
            short_brand = words[0] if words else carrier_name
        # Ensure short_brand is genuinely shorter than full legal carrier_name when possible
        if short_brand.upper() == carrier_name.upper() and len(words) >= 2:
            short_brand = words[0]
        sidebar = f"{short_brand} - {form_rev}"
    else:
        # `header_and_sig` and `header_only`: display full legal carrier name at top letterhead
        short_brand = carrier_name if len(carrier_name) <= 44 else " ".join(words[:5])
        sidebar = f"{carrier_name} - {form_rev}"

    return CarrierIdentity(
        carrier_id=_slugify(carrier_name),
        carrier_name=carrier_name,
        short_brand=short_brand,
        scac=scac,
        hq_line1=hq_line,
        hq_line2=footer_contact,
        agent_name=f"{carrier_name} AS CARRIER",
        form_rev_code=form_rev,
        sidebar_notice=sidebar,
        accent_rgb=accent,
        caption_font=cap_f,
        caption_bold_font=cap_b,
        entry_font=ent_f,
        entry_bold_font=ent_b,
        is_unbranded=False,
    )


def build_packet_request_from_r35(
    *,
    packet_id: str,
    condition: Any,
    target: Mapping[str, Any],
    render_options: Mapping[str, Any],
    render_meta: Mapping[str, Any],
    seed: int,
    mode_a_ratio: float = 0.85,
) -> PacketRequest:
    """Build a Real-149-calibrated multi-page `PacketRequest` honoring `condition.page_bucket`.

    Matches real B/L packet structure (`1pg ~39%`, `2pg ~37%`, `3pg ~15%`, `4pg ~6%`, `5pg ~3%`)
    including authentic 2-page cover+T&C reverse sheets for 0-1 container bills and duplex
    3-5 page `[cover, legal, rider, ...]` packets for multi-container and long-form shipments.
    """
    rng = random.Random(seed ^ 0xA44E1)
    topo_mode: TopologyMode = (
        "mode_a_lm" if rng.random() < float(mode_a_ratio) else "mode_b_compositional"
    )
    form_style = rng.choices(
        ["full_ruled", "semi_ruled_horiz", "borderless_overlay"],
        weights=[0.74, 0.22, 0.04],
        k=1,
    )[0]
    has_freight_grid = bool(target.get("freight") is not None and rng.random() < 0.48)
    density = rng.choices(["sparse", "medium", "dense"], weights=[0.24, 0.52, 0.24], k=1)[0]

    n_ctrs = len(target.get("containerInformation") or [])
    page_bucket = str(getattr(condition, "page_bucket", "") or "")
    pref_pages_raw = render_meta.get("preferred_total_pages")
    pref_pages = int(pref_pages_raw) if pref_pages_raw is not None else None

    if pref_pages == 5 or (page_bucket == "3plus_page" and n_ctrs >= 12 and rng.random() < 0.30):
        target_pages = 5
    elif pref_pages == 4 or (page_bucket == "3plus_page" and n_ctrs >= 8 and rng.random() < 0.40):
        target_pages = 4
    elif page_bucket == "3plus_page":
        target_pages = 3
    elif page_bucket == "2_page" or n_ctrs >= 5:
        target_pages = 2
    elif pref_pages == 1 or page_bucket == "1_page":
        target_pages = 1
    else:
        target_pages = 2 if n_ctrs >= 4 else 1

    n_riders = 0
    n_legal_pages = 0
    duplex_after_cover = False
    want_rider_disclosure = bool(
        render_options.get("desc_on_rider_only")
        or render_options.get("desc_split_p0_rider")
        or render_options.get("cross_page_ctr_repeat")
    )
    keep_3_5_on_p0 = bool(render_options.get("keep_3_5_ctrs_on_p0"))

    if target_pages == 1:
        n_riders = 0
        n_legal_pages = 0
    elif target_pages == 2:
        if want_rider_disclosure or n_ctrs >= 5:
            # Explicit cross-page disclosure or 5+ container manifest: cover + continuation rider
            n_riders = 1
            n_legal_pages = 0
        elif 2 <= n_ctrs <= 4:
            # 2-4 container 2-page B/Ls split realistically: ~60% (or keep_3_5_ctrs_on_p0) keep
            # all containers on Page 0 with a reverse T&C sheet; ~40% use a continuation rider.
            if keep_3_5_on_p0 or rng.random() < 0.60:
                n_riders = 0
                n_legal_pages = 1
            else:
                n_riders = 1
                n_legal_pages = 0
        else:
            # 0-1 container 2-page packet: ~62% dense reverse T&C sheet (matching Real-149!),
            # ~38% substantive continuation rider (enabling authentic 1-ctr-on-rider placement).
            if rng.random() < 0.62:
                n_riders = 0
                n_legal_pages = 1
            else:
                n_riders = 1
                n_legal_pages = 0
    elif target_pages == 3:
        if n_ctrs >= 7 and rng.random() < 0.40:
            n_riders = 2
            n_legal_pages = 0
        else:
            n_riders = 1
            n_legal_pages = 1
            duplex_after_cover = rng.random() < 0.38
    elif target_pages == 4:
        if n_ctrs >= 8 and rng.random() < 0.50:
            n_riders = 2
            n_legal_pages = 1
            duplex_after_cover = rng.random() < 0.35
        else:
            # Duplex 4-page B/L: [cover, legal_1, rider, legal_2] (matches Real-149!)
            n_riders = 1
            n_legal_pages = 2
            duplex_after_cover = True
    else:  # target_pages >= 5
        if n_ctrs >= 10 and rng.random() < 0.45:
            n_riders = 3
            n_legal_pages = 1
            duplex_after_cover = rng.random() < 0.35
        else:
            # Duplex 5-page B/L: [cover, legal_1, rider_1, legal_2, rider_2]
            n_riders = 2
            n_legal_pages = 2
            duplex_after_cover = True

    rider_role: RiderRole = "continuation_rider" if rng.random() < 0.68 else "hybrid_rider"
    carrier = carrier_identity_from_r35_scenario(target, render_options, render_meta, seed=seed)
    return PacketRequest(
        packet_id=packet_id,
        carrier=carrier,
        form_style=form_style,
        has_freight_grid=has_freight_grid,
        density_bucket=density,
        n_riders=n_riders,
        rider_role=rider_role,
        include_legal=(n_legal_pages > 0),
        n_legal_pages=n_legal_pages,
        duplex_legal_after_cover=duplex_after_cover,
        populate_planned_riders=(n_riders > 0),
        topology_mode=topo_mode,
        seed=seed,
    )


_REQUIRED_COMPARTMENTS = (
    "shipper",
    "consignee",
    "notify",
    "bl_number",
    "cargo_canvas",
    "port_loading",
    "port_discharge",
)


def _cover_compartment_errors(topo: DecodedTopology, require_freight_owner: bool) -> list[str]:
    roles = set(topo.leaf_roles)
    errors = [f"missing_required:{r}" for r in _REQUIRED_COMPARTMENTS if r not in roles]
    if topo.leaf_roles.count("legal_prose") > 3:
        errors.append("too_many_legal_prose")
    if require_freight_owner and "freight_charges" not in roles:
        errors.append("missing_required:freight_charges")
    return errors


def _cover_has_required_compartments(
    topo: DecodedTopology,
    *,
    require_freight_owner: bool = False,
) -> bool:
    return not _cover_compartment_errors(topo, require_freight_owner)


class CoverGenerationExhaustedError(RuntimeError):
    """Raised loudly when a packet fails hard cover structural invariants after all retries."""


_PAYMENT_PROMPTS = ("freight_payable", "num_originals")
_PAIRED_ROUTE_ROLES = (*_PAYMENT_PROMPTS, "port_loading", "port_discharge", "cargo_header")
_ROUTE_FIELDS = ("port_loading", "port_discharge", "vessel_only", "vessel_voyage")
_FOOTER_CLEARANCE = 0.025
# The source comparison used one percent of each page axis for alignment
# and minimum field size. This allowance never licenses overlapping boxes.
_PROMPT_ALIGNMENT = 0.01


def _freight_originals_above_route(active: list[RenderRegionSpec], cargo_y: float) -> bool:
    """Recognize the adjacent payment/originals row immediately before the route.

    All three route fields must fit below the pair and above the cargo header.
    A stacked pair, an isolated upper field or ambiguous ownership is insufficient.
    """
    fields = {}
    for region in active:
        role = region.role
        if role in ("vessel_voyage", "vessel_only"):
            role = "vessel"
        elif role not in _PAIRED_ROUTE_ROLES:
            continue
        if role in fields:
            return False
        fields[role] = region.box
    if len(fields) != len(_PAIRED_ROUTE_ROLES) + 1:  # plus the unique vessel field
        return False
    fx, fy, fr, fb = fields["freight_payable"]
    ox, oy, right, ob = fields["num_originals"]
    tol = NORMALIZED_SIZE_TOLERANCE
    bottom = max(fb, ob)
    if (
        bottom >= cargo_y - _FOOTER_CLEARANCE - tol
        or min(fr - fx, fb - fy, right - ox, ob - oy) < _PROMPT_ALIGNMENT - tol
        or abs(fy - oy) > _PROMPT_ALIGNMENT + tol
        or abs(fb - ob) > _PROMPT_ALIGNMENT + tol
        or not -tol <= ox - fr <= _PROMPT_ALIGNMENT + tol
    ):
        return False
    return all(
        fields[key][1] >= bottom - tol and fields[key][3] <= fields["cargo_header"][1] + tol
        for key in ("vessel", "port_loading", "port_discharge")
    )


def audit_cover_hard_invariants(
    bp: RenderPageBlueprint,
    *,
    physical_contract: bool = True,
    requested_freight_grid: bool | None = None,
) -> list[str]:
    """Check physical validity and, when provided, the original grid request."""
    return _audit_cover(bp, physical_contract, requested_freight_grid)[0]


def _audit_cover(
    bp: RenderPageBlueprint, physical_contract: bool, requested_freight_grid: bool | None
) -> tuple[list[str], bool]:
    reasons: list[str] = []
    active = [rg for rg in bp.regions if rg.role != "SPACER"]
    roles_present: set[str] = set()
    cargo_ys: list[float] = []
    headers: list[RenderRegionSpec] = []
    for rg in active:
        roles_present.add(rg.role)
        if rg.role == "cargo_header":
            cargo_ys.append(rg.box[1])
            headers.append(rg)
        elif rg.role == "cargo_canvas":
            cargo_ys.append(rg.box[1])
    for req_r in _REQUIRED_COMPARTMENTS:
        if req_r not in roles_present:
            reasons.append(f"missing_required:{req_r}")

    cargo_y = min(cargo_ys) if cargo_ys else 0.45
    primary = primary_cargo_region(active)
    if bp.cargo_plan is not None:
        if (
            not bp.cargo_plan.columns
            or primary is None
            or not cargo_header_covers_plan(bp.cargo_plan, primary.box)
        ):
            reasons.append("cargo_tracks_outside_canvas")
        if not any(cargo_header_covers_plan(bp.cargo_plan, rg.box) for rg in headers):
            reasons.append("cargo_tracks_outside_header")
    # Conversion can clear has_freight_grid when an eligible owner is missing.
    # Compare against the immutable request, not just the post-conversion flag.
    has_plan = bp.freight_plan is not None
    if requested_freight_grid is not None and requested_freight_grid != has_plan:
        reasons.append(
            "freight_grid_missing" if requested_freight_grid else "freight_grid_unrequested"
        )
    if bp.has_freight_grid != has_plan:
        reasons.append("freight_grid_flag_mismatch")
    if bp.freight_plan is not None:
        if len(bp.freight_plan.columns) < 2:
            reasons.append("freight_grid_missing_columns")
        if (
            freight_grid_owner(active, plan=bp.freight_plan, physical_contract=physical_contract)
            is None
        ):
            reasons.append("freight_grid_missing_owner")

    tol = NORMALIZED_SIZE_TOLERANCE
    upper_pair: bool | None = None
    for i, rg in enumerate(active):
        x1, y1, x2, y2 = rg.box
        w, h = x2 - x1, y2 - y1
        if (
            not (math.isfinite(w) and math.isfinite(h))
            or w <= 1e-4
            or h <= 1e-4
            or x1 < -0.005
            or y1 < -0.005
            or x2 > 1.005
            or y2 > 1.005
        ):
            reasons.append(f"invalid_box:{rg.role}")
            continue
        if rg.role in ("shipper", "consignee", "notify") and (w < 0.22 - tol or h < 0.044 - tol):
            reasons.append(f"cramped_party:{rg.role}:{w:.3f}x{h:.3f}")
        if rg.role == "bl_number" and (y1 > 0.22 + tol or w < 0.075 - tol or h < 0.015 - tol):
            reasons.append(f"displaced_or_cramped_bl:{x1:.3f},{y1:.3f},{w:.3f}x{h:.3f}")
        if rg is primary and (
            w < MIN_CARGO_CANVAS_WIDTH - tol or h < MIN_CARGO_CANVAS_HEIGHT - tol
        ):
            reasons.append(f"cramped_cargo_canvas:{w:.3f}x{h:.3f}")
        if rg.role in _PAYMENT_PROMPTS and y2 < cargo_y - _FOOTER_CLEARANCE - tol:
            if upper_pair is None:
                upper_pair = _freight_originals_above_route(active, cargo_y)
            if not upper_pair:
                reasons.append(f"footer_above_cargo:{rg.role}:{y2:.3f}<{cargo_y:.3f}")
        for j in range(i + 1, len(active)):
            bx1, by1, bx2, by2 = active[j].box
            # Guillotine leaves normally share a wall or have disjoint spans.
            if y2 <= by1 or by2 <= y1 or x2 <= bx1 or bx2 <= x1:
                continue
            # Real covers often stack both ports beside a full-height notify
            # block. They may share a wall, but never borrow its interior.
            other = active[j].role
            party_route = (rg.role == "notify" and other in _ROUTE_FIELDS) or (
                other == "notify" and rg.role in _ROUTE_FIELDS
            )
            limit = tol if party_route else 0.004 + tol
            if min(x2, bx2) - max(x1, bx1) > limit and min(y2, by2) - max(y1, by1) > limit:
                reasons.append(f"overlap:{rg.role}:{active[j].role}")
                break
    return reasons, bool(upper_pair)


def audit_cover_soft_warnings(bp: RenderPageBlueprint) -> list[str]:
    """Soft quality preferences (used to rank retries, NEVER hard-blocking real exceptions)."""
    warns: list[str] = []
    upper_right_micro_legal = 0
    roles_present = {rg.role for rg in bp.regions if rg.role != "SPACER"}
    if "vessel_voyage" not in roles_present and "vessel_only" not in roles_present:
        warns.append("missing_vessel_slot")
    for rg in bp.regions:
        if rg.role == "SPACER":
            continue
        x1, y1, x2, y2 = rg.box
        w, h = x2 - x1, y2 - y1
        cx = 0.5 * (x1 + x2)
        if rg.role in ("shipper", "consignee", "notify") and (w < 0.25 or h < 0.050):
            warns.append(f"tight_party:{rg.role}")
        if rg.role == "bl_number" and (y1 > 0.18 or cx < 0.42):
            warns.append("off_quadrant_bl")
        if rg.role in ("legal_prose", "other_static_box") and y1 < 0.20 and x1 > 0.45 and h < 0.045:
            upper_right_micro_legal += 1
    if upper_right_micro_legal >= 2:
        warns.append(f"upper_right_micro_legal:{upper_right_micro_legal}")
    return warns


def _cover_blueprint_is_coherent(bp: RenderPageBlueprint) -> bool:
    """Backward-compatible helper returning True iff hard invariants & soft checks pass."""
    return (not audit_cover_hard_invariants(bp)) and (not audit_cover_soft_warnings(bp))


class FlowV8PacketGenerator:
    """Batched GPU multi-page packet generator combining Stage 1 Topology + Stage 2 Flow DiT."""

    def __init__(
        self,
        *,
        topo_lm_path: Path | str | None = None,
        flow_dit_path: Path | str | None = None,
        dataset_dir: Path | str | None = None,
        bundle: PinnedFlowBundle | None = None,
        device: str = "cuda",
        load_compositional: bool = True,
        snap_spines: bool = True,
        spine_tol_x: float = 0.028,
        use_physical_contract: bool = True,
        fit_prior_from_train: bool = True,
    ) -> None:
        if bundle is None:
            bundle = resolve_pinned_flow_bundle(
                topo_lm_path=topo_lm_path, flow_dit_path=flow_dit_path, dataset_dir=dataset_dir
            )
        else:
            if any(path is not None for path in (topo_lm_path, flow_dit_path, dataset_dir)):
                raise ValueError("Cannot combine a pinned bundle with explicit path overrides")
            bundle.verify()
        self.bundle = bundle

        self.device = torch.device(device)
        self.snap_spines = snap_spines
        self.spine_tol_x = spine_tol_x
        self.use_physical_contract = use_physical_contract
        self.exhaustion_counts: Counter[str] = Counter()
        self.last_disposition_trace: PacketDispositionTrace = PacketDispositionTrace()

        self.topo_lm: TreeTopologyLM
        self.topo_lm, _ = load_tree_topology_lm(bundle.topo_lm_path, device=self.device)
        self.topo_lm.eval()

        ckpt = torch.load(bundle.flow_dit_path, map_location=self.device, weights_only=False)
        self.flow_model = SubtreeGuillotineFlowDiT(SubtreeFlowDiTConfig(**ckpt["config"])).to(
            self.device
        )
        self.flow_model.load_state_dict(ckpt["model_state"])
        self.flow_model.eval()

        self.comp_gen: Compositional4BandGenerator | None = None
        self.physical_prior: PhysicalFormPrior = PhysicalFormPrior()
        train_covers: list[Any] = []
        if load_compositional or (use_physical_contract and fit_prior_from_train):
            train_covers = [
                r
                for r in load_compiled_v8_split(bundle.dataset_dir, "train")
                if r.staged_role == "F"
            ]
        if load_compositional:
            self.comp_gen = Compositional4BandGenerator(train_covers)
        if use_physical_contract and fit_prior_from_train and train_covers:
            self.physical_prior = fit_physical_form_prior(train_covers)

    def sample_cover_topology(
        self,
        *,
        form_style: str,
        has_freight_grid: bool,
        density_bucket: str,
        topology_mode: TopologyMode,
        seed: int,
        trace_attempt: CoverAttempt | None = None,
    ) -> DecodedTopology:
        """Sample one valid cover topology guaranteed to carry core parties, ports, and cargo.

        Fails loudly with `RuntimeError` (and increments `self.exhaustion_counts`) if no candidate
        satisfies `_cover_has_required_compartments` — never silently returns a rejected cover!
        """

        def observe_draw(inner: int, decoded: DecodedTopology | None, errors: list[str]) -> None:
            if trace_attempt is None:
                return
            # Only grammar-valid output reaches the outer compartment check.
            if decoded is not None and not errors:
                errors = _cover_compartment_errors(decoded, has_freight_grid)
            trace_attempt.topology_draws.append(
                TopologyDraw(
                    sample=trace_attempt.topology_samples,
                    seed=sample_seed,
                    decode_attempt=inner,
                    cargo_cols=decoded.cargo_cols if decoded is not None else None,
                    freight_cols=decoded.freight_cols if decoded is not None else None,
                    has_freight_grid=decoded.has_freight_grid if decoded is not None else None,
                    reject_reasons=tuple(errors),
                )
            )

        if topology_mode == "mode_b_compositional":
            if self.comp_gen is None:
                raise RuntimeError("Compositional4BandGenerator was not loaded")
            for attempt in range(24):
                sample_seed = seed + attempt * 7919
                if trace_attempt is not None:
                    trace_attempt.topology_samples = attempt + 1
                topo = self.comp_gen.sample(
                    form_style=form_style,
                    has_freight_grid=has_freight_grid,
                    density_bucket=density_bucket,
                    seed=sample_seed,
                    observe_draw=observe_draw if trace_attempt is not None else None,
                )
                if _cover_has_required_compartments(topo, require_freight_owner=has_freight_grid):
                    if self.comp_gen.last_sample_exhausted_density:
                        self.exhaustion_counts["mode_b_compositional:density_relaxed"] += 1
                    return topo
            self.exhaustion_counts["mode_b_compositional:cover_missing_required"] += 1
            raise RuntimeError(
                "Compositional4BandGenerator exhausted 24 attempts without satisfying required "
                f"cover compartments (form_style={form_style}, has_freight_grid={has_freight_grid})"
            )

        for attempt in range(32):
            sample_seed = seed + attempt * 7919
            if trace_attempt is not None:
                trace_attempt.topology_samples = attempt + 1
            res = sample_topology_lm(
                self.topo_lm,
                page_role="cover_bl",
                form_style=form_style,
                has_freight_grid=has_freight_grid,
                density_bucket=density_bucket,
                temperature=0.92,
                top_p=0.95,
                seed=sample_seed,
                observe_draw=observe_draw if trace_attempt is not None else None,
            )
            if _cover_has_required_compartments(
                res.topology, require_freight_owner=has_freight_grid
            ):
                return res.topology
        self.exhaustion_counts["mode_a_lm:cover_missing_required"] += 1
        raise RuntimeError(
            "TreeTopologyLM exhausted 32 attempts without satisfying required cover compartments "
            f"(form_style={form_style}, has_freight_grid={has_freight_grid}, "
            f"density_bucket={density_bucket})"
        )

    def sample_secondary_topology(
        self,
        *,
        page_role: Literal["continuation_rider", "hybrid_rider", "legal_terms"],
        form_style: str,
        seed: int,
    ) -> DecodedTopology:
        """Sample a valid continuation_rider, hybrid_rider, or legal_terms topology."""
        for attempt in range(24):
            res = sample_topology_lm(
                self.topo_lm,
                page_role=page_role,
                form_style=form_style if page_role != "legal_terms" else "borderless_overlay",
                has_freight_grid=False,
                density_bucket="sparse",
                temperature=0.90,
                top_p=0.95,
                seed=seed + attempt * 6151,
            )
            if page_role in ("continuation_rider", "hybrid_rider"):
                if "cargo_canvas" in res.topology.leaf_roles:
                    return res.topology
            else:
                return res.topology
        self.exhaustion_counts[f"secondary:{page_role}:missing_cargo"] += 1
        raise RuntimeError(
            f"TreeTopologyLM exhausted 24 attempts for {page_role} without producing cargo_canvas"
        )

    def sample_page_blueprints(
        self,
        topologies: Sequence[DecodedTopology],
        page_ids: Sequence[str],
        *,
        seed: int = 0,
        steps: int = 24,
        batch_size: int = 64,
    ) -> list[RenderPageBlueprint]:
        """Run batched Heun ODE sampling on Stage 2 Flow DiT to produce renderer blueprints."""
        if len(topologies) != len(page_ids):
            raise ValueError("topologies and page_ids must have equal length")
        if not topologies:
            return []

        blueprints: list[RenderPageBlueprint] = []
        for start in range(0, len(topologies), batch_size):
            end = min(len(topologies), start + batch_size)
            chunk_topos = topologies[start:end]
            chunk_ids = page_ids[start:end]
            inf_batch, inf_flats = pack_topologies_to_inference_batch(
                chunk_topos, device=self.device
            )
            sample_out = sample_flow_v8_heun(
                self.flow_model,
                inf_batch,
                steps=steps,
                seed=seed + start,
            )
            for i in range(len(chunk_topos)):
                f_var = derive_sub_rng(seed + start + i, "freight_schema_variant").randrange(3)
                blueprints.append(
                    blueprint_from_flow_sample(
                        chunk_topos[i],
                        inf_flats[i],
                        sample_out,
                        i,
                        page_id=chunk_ids[i],
                        snap_spines=self.snap_spines,
                        spine_tol_x=self.spine_tol_x,
                        use_physical_contract=self.use_physical_contract,
                        physical_prior=self.physical_prior,
                        freight_schema_variant=f_var,
                    )
                )
        return blueprints

    def sample_extra_rider(
        self,
        *,
        packet: MultiPagePacketBlueprint,
        rider_role: RiderRole = "continuation_rider",
        seed: int,
        steps: int = 24,
    ) -> RenderPageBlueprint:
        """Dynamically sample one additional rider page compatible with `packet`."""
        topo = self.sample_secondary_topology(
            page_role=rider_role,
            form_style=packet.form_style,
            seed=seed,
        )
        rider_idx = len(packet.riders) + 1
        bp = self.sample_page_blueprints(
            [topo],
            [f"{packet.packet_id}_rider_{rider_idx}"],
            seed=seed,
            steps=steps,
            batch_size=1,
        )[0]
        return replace(bp, aspect_ratio=packet.aspect_ratio, form_style=packet.form_style)

    def assemble_packets_with_trace(
        self,
        requests: Sequence[PacketRequest],
        *,
        steps: int = 24,
        batch_size: int = 64,
        fail_on_exhaustion: bool = False,
    ) -> tuple[list[MultiPagePacketBlueprint | None], PacketDispositionTrace]:
        """Assemble coherent multi-page packets with explicit hard-vs-soft disposition accounting.

        NEVER silently returns a cover that violates `audit_cover_hard_invariants`! If a packet
        exhausts all retries, its slot is `None` (or raises `CoverGenerationExhaustedError` when
        `fail_on_exhaustion=True`) and its exact rejection reasons are logged in `trace`.
        """
        trace = PacketDispositionTrace()
        self.last_disposition_trace = trace
        if not requests:
            return [], trace

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        all_topos: list[DecodedTopology] = []
        all_ids: list[str] = []
        manifest: list[tuple[int, str]] = []
        disps = trace.records
        base_seed = requests[0].seed

        def draw_cover(i: int, round_index: int) -> DecodedTopology | None:
            req = requests[i]
            candidate = CoverAttempt(round_index, req.seed + round_index * 104729)
            disps[i].cover_attempts.append(candidate)
            try:
                topo = self.sample_cover_topology(
                    form_style=req.form_style,
                    has_freight_grid=req.has_freight_grid,
                    density_bucket=req.density_bucket,
                    topology_mode=req.topology_mode,
                    seed=candidate.topology_seed,
                    trace_attempt=candidate,
                )
            except torch.OutOfMemoryError:
                raise
            except RuntimeError as exc:
                candidate.error = f"cover: {type(exc).__name__}: {exc}"
                return None
            candidate.conditioning_density = topo.density_bucket
            return topo

        for i, req in enumerate(requests):
            rec = PacketDispositionRecord(
                packet_id=req.packet_id,
                seed=req.seed,
                topology_mode=req.topology_mode,
                requested_form_style=req.form_style,
                effective_form_style=None,
                requested_density=req.density_bucket,
                effective_density=None,
                requested_freight_grid=req.has_freight_grid,
            )
            trace.add(rec)
            cover_topo = draw_cover(i, 0)
            if cover_topo is None:
                rec.disposition = "rejected_topology"
                rec.hard_reject_reasons.append("topo_exhausted:cover")
                rec.detail = rec.cover_attempts[0].error
                continue

            # Commit a request to the flat Flow batch only when ALL its sheets
            # decoded. A failed secondary must leave no orphan cover or rider.
            sheets = [("cover", f"{req.packet_id}_p0", cover_topo)]
            try:
                for k in range(req.n_riders):
                    page_id = f"{req.packet_id}_r{k + 1}"
                    role = req.rider_role
                    topo = self.sample_secondary_topology(
                        page_role=role,
                        form_style=req.form_style,
                        seed=req.seed + 1009 * (k + 1),
                    )
                    sheets.append(("rider", page_id, topo))
                for k in range(req.effective_n_legal()):
                    page_id = f"{req.packet_id}_legal{k + 1}"
                    role = "legal_terms"
                    topo = self.sample_secondary_topology(
                        page_role=role,
                        form_style="borderless_overlay",
                        seed=req.seed + 9001 + 313 * k,
                    )
                    sheets.append(("legal", page_id, topo))
            except torch.OutOfMemoryError:
                raise
            except RuntimeError as exc:
                rec.disposition = "rejected_topology"
                rec.hard_reject_reasons.append(f"topo_exhausted:{role}")
                rec.detail = f"{page_id} ({role}): {type(exc).__name__}: {exc}"
                continue
            for kind, sheet_id, topo in sheets:
                all_topos.append(topo)
                all_ids.append(sheet_id)
                manifest.append((i, kind))

        # Track the winning hard-valid candidate separately from the last draw.
        # Ties retain the earlier candidate, including if later decoding fails.
        winners: dict[int, tuple[CoverAttempt, RenderPageBlueprint]] = {}

        def score(i: int, bp: RenderPageBlueprint, wave_seed: int, offset: int) -> None:
            rec = disps[i]
            attempt = rec.cover_attempts[-1]
            attempt.batch_index = offset % batch_size
            attempt.flow_seed = wave_seed + offset - attempt.batch_index
            attempt.effective_density = density_bucket_for_leaf_count(
                sum(rg.role != "SPACER" for rg in bp.regions), "cover_bl"
            )
            attempt.effective_cargo_cols = len(bp.cargo_plan.columns) if bp.cargo_plan else 0
            attempt.effective_freight_cols = len(bp.freight_plan.columns) if bp.freight_plan else 0
            attempt.effective_freight_grid = bp.has_freight_grid
            attempt.hard_reject_reasons, attempt.freight_originals_above_route = _audit_cover(
                bp, self.use_physical_contract, rec.requested_freight_grid
            )
            attempt.soft_warnings = audit_cover_soft_warnings(bp)
            prev = winners.get(i)
            if attempt.hard_reject_reasons:
                if prev is None:
                    rec.hard_reject_reasons = list(attempt.hard_reject_reasons)
            elif prev is None or len(attempt.soft_warnings) < len(prev[0].soft_warnings):
                winners[i] = (attempt, bp)

        all_bps = (
            self.sample_page_blueprints(
                all_topos, all_ids, seed=base_seed, steps=steps, batch_size=batch_size
            )
            if all_topos
            else []
        )
        riders_by_req: dict[int, list[RenderPageBlueprint]] = {i: [] for i in range(len(requests))}
        legals_by_req: dict[int, list[RenderPageBlueprint]] = {i: [] for i in range(len(requests))}

        active = []
        for offset, ((i, kind), bp) in enumerate(zip(manifest, all_bps, strict=True)):
            if kind == "cover":
                score(i, bp, base_seed, offset)
                active.append(i)
            elif kind == "rider":
                riders_by_req[i].append(bp)
            else:
                legals_by_req[i].append(bp)

        # The existing budgets are eight rounds for structural failures and
        # three for soft preferences. An all-error wave still consumes one round.
        for retry_round in range(1, 9):
            todo = [i for i in active if i not in winners]
            if retry_round <= 3:
                todo.extend(i for i in active if i in winners and winners[i][0].soft_warnings)
            if not todo:
                break
            self.exhaustion_counts["cover_coherence_resampled"] += len(todo)
            retry_topos: list[DecodedTopology] = []
            valid_todo: list[int] = []
            for i in todo:
                retry = draw_cover(i, retry_round)
                if retry is not None:
                    retry_topos.append(retry)
                    valid_todo.append(i)
            if not retry_topos:
                continue
            wave_seed = base_seed + retry_round * 31337
            retry_bps = self.sample_page_blueprints(
                retry_topos,
                [f"{requests[i].packet_id}_p0" for i in valid_todo],
                seed=wave_seed,
                steps=steps,
                batch_size=batch_size,
            )
            for offset, (i, bp) in enumerate(zip(valid_todo, retry_bps, strict=True)):
                score(i, bp, wave_seed, offset)
            active = todo

        packets_out: list[MultiPagePacketBlueprint | None] = []
        for r_idx, req in enumerate(requests):
            rec = disps[r_idx]
            if rec.disposition == "rejected_topology":
                packets_out.append(None)
                continue
            chosen = winners.get(r_idx)
            if chosen is None:
                self.exhaustion_counts["cover_coherence_exhausted"] += 1
                rec.disposition = "rejected_coherence"
                rec.detail = f"no hard-valid cover after {rec.coherence_attempts} attempts"
                if rec.cover_attempts[-1].error:
                    rec.detail += f" (last error: {rec.cover_attempts[-1].error})"
                packets_out.append(None)
                continue
            winner, cov = chosen
            rec.selected_round = winner.round_index
            rec.effective_density = winner.effective_density
            rec.effective_form_style = cov.form_style
            rec.hard_reject_reasons = []
            rec.soft_warnings = list(winner.soft_warnings)
            rec.disposition = "accepted"

            shared_aspect = cov.aspect_ratio
            r_list = riders_by_req[r_idx]
            l_list = legals_by_req[r_idx]
            total = 1 + len(r_list) + len(l_list)

            cov_final = replace(cov, page_number=1, total_pages=total, aspect_ratio=shared_aspect)
            riders_final = tuple(
                replace(
                    rp,
                    page_number=k + 2,
                    total_pages=total,
                    aspect_ratio=shared_aspect,
                    form_style=req.form_style,
                )
                for k, rp in enumerate(r_list)
            )
            legals_final = tuple(
                replace(
                    lp,
                    page_number=total,
                    total_pages=total,
                    aspect_ratio=shared_aspect,
                )
                for lp in l_list
            )
            packets_out.append(
                MultiPagePacketBlueprint(
                    packet_id=req.packet_id,
                    carrier=req.carrier,
                    form_style=req.form_style,
                    has_freight_grid=cov_final.has_freight_grid,
                    aspect_ratio=shared_aspect,
                    topology_mode=req.topology_mode,
                    cover=cov_final,
                    riders=riders_final,
                    legal_page=legals_final[0] if legals_final else None,
                    extra_legal_pages=legals_final[1:] if len(legals_final) > 1 else (),
                    duplex_legal_after_cover=req.duplex_legal_after_cover,
                    populate_planned_riders=req.populate_planned_riders,
                )
            )

        if fail_on_exhaustion and any(p is None for p in packets_out):
            bad_ids = [r.packet_id for r, p in zip(requests, packets_out, strict=True) if p is None]
            raise CoverGenerationExhaustedError(
                f"Packet topology or cover coherence failed on {len(bad_ids)}/{len(requests)} "
                f"packets: {bad_ids[:8]}"
            )
        return packets_out, trace

    def assemble_packets_batch(
        self,
        requests: Sequence[PacketRequest],
        *,
        steps: int = 24,
        batch_size: int = 64,
    ) -> list[MultiPagePacketBlueprint]:
        """Assemble a batch of coherent multi-page packets; fails loudly on hard exhaustion."""
        pkts_opt, _trace = self.assemble_packets_with_trace(
            requests, steps=steps, batch_size=batch_size, fail_on_exhaustion=True
        )
        return [p for p in pkts_opt if p is not None]


__all__ = [
    "CoverGenerationExhaustedError",
    "FlowV8PacketGenerator",
    "MultiPagePacketBlueprint",
    "PacketRequest",
    "RiderRole",
    "TopologyMode",
    "audit_cover_hard_invariants",
    "audit_cover_soft_warnings",
    "build_packet_request_from_r35",
    "carrier_identity_from_r35_scenario",
]
