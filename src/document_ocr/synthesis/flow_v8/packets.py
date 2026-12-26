"""Stage 3: Multi-Page Packet Assembler for Flow V8 (Guillotine-R38).

Assembles coherent multi-page Bill of Lading packets (`cover_bl` + `0..K` continuation/hybrid
riders + optional `legal_terms` reverse sheet) sharing ONE immutable `CarrierIdentity`, shared
`form_style`, consistent page paper `aspect_ratio`, and sequential `PAGE k OF N` numbering, while
allowing each continuation rider to draw its own independent Flow-V8 cargo table column geometry.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import torch

from document_ocr.synthesis.flow_v8.compiler import DEFAULT_OUTPUT_DIR, load_compiled_v8_split
from document_ocr.synthesis.flow_v8.compositional import Compositional4BandGenerator
from document_ocr.synthesis.flow_v8.flow_model import (
    SubtreeFlowDiTConfig,
    SubtreeGuillotineFlowDiT,
    sample_flow_v8_heun,
)
from document_ocr.synthesis.flow_v8.grammar import DecodedTopology
from document_ocr.synthesis.flow_v8.renderer import RenderPageBlueprint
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

DEFAULT_TOPO_LM_CKPT: Path = Path("artifacts/flow_v8/stage1_topo_lm/best_topo_lm.pt")
DEFAULT_FLOW_DIT_CKPT: Path = Path("artifacts/flow_v8/stage2_flow_dit/best_flow_full_multipage.pt")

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


def _cover_has_required_compartments(
    topo: DecodedTopology,
    *,
    require_freight_owner: bool = False,
) -> bool:
    roles = set(topo.leaf_roles)
    base_ok = (
        "shipper" in roles
        and "consignee" in roles
        and "notify" in roles
        and "bl_number" in roles
        and "cargo_canvas" in roles
        and "port_loading" in roles
        and "port_discharge" in roles
    )
    if not base_ok:
        return False
    if topo.leaf_roles.count("legal_prose") > 3:
        return False
    return not (require_freight_owner and "freight_charges" not in roles)


def _cover_blueprint_is_coherent(bp: RenderPageBlueprint) -> bool:
    """Reject cramped parties, displaced B/L or footer roles, or stacked upper-right clutter."""
    upper_right_micro_legal = 0
    cargo_ys = [rg.box[1] for rg in bp.regions if rg.role in ("cargo_header", "cargo_canvas")]
    cargo_y = min(cargo_ys) if cargo_ys else 0.45
    notify_box = next((rg.box for rg in bp.regions if rg.role == "notify"), None)
    for rg in bp.regions:
        if rg.role == "SPACER":
            continue
        x1, y1, x2, y2 = rg.box
        w, h = x2 - x1, y2 - y1
        cx = 0.5 * (x1 + x2)
        if rg.role in ("shipper", "consignee", "notify") and (w < 0.25 or h < 0.050):
            return False
        if rg.role == "bl_number" and (y1 > 0.18 or cx < 0.42 or w < 0.08):
            return False
        if rg.role in ("freight_payable", "num_originals") and y2 < cargo_y + 0.01:
            return False
        if (
            rg.role in ("port_loading", "port_discharge", "vessel_only", "vessel_voyage")
            and notify_box is not None
            and x1 > notify_box[2] - 0.02
            and y1 < notify_box[3] - 0.02
            and y2 > notify_box[1] + 0.02
        ):
            return False
        if rg.role in ("legal_prose", "other_static_box") and y1 < 0.20 and x1 > 0.45 and h < 0.045:
            upper_right_micro_legal += 1
    return upper_right_micro_legal < 2


class FlowV8PacketGenerator:
    """Batched GPU multi-page packet generator combining Stage 1 Topology + Stage 2 Flow DiT."""

    def __init__(
        self,
        *,
        topo_lm_path: Path | str = DEFAULT_TOPO_LM_CKPT,
        flow_dit_path: Path | str = DEFAULT_FLOW_DIT_CKPT,
        dataset_dir: Path | str = DEFAULT_OUTPUT_DIR,
        device: str = "cuda",
        load_compositional: bool = True,
        snap_spines: bool = True,
        spine_tol_x: float = 0.028,
    ) -> None:
        self.device = torch.device(device)
        self.snap_spines = snap_spines
        self.spine_tol_x = spine_tol_x
        self.exhaustion_counts: Counter[str] = Counter()

        self.topo_lm: TreeTopologyLM
        self.topo_lm, _ = load_tree_topology_lm(Path(topo_lm_path), device=self.device)
        self.topo_lm.eval()

        ckpt = torch.load(Path(flow_dit_path), map_location=self.device, weights_only=False)
        self.flow_model = SubtreeGuillotineFlowDiT(SubtreeFlowDiTConfig(**ckpt["config"])).to(
            self.device
        )
        self.flow_model.load_state_dict(ckpt["model_state"])
        self.flow_model.eval()

        self.comp_gen: Compositional4BandGenerator | None = None
        if load_compositional:
            train_covers = [
                r
                for r in load_compiled_v8_split(Path(dataset_dir), "train")
                if r.staged_role == "F"
            ]
            self.comp_gen = Compositional4BandGenerator(train_covers)

    def sample_cover_topology(
        self,
        *,
        form_style: str,
        has_freight_grid: bool,
        density_bucket: str,
        topology_mode: TopologyMode,
        seed: int,
    ) -> DecodedTopology:
        """Sample one valid cover topology guaranteed to carry core parties, ports, and cargo.

        Fails loudly with `RuntimeError` (and increments `self.exhaustion_counts`) if no candidate
        satisfies `_cover_has_required_compartments` — never silently returns a rejected cover!
        """
        if topology_mode == "mode_b_compositional":
            if self.comp_gen is None:
                raise RuntimeError("Compositional4BandGenerator was not loaded")
            for attempt in range(24):
                topo = self.comp_gen.sample(
                    form_style=form_style,
                    has_freight_grid=has_freight_grid,
                    density_bucket=density_bucket,
                    seed=seed + attempt * 7919,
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
            res = sample_topology_lm(
                self.topo_lm,
                page_role="cover_bl",
                form_style=form_style,
                has_freight_grid=has_freight_grid,
                density_bucket=density_bucket,
                temperature=0.92,
                top_p=0.95,
                seed=seed + attempt * 7919,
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
                blueprints.append(
                    blueprint_from_flow_sample(
                        chunk_topos[i],
                        inf_flats[i],
                        sample_out,
                        i,
                        page_id=chunk_ids[i],
                        snap_spines=self.snap_spines,
                        spine_tol_x=self.spine_tol_x,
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

    def assemble_packets_batch(
        self,
        requests: Sequence[PacketRequest],
        *,
        steps: int = 24,
        batch_size: int = 64,
    ) -> list[MultiPagePacketBlueprint]:
        """Assemble a batch of coherent multi-page packets in one GPU pass."""
        if not requests:
            return []

        all_topos: list[DecodedTopology] = []
        all_ids: list[str] = []
        # Track (req_idx, slot_kind, sub_idx) per flat topology entry
        manifest: list[tuple[int, str, int]] = []

        for r_idx, req in enumerate(requests):
            c_topo = self.sample_cover_topology(
                form_style=req.form_style,
                has_freight_grid=req.has_freight_grid,
                density_bucket=req.density_bucket,
                topology_mode=req.topology_mode,
                seed=req.seed,
            )
            all_topos.append(c_topo)
            all_ids.append(f"{req.packet_id}_p0")
            manifest.append((r_idx, "cover", 0))

            for k in range(req.n_riders):
                r_topo = self.sample_secondary_topology(
                    page_role=req.rider_role,
                    form_style=req.form_style,
                    seed=req.seed + 1009 * (k + 1),
                )
                all_topos.append(r_topo)
                all_ids.append(f"{req.packet_id}_r{k + 1}")
                manifest.append((r_idx, "rider", k))

            n_leg = req.effective_n_legal()
            for lk in range(n_leg):
                l_topo = self.sample_secondary_topology(
                    page_role="legal_terms",
                    form_style="borderless_overlay",
                    seed=req.seed + 9001 + 313 * lk,
                )
                all_topos.append(l_topo)
                all_ids.append(f"{req.packet_id}_legal{lk + 1}")
                manifest.append((r_idx, "legal", lk))

        base_seed = requests[0].seed if requests else 0
        all_bps = self.sample_page_blueprints(
            all_topos, all_ids, seed=base_seed, steps=steps, batch_size=batch_size
        )

        covers: dict[int, RenderPageBlueprint] = {}
        riders_by_req: dict[int, list[RenderPageBlueprint]] = {i: [] for i in range(len(requests))}
        legals_by_req: dict[int, list[RenderPageBlueprint]] = {i: [] for i in range(len(requests))}

        for (r_idx, slot_kind, _), bp in zip(manifest, all_bps, strict=True):
            if slot_kind == "cover":
                covers[r_idx] = bp
            elif slot_kind == "rider":
                riders_by_req[r_idx].append(bp)
            else:
                legals_by_req[r_idx].append(bp)

        # Post-Stage-2 cover geometric coherence guard: cleanly resample covers with cramped
        # core party boxes, displaced B/L numbers, or stacked upper-right micro-legal strips!
        bad_cover_idxs = [
            i for i in range(len(requests)) if not _cover_blueprint_is_coherent(covers[i])
        ]
        for retry_round in range(1, 7):
            if not bad_cover_idxs:
                break
            self.exhaustion_counts["cover_coherence_resampled"] += len(bad_cover_idxs)
            retry_topos: list[DecodedTopology] = []
            retry_ids: list[str] = []
            for r_idx in bad_cover_idxs:
                req = requests[r_idx]
                retry_topos.append(
                    self.sample_cover_topology(
                        form_style=req.form_style,
                        has_freight_grid=req.has_freight_grid,
                        density_bucket=req.density_bucket,
                        topology_mode=req.topology_mode,
                        seed=req.seed + retry_round * 104729,
                    )
                )
                retry_ids.append(f"{req.packet_id}_p0")
            retry_bps = self.sample_page_blueprints(
                retry_topos,
                retry_ids,
                seed=base_seed + retry_round * 31337,
                steps=steps,
                batch_size=batch_size,
            )
            still_bad: list[int] = []
            for r_idx, r_bp in zip(bad_cover_idxs, retry_bps, strict=True):
                covers[r_idx] = r_bp
                if not _cover_blueprint_is_coherent(r_bp):
                    still_bad.append(r_idx)
            bad_cover_idxs = still_bad
        if bad_cover_idxs:
            self.exhaustion_counts["cover_coherence_exhausted"] += len(bad_cover_idxs)

        packets: list[MultiPagePacketBlueprint] = []
        for r_idx, req in enumerate(requests):
            cov = covers[r_idx]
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
            packets.append(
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
        return packets


__all__ = [
    "DEFAULT_FLOW_DIT_CKPT",
    "DEFAULT_TOPO_LM_CKPT",
    "FlowV8PacketGenerator",
    "MultiPagePacketBlueprint",
    "PacketRequest",
    "RiderRole",
    "TopologyMode",
    "build_packet_request_from_r35",
    "carrier_identity_from_r35_scenario",
]
