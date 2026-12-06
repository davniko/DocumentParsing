"""Track 2: 3-Way Quadrant Recombination + Boutique-Elastic Layout Synthesis (Quadrant-Mix v1).

Decomposes Page 0 into three independent real-OCR structural donors:
  - Donor A (Upper-Left Parties + Route/Vessel Band): Shipper, Consignee, Notify, Contacts,
    VAT/Tax IDs, Vessel, Voyage, POL/POD/POR/PODel — keeping parties & route 100% geographically
    consistent.
  - Donor B (Upper-Right Header + B/L No. + Clauses/Booking Refs): Document title, top banner
    (if any), B/L No., Booking/Export refs, carrier receipt clauses — independently shifting
    B/L placement and right-hand boilerplate topology.
  - Donor C (Lower Cargo Table + Marks & Numbers + Containers/Goods + Footer + Pages 2..N Riders):
    Full cargo table and rider pages, with B/L rewritten to Donor B and Vessel/Voyage/POL/
    Exporter-Country/Consignee-VAT-Country rewritten to Donor A.

Optional `enable_boutique_elastic=True` shifts macro column gutters and inter-band whitespace
anchors using empirical bounds mined leak-free from novel boutique-forwarder HBL layouts while
preserving every individual OCR region's authentic font height and box aspect ratio.
"""

from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from document_ocr.hashing import canonical_json_bytes
from document_ocr.label_schemas.bill_of_lading_r34 import BillOfLadingR34DirectTarget
from document_ocr.spatial_inputs.paddle import (
    PaddlePage,
    PaddleRegion,
    pages_from_record,
    serialize,
    validate,
)
from document_ocr.spatial_inputs.paddle_layout_jitter import (
    PaddleLayoutJitterPolicy,
    apply_paddle_layout_jitter,
    pages_to_dicts,
)
from document_ocr.synthesis.direct_layout.blueprint import verify_target_grounding
from document_ocr.synthesis.direct_layout.ocr_noise import (
    PaddleOcrBoxNoisePolicy,
    apply_paddle_ocr_box_noise,
)
from document_ocr.synthesis.direct_layout.zone_mix import (
    _CONSIGNEE_VAT_COUNTRY_RE,
    _EGYPT_CORRIDOR_RE,
    _EXPLICIT_NEG_FOOTER_RE,
    _EXPORTER_COUNTRY_CODE_RE,
    _EXPORTER_COUNTRY_NAME_RE,
    _NON_NEG_FOOTER_RE,
    _UAE_CORRIDOR_RE,
    ZoneMixConfig,
    _detect_brands,
    _horizontal_frame,
    _lower_has_donor_party_leak,
    _median_box_height_norm,
    _norm_alnum,
    _resolve_party_country,
    _rewrite_stale_literals,
    _upper_destination_corridor,
    _upper_freight_conflict,
    _upper_has_stale_cargo_residue,
    find_clean_seam,
    has_amputated_party_details,
    has_duplicate_cargo_header,
    has_rider_bl_conflict,
    has_severe_box_collision,
)
from document_ocr.synthesis.paddle_reflow import rectangle_order
from document_ocr.synthesis.r34_fields import (
    freight_arrangement_survived,
    reconcile_surviving_number_of_originals,
    reconcile_surviving_service_mode,
)

_ROUTE_CAPTION_RE = re.compile(
    r"\b(?:VESSEL|PRE[- ]?CARRIAGE|PORT\s+OF\s+LOAD|OCEAN\s+VESSEL)\b",
    re.I,
)


class QuadrantMixConfig(BaseModel):
    """Configuration & strict 3-way fail-closed coherence thresholds for Quadrant-Mix v1."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = 3421
    min_seam_y_frac: float = Field(default=0.26, ge=0.15, le=0.55)
    max_seam_y_frac: float = Field(default=0.60, ge=0.25, le=0.70)
    min_route_y_frac: float = Field(default=0.19, ge=0.12, le=0.40)
    min_gutter_x_frac: float = Field(default=0.42, ge=0.35, le=0.55)
    max_gutter_x_frac: float = Field(default=0.56, ge=0.45, le=0.65)
    banner_cutoff_y_frac: float = Field(default=0.065, ge=0.02, le=0.12)
    gutter_pad_frac: float = Field(default=0.010, ge=0.002, le=0.04)
    band_gap_frac: float = Field(default=0.008, ge=0.002, le=0.04)
    seam_gap_frac: float = Field(default=0.012, ge=0.002, le=0.05)
    min_y_scale_lower: float = Field(default=0.94, ge=0.75, le=1.0)
    min_font_height_ratio: float = Field(default=0.78, ge=0.5, le=1.0)
    max_font_height_ratio: float = Field(default=1.28, ge=1.0, le=2.0)
    max_margin_scale_delta: float = Field(default=0.15, ge=0.02, le=0.35)
    enforce_carrier_coherence: bool = True
    enforce_corridor_coherence: bool = True
    enforce_negotiability_coherence: bool = True
    enable_boutique_elastic: bool = False
    elastic_gutter_range: tuple[float, float] = (0.45, 0.55)
    elastic_top_pad_range: tuple[float, float] = (-0.012, 0.025)
    elastic_seam_pad_range: tuple[float, float] = (0.008, 0.028)

    def to_zone_mix_config(self) -> ZoneMixConfig:
        return ZoneMixConfig(
            seed=self.seed,
            min_seam_y_frac=self.min_seam_y_frac,
            max_seam_y_frac=self.max_seam_y_frac,
            seam_gap_frac=self.seam_gap_frac,
            min_y_scale_lower=self.min_y_scale_lower,
            min_font_height_ratio=self.min_font_height_ratio,
            max_font_height_ratio=self.max_font_height_ratio,
            max_margin_scale_delta=self.max_margin_scale_delta,
            enforce_carrier_coherence=self.enforce_carrier_coherence,
            enforce_corridor_coherence=self.enforce_corridor_coherence,
            enforce_negotiability_coherence=self.enforce_negotiability_coherence,
        )


@dataclass(frozen=True)
class QuadrantGeometry:
    """Verified Page-0 3-way structural split coordinates (all normalized to [0, 1])."""

    seam_y: float
    route_y1: float
    x_gutter: float
    banner_cutoff_y: float


def _party_quadrant(
    rec: dict[str, Any],
    role: str,
    geom: QuadrantGeometry,
) -> str:
    """Locate an optional party (`deliveryAgent` / `forwardingAgent`) across the 4 zones."""

    target = rec["target"]
    if "documentPatch" in target:
        target = target["documentPatch"]
    party = (target.get("parties") or {}).get(role)
    if not isinstance(party, dict) or not party.get("name"):
        return "none"
    raw = str(party["name"]).strip()
    needle = _norm_alnum(raw)
    if len(needle) < 4:
        return "none"
    words = [w for w in re.split(r"\W+", raw) if len(w) >= 3]
    prefix = _norm_alnum("".join(words[:2])) if len(words) >= 2 else ""

    p0 = rec["pages"][0]
    pw, ph = float(p0["width"]), float(p0["height"])
    buckets: dict[str, list[str]] = {
        "upper_left": [],
        "upper_right": [],
        "route_band": [],
        "lower": [],
    }
    for reg in p0["regions"]:
        cx = (reg["box"][0] + reg["box"][2]) * 0.5 / pw
        cy = (reg["box"][1] + reg["box"][3]) * 0.5 / ph
        txt = str(reg["text"])
        if cy >= geom.seam_y:
            buckets["lower"].append(txt)
        elif cy >= geom.route_y1:
            buckets["route_band"].append(txt)
        elif cx < geom.x_gutter:
            buckets["upper_left"].append(txt)
        else:
            buckets["upper_right"].append(txt)
    for extra in rec["pages"][1:]:
        for reg in extra.get("regions") or []:
            buckets["lower"].append(str(reg["text"]))

    hits = [k for k, txts in buckets.items() if needle in _norm_alnum(" ".join(txts))]
    if not hits and len(prefix) >= 6:
        hits = [k for k, txts in buckets.items() if prefix in _norm_alnum(" ".join(txts))]
    if len(hits) == 1:
        return hits[0]
    return "ambiguous"


def find_clean_quadrant(
    rec: dict[str, Any],
    *,
    config: QuadrantMixConfig,
) -> QuadrantGeometry | None:
    """Return verified `(seam_y, route_y1, x_gutter)` or None if Page 0 cannot split cleanly."""

    seam_y = find_clean_seam(rec, config=config.to_zone_mix_config())
    if seam_y is None:
        return None
    pages = rec.get("pages") or []
    if not pages:
        return None
    p0 = pages[0]
    pw, ph = float(p0["width"]), float(p0["height"])
    target = rec["target"]
    if "documentPatch" in target:
        target = target["documentPatch"]

    # Collect route/vessel needles to locate the top of the route band (`route_y1`).
    route_needles: list[str] = []
    route = target.get("route") or {}
    for rk in ("portOfLoading", "portOfDischarge", "placeOfReceipt", "placeOfDelivery"):
        loc = route.get(rk)
        if isinstance(loc, dict) and loc.get("name"):
            n = _norm_alnum(str(loc["name"]))
            if len(n) >= 4:
                route_needles.append(n)
    vessel = str((target.get("transport") or {}).get("vesselName") or "")
    if len(_norm_alnum(vessel)) >= 4:
        route_needles.append(_norm_alnum(vessel))

    route_y1: float | None = None
    for reg in p0.get("regions") or []:
        y1 = float(reg["box"][1]) / ph
        y2 = float(reg["box"][3]) / ph
        if y2 > seam_y + 0.002 or y1 < config.min_route_y_frac:
            continue
        txt = str(reg.get("text") or "")
        na = _norm_alnum(txt)
        if any(nd in na for nd in route_needles) or _ROUTE_CAPTION_RE.search(txt):
            route_y1 = y1 if route_y1 is None else min(route_y1, y1)

    if route_y1 is None or route_y1 < config.min_route_y_frac or route_y1 >= seam_y - 0.025:
        return None

    bl_needle = _norm_alnum(str(target.get("billOfLadingNumber") or ""))
    if len(bl_needle) < 4:
        return None

    parties = target.get("parties") or {}
    left_party_needles: list[str] = []
    for rk in ("shipper", "consignee"):
        p = parties.get(rk)
        if isinstance(p, dict) and p.get("name"):
            n = _norm_alnum(str(p["name"]))
            if len(n) >= 4:
                left_party_needles.append(n)
    for nparty in parties.get("notifyParties") or []:
        if isinstance(nparty, dict) and nparty.get("name"):
            n = _norm_alnum(str(nparty["name"]))
            if len(n) >= 4:
                left_party_needles.append(n)

    top_regs = [
        reg
        for reg in p0.get("regions") or []
        if (float(reg["box"][1]) + float(reg["box"][3])) * 0.5 / ph < route_y1 - 0.001
    ]
    if len(top_regs) < 8:
        return None

    # Find a zero-crossing vertical gutter in [min_gutter_x, max_gutter_x] (below top banner).
    grid = np.linspace(config.min_gutter_x_frac, config.max_gutter_x_frac, 29)
    for gx_val in grid:
        gx = float(gx_val)
        crosses = [
            reg
            for reg in top_regs
            if (float(reg["box"][0]) / pw < gx - 0.004 and float(reg["box"][2]) / pw > gx + 0.004)
            and float(reg["box"][1]) / ph >= config.banner_cutoff_y_frac
        ]
        if crosses:
            continue
        left_regs = [
            reg
            for reg in top_regs
            if (float(reg["box"][0]) + float(reg["box"][2])) * 0.5 / pw < gx
            and not (
                float(reg["box"][1]) / ph < config.banner_cutoff_y_frac
                and float(reg["box"][2]) / pw > gx + 0.004
            )
        ]
        right_regs = [
            reg
            for reg in top_regs
            if (float(reg["box"][0]) + float(reg["box"][2])) * 0.5 / pw >= gx
            or (
                float(reg["box"][1]) / ph < config.banner_cutoff_y_frac
                and float(reg["box"][0]) / pw < gx - 0.004
                and float(reg["box"][2]) / pw > gx + 0.004
            )
        ]
        if len(left_regs) < 4 or len(right_regs) < 3:
            continue
        left_txt = _norm_alnum(" ".join(str(r["text"]) for r in left_regs))
        right_txt = _norm_alnum(" ".join(str(r["text"]) for r in right_regs))
        if (
            bl_needle in right_txt
            and bl_needle not in left_txt
            and all(pn in left_txt and pn not in right_txt for pn in left_party_needles)
        ):
            return QuadrantGeometry(
                seam_y=seam_y,
                route_y1=route_y1,
                x_gutter=round(gx, 4),
                banner_cutoff_y=config.banner_cutoff_y_frac,
            )
    return None


def _split_upper_quadrants(
    page: PaddlePage,
    geom: QuadrantGeometry,
) -> tuple[list[PaddleRegion], list[PaddleRegion], list[PaddleRegion], list[PaddleRegion]]:
    """Return `(top_banner, upper_left, upper_right_no_banner, route_band)`."""

    pw, ph = float(page.width), float(page.height)
    top_banner: list[PaddleRegion] = []
    upper_left: list[PaddleRegion] = []
    upper_right: list[PaddleRegion] = []
    route_band: list[PaddleRegion] = []

    for r in page.regions:
        x1, y1, x2, y2 = r.box[0] / pw, r.box[1] / ph, r.box[2] / pw, r.box[3] / ph
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        if cy >= geom.seam_y:
            continue
        if cy >= geom.route_y1 - 0.001:
            route_band.append(r)
        elif (
            y1 < geom.banner_cutoff_y and x1 < geom.x_gutter - 0.004 and x2 > geom.x_gutter + 0.004
        ):
            top_banner.append(r)
        elif cx < geom.x_gutter:
            upper_left.append(r)
        else:
            upper_right.append(r)
    return top_banner, upper_left, upper_right, route_band


def _det_rng(seed: int, identity: str) -> np.random.Generator:
    digest = hashlib.blake2b(f"{seed}:{identity}".encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def generate_quadrant_mix_sample(
    *,
    left_route_donor: dict[str, Any],
    right_header_donor: dict[str, Any],
    lower_donor: dict[str, Any],
    document_id: str,
    config: QuadrantMixConfig,
    ocr_noise_policy: PaddleOcrBoxNoisePolicy | None = None,
    jitter_policy: PaddleLayoutJitterPolicy | None = None,
) -> dict[str, Any] | None:
    """Stitch 3 independent real donors `(Left+Route A, Right+BL B, Lower+Riders C)` fail-closed."""

    geom_a = find_clean_quadrant(left_route_donor, config=config)
    geom_b = find_clean_quadrant(right_header_donor, config=config)
    seam_c = find_clean_seam(lower_donor, config=config.to_zone_mix_config())
    if geom_a is None or geom_b is None or seam_c is None:
        return None

    # Track optional deliveryAgent / forwardingAgent ownership across all 3 donors.
    geom_c_proxy = QuadrantGeometry(
        seam_y=seam_c, route_y1=seam_c * 0.7, x_gutter=0.5, banner_cutoff_y=0.065
    )
    opt_owners: dict[str, dict[str, Any] | None] = {}
    opt_owner_sources: dict[str, str] = {}
    for role in ("deliveryAgent", "forwardingAgent"):
        qa = _party_quadrant(left_route_donor, role, geom_a)
        qb = _party_quadrant(right_header_donor, role, geom_b)
        qc = _party_quadrant(lower_donor, role, geom_c_proxy)
        if "ambiguous" in (qa, qb, qc):
            return None
        # Prevent dropped Donor-A upper_right deliveryAgent address tails from dangling into
        # Route-Band A beneath Donor B's own upper_right agent block.
        if qa == "upper_right":
            return None
        kept: list[tuple[str, dict[str, Any]]] = []
        if qa in ("upper_left", "route_band"):
            t_a_raw = left_route_donor["target"]
            if "documentPatch" in t_a_raw:
                t_a_raw = t_a_raw["documentPatch"]
            kept.append(("a", copy.deepcopy((t_a_raw.get("parties") or {})[role])))
        if qb == "upper_right":
            t_b_raw = right_header_donor["target"]
            if "documentPatch" in t_b_raw:
                t_b_raw = t_b_raw["documentPatch"]
            kept.append(("b", copy.deepcopy((t_b_raw.get("parties") or {})[role])))
        if qc == "lower":
            t_c_raw = lower_donor["target"]
            if "documentPatch" in t_c_raw:
                t_c_raw = t_c_raw["documentPatch"]
            kept.append(("c", copy.deepcopy((t_c_raw.get("parties") or {})[role])))
        if len(kept) > 1:
            return None
        if kept:
            opt_owner_sources[role] = kept[0][0]
            opt_owners[role] = kept[0][1]
        else:
            opt_owners[role] = None

    t_a = copy.deepcopy(left_route_donor["target"])
    if "documentPatch" in t_a:
        t_a = t_a["documentPatch"]
    t_b = copy.deepcopy(right_header_donor["target"])
    if "documentPatch" in t_b:
        t_b = t_b["documentPatch"]
    t_c = copy.deepcopy(lower_donor["target"])
    if "documentPatch" in t_c:
        t_c = t_c["documentPatch"]

    # Negotiability must agree between Left-Consignee A (`TO ORDER`) and Right-Title B!
    if config.enforce_negotiability_coherence and t_a.get("negotiability") != t_b.get(
        "negotiability"
    ):
        return None

    pages_a = pages_from_record(left_route_donor)
    pages_b = pages_from_record(right_header_donor)
    pages_c = pages_from_record(lower_donor)
    pw_a, ph_a = float(pages_a[0].width), float(pages_a[0].height)
    pw_b, ph_b = float(pages_b[0].width), float(pages_b[0].height)
    pw_c, ph_c = float(pages_c[0].width), float(pages_c[0].height)

    _, left_a, _, route_a = _split_upper_quadrants(pages_a[0], geom_a)
    banner_b, _, right_b, _ = _split_upper_quadrants(pages_b[0], geom_b)
    lower_c_raw = [r for r in pages_c[0].regions if (r.box[1] + r.box[3]) * 0.5 / ph_c >= seam_c]
    if len(left_a) < 5 or len(right_b) < 3 or len(route_a) < 3 or len(lower_c_raw) < 10:
        return None

    # Guard 0 (Residue): Zero cargo headers/weights/containers from A or B above seam.
    if _upper_has_stale_cargo_residue(left_a + route_a, t_a):
        return None
    if _upper_has_stale_cargo_residue(banner_b + right_b, t_b):
        return None

    # Guard 1: 3-way font-height continuity across A, B, and C.
    h_a = _median_box_height_norm(left_a + route_a, ph_a)
    h_b = _median_box_height_norm(right_b, ph_b)
    h_c = _median_box_height_norm(lower_c_raw, ph_c)
    font_ratio_ba = h_b / max(h_a, 1e-4)
    font_ratio_ca = h_c / max(h_a, 1e-4)
    if not (config.min_font_height_ratio <= font_ratio_ba <= config.max_font_height_ratio):
        return None
    if not (config.min_font_height_ratio <= font_ratio_ca <= config.max_font_height_ratio):
        return None

    # Guard 2: 3-way non-vessel carrier-brand coherence.
    vessel_a = str((t_a.get("transport") or {}).get("vesselName") or "")
    vessel_b = str((t_b.get("transport") or {}).get("vesselName") or "")
    vessel_c = str((t_c.get("transport") or {}).get("vesselName") or "")
    kept_a_lines = "\n".join(r.text for r in left_a + route_a)
    kept_b_lines = "\n".join(r.text for r in banner_b + right_b)
    kept_c_lines = "\n".join(
        [*(r.text for r in lower_c_raw), *(r.text for p in pages_c[1:] for r in p.regions)]
    )
    full_a_text = str(left_route_donor.get("joinedRawText") or serialize(pages_a, geometry="none"))
    full_b_text = str(
        right_header_donor.get("joinedRawText") or serialize(pages_b, geometry="none")
    )
    full_c_text = str(lower_donor.get("joinedRawText") or serialize(pages_c, geometry="none"))
    roles_a: list[str] = ["shipper", "consignee", "notifyParties"]
    roles_b: list[str] = []
    roles_c: list[str] = []
    for role, src in opt_owner_sources.items():
        if src == "a":
            roles_a.append(role)
        elif src == "b":
            roles_b.append(role)
        elif src == "c":
            roles_c.append(role)
    if has_amputated_party_details(kept_a_lines, full_a_text, t_a.get("parties"), roles_a):
        return None
    if has_amputated_party_details(kept_b_lines, full_b_text, t_b.get("parties"), roles_b):
        return None
    if has_amputated_party_details(kept_c_lines, full_c_text, t_c.get("parties"), roles_c):
        return None
    blob_a = " ".join(r.text for r in left_a + route_a)
    blob_b = " ".join(r.text for r in banner_b + right_b)
    if _upper_freight_conflict(blob_a + " " + blob_b, t_c):
        return None
    blob_c = (
        " ".join(r.text for r in lower_c_raw)
        + " "
        + " ".join(r.text for p in pages_c[1:] for r in p.regions)
    )

    combined_target: dict[str, Any] = {}
    # B/L & Booking numbers come strictly from Upper-Right Donor B.
    for k in (
        "billOfLadingNumber",
        "originalBillOfLadingNumber",
        "masterBillOfLadingNumber",
        "bookingNumber",
    ):
        if k in t_b:
            combined_target[k] = copy.deepcopy(t_b[k])
    # Negotiability, Shipper/Consignee/Notify, Route, Vessel come from Donor A.
    for k in ("negotiability", "parties", "route", "transport"):
        if k in t_a:
            combined_target[k] = copy.deepcopy(t_a[k])

    ok_svc, merged_svc = reconcile_surviving_service_mode(
        [
            (t_a.get("serviceMode"), kept_a_lines, full_a_text),
            (t_b.get("serviceMode"), kept_b_lines, full_b_text),
            (t_c.get("serviceMode"), kept_c_lines, full_c_text),
        ]
    )
    if not ok_svc:
        return None
    if merged_svc is not None:
        combined_target["serviceMode"] = merged_svc

    parties_out = combined_target.setdefault("parties", {})
    for role in ("deliveryAgent", "forwardingAgent"):
        if opt_owners[role] is None:
            parties_out.pop(role, None)
        else:
            parties_out[role] = opt_owners[role]
    if not freight_arrangement_survived(
        t_c.get("freight"), kept_text=kept_c_lines, full_text=full_c_text
    ):
        return None
    # Cargo, containers, weights, freight, dates, placeOfIssue come from Lower Donor C.
    for k in (
        "containerInformation",
        "goodsItemDetails",
        "freight",
        "issueDate",
        "shippedOnBoardDate",
        "placeOfIssue",
        "declaredTotals",
        "totalNumberOfPackages",
        "totalGrossWeight",
        "totalNetWeight",
        "totalVolume",
    ):
        if k in t_c:
            combined_target[k] = copy.deepcopy(t_c[k])

    ok_orig, resolved_orig = reconcile_surviving_number_of_originals(
        [
            (t_a.get("numberOfOriginals"), kept_a_lines, full_a_text),
            (t_b.get("numberOfOriginals"), kept_b_lines, full_b_text),
            (t_c.get("numberOfOriginals"), kept_c_lines, full_c_text),
        ],
        negotiability=combined_target.get("negotiability"),
        header_text=kept_b_lines + "\n" + kept_a_lines,
    )
    if not ok_orig:
        return None
    if resolved_orig is not None:
        combined_target["numberOfOriginals"] = resolved_orig

    if (
        isinstance(combined_target.get("serviceMode"), dict)
        and combined_target["serviceMode"].get("loadMode") == "BREAKBULK"
        and combined_target.get("containerInformation")
    ):
        return None

    try:
        validated = BillOfLadingR34DirectTarget.model_validate_json(
            canonical_json_bytes(combined_target), strict=True
        )
        canonical_target = validated.canonical_target()
    except Exception:
        return None
    brands_a = _detect_brands(blob_a, exclude_vessel=vessel_a)
    brands_b = _detect_brands(blob_b, exclude_vessel=vessel_b)
    brands_c = _detect_brands(blob_c, exclude_vessel=vessel_c)
    all_brand_sets = [bs for bs in (brands_a, brands_b, brands_c) if bs]
    if config.enforce_carrier_coherence and len(all_brand_sets) >= 2:
        common = set.intersection(*all_brand_sets)
        if not common:
            return None

    # Guard 3: Corridor & Exporter/Consignee country reconciliation.
    upper_corridor = _upper_destination_corridor(t_a)
    lower_has_egypt = bool(_EGYPT_CORRIDOR_RE.search(blob_c)) or bool(
        _EGYPT_CORRIDOR_RE.search(blob_b)
    )
    lower_has_uae = bool(_UAE_CORRIDOR_RE.search(blob_c))
    host_shipper_country, host_shipper_iso2 = _resolve_party_country(t_a, "shipper")
    host_consignee_country, host_consignee_iso2 = _resolve_party_country(t_a, "consignee")
    lower_all_regs = [*lower_c_raw, *(r for p in pages_c[1:] for r in p.regions)]
    lower_has_exp_country = any(
        _EXPORTER_COUNTRY_NAME_RE.search(r.text) or _EXPORTER_COUNTRY_CODE_RE.search(r.text)
        for r in lower_all_regs
    )
    lower_has_cons_country = any(_CONSIGNEE_VAT_COUNTRY_RE.search(r.text) for r in lower_all_regs)
    if config.enforce_corridor_coherence:
        if lower_has_egypt and upper_corridor != "egypt":
            return None
        if lower_has_uae and upper_corridor == "egypt" and not lower_has_egypt:
            return None
        if lower_has_exp_country and (host_shipper_country is None or host_shipper_iso2 is None):
            return None
        if lower_has_cons_country and (
            host_consignee_country is None or host_consignee_iso2 is None
        ):
            return None

    # Guard 4: Lower-C negotiability coherence with Donor A/B negotiability.
    neg_a = str(t_a.get("negotiability") or "")
    lower_has_non_neg = bool(_NON_NEG_FOOTER_RE.search(blob_c))
    lower_has_exp_neg = bool(_EXPLICIT_NEG_FOOTER_RE.search(blob_c))
    if config.enforce_negotiability_coherence:
        if neg_a == "negotiable" and lower_has_non_neg:
            return None
        if neg_a == "non_negotiable" and lower_has_exp_neg and not lower_has_non_neg:
            return None

    # Guard 5: Horizontal frame compatibility across A and C.
    u_x1, u_x2 = _horizontal_frame(left_a + route_a, pw_a)
    l_x1, l_x2 = _horizontal_frame(lower_c_raw, pw_c)
    margin_scale_x = max(u_x2 - u_x1, 0.30) / max(l_x2 - l_x1, 0.30)
    if abs(margin_scale_x - 1.0) > config.max_margin_scale_delta:
        return None

    # Compute deterministic elastic macro-frame parameters (preserving every box's w & h!).
    rng = _det_rng(config.seed, document_id)
    top_shift_norm = 0.0
    seam_gap = config.seam_gap_frac
    gutter_target = max(geom_a.x_gutter, geom_b.x_gutter)
    if config.enable_boutique_elastic:
        top_shift_norm = float(rng.uniform(*config.elastic_top_pad_range))
        seam_gap = float(rng.uniform(*config.elastic_seam_pad_range))
        gutter_target = float(rng.uniform(*config.elastic_gutter_range))

    # Place Banner B (optional, top y < banner_cutoff) on canvas A.
    stitched_banner: list[PaddleRegion] = []
    banner_max_y_px = 0.0
    for r in banner_b:
        y1_n = max(0.006, r.box[1] / ph_b + top_shift_norm)
        y2_n = y1_n + (r.box[3] - r.box[1]) / ph_b
        stitched_banner.append(
            PaddleRegion(
                0,
                r.text,
                (
                    round(max(0.0, min(pw_a - 2.0, (r.box[0] / pw_b) * pw_a)), 3),
                    round(max(0.0, min(ph_a - 2.0, y1_n * ph_a)), 3),
                    round(max(1.0, min(pw_a, (r.box[2] / pw_b) * pw_a)), 3),
                    round(max(1.0, min(ph_a, y2_n * ph_a)), 3),
                ),
            )
        )
        banner_max_y_px = max(banner_max_y_px, y2_n * ph_a)

    # Place Upper-Left A strictly below banner_max_y_px and left of gutter_target.
    left_a_min_y = min(r.box[1] / ph_a for r in left_a)
    left_a_max_x = max(r.box[2] / pw_a for r in left_a)
    # Shift Upper-Left A vertically so it clears banner_b cleanly with optional top_shift_norm.
    left_top_target = max(
        0.012,
        left_a_min_y + top_shift_norm,
        (banner_max_y_px / ph_a) + 0.008 if stitched_banner else 0.012,
    )
    left_dy_px = (left_top_target - left_a_min_y) * ph_a
    # If elastic gutter is tighter than left_a_max_x, keep gutter safely right of left_a_max_x!
    effective_gutter = max(gutter_target, left_a_max_x + config.gutter_pad_frac)
    if effective_gutter > 0.62:
        return None

    stitched_left: list[PaddleRegion] = []
    for r in left_a:
        stitched_left.append(
            PaddleRegion(
                0,
                r.text,
                (
                    round(r.box[0], 3),
                    round(r.box[1] + left_dy_px, 3),
                    round(r.box[2], 3),
                    round(r.box[3] + left_dy_px, 3),
                ),
            )
        )

    # Place Upper-Right B strictly right of effective_gutter and below banner_max_y_px,
    # keeping each box's real width/height intact (pure translation + tiny scale only if needed).
    right_b_min_x = min(r.box[0] / pw_b for r in right_b)
    right_b_max_x = max(r.box[2] / pw_b for r in right_b)
    right_b_span_x = max(right_b_max_x - right_b_min_x, 0.10)
    avail_right_x = max(0.985 - effective_gutter, 0.05)
    # Reject if Right-B would need horizontal compression > 12%.
    if right_b_span_x > avail_right_x * 1.12:
        return None
    right_x_scale = min(1.0, avail_right_x / right_b_span_x)
    right_b_min_y = min(r.box[1] / ph_b for r in right_b)
    right_top_target = max(
        0.012,
        right_b_min_y + top_shift_norm,
        (banner_max_y_px / ph_a) + 0.008 if stitched_banner else 0.012,
    )

    stitched_right: list[PaddleRegion] = []
    for r in right_b:
        nx1 = effective_gutter + ((r.box[0] / pw_b) - right_b_min_x) * right_x_scale
        nx2 = effective_gutter + ((r.box[2] / pw_b) - right_b_min_x) * right_x_scale
        ny1 = right_top_target + ((r.box[1] / ph_b) - right_b_min_y)
        ny2 = ny1 + (r.box[3] - r.box[1]) / ph_b
        stitched_right.append(
            PaddleRegion(
                0,
                r.text,
                (
                    round(max(0.0, min(pw_a - 2.0, nx1 * pw_a)), 3),
                    round(max(0.0, min(ph_a - 2.0, ny1 * ph_a)), 3),
                    round(max(1.0, min(pw_a, nx2 * pw_a)), 3),
                    round(max(1.0, min(ph_a, ny2 * ph_a)), 3),
                ),
            )
        )

    # Place Route-Band A strictly below max(bottom(Left-A), bottom(Right-B)) + band_gap.
    top_quads_bottom_px = max(r.box[3] for r in stitched_left + stitched_right)
    route_a_min_y_px = min(r.box[1] for r in route_a)
    route_dy_px = (top_quads_bottom_px + config.band_gap_frac * ph_a) - route_a_min_y_px
    stitched_route = [
        PaddleRegion(
            0,
            r.text,
            (
                round(r.box[0], 3),
                round(r.box[1] + route_dy_px, 3),
                round(r.box[2], 3),
                round(r.box[3] + route_dy_px, 3),
            ),
        )
        for r in route_a
    ]

    upper_all = stitched_banner + stitched_left + stitched_right + stitched_route
    upper_max_px = max(r.box[3] for r in upper_all)

    # Guard 6: Vertical budget compatibility for Lower C (zero height squashing!).
    lower_min_norm = min(r.box[1] / ph_c for r in lower_c_raw)
    lower_max_norm = max(r.box[3] / ph_c for r in lower_c_raw)
    lower_span_norm = max(lower_max_norm - lower_min_norm, 0.05)
    target_top_px = upper_max_px + seam_gap * ph_a
    avail_px = max(ph_a * 0.985 - target_top_px, 0.0)
    natural_lower_px = lower_span_norm * ph_a
    if avail_px < natural_lower_px * config.min_y_scale_lower:
        return None
    y_scale_c = min(1.0, avail_px / max(natural_lower_px, 1.0))

    stitched_lower: list[PaddleRegion] = []
    for r in lower_c_raw:
        nx1 = u_x1 + ((r.box[0] / pw_c) - l_x1) * margin_scale_x
        nx2 = u_x1 + ((r.box[2] / pw_c) - l_x1) * margin_scale_x
        y1 = target_top_px + ((r.box[1] / ph_c) - lower_min_norm) * ph_a * y_scale_c
        y2 = target_top_px + ((r.box[3] / ph_c) - lower_min_norm) * ph_a * y_scale_c
        if y2 <= y1 + 1.0:
            y2 = y1 + 1.0
        stitched_lower.append(
            PaddleRegion(
                0,
                r.text,
                (
                    round(max(0.0, min(pw_a - 2.0, nx1 * pw_a)), 3),
                    round(max(0.0, min(ph_a - 2.0, y1)), 3),
                    round(max(1.0, min(pw_a, nx2 * pw_a)), 3),
                    round(max(1.0, min(ph_a, y2)), 3),
                ),
            )
        )

    lower_and_rider_pages = [
        PaddlePage(0, pw_a, ph_a, tuple(stitched_lower)),
        *[
            PaddlePage(p_idx, float(p.width), float(p.height), p.regions)
            for p_idx, p in enumerate(pages_c[1:], start=1)
        ],
    ]

    # Guard 7: Verify zero party leaks from Donor C below seam OR Donor B into Right-B.
    if _lower_has_donor_party_leak(lower_and_rider_pages, t_c.get("parties") or {}):
        return None
    if _lower_has_donor_party_leak(
        [PaddlePage(0, pw_a, ph_a, tuple(stitched_banner + stitched_right))],
        t_b.get("parties") or {},
    ):
        return None

    # Rewrite Donor C's B/L -> Donor B's B/L, and Vessel/Voyage/POL/Countries -> Donor A's!
    tr_a = t_a.get("transport") or {}
    tr_c = t_c.get("transport") or {}
    host_bl = str(t_b.get("billOfLadingNumber") or "")
    pol_a = str(((t_a.get("route") or {}).get("portOfLoading") or {}).get("name") or "")
    pol_c = str(((t_c.get("route") or {}).get("portOfLoading") or {}).get("name") or "")
    poi_c_obj = t_c.get("placeOfIssue")
    poi_c = (
        str(poi_c_obj.get("name") or "") if isinstance(poi_c_obj, dict) else str(poi_c_obj or "")
    )
    lower_and_rider_pages = _rewrite_stale_literals(
        lower_and_rider_pages,
        replacements=[
            (str(t_c.get("billOfLadingNumber") or ""), host_bl),
            (str(t_c.get("bookingNumber") or ""), str(t_b.get("bookingNumber") or "")),
            (str(tr_c.get("vesselName") or ""), str(tr_a.get("vesselName") or "")),
            (str(tr_c.get("voyageNumber") or ""), str(tr_a.get("voyageNumber") or "")),
        ],
        host_bl=host_bl,
        host_shipper_country=host_shipper_country,
        host_shipper_iso2=host_shipper_iso2,
        host_consignee_country=host_consignee_country,
        host_consignee_iso2=host_consignee_iso2,
        donor_pol=pol_c or None,
        host_pol=pol_a or None,
        lower_place_of_issue=poi_c or None,
    )

    page0_regions = rectangle_order(upper_all + list(lower_and_rider_pages[0].regions))
    pre_seam_norm = 0.5 * (upper_max_px + target_top_px) / ph_a
    pre_y1s = [r.box[1] / ph_a for r in page0_regions]
    all_pages = (
        PaddlePage(0, pw_a, ph_a, tuple(page0_regions)),
        *lower_and_rider_pages[1:],
    )
    validate(all_pages)

    noise_receipt = None
    if ocr_noise_policy is not None:
        all_pages, noise_receipt = apply_paddle_ocr_box_noise(
            all_pages, policy=ocr_noise_policy, identity=document_id
        )

    jitter_receipt = None
    if jitter_policy is not None:
        all_pages, jitter_receipt = apply_paddle_layout_jitter(
            all_pages, policy=jitter_policy, identity=document_id
        )

    # Post-assembly fail-closed Gate-B purity guards (collisions, duplicate headers, rider B/L,
    # brand, corridor, and negotiability coherence).
    if (
        has_severe_box_collision(all_pages[0])
        or has_duplicate_cargo_header(all_pages[0])
        or has_rider_bl_conflict(all_pages, host_bl)
    ):
        return None
    full_text_post = " ".join(r.text for p in all_pages for r in p.regions)
    if (
        config.enforce_carrier_coherence
        and len(_detect_brands(full_text_post, exclude_vessel=vessel_a)) >= 2
    ):
        return None
    if (
        config.enforce_corridor_coherence
        and upper_corridor != "egypt"
        and _EGYPT_CORRIDOR_RE.search(full_text_post)
    ):
        return None
    if config.enforce_negotiability_coherence:
        neg_post = str(canonical_target.get("negotiability") or "")
        if neg_post == "negotiable" and _NON_NEG_FOOTER_RE.search(full_text_post):
            return None
        if (
            neg_post == "non_negotiable"
            and _EXPLICIT_NEG_FOOTER_RE.search(full_text_post)
            and not _NON_NEG_FOOTER_RE.search(full_text_post)
        ):
            return None

    raw_text = serialize(all_pages, geometry="none")
    missing = verify_target_grounding(raw_text, canonical_target)
    if missing:
        return None

    post_p0 = all_pages[0]
    if len(post_p0.regions) == len(pre_y1s) and pre_y1s:
        post_y1s = [r.box[1] / float(post_p0.height) for r in post_p0.regions]
        dy_med = float(np.median([a - b for a, b in zip(post_y1s, pre_y1s, strict=True)]))
        seam_y_final = round(max(0.05, min(0.95, pre_seam_norm + dy_med)), 4)
    else:
        seam_y_final = round(pre_seam_norm, 4)

    n_ctrs = len(canonical_target.get("containerInformation") or [])
    gen_name = "quadrant_mix_elastic_v1" if config.enable_boutique_elastic else "quadrant_mix_v1"
    return {
        "documentId": document_id,
        "generator": gen_name,
        "archetype": f"qmix_p{len(all_pages)}_c{n_ctrs}",
        "leftRouteDonorId": left_route_donor["documentId"],
        "rightHeaderDonorId": right_header_donor["documentId"],
        "lowerDonorId": lower_donor["documentId"],
        "seamAudit": {
            "seamYNorm": seam_y_final,
            "gutterXNorm": round(effective_gutter, 4),
            "fontHeightRatio": round(font_ratio_ca, 3),
            "fontHeightRatioRight": round(font_ratio_ba, 3),
            "marginScaleX": round(margin_scale_x, 3),
            "yScaleLower": round(y_scale_c, 3),
            "upperBrands": sorted(brands_a | brands_b),
            "lowerBrands": sorted(brands_c),
            "upperCorridor": upper_corridor,
            "elasticBoutique": config.enable_boutique_elastic,
        },
        "pages": pages_to_dicts(all_pages),
        "joinedRawText": raw_text,
        "positionedText": serialize(all_pages, geometry="centroid"),
        "target": canonical_target,
        "ocrNoise": noise_receipt,
        "layoutJitter": jitter_receipt,
    }
