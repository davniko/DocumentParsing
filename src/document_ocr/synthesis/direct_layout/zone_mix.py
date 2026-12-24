"""Track 1: Cross-Template Macro-Zone Recombination (Zone-Mix v2.2) directly in OCR space.

Stitches Template A's Upper Half (Header / B/L No. + Shipper / Consignee / Notify + Route /
Vessel) with Template B's Lower Half (+ Pages 2..N rider pages: Cargo Table Banner + Headers +
Containers + Marks + Goods + Weights + Dates + Issue Footer) to form reusable hybrid templates
`(Template_A, Template_B)` that instantiate cleanly across multiple synthetic descendants.

Fail-closed cross-seam coherence & purity guards prevent superficial-looking defects:
  1. Exact semantic seam placement strictly ABOVE each donor's cargo table banner/headers,
     adjacent column headers (`Vol`, `CBM`, `Weight`), and first cargo/package/weight/COB
     row (preventing duplicate cargo headers, weights, package counts, or orphaned `Vol` headers).
  2. Fail-closed upper-residue guard verifying zero Upper-A containers/goods/weights/dates
     survive above the seam.
  3. Horizontal margin frame alignment (`0.86 <= scale_x <= 1.14`), font-height continuity
     (`0.78 <= h_lower / h_upper <= 1.28`), and zero vertical height squashing (`y_scale >= 0.94`).
  4. Non-vessel carrier-brand coherence across 38 shipping/forwarder brands (strips `vesselName`
     before brand detection and matches URL domains such as `coscoshipping.eu`).
  5. Destination corridor coherence AND automatic Exporter-Country / ISO-2 code rewriting (via the
     pinned ISO/CLDR country registry; fails closed if a Lower-B exporter-country line cannot be
     reconciled with Host A's shipper country).
  6. Negotiability coherence (distinguishes explicit `NEGOTIABLE BILL` vs standard witness clauses).
  7. Multi-line + column-ordered stale party leak rejection (catches wrapped Consignee Marks in
     Lower B's left column) AND complete stale B/L, rider-page `B/L:`, vessel, voyage, and
     `CLEAN ON BOARD` POL rewriting.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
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
from document_ocr.synthesis.country_presentations import Registry
from document_ocr.synthesis.direct_layout.blueprint import verify_target_grounding
from document_ocr.synthesis.direct_layout.ocr_noise import (
    PaddleOcrBoxNoisePolicy,
    apply_paddle_ocr_box_noise,
)
from document_ocr.synthesis.paddle_reflow import rectangle_order
from document_ocr.synthesis.r34_fields import (
    freight_arrangement_survived,
    reconcile_surviving_number_of_originals,
    reconcile_surviving_service_mode,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_ALNUM_RE = re.compile(r"[^a-z0-9]")

_MOVEMENT_TYPE_CAP_RE = re.compile(
    r"\bTYPE\s+OF\s+MOVEMENT\b|\bIF\s+MIXED,\s*USE\s+DESCRIPTION\b",
    re.I,
)
_CARGO_BANNER_RE = re.compile(
    r"(?:PARTICULARS\s+(?:FURNISHED|DECLARED)\s+BY|"
    r"MARKS\s*(?:&|AND)\s*NO|"
    r"DESCRIPTION\s+OF\s+(?:GOODS|PACKAGES)|"
    r"KIND\s+OF\s+PACKAGES|"
    r"NO\.?\s*(?:&|AND)?\s*KIND\s+OF\s+PKGS?|"
    r"CONTAINER\s+NO\.?\s*(?:AND|&|/)\s*SEAL|"
    r"SAID\s+TO\s+CONTAIN|"
    r"\b\d+\s+CONTAINERS?\s+SAID\s+TO\s+CONTAIN|"
    r"\bSHIPPED\s+ON\s+BOARD\b)",
    re.I,
)
# Upper-residue banner guard excludes bare legal boilerplate "SAID TO CONTAIN" (which carriers
# such as MSC print in their top-right receipt clause at y ~ 0.11 alongside vessel IMO numbers)
# while still failing closed on quantified cargo lines (e.g. "1 CONTAINER SAID TO CONTAIN") and
# every cargo-table header banner.
_UPPER_RESIDUE_BANNER_RE = re.compile(
    r"(?:PARTICULARS\s+(?:FURNISHED|DECLARED)\s+BY|"
    r"MARKS\s*(?:&|AND)\s*NO|"
    r"DESCRIPTION\s+OF\s+(?:GOODS|PACKAGES)|"
    r"KIND\s+OF\s+PACKAGES|"
    r"NO\.?\s*(?:&|AND)?\s*KIND\s+OF\s+PKGS?|"
    r"CONTAINER\s+NO\.?\s*(?:AND|&|/)\s*SEAL|"
    r"\b\d+\s*(?:X\s*\d+|CONTAINERS?|PACKAGES?|CARTONS?|PALLETS?)\b[^.\n]{0,30}SAID\s+TO\s+CONTAIN|"
    r"\bSHIPPED\s+ON\s+BOARD\b)",
    re.I,
)
_CARGO_COL_HEADER_RE = re.compile(
    r"^(?:VOL\.?|VOLUME|CBM|\(CBM\)|GROSS|WEIGHT|GROSS\s+WEIGHT|MEASUREMENT|"
    r"CARRIER'?S\s+RECEIPT|NO\.?\s*OF\s+PKGS?\.?|PACKAGES|QUANTITY|IMO)$",
    re.I,
)

_CARRIER_BRANDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("MAERSK", re.compile(r"\bMAERSK\b|\bSEALAND\b|\bHAMBURG\s+SUD\b|\bMAEU\b", re.I)),
    ("MSC", re.compile(r"\bMEDITERRANEAN\s+SHIPPING\b|\bMSC\b", re.I)),
    ("CMA_CGM", re.compile(r"\bCMA\s*CGM\b|\bAPL\b|\bANL\b", re.I)),
    ("HAPAG_LLOYD", re.compile(r"\bHAPAG[- ]LLOYD\b", re.I)),
    ("COSCO", re.compile(r"COSCOSHIPPING|\bCOSCO\b|\bDIAMOND\s+LINE\b", re.I)),
    ("OOCL", re.compile(r"\bOOCL\b|\bORIENT\s+OVERSEAS\b", re.I)),
    ("ONE", re.compile(r"\bOCEAN\s+NETWORK\s+EXPRESS\b", re.I)),
    ("EVERGREEN", re.compile(r"\bEVERGREEN\b", re.I)),
    ("YANG_MING", re.compile(r"\bY+ANG\s+MING\b", re.I)),
    ("HMM", re.compile(r"\bHYUNDAI\s+MERCHANT\b|\bHMM\s+CO\b", re.I)),
    ("ZIM", re.compile(r"\bZIM\s+INTEGRATED\b", re.I)),
    ("WAN_HAI", re.compile(r"\bWAN\s+HAI\b", re.I)),
    ("PIL", re.compile(r"\bPACIFIC\s+INTERNATIONAL\s+LINES\b", re.I)),
    ("EMIRATES_SHIPPING", re.compile(r"(?<!ARAB\s)\bEMIRATES\s+SHIPPING\b", re.I)),
    ("VASCO_MARITIME", re.compile(r"\bVASCO\s*MARITIME\b|VASCOMARITIME", re.I)),
    ("TRANSOCEAN_LINES", re.compile(r"\bTRANSOCEAN\s+LINES\b", re.I)),
    ("SEA_LEAD", re.compile(r"\bSEA\s*LEAD\b", re.I)),
    ("VMR_LINE", re.compile(r"\bVMR\s+LINE\b", re.I)),
    ("CIMC", re.compile(r"\bCIMC\s+GOLD\s+WIDE\b", re.I)),
    ("OCEANIC_STAR", re.compile(r"\bOCEANIC\s+STAR\s+LINE\b", re.I)),
    ("FAMOUS_PACIFIC", re.compile(r"\bFAMOUS\s+PACIFIC\b", re.I)),
    ("CU_LINES", re.compile(r"\bCU\s+LINES\b", re.I)),
    ("BORCHARD", re.compile(r"\bBORCHARD\s+LINES\b", re.I)),
    ("SHENZHEN_LUCKY", re.compile(r"\bSHENZHEN\s+LUCKY\s+LOGISTICS\b", re.I)),
    ("SITC", re.compile(r"\bSITC\s+CONTAINER\b", re.I)),
    ("TS_LINES", re.compile(r"\bT\.?S\.?\s+LINES\b", re.I)),
    ("KMTC", re.compile(r"\bKMTC\b|\bKOREA\s+MARINE\s+TRANSPORT\b", re.I)),
    ("SINOKOR", re.compile(r"\bSINOKOR\b", re.I)),
    ("RCL", re.compile(r"\bREGIONAL\s+CONTAINER\s+LINES\b", re.I)),
    ("SAFEEN", re.compile(r"\bSAFEEN\s+FEEDERS\b", re.I)),
    ("ARKAS", re.compile(r"\bARKAS\b", re.I)),
    ("TURKON", re.compile(r"\bTURKON\b", re.I)),
    ("GRIMALDI", re.compile(r"\bGRIMALDI\b", re.I)),
    ("MESSINA", re.compile(r"\bIGNAZIO\s+MESSINA\b", re.I)),
    ("TARROS", re.compile(r"\bTARROS\b", re.I)),
    ("DHL", re.compile(r"\bDHL\s+GLOBAL\b|\bDANMAR\b", re.I)),
    ("KUEHNE_NAGEL", re.compile(r"\bKUEHNE\s*\+?\s*NAGEL\b|\bBLUE\s+ANCHOR\b", re.I)),
    ("DSV", re.compile(r"\bDSV\s+OCEAN\b|\bPANALPINA\b", re.I)),
    ("EMU_LINES", re.compile(r"\bEMU\s+LINES\b", re.I)),
    ("FRACHT_HELVETIA", re.compile(r"\bFRACHT\s+FWO\b|\bHELVETIA\s+CONTAINER\b", re.I)),
    ("NLINE", re.compile(r"\bNLINE\s+SHIPPING\b", re.I)),
    ("GLOBELINK", re.compile(r"\bGLOBELINK\s+CONTAINER\b", re.I)),
    (
        "SCHENKER_GOL",
        re.compile(r"\bGREAT\s+OCEAN\s+LINE\b|\bDB\s+SCHENKER\b|\bSCHENKER\s+ITALIANA\b", re.I),
    ),
    ("EXPEDITORS", re.compile(r"\bEXPEDITORS\s+INTERNATIONAL\b", re.I)),
    ("AMASS_GLOBAL", re.compile(r"\bAMASS\s+GLOBAL\b", re.I)),
    ("ADMIRAL", re.compile(r"\bADMIRAL\s+CONTAINER\s+LINES\b", re.I)),
    ("PENAVICO", re.compile(r"\bPENAVICO\b", re.I)),
    ("GLC_OCEAN", re.compile(r"\bGLC\s+OCEAN\s+LINES\b", re.I)),
    ("AOL_CONTAINER", re.compile(r"\bAOL\s+CONTAINER\s+LINE\b", re.I)),
    ("HAEROU_LINE", re.compile(r"\bHAEROU\s+LINE\b", re.I)),
    ("POLESTAR_LINE", re.compile(r"\bPOLESTAR\s+LINE\b", re.I)),
    ("PYRAMIDLINES", re.compile(r"\bPYRAMIDLINES\b", re.I)),
    ("SCLINES", re.compile(r"\bSCLINES\s+SHIPPING\b", re.I)),
    ("GLOBERUNNERS", re.compile(r"\bGLOBERUNNERS\b", re.I)),
    ("OVP_SHIPPING", re.compile(r"\bOVP\s+SHIPPING\b|CarrierOVP", re.I)),
    ("TRANSLINER", re.compile(r"\bTRANSLINER\b", re.I)),
    ("UNITED_SHIPPING", re.compile(r"\bUNITED\s+SHIPPING\s+CO\b", re.I)),
    ("MG_INTL", re.compile(r"\bM\.?G\.?\s+INTERNATIONAL\s+(?:OCEAN|LOGISTICS)\b", re.I)),
)

_FREIGHT_ARR_RE = re.compile(r"\bFREIGHT\s+(PREPAID|COLLECT)\b", re.I)


def _upper_freight_conflict(upper_text: str, lower_target: dict[str, Any]) -> bool:
    """Reject if upper-half text states a freight arrangement contradicting lower_target."""
    matches = {m.group(1).lower() for m in _FREIGHT_ARR_RE.finditer(upper_text)}
    if not matches:
        return False
    lower_arr = str(((lower_target.get("freight") or {}).get("paymentArrangement")) or "").lower()
    if not lower_arr:
        return True
    return any(m != lower_arr for m in matches)


_CARGO_HDR_DUP_RE = re.compile(
    r"(?:PARTICULARS\s+(?:FURNISHED|DECLARED)\s+BY|"
    r"MARKS\s*(?:&|AND)\s*NO|"
    r"DESCRIPTION\s+OF\s+(?:GOODS|PACKAGES)|"
    r"KIND\s+OF\s+PACKAGES)",
    re.I,
)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def has_severe_box_collision(page0: PaddlePage) -> bool:
    """Return True if any two non-trivial OCR regions on Page 0 overlap with IoU > 0.30."""
    pw, ph = float(page0.width), float(page0.height)
    boxes = [
        (r.box[0] / pw, r.box[1] / ph, r.box[2] / pw, r.box[3] / ph)
        for r in page0.regions
        if len(r.text.strip()) >= 3
    ]
    boxes.sort(key=lambda b: b[1])
    for i in range(len(boxes)):
        bi = boxes[i]
        for j in range(i + 1, len(boxes)):
            bj = boxes[j]
            if bj[1] >= bi[3]:
                break
            if _box_iou(bi, bj) > 0.30:
                return True
    return False


def has_duplicate_cargo_header(page0: PaddlePage) -> bool:
    """Return True if vertically separated (`dy > 0.045`) cargo-header banners appear on Page 0."""
    ph = float(page0.height)
    ys = [
        r.box[1] / ph
        for r in page0.regions
        if 0.22 <= r.box[1] / ph <= 0.68
        and len(r.text.strip()) >= 3
        and _CARGO_HDR_DUP_RE.search(r.text)
    ]
    return bool(ys and (max(ys) - min(ys)) > 0.045)


def has_rider_bl_conflict(pages: tuple[PaddlePage, ...], host_bl: str) -> bool:
    """Return True if any rider page (`pages[1:]`) prints a stale B/L mismatching `host_bl`.

    Fails closed both when a rider prints a different B/L number AND when `host_bl` is empty
    while a rider page still carries a labeled Donor B/L number.
    """
    if len(pages) < 2:
        return False
    host_norm = _norm_alnum(host_bl)
    for rp in pages[1:]:
        for r in rp.regions:
            for m_bl in _STALE_BL_LABEL_RE.finditer(r.text):
                found = m_bl.group(1)
                if _ISO_OR_DMY_DATE_RE.fullmatch(found):
                    continue
                if not host_norm or _norm_alnum(found) != host_norm:
                    return True
    return False


def has_exporter_country_conflict(
    pages: tuple[PaddlePage, ...],
    host_shipper_iso2: str | None,
) -> bool:
    """Return True if any page prints an exporter country code conflicting with shipper ISO2."""
    if not host_shipper_iso2:
        return False
    registry = _load_country_registry()
    for p in pages:
        for r in p.regions:
            m_code = _EXPORTER_COUNTRY_CODE_RE.search(r.text)
            if m_code:
                found_c = m_code.group(2).upper()
                try:
                    found_iso = registry.resolve(found_c)
                except ValueError:
                    found_iso = found_c
                if found_iso != host_shipper_iso2:
                    return True
    return False


_EGYPT_CORRIDOR_RE = re.compile(
    r"(?:\bACID\s*(?:NO\.?|NUMBER|CODE|:)?\s*:?\s*\d{10,}|"
    r"\bACID\s*(?:NO\.?|NUMBER|CODE|:)\s*\d|"
    r"\b(?:EGYPT\w*[ \t]+IMPORTER|S[OU]KHNA|ALEXANDRIA|DAMIETTA|"
    r"PORT[ \t]+SAID(?!\s+TO\s+CONTAIN)|DEKHEILA|ADABIYA|SAFAGA|SUEZ|"
    r"PORT[ \t]+TAWFIQ|ABU[ \t]+QIR|EGYPT)\b)",
    re.I,
)
_UAE_CORRIDOR_RE = re.compile(
    r"\b(?:JEBEL\s+ALI|DUBAI|ABU\s+DHABI|KHALIFA\s+PORT|SHARJAH|UNITED\s+ARAB\s+EMIRATES|U\.A\.E\.)\b",
    re.I,
)
_NON_NEG_FOOTER_RE = re.compile(
    r"\b(?:SEA\s*WAYBILL|NON[- ]NEGOTIABLE\s+(?:WAYBILL|BILL)|EXPRESS\s+RELEASE\s+WAYBILL)\b",
    re.I,
)
_EXPLICIT_NEG_FOOTER_RE = re.compile(r"(?<!NON[- ])(?<!NOT\s)\bNEGOTIABLE\s+BILL\b", re.I)
_STALE_BL_LABEL_RE = re.compile(
    r"\b(?:B/L|BILL\s+OF\s+LADING|WAYBILL|BL(?:\s*(?:NO\.?|NUMBER|#)|[\s\-:.]+))"
    r"[\s\-]*(?:NO\.?|NUMBER|#)?\s*[:.]?\s*"
    r"((?=[A-Z0-9\-/]*\d)[A-Z0-9][A-Z0-9\-/]{3,}[A-Z0-9])\b",
    re.I,
)
_ISO_OR_DMY_DATE_RE = re.compile(r"(?:\d{4}-\d{2}-\d{2}|\d{1,2}-\d{1,2}-\d{2,4})")
_EXPORTER_COUNTRY_CODE_RE = re.compile(
    r"((?:(?:FOREI\s*GN\s+)?EXPORTER|SHIPPER)\s+COUNTRY\s+CODE\s*:?\s*|COUNTRY\s+CODE\s*:\s*)([A-Z]{2,3})\b",
    re.I,
)
_EXPORTER_COUNTRY_NAME_RE = re.compile(
    r"((?:(?:FOREI\s*GN\s+)?EXPORTER(?:\s+REGISTRATION)?|SHIPPER)\s+COU(?:NTRY|[A-Z]{1,4})(?:\s*:\s*|\s+))"
    r"([A-Z][A-Z .'\-&(),]{1,45})$",
    re.I,
)
_EXPORTER_COUNTRY_LABEL_ONLY_RE = re.compile(
    r"^(?:(?:FOREI\s*GN\s+)?EXPORTER(?:\s+REGISTRATION)?|SHIPPER)\s+COU(?:NTRY|[A-Z]{0,5})\s*:?\s*$",
    re.I,
)
_WAYBILL_BANNER_RE = re.compile(
    r"\b(?:SEA\s*WAYBILL|SEAWAY\s*BILL|EXPRESS\s+(?:BILL\s+OF\s+LADING|RELEASE|WAYBILL)|"
    r"NON[-\s]*NEGOTIABLE\s+(?:SEA\s*)?WAYBILL)\b",
    re.I,
)
_UPPER_ORIG_BOX_RE = re.compile(
    r"(?:NO\.?\s*OF\s*ORIGINAL|NUMBER\s+OF\s+ORIGINAL|ORIGINAL\s+SEA\s*WAYBILL|"
    r"\b0\s*\(\s*ZERO\s*\)|\bZERO\s*\(\s*0\s*\)|\b1\s+OF\s+THREE\b|\b3\s*/\s*THREE\b)",
    re.I,
)
_CONSIGNEE_VAT_COUNTRY_RE = re.compile(
    r"(VAT\s*ID\s+OF\s+)([A-Z][A-Z .'\-&(),]{2,50}?)(\s+CONSIGNEE[.:]?\s*)([A-Z]{2,3})\b",
    re.I,
)
_CLEAN_ON_BOARD_RE = re.compile(r"\b(?:CLEAN|SHIPPED)\s+ON\s+BOARD\b", re.I)


def _load_country_registry() -> Registry:
    return Registry.load(_PROJECT_ROOT)


def _resolve_party_country(
    target: dict[str, Any], role: str, *, registry: Registry | None = None
) -> tuple[str | None, str | None]:
    """Return `(preferred_country_name, iso2_code)` for a party (POD fallback for consignee)."""

    if registry is None:
        registry = _load_country_registry()
    parties = target.get("parties") or {}
    party = parties.get(role)
    candidates: list[str] = []
    if isinstance(party, dict):
        if party.get("country"):
            candidates.append(str(party["country"]).strip())
        if party.get("addressLine"):
            candidates.append(str(party["addressLine"]).strip())
    if role == "consignee":
        route = target.get("route") or {}
        for rk in ("portOfDischarge", "placeOfDelivery"):
            loc = route.get(rk)
            if isinstance(loc, dict) and loc.get("country"):
                candidates.append(str(loc["country"]).strip())

    for raw in candidates:
        if not raw:
            continue
        try:
            iso2 = registry.resolve(raw)
            return registry.preferred_name(iso2), iso2
        except ValueError:
            terminal = registry.terminal_named_country(raw)
            if terminal is not None:
                iso2 = terminal[3]
                return registry.preferred_name(iso2), iso2
    return None, None


def _norm_alnum(text: str) -> str:
    return _ALNUM_RE.sub("", text.lower())


def _detect_brands(text: str, *, exclude_vessel: str | None = None) -> set[str]:
    cleaned = text
    if exclude_vessel and len(exclude_vessel) >= 4:
        cleaned = re.sub(re.escape(exclude_vessel), " ", cleaned, flags=re.I)
    return {name for name, pat in _CARRIER_BRANDS if pat.search(cleaned)}


class ZoneMixConfig(BaseModel):
    """Configuration & strict cross-seam coherence thresholds for Zone-Mix v2.1."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = 3411
    min_seam_y_frac: float = Field(default=0.26, ge=0.15, le=0.55)
    max_seam_y_frac: float = Field(default=0.60, ge=0.25, le=0.70)
    seam_gap_frac: float = Field(default=0.012, ge=0.002, le=0.05)
    min_y_scale_lower: float = Field(default=0.94, ge=0.75, le=1.0)
    min_font_height_ratio: float = Field(default=0.78, ge=0.5, le=1.0)
    max_font_height_ratio: float = Field(default=1.28, ge=1.0, le=2.0)
    align_horizontal_margins: bool = True
    max_margin_scale_delta: float = Field(default=0.14, ge=0.02, le=0.35)
    enforce_carrier_coherence: bool = True
    enforce_corridor_coherence: bool = True
    enforce_negotiability_coherence: bool = True


def _locate_semantic_boundaries(rec: dict[str, Any]) -> tuple[float | None, float | None]:
    """Find (upper_end_y, cargo_start_y) on Page 0 strictly above the cargo table banner.

    - `upper_end_y`: bottom (`y2`) of upper-half parties, route, and vessel fields (ignoring
      repeated port mentions in page-bottom footers at `y >= 0.54`).
    - `cargo_start_y`: top (`y1`) of the FIRST cargo table banner/header OR cargo/container/
      weight/package/shipped-on-board row (`y >= 0.24`).
    """

    target = rec["target"]
    if "documentPatch" in target:
        target = target["documentPatch"]
    pages = rec.get("pages") or []
    if not pages:
        return None, None
    p0 = pages[0]
    ph = float(p0["height"])

    upper_needles: list[str] = []
    parties = target.get("parties") or {}
    for role in ("shipper", "consignee"):
        party = parties.get(role)
        if isinstance(party, dict) and party.get("name"):
            n = _norm_alnum(str(party["name"]))
            if len(n) >= 4:
                upper_needles.append(n)
    for nparty in parties.get("notifyParties") or []:
        if isinstance(nparty, dict) and nparty.get("name"):
            n = _norm_alnum(str(nparty["name"]))
            if len(n) >= 4:
                upper_needles.append(n)
    route = target.get("route") or {}
    for rk in ("portOfLoading", "portOfDischarge", "placeOfReceipt", "placeOfDelivery"):
        loc = route.get(rk)
        if isinstance(loc, dict) and loc.get("name"):
            n = _norm_alnum(str(loc["name"]))
            if len(n) >= 4:
                upper_needles.append(n)
    tr = target.get("transport") or {}
    if tr.get("vesselName"):
        n = _norm_alnum(str(tr["vesselName"]))
        if len(n) >= 4:
            upper_needles.append(n)

    cargo_needles: list[str] = []
    for ctr in target.get("containerInformation") or []:
        if ctr.get("equipmentIdentifier"):
            cargo_needles.append(_norm_alnum(str(ctr["equipmentIdentifier"])))
    for g in target.get("goodsItemDetails") or []:
        if g.get("description"):
            n = _norm_alnum(str(g["description"])[:24])
            if len(n) >= 4:
                cargo_needles.append(n)
        for mkey in ("grossWeight", "volume"):
            mval = g.get(mkey)
            if isinstance(mval, dict) and mval.get("value") is not None:
                v_str = (
                    str(int(mval["value"]))
                    if float(mval["value"]).is_integer()
                    else str(mval["value"])
                )
                n = _norm_alnum(v_str)
                if len(n) >= 4:
                    cargo_needles.append(n)

    # First pass: locate the earliest cargo table banner/header or cargo data row (`y >= 0.24`).
    cargo_start_y: float | None = None
    for reg in p0.get("regions") or []:
        txt = str(reg.get("text", ""))
        y1 = float(reg["box"][1]) / ph
        if y1 < 0.24 or y1 > 0.65:
            continue
        if _MOVEMENT_TYPE_CAP_RE.search(txt):
            continue
        na = _norm_alnum(txt)
        if _CARGO_BANNER_RE.search(txt) or any(nd in na for nd in cargo_needles):
            cargo_start_y = y1 if cargo_start_y is None else min(cargo_start_y, y1)

    if cargo_start_y is None:
        return None, None

    # Sweep any adjacent short cargo-column headers (e.g. `Vol`, `CBM`, `Weight`) just above
    # `cargo_start_y` so they never stay orphaned in Upper A above Lower B's cargo headers.
    for reg in p0.get("regions") or []:
        txt = str(reg.get("text", "")).strip()
        y1 = float(reg["box"][1]) / ph
        if cargo_start_y - 0.024 <= y1 < cargo_start_y and _CARGO_COL_HEADER_RE.match(txt):
            na = _norm_alnum(txt)
            if not any(nd in na for nd in upper_needles):
                cargo_start_y = min(cargo_start_y, y1)

    # Second pass: verify all primary upper-half party/route/vessel lines sit ABOVE cargo_start_y.
    # Needles already grounded above `cargo_start_y` may legitimately repeat inside the cargo body
    # (e.g., Yang Ming's `LOADED ON M/V` stamp or Hapag-Lloyd's `PORT SAID FREE ZONE` cargo line,
    # both handled by `_rewrite_stale_literals`); only an ungrounded needle below `cargo_start_y`
    # pushes `upper_end_y` past the seam.
    upper_seen_above: set[str] = set()
    upper_end_y: float | None = None
    for reg in p0.get("regions") or []:
        txt = str(reg.get("text", ""))
        y1 = float(reg["box"][1]) / ph
        y2 = float(reg["box"][3]) / ph
        if y1 >= cargo_start_y - 0.002:
            continue
        na = _norm_alnum(txt)
        matched = [nd for nd in upper_needles if nd in na]
        if matched:
            upper_seen_above.update(matched)
            upper_end_y = y2 if upper_end_y is None else max(upper_end_y, y2)

    for reg in p0.get("regions") or []:
        txt = str(reg.get("text", ""))
        y1 = float(reg["box"][1]) / ph
        y2 = float(reg["box"][3]) / ph
        if y1 < cargo_start_y - 0.002 or y1 >= 0.54:
            continue
        if _CARGO_BANNER_RE.search(txt):
            continue
        na = _norm_alnum(txt)
        if any(nd in na and nd not in upper_seen_above for nd in upper_needles):
            upper_end_y = y2 if upper_end_y is None else max(upper_end_y, y2)

    return upper_end_y, cargo_start_y


def find_clean_seam(rec: dict[str, Any], *, config: ZoneMixConfig) -> float | None:
    """Return exact normalized y seam strictly ABOVE the cargo table banner/headers."""

    upper_end_y, cargo_start_y = _locate_semantic_boundaries(rec)
    if upper_end_y is None or cargo_start_y is None:
        return None
    if upper_end_y >= cargo_start_y + 0.002:
        return None
    # Cut right above cargo_start_y (never leaving Upper A's cargo header or summary row behind!).
    seam = max(upper_end_y + 0.001, cargo_start_y - 0.002)
    if not (config.min_seam_y_frac <= seam <= config.max_seam_y_frac):
        return None
    return seam


def _check_party_side(rec: dict[str, Any], role: str, seam_y: float) -> str:
    """Locate whether an optional party (deliveryAgent/forwardingAgent) lives upper or lower.

    Checks single-region hits, side-joined multi-line hits (for OCR-wrapped names), and
    first-two-word prefix hits when OCR truncated a middle word across lines.
    """

    target = rec["target"]
    if "documentPatch" in target:
        target = target["documentPatch"]
    party = (target.get("parties") or {}).get(role)
    if not isinstance(party, dict) or not party.get("name"):
        return "none"
    raw_name = str(party["name"]).strip()
    needle = _norm_alnum(raw_name)
    if len(needle) < 4:
        return "none"

    p0 = rec["pages"][0]
    ph = float(p0["height"])
    upper_texts: list[str] = []
    lower_texts: list[str] = []
    for reg in p0["regions"]:
        cy = (reg["box"][1] + reg["box"][3]) / (2.0 * ph)
        if cy < seam_y:
            upper_texts.append(str(reg["text"]))
        else:
            lower_texts.append(str(reg["text"]))
    for extra_page in rec["pages"][1:]:
        for reg in extra_page.get("regions") or []:
            lower_texts.append(str(reg["text"]))

    u_joined = _norm_alnum(" ".join(upper_texts))
    l_joined = _norm_alnum(" ".join(lower_texts))
    hits_upper = needle in u_joined
    hits_lower = needle in l_joined

    if not hits_upper and not hits_lower:
        words = [w for w in re.split(r"\W+", raw_name) if len(w) >= 3]
        if len(words) >= 2:
            prefix = _norm_alnum("".join(words[:2]))
            if len(prefix) >= 6:
                hits_upper = prefix in u_joined
                hits_lower = prefix in l_joined

    if hits_upper and not hits_lower:
        return "upper"
    if hits_lower and not hits_upper:
        return "lower"
    return "ambiguous"


_PARTY_WORD_RE = re.compile(r"[A-Za-z0-9]{3,}")


def has_amputated_party_details(
    kept_text: str,
    full_donor_text: str,
    parties: Mapping[str, Any] | None,
    roles: Sequence[str],
) -> bool:
    """Fail-closed check: return True if slicing a donor dropped owned address/contact details.

    Catches seam or Page-1 overflows (e.g., Maersk ``+`` continuation addresses, CMA CGM
    ``EMAIL:***`` cargo-body email lists, or Page-1 notify/delivery-agent phone numbers) where
    the leaf was grounded in the source donor's full OCR text but vanished from the kept slice.
    """
    if not isinstance(parties, Mapping) or not roles:
        return False

    kept_lower = kept_text.lower()
    full_lower = full_donor_text.lower()
    kept_alnum = _norm_alnum(kept_text)
    full_alnum = _norm_alnum(full_donor_text)

    for role in roles:
        raw_val = parties.get(role)
        if raw_val is None:
            continue
        party_items: Sequence[Any] = (
            raw_val if isinstance(raw_val, (list, tuple)) else (raw_val,)
        )
        for item in party_items:
            if not isinstance(item, Mapping):
                continue
            addr = item.get("addressLine")
            if isinstance(addr, str) and addr.strip():
                for word in set(_PARTY_WORD_RE.findall(addr)):
                    w_low = word.lower()
                    if w_low in full_lower and w_low not in kept_lower:
                        return True
            cd = item.get("contactDetails")
            if isinstance(cd, Mapping):
                for list_key in ("emailAddresses", "phoneNumbers", "websiteUrls"):
                    for val in cd.get(list_key) or ():
                        if not isinstance(val, str):
                            continue
                        na = _norm_alnum(val)
                        if len(na) >= 4 and na in full_alnum and na not in kept_alnum:
                            return True
                contact_name = cd.get("contactName")
                if isinstance(contact_name, str) and contact_name.strip():
                    for word in set(_PARTY_WORD_RE.findall(contact_name)):
                        w_low = word.lower()
                        if w_low in full_lower and w_low not in kept_lower:
                            return True
    return False


def _upper_has_stale_cargo_residue(
    upper_regs: list[PaddleRegion],
    target_a: dict[str, Any],
) -> bool:
    """Fail-closed: zero containers, goods, weights, or cargo banners may remain in Upper A."""

    joined = " ".join(r.text for r in upper_regs)
    if _UPPER_RESIDUE_BANNER_RE.search(joined):
        return True
    na_joined = _norm_alnum(joined)
    for ctr in target_a.get("containerInformation") or []:
        cid = _norm_alnum(str(ctr.get("equipmentIdentifier") or ""))
        if len(cid) >= 8 and cid in na_joined:
            return True
    for g in target_a.get("goodsItemDetails") or []:
        desc = _norm_alnum(str(g.get("description") or "")[:24])
        if len(desc) >= 8 and desc in na_joined:
            return True
        gw = g.get("grossWeight")
        if isinstance(gw, dict) and gw.get("value") is not None:
            v = float(gw["value"])
            if v >= 100.0:
                v_int = str(round(v))
                if len(v_int) >= 4 and v_int in na_joined:
                    return True
    return False


def _compile_port_rewrite(
    donor_port: str | None,
    host_port: str | None,
    protected_norms: tuple[str, ...],
) -> tuple[str, str, re.Pattern[str], re.Pattern[str]] | None:
    """Compile `(donor_clean, host_clean, dup_pat, single_pat)` for safe port rewriting."""
    if not donor_port or not host_port:
        return None
    old_clean = donor_port.strip()
    new_clean = host_port.strip()
    old_norm = _norm_alnum(old_clean)
    if len(old_clean) < 4 or not new_clean or old_norm == _norm_alnum(new_clean):
        return None
    if any(old_norm in pn for pn in protected_norms):
        return None
    esc = re.escape(old_clean)
    dup_pat = re.compile(rf"(?<![A-Za-z0-9])(?:{esc}\s*){{2}}(?![A-Za-z0-9])", re.I)
    single_pat = re.compile(rf"(?<![A-Za-z0-9]){esc}(?![A-Za-z0-9])", re.I)
    return old_clean, new_clean, dup_pat, single_pat


def _collapse_split_box_literals(
    regions: list[PaddleRegion],
    *,
    page_w: float,
    page_h: float,
    split_targets: list[tuple[str, str, bool]],
) -> list[PaddleRegion]:
    """Rewrite spatially adjacent 2-box split literals (e.g. `MKKQ` + `060066693043`, `HONG` + `KONG`).

    Each entry in `split_targets` is `(donor_norm, replacement_text, keep_second)`:
    - `keep_second=True` (split B/L): replaces the second box with `replacement_text` and drops
      the stale prefix box.
    - `keep_second=False` (split multi-word port): replaces the first box with `replacement_text`
      (matching case) and drops the second half box.
    """
    if not split_targets or len(regions) < 2:
        return regions

    order = sorted(range(len(regions)), key=lambda idx: (regions[idx].box[1], regions[idx].box[0]))
    norms = [_norm_alnum(r.text) for r in regions]
    drop_indices: set[int] = set()
    updated_text: dict[int, tuple[str, int]] = {}  # idx -> (new_text, orig_combined_len)

    max_dy = 0.045 * page_h
    max_col_dx = 0.14 * page_w
    max_row_dy = 0.015 * page_h
    max_row_dx = 0.08 * page_w

    for pos_a, i in enumerate(order):
        if i in drop_indices or len(norms[i]) < 2:
            continue
        ri = regions[i]
        for pos_b in range(pos_a + 1, len(order)):
            j = order[pos_b]
            if j in drop_indices or len(norms[j]) < 2:
                continue
            rj = regions[j]
            dy = rj.box[1] - ri.box[1]
            if dy > max_dy:
                break
            vert_adj = 0.0 <= dy <= max_dy and abs(rj.box[0] - ri.box[0]) <= max_col_dx
            horiz_adj = (
                abs(dy) <= max_row_dy
                and 0.0 <= (rj.box[0] - ri.box[2]) <= max_row_dx
            )
            if not (vert_adj or horiz_adj):
                continue
            combined = norms[i] + norms[j]
            matched = False
            for donor_norm, repl_text, keep_second in split_targets:
                if combined == donor_norm and norms[i] != donor_norm and norms[j] != donor_norm:
                    if keep_second:
                        updated_text[j] = (repl_text, len(ri.text.strip()) + len(rj.text.strip()))
                        drop_indices.add(i)
                    else:
                        final_txt = (
                            repl_text.upper()
                            if (ri.text.isupper() and rj.text.isupper())
                            else repl_text
                        )
                        updated_text[i] = (final_txt, len(ri.text.strip()) + len(rj.text.strip()))
                        drop_indices.add(j)
                    matched = True
                    break
            if matched:
                break

    if not drop_indices and not updated_text:
        return regions

    out: list[PaddleRegion] = []
    for idx, reg in enumerate(regions):
        if idx in drop_indices:
            continue
        if idx in updated_text:
            new_txt, orig_len = updated_text[idx]
            old_w = max(reg.box[2] - reg.box[0], 2.0)
            ratio = max(0.55, min(1.65, len(new_txt.strip()) / max(len(reg.text.strip()), 1)))
            if orig_len > 0 and len(new_txt.strip()) > len(reg.text.strip()):
                ratio = max(0.60, min(1.50, len(new_txt.strip()) / max(len(reg.text.strip()), 1)))
            new_x2 = round(min(page_w, max(reg.box[0] + 2.0, reg.box[0] + old_w * ratio)), 3)
            out.append(PaddleRegion(reg.index, new_txt, (reg.box[0], reg.box[1], new_x2, reg.box[3])))
        else:
            out.append(reg)
    return out


def _rewrite_stale_literals(
    pages: list[PaddlePage],
    *,
    replacements: list[tuple[str, str]],
    host_bl: str | None = None,
    donor_bl: str | None = None,
    host_shipper_country: str | None = None,
    host_shipper_iso2: str | None = None,
    host_consignee_country: str | None = None,
    host_consignee_iso2: str | None = None,
    donor_pol: str | None = None,
    host_pol: str | None = None,
    donor_pod: str | None = None,
    host_pod: str | None = None,
    donor_place_of_delivery: str | None = None,
    host_place_of_delivery: str | None = None,
    donor_place_of_receipt: str | None = None,
    host_place_of_receipt: str | None = None,
    donor_final_destination: str | None = None,
    host_final_destination: str | None = None,
    lower_place_of_issue: str | None = None,
    protected_literals: Sequence[str] = (),
) -> list[PaddlePage]:
    """Rewrite Donor B/C B/L, vessel, voyage, countries, and all 5 route ports to Host A."""

    active: list[tuple[re.Pattern[str], str]] = []
    for old, new in replacements:
        if not old or not new or old.lower() == new.lower():
            continue
        old_s = old.strip()
        is_short_alnum_voyage = (
            len(old_s) == 4
            and any(ch.isdigit() for ch in old_s)
            and any(ch.isalpha() for ch in old_s)
        )
        if len(old_s) < 5 and not is_short_alnum_voyage:
            continue
        # Enforce alphanumeric token boundaries so a numeric B/L or Booking ID never
        # corrupts a longer Egypt ACID, VAT, or registration number substring.
        active.append(
            (re.compile(rf"(?<![A-Za-z0-9]){re.escape(old_s)}(?![A-Za-z0-9])", re.I), new)
        )
        old_compact = _norm_alnum(old_s)
        if len(old_compact) >= 6 and old_compact != old_s.lower():
            active.append(
                (
                    re.compile(
                        rf"(?<![A-Za-z0-9]){re.escape(old_compact)}(?![A-Za-z0-9])", re.I
                    ),
                    new,
                )
            )
        # Multi-word vessel names (e.g. `Bahri Jeddah` glued as `81612VBahri Jeddah`) cannot
        # accidentally substring-match ACID/VAT/English words, so allow voyage-glued prefixes.
        words = [w for w in old_s.split() if len(w) >= 3]
        if len(old_s) >= 8 and len(words) >= 2:
            active.append((re.compile(rf"(?:(?<![A-Za-z0-9])|(?<=\d[A-Z])|(?<=M/V)){re.escape(old_s)}(?![A-Za-z0-9])", re.I), new))

    protected_norms = tuple(
        n
        for raw in (lower_place_of_issue, *protected_literals)
        if raw and len(n := _norm_alnum(str(raw))) >= 4
    )
    rider_protected_norms = tuple(
        n for raw in protected_literals if raw and len(n := _norm_alnum(str(raw))) >= 4
    )
    pol_rw = _compile_port_rewrite(donor_pol, host_pol, protected_norms)
    pod_rw = _compile_port_rewrite(donor_pod, host_pod, protected_norms)
    del_target = host_place_of_delivery or host_pod
    del_rw = _compile_port_rewrite(donor_place_of_delivery, del_target, protected_norms)
    por_target = host_place_of_receipt or host_pol
    por_rw = _compile_port_rewrite(donor_place_of_receipt, por_target, protected_norms)
    fd_target = host_final_destination or del_target
    fd_rw = _compile_port_rewrite(donor_final_destination, fd_target, protected_norms)
    p0_nonfooter_port_rws = [
        rw for rw in (pol_rw, pod_rw, del_rw, por_rw, fd_rw) if rw is not None
    ]

    rider_pol_rw = _compile_port_rewrite(donor_pol, host_pol, rider_protected_norms)
    rider_pod_rw = _compile_port_rewrite(donor_pod, host_pod, rider_protected_norms)
    rider_del_rw = _compile_port_rewrite(
        donor_place_of_delivery, del_target, rider_protected_norms
    )
    rider_por_rw = _compile_port_rewrite(
        donor_place_of_receipt, por_target, rider_protected_norms
    )
    rider_fd_rw = _compile_port_rewrite(
        donor_final_destination, fd_target, rider_protected_norms
    )
    rider_port_rws = [
        rw
        for rw in (rider_pol_rw, rider_pod_rw, rider_del_rw, rider_por_rw, rider_fd_rw)
        if rw is not None
    ]

    # Split-box targets: B/L (all lower + rider pages) and multi-word ports (rider pages only).
    bl_split_targets: list[tuple[str, str, bool]] = []
    eff_donor_bl = donor_bl if donor_bl is not None else (replacements[0][0] if replacements else "")
    donor_bl_norm = _norm_alnum(eff_donor_bl)
    if host_bl and len(donor_bl_norm) >= 8 and donor_bl_norm != _norm_alnum(host_bl):
        bl_split_targets.append((donor_bl_norm, host_bl, True))

    rider_port_splits: list[tuple[str, str, bool]] = []
    for old_clean, new_clean, _, _ in rider_port_rws:
        if " " in old_clean and len(_norm_alnum(old_clean)) >= 6:
            rider_port_splits.append((_norm_alnum(old_clean), new_clean, False))

    out: list[PaddlePage] = []
    for p in pages:
        split_targets = bl_split_targets + (rider_port_splits if p.index >= 1 else [])
        page_regs = _collapse_split_box_literals(
            list(p.regions),
            page_w=float(p.width),
            page_h=float(p.height),
            split_targets=split_targets,
        )
        has_cob = any(_CLEAN_ON_BOARD_RE.search(r.text) for r in page_regs)
        is_rider = p.index >= 1
        # Identify value boxes directly below standalone "Foreign Exporter Country:" label boxes
        # (2-box split layout where OCR put the country name on the next line).
        split_exp_country_indices: set[int] = set()
        if host_shipper_country and host_shipper_iso2:
            pw_f, ph_f = float(p.width), float(p.height)
            for idx_lbl, lbl_r in enumerate(page_regs):
                if not _EXPORTER_COUNTRY_LABEL_ONLY_RE.match(lbl_r.text.strip()):
                    continue
                lx1, _ly1, _, ly2 = lbl_r.box
                best_j: int | None = None
                best_dy = 1e9
                for idx_val, val_r in enumerate(page_regs):
                    if idx_val == idx_lbl:
                        continue
                    vx1, vy1, _, _ = val_r.box
                    dy = vy1 - ly2
                    if -0.004 * ph_f <= dy <= 0.032 * ph_f and abs(vx1 - lx1) <= 0.08 * pw_f:
                        val_txt = val_r.text.strip()
                        if (
                            2 <= len(val_txt) <= 35
                            and re.fullmatch(r"[A-Za-z][A-Za-z .'\-&(),]*", val_txt)
                            and val_txt.upper() not in ("NOT SPECIFIED", "N/A", "NONE", "UNKNOWN")
                            and dy < best_dy
                        ):
                            best_dy = dy
                            best_j = idx_val
                if best_j is not None:
                    split_exp_country_indices.add(best_j)

        new_regs = []
        for idx_r, r in enumerate(page_regs):
            txt = r.text
            if idx_r in split_exp_country_indices and host_shipper_country and host_shipper_iso2:
                val_s = txt.strip()
                if re.fullmatch(r"[A-Z]{2,3}", val_s):
                    txt = host_shipper_iso2
                else:
                    txt = host_shipper_country.upper() if val_s.isupper() else host_shipper_country
            for pat, repl in active:
                txt = pat.sub(repl, txt)
            if host_bl:

                def _sub_bl(m: re.Match[str]) -> str:
                    found = m.group(1)
                    if _ISO_OR_DMY_DATE_RE.fullmatch(found) or _norm_alnum(found) == _norm_alnum(
                        host_bl
                    ):
                        return m.group(0)
                    return m.group(0)[: m.start(1) - m.start(0)] + host_bl

                txt = _STALE_BL_LABEL_RE.sub(_sub_bl, txt)
            if host_shipper_iso2:
                txt = _EXPORTER_COUNTRY_CODE_RE.sub(
                    lambda m: f"{m.group(1)}{host_shipper_iso2}", txt
                )
            if host_shipper_country and host_shipper_iso2:

                def _sub_exp_country(m: re.Match[str]) -> str:
                    val = m.group(2).strip()
                    if val.upper() in ("NOT SPECIFIED", "N/A", "NONE", "UNKNOWN"):
                        return m.group(0)
                    if re.fullmatch(r"[A-Z]{2,3}", val):
                        return f"{m.group(1)}{host_shipper_iso2}"
                    repl_name = (
                        host_shipper_country.upper() if val.isupper() else host_shipper_country
                    )
                    return f"{m.group(1)}{repl_name}"

                txt = _EXPORTER_COUNTRY_NAME_RE.sub(_sub_exp_country, txt)
            if host_consignee_country and host_consignee_iso2:

                def _sub_cons_vat_country(m: re.Match[str]) -> str:
                    old_country = m.group(2)
                    repl_name = (
                        host_consignee_country.upper()
                        if old_country.isupper()
                        else host_consignee_country
                    )
                    return f"{m.group(1)}{repl_name}{m.group(3)}{host_consignee_iso2}"

                txt = _CONSIGNEE_VAT_COUNTRY_RE.sub(_sub_cons_vat_country, txt)
            if is_rider and rider_port_rws:
                txt_norm = _norm_alnum(txt)
                if "issue" not in txt_norm and not any(pn in txt_norm for pn in rider_protected_norms):
                    for old_port, new_port, dup_pat, single_pat in rider_port_rws:
                        if len(txt.strip()) <= max(len(old_port) + 120, 260):
                            repl_port = new_port.upper() if txt.isupper() else new_port
                            txt = dup_pat.sub(repl_port, txt)
                            txt = single_pat.sub(repl_port, txt)
            elif not is_rider and p0_nonfooter_port_rws:
                y_norm = ((r.box[1] + r.box[3]) * 0.5) / max(float(p.height), 1.0)
                txt_norm = _norm_alnum(txt)
                if (
                    y_norm < 0.72
                    and "issue" not in txt_norm
                    and not any(pn in txt_norm for pn in protected_norms)
                ):
                    for old_port, new_port, dup_pat, single_pat in p0_nonfooter_port_rws:
                        if len(txt.strip()) <= max(len(old_port) + 48, 96):
                            repl_port = new_port.upper() if txt.isupper() else new_port
                            txt = dup_pat.sub(repl_port, txt)
                            txt = single_pat.sub(repl_port, txt)
                elif (
                    pol_rw is not None
                    and has_cob
                    and len(txt.strip()) <= max(len(pol_rw[0]) + 16, 36)
                ):
                    repl_pol = pol_rw[1].upper() if txt.isupper() else pol_rw[1]
                    txt = pol_rw[2].sub(repl_pol, txt)
                    txt = pol_rw[3].sub(repl_pol, txt)
            box = r.box
            if txt != r.text and len(r.text.strip()) >= 4 and len(txt.strip()) >= 3:
                # Adjust x2 proportionally on rewritten literals while respecting same-row neighbors.
                old_w = max(box[2] - box[0], 2.0)
                ratio = max(0.35, min(1.35, len(txt.strip()) / len(r.text.strip())))
                max_x2 = float(p.width)
                for other in p.regions:
                    if other.index == r.index:
                        continue
                    ob = other.box
                    # Same visual row (vertical overlap > 30% of shorter box) strictly to the right.
                    v_ov = min(box[3], ob[3]) - max(box[1], ob[1])
                    min_h = max(1.0, min(box[3] - box[1], ob[3] - ob[1]))
                    if v_ov > 0.30 * min_h and ob[0] >= box[2] - 2.0:
                        max_x2 = min(max_x2, ob[0] - 2.0)
                desired_x2 = box[0] + old_w * ratio
                capped_x2 = min(max_x2, desired_x2) if max_x2 > box[0] + 4.0 else min(float(p.width), desired_x2)
                new_x2 = round(max(box[0] + 2.0, capped_x2), 3)
                box = (box[0], box[1], new_x2, box[3])
            new_regs.append(PaddleRegion(r.index, txt, box))
        out.append(PaddlePage(p.index, p.width, p.height, tuple(new_regs)))
    return out


_LOWER_ROUTE_LABEL_RE = re.compile(
    r"^\s*(?:PORT\s+OF\s+(?:LOADING|DISCHARGE)|PLACE\s+OF\s+(?:RECEIPT|DELIVERY|ACCEPTANCE)|"
    r"FINAL\s+DESTINATION|PRE[-\s]*CARRIAGE\s+BY)\s*[:.]?\s*$",
    re.I,
)
_LOADED_AT_PORT_RE = re.compile(
    r"\bAT\s*:\s*([A-Z][A-Z ,.\-]{2,28})\b",
    re.I,
)
_DELIVERY_AGENT_ANCHOR_RE = re.compile(
    r"\b(?:DELIVERY\s+AGENT|FOR\s+DELIVERY(?:\s+OF\s+GOODS)?|APPLY\s+(?:TO|FOR\s+DELIVERY)|"
    r"AGENT\s+AT\s+DESTINATION|DESTINATION\s+AGENT|CONTACT\s+AGENT|RELEASING\s+AGENT|"
    r"DISCHARGE\s+(?:PORT\s+)?AGENT|IMPORT\s+AGENT|DELIVERY\s+ORDER)\b",
    re.I,
)
_FORWARDING_AGENT_ANCHOR_RE = re.compile(
    r"\b(?:FORWARDING\s+AGENT|FREIGHT\s+FORWARDER|EXPORT\s+AGENT|FMC\s*(?:NO|LIC|#)?)\b",
    re.I,
)
_CARRIER_ADDR_LEAK_RE = re.compile(
    r"\b(?:AVENUE|AVE\.?|STREET|STR\.?|ROAD|RD\.?|BLVD\.?|BOULEVARD|BLDG\.?|BUILDING|"
    r"FLOOR|SUITE|DIJK|SUCHET|PLAZA|TOWER|CENTRE|CENTER|SINGAPORE|ROTTERDAM|RIYADH|"
    r"LIMASSOL|LYON|ANTWERP|HAMBURG|GENOA|PIRAEUS|MARSEILLE)\b",
    re.I,
)
_COUNTRY_ALIASES: dict[str, tuple[str, ...]] = {
    "UNITED STATES": ("USA", "U.S.A", "U.S.", "UNITED STATES OF AMERICA"),
    "UNITED KINGDOM": ("UK", "U.K.", "GREAT BRITAIN", "ENGLAND"),
    "UNITED ARAB EMIRATES": ("UAE", "U.A.E", "DUBAI", "ABU DHABI", "SHARJAH", "JEBEL ALI"),
    "CHINA": (
        "PRC",
        "P.R.C",
        "P.R. CHINA",
        "SHANGHAI",
        "NINGBO",
        "SHENZHEN",
        "QINGDAO",
        "XIAMEN",
        "TIANJIN",
    ),
    "SOUTH KOREA": ("KOREA", "REPUBLIC OF KOREA", "BUSAN", "INCHEON"),
    "TURKEY": ("TURKIYE", "TÜRKIYE", "ISTANBUL", "IZMIR", "MERSIN"),
    "NETHERLANDS": ("HOLLAND", "THE NETHERLANDS", "ROTTERDAM"),
    "ITALY": ("ITALIAN REPUBLIC", "GENOA", "GENOVA", "LA SPEZIA", "TRIESTE", "NAPLES"),
    "EGYPT": ("ALEXANDRIA", "SOKHNA", "DAMIETTA", "PORT SAID", "CAIRO"),
    "GERMANY": ("DEUTSCHLAND", "HAMBURG", "BREMERHAVEN"),
    "SPAIN": ("ESPANA", "ESPAÑA", "VALENCIA", "BARCELONA", "ALGECIRAS"),
    "FRANCE": ("LE HAVRE", "MARSEILLE", "FOS"),
    "INDIA": ("NHAVA SHEVA", "MUMBAI", "MUNDRA", "CHENNAI"),
    "JAPAN": ("TOKYO", "YOKOHAMA", "KOBE", "OSAKA", "NAGOYA"),
    "SAUDI ARABIA": ("KSA", "K.S.A", "JEDDAH", "DAMMAM", "RIYADH"),
    "VIETNAM": ("VIET NAM", "HO CHI MINH", "HAIPHONG"),
    "TAIWAN": ("KAOHSIUNG", "KEELUNG", "TAICHUNG"),
    "MALAYSIA": ("PORT KLANG", "TANJUNG PELEPAS"),
    "SINGAPORE": ("SINGAPORE",),
    "BRAZIL": ("BRASIL", "SANTOS", "PARANAGUA"),
    "BELGIUM": ("ANTWERP", "ANTWERPEN", "ZEEBRUGGE"),
    "GREECE": ("PIRAEUS", "THESSALONIKI"),
    "RUSSIA": ("RUSSIAN FEDERATION",),
    "CZECH REPUBLIC": ("CZECHIA",),
}


def has_lower_route_leak(
    p0_lower_regions: Sequence[PaddleRegion],
    *,
    page_h: float,
    donor_route: Mapping[str, Any] | None,
    host_route: Mapping[str, Any] | None,
    lower_place_of_issue: str | None = None,
) -> bool:
    """Fail closed when Page-0 lower C retains a duplicate route box or conflicting Donor C port."""

    ph = max(float(page_h), 1.0)
    host_norms: set[str] = set()
    if isinstance(host_route, Mapping):
        for rk in (
            "portOfLoading",
            "portOfDischarge",
            "placeOfReceipt",
            "placeOfDelivery",
            "finalDestination",
            "transshipmentPort",
        ):
            loc = host_route.get(rk)
            if isinstance(loc, Mapping) and loc.get("name"):
                na = _norm_alnum(str(loc["name"]))
                if len(na) >= 4:
                    host_norms.add(na)
    poi_norm = _norm_alnum(str(lower_place_of_issue or ""))

    donor_conflict_norms: list[str] = []
    if isinstance(donor_route, Mapping):
        for rk in (
            "portOfLoading",
            "portOfDischarge",
            "placeOfReceipt",
            "placeOfDelivery",
            "finalDestination",
        ):
            loc = donor_route.get(rk)
            if isinstance(loc, Mapping) and loc.get("name"):
                na = _norm_alnum(str(loc["name"]))
                if len(na) >= 5 and na not in host_norms:
                    donor_conflict_norms.append(na)

    for reg in p0_lower_regions:
        y_norm = ((reg.box[1] + reg.box[3]) * 0.5) / ph
        if y_norm >= 0.72:
            # Footer band legitimately carries Place of Issue and standard legal clauses.
            continue
        txt = reg.text.strip()
        if not txt:
            continue
        # 1. Standalone route field label directly below seam_y -> duplicate route band!
        if _LOWER_ROUTE_LABEL_RE.match(txt):
            return True
        # 2. Inline `AT: <STALE_PORT>` inside a cargo/COB stamp contradicting Host A's route.
        m_at = _LOADED_AT_PORT_RE.search(txt)
        if m_at and host_norms:
            at_norm = _norm_alnum(m_at.group(1))
            if len(at_norm) >= 5 and not any(
                hn in at_norm or at_norm in hn for hn in host_norms
            ):
                return True
        # 3. Unrewritten Donor C port sitting in Page-0 upper-cargo / post-seam band.
        if donor_conflict_norms and len(txt) <= 80:
            t_norm = _norm_alnum(txt)
            if "issue" not in t_norm:
                for cn in donor_conflict_norms:
                    if cn in t_norm and (not poi_norm or cn != poi_norm or y_norm < 0.62):
                        return True
    return False


def has_unanchored_optional_party(
    kept_regions: Sequence[PaddleRegion],
    party_obj: Mapping[str, Any] | None,
    *,
    role: str,
) -> bool:
    """Fail closed if a kept `deliveryAgent` or `forwardingAgent` lost its explicit role header."""

    if not isinstance(party_obj, Mapping) or not party_obj.get("name"):
        return False
    anchor_re = (
        _DELIVERY_AGENT_ANCHOR_RE if role == "deliveryAgent" else _FORWARDING_AGENT_ANCHOR_RE
    )
    joined = " ".join(r.text for r in kept_regions)
    return not bool(anchor_re.search(joined))


def has_unowned_right_column_address_leak(
    right_b_regions: Sequence[PaddleRegion],
    opt_owners: Mapping[str, Mapping[str, Any] | None],
) -> bool:
    """Fail closed if `right_b_raw` carries a stale carrier/third-party address next to Donor A."""

    owned_norms: set[str] = set()
    for role in ("deliveryAgent", "forwardingAgent"):
        p_obj = opt_owners.get(role)
        if isinstance(p_obj, Mapping):
            for fk in ("name", "addressLine", "country"):
                val = p_obj.get(fk)
                if isinstance(val, str) and len(val.strip()) >= 4:
                    owned_norms.add(_norm_alnum(val))

    addr_hits = 0
    for reg in right_b_regions:
        txt = reg.text.strip()
        if len(txt) < 6 or len(txt) > 95:
            continue
        t_norm = _norm_alnum(txt)
        if any(t_norm in own or own in t_norm for own in owned_norms if len(own) >= 6):
            continue
        if _CARRIER_ADDR_LEAK_RE.search(txt):
            addr_hits += 1
    return addr_hits >= 2


def has_ungrounded_target_countries(
    joined_raw_text: str,
    target: Mapping[str, Any],
) -> bool:
    """Fail closed if any target `.country` string lacks verbatim or standard-alias OCR evidence."""

    raw_upper = joined_raw_text.upper()
    raw_alnum = _norm_alnum(joined_raw_text)
    countries: list[str] = []

    def _collect(obj: Any) -> None:
        if isinstance(obj, Mapping):
            c = obj.get("country")
            if isinstance(c, str) and c.strip():
                countries.append(c.strip().upper())
            for v in obj.values():
                _collect(v)
        elif isinstance(obj, list):
            for item in obj:
                _collect(item)

    _collect(target)
    for country in countries:
        if country in raw_upper or _norm_alnum(country) in raw_alnum:
            continue
        aliases = _COUNTRY_ALIASES.get(country, ())
        if any(alias in raw_upper for alias in aliases):
            continue
        return True
    return False


def _lower_has_donor_party_leak(
    pages: list[PaddlePage],
    donor_parties: dict[str, Any],
) -> bool:
    """Reject if Donor B's shipper/consignee/notify leaks below the seam (incl. wrapped Marks)."""

    needles: list[str] = []
    prefix_needles: list[str] = []
    for role in ("shipper", "consignee"):
        party = donor_parties.get(role)
        if isinstance(party, dict) and party.get("name"):
            raw = str(party["name"]).strip()
            na = _norm_alnum(raw)
            if len(na) >= 6:
                needles.append(na)
            words = [w for w in re.split(r"\W+", raw) if len(w) >= 3]
            if len(words) >= 2:
                pref = _norm_alnum("".join(words[:2]))
                if len(pref) >= 8:
                    prefix_needles.append(pref)
    for np_item in donor_parties.get("notifyParties") or []:
        if isinstance(np_item, dict) and np_item.get("name"):
            na = _norm_alnum(str(np_item["name"]))
            if len(na) >= 6:
                needles.append(na)

    for lp in pages:
        txt_joined = _norm_alnum(" ".join(r.text for r in lp.regions))
        if any(nd in txt_joined for nd in needles):
            return True
        # Also join the left-hand Marks & Numbers column (`x1 < 0.35`) top-to-bottom so multi-line
        # wrapped Consignee Marks (interleaved by row-major reading order) are caught reliably.
        left_col = sorted(
            (r for r in lp.regions if (r.box[0] / max(lp.width, 1.0)) < 0.35),
            key=lambda r: (r.box[1], r.box[0]),
        )
        left_joined = _norm_alnum(" ".join(r.text for r in left_col))
        if any(nd in left_joined for nd in needles) or any(
            pf in left_joined for pf in prefix_needles
        ):
            return True
    return False


def _horizontal_frame(regions: list[PaddleRegion], width: float) -> tuple[float, float]:
    x1s = [r.box[0] / width for r in regions if len(r.text.strip()) >= 3]
    x2s = [r.box[2] / width for r in regions if len(r.text.strip()) >= 3]
    if not x1s or not x2s:
        return 0.04, 0.96
    return float(np.percentile(x1s, 5)), float(np.percentile(x2s, 95))


def _median_box_height_norm(regions: list[PaddleRegion], height: float) -> float:
    hs = [(r.box[3] - r.box[1]) / height for r in regions if len(r.text.strip()) >= 3]
    return float(np.median(hs)) if hs else 0.009


def _upper_destination_corridor(target_a: dict[str, Any]) -> str:
    parts: list[str] = []
    route = target_a.get("route") or {}
    for k in ("portOfDischarge", "placeOfDelivery", "finalDestination"):
        loc = route.get(k)
        if isinstance(loc, dict):
            parts.extend(str(loc.get(f) or "") for f in ("name", "country"))
    parties = target_a.get("parties") or {}
    cons = parties.get("consignee")
    if isinstance(cons, dict):
        parts.extend(str(cons.get(f) or "") for f in ("addressLine", "country"))
    blob = " ".join(parts)
    if _EGYPT_CORRIDOR_RE.search(blob):
        return "egypt"
    if _UAE_CORRIDOR_RE.search(blob):
        return "uae"
    # TO ORDER consignees omit address/country; fall back to notifyParties/deliveryAgent.
    fallback_parts: list[str] = []
    for np_item in parties.get("notifyParties") or ():
        if isinstance(np_item, dict):
            fallback_parts.extend(str(np_item.get(f) or "") for f in ("addressLine", "country"))
    da = parties.get("deliveryAgent")
    if isinstance(da, dict):
        fallback_parts.extend(str(da.get(f) or "") for f in ("addressLine", "country"))
    fb_blob = " ".join(fallback_parts)
    if _EGYPT_CORRIDOR_RE.search(fb_blob):
        return "egypt"
    if _UAE_CORRIDOR_RE.search(fb_blob):
        return "uae"
    return "other"


def generate_zone_mix_sample(
    *,
    upper_donor: dict[str, Any],
    lower_donor: dict[str, Any],
    document_id: str,
    config: ZoneMixConfig,
    ocr_noise_policy: PaddleOcrBoxNoisePolicy | None = None,
    jitter_policy: PaddleLayoutJitterPolicy | None = None,
) -> dict[str, Any] | None:
    """Stitch upper_donor's top half with lower_donor's bottom half + rider pages cleanly.

    Returns None whenever ANY structural, visual, residue, brand, corridor, negotiability,
    or label coherence check fails (strictly fail-closed).
    """

    seam_a = find_clean_seam(upper_donor, config=config)
    seam_b = find_clean_seam(lower_donor, config=config)
    if seam_a is None or seam_b is None:
        return None

    da_a = _check_party_side(upper_donor, "deliveryAgent", seam_a)
    da_b = _check_party_side(lower_donor, "deliveryAgent", seam_b)
    fa_a = _check_party_side(upper_donor, "forwardingAgent", seam_a)
    fa_b = _check_party_side(lower_donor, "forwardingAgent", seam_b)
    if "ambiguous" in (da_a, da_b, fa_a, fa_b):
        return None
    if (da_a == "upper" and da_b == "lower") or (fa_a == "upper" and fa_b == "lower"):
        return None

    t_a = copy.deepcopy(upper_donor["target"])
    if "documentPatch" in t_a:
        t_a = t_a["documentPatch"]
    t_b = copy.deepcopy(lower_donor["target"])
    if "documentPatch" in t_b:
        t_b = t_b["documentPatch"]

    pages_a = pages_from_record(upper_donor)
    pages_b = pages_from_record(lower_donor)
    pw_a, ph_a = float(pages_a[0].width), float(pages_a[0].height)
    pw_b, ph_b = float(pages_b[0].width), float(pages_b[0].height)

    upper_regs = [r for r in pages_a[0].regions if (r.box[1] + r.box[3]) * 0.5 / ph_a < seam_a]
    lower_regs_raw = [r for r in pages_b[0].regions if (r.box[1] + r.box[3]) * 0.5 / ph_b >= seam_b]
    if len(upper_regs) < 10 or len(lower_regs_raw) < 10:
        return None

    # Guard 0 (Residue): Verify ZERO Upper-A cargo headers, weights, containers, or goods remain!
    if _upper_has_stale_cargo_residue(upper_regs, t_a):
        return None

    # Guard 1: Font-height continuity across the seam.
    h_upper = _median_box_height_norm(upper_regs, ph_a)
    h_lower = _median_box_height_norm(lower_regs_raw, ph_b)
    font_ratio = h_lower / max(h_upper, 1e-4)
    if not (config.min_font_height_ratio <= font_ratio <= config.max_font_height_ratio):
        return None

    # Guard 2: Vertical budget compatibility (zero height squashing).
    upper_max_px = max(r.box[3] for r in upper_regs)
    lower_min_norm = min(r.box[1] / ph_b for r in lower_regs_raw)
    lower_max_norm = max(r.box[3] / ph_b for r in lower_regs_raw)
    lower_span_norm = max(lower_max_norm - lower_min_norm, 0.05)

    target_top_px = upper_max_px + config.seam_gap_frac * ph_a
    avail_px = max(ph_a * 0.985 - target_top_px, 0.0)
    natural_lower_px = lower_span_norm * ph_a
    if avail_px < natural_lower_px * config.min_y_scale_lower:
        return None
    y_scale_b = min(1.0, avail_px / max(natural_lower_px, 1.0))

    # Guard 3: Horizontal margin frame alignment & aspect check.
    u_x1, u_x2 = _horizontal_frame(upper_regs, pw_a)
    l_x1, l_x2 = _horizontal_frame(lower_regs_raw, pw_b)
    u_span = max(u_x2 - u_x1, 0.30)
    l_span = max(l_x2 - l_x1, 0.30)
    margin_scale_x = u_span / l_span
    if abs(margin_scale_x - 1.0) > config.max_margin_scale_delta:
        return None

    # Guard 4: Non-vessel carrier-brand coherence (exclude vesselName from brand detection!).
    kept_a_lines = "\n".join(r.text for r in upper_regs)
    kept_b_lines = "\n".join(
        [*(r.text for r in lower_regs_raw), *(r.text for p in pages_b[1:] for r in p.regions)]
    )
    full_a_text = str(upper_donor.get("joinedRawText") or serialize(pages_a, geometry="none"))
    full_b_text = str(lower_donor.get("joinedRawText") or serialize(pages_b, geometry="none"))
    roles_a: list[str] = ["shipper", "consignee", "notifyParties"]
    roles_b: list[str] = []
    if da_a == "upper":
        roles_a.append("deliveryAgent")
    elif da_b == "lower":
        roles_b.append("deliveryAgent")
    if fa_a == "upper":
        roles_a.append("forwardingAgent")
    elif fa_b == "lower":
        roles_b.append("forwardingAgent")
    if has_amputated_party_details(kept_a_lines, full_a_text, t_a.get("parties"), roles_a):
        return None
    if has_amputated_party_details(kept_b_lines, full_b_text, t_b.get("parties"), roles_b):
        return None
    upper_text_blob = " ".join(r.text for r in upper_regs)
    if _upper_freight_conflict(upper_text_blob, t_b):
        return None
    lower_text_blob = (
        " ".join(r.text for r in lower_regs_raw)
        + " "
        + " ".join(r.text for p in pages_b[1:] for r in p.regions)
    )

    combined_target: dict[str, Any] = {}
    for k in (
        "billOfLadingNumber",
        "originalBillOfLadingNumber",
        "masterBillOfLadingNumber",
        "bookingNumber",
        "negotiability",
        "parties",
        "route",
        "transport",
    ):
        if k in t_a:
            combined_target[k] = copy.deepcopy(t_a[k])

    ok_svc, merged_svc = reconcile_surviving_service_mode(
        [
            (t_a.get("serviceMode"), kept_a_lines, full_a_text),
            (t_b.get("serviceMode"), kept_b_lines, full_b_text),
        ]
    )
    if not ok_svc:
        return None
    if merged_svc is not None:
        combined_target["serviceMode"] = merged_svc

    parties_out = combined_target.setdefault("parties", {})
    if da_a == "lower":
        parties_out.pop("deliveryAgent", None)
    if da_b == "lower" and isinstance((t_b.get("parties") or {}).get("deliveryAgent"), dict):
        parties_out["deliveryAgent"] = copy.deepcopy(t_b["parties"]["deliveryAgent"])
    if fa_a == "lower":
        parties_out.pop("forwardingAgent", None)
    if fa_b == "lower" and isinstance((t_b.get("parties") or {}).get("forwardingAgent"), dict):
        parties_out["forwardingAgent"] = copy.deepcopy(t_b["parties"]["forwardingAgent"])

    if not freight_arrangement_survived(
        t_b.get("freight"), kept_text=kept_b_lines, full_text=full_b_text
    ):
        return None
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
        if k in t_b:
            combined_target[k] = copy.deepcopy(t_b[k])

    ok_orig, resolved_orig = reconcile_surviving_number_of_originals(
        [
            (t_a.get("numberOfOriginals"), kept_a_lines, full_a_text),
            (t_b.get("numberOfOriginals"), kept_b_lines, full_b_text),
        ],
        negotiability=combined_target.get("negotiability"),
        header_text=kept_a_lines,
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
    vessel_a = str((t_a.get("transport") or {}).get("vesselName") or "")
    vessel_b = str((t_b.get("transport") or {}).get("vesselName") or "")
    brands_upper = _detect_brands(upper_text_blob, exclude_vessel=vessel_a)
    brands_lower = _detect_brands(lower_text_blob, exclude_vessel=vessel_b)
    if (
        config.enforce_carrier_coherence
        and brands_upper
        and brands_lower
        and not (brands_upper & brands_lower)
    ):
        return None

    # Guard 5: Destination corridor AND exporter/consignee country reconciliation across the seam.
    upper_corridor = _upper_destination_corridor(t_a)
    lower_has_egypt = bool(_EGYPT_CORRIDOR_RE.search(lower_text_blob))
    lower_has_uae = bool(_UAE_CORRIDOR_RE.search(lower_text_blob))
    host_shipper_country, host_shipper_iso2 = _resolve_party_country(t_a, "shipper")
    host_consignee_country, host_consignee_iso2 = _resolve_party_country(t_a, "consignee")
    lower_all_regs = [
        *lower_regs_raw,
        *(r for p in pages_b[1:] for r in p.regions),
    ]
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

    # Guard 6: Negotiability coherence across the seam (never mis-flag standard witness clauses).
    neg_a = str(t_a.get("negotiability") or "")
    lower_has_non_neg = bool(_NON_NEG_FOOTER_RE.search(lower_text_blob))
    lower_has_explicit_neg = bool(_EXPLICIT_NEG_FOOTER_RE.search(lower_text_blob))
    if config.enforce_negotiability_coherence:
        if neg_a == "negotiable" and lower_has_non_neg:
            return None
        if neg_a == "non_negotiable" and lower_has_explicit_neg and not lower_has_non_neg:
            return None

    # Map lower half onto upper canvas with smooth horizontal margin alignment.
    stitched_lower: list[PaddleRegion] = []
    for r in lower_regs_raw:
        nx1 = r.box[0] / pw_b
        nx2 = r.box[2] / pw_b
        if config.align_horizontal_margins:
            nx1 = u_x1 + (nx1 - l_x1) * margin_scale_x
            nx2 = u_x1 + (nx2 - l_x1) * margin_scale_x
        x1 = nx1 * pw_a
        x2 = nx2 * pw_a
        y1 = target_top_px + ((r.box[1] / ph_b) - lower_min_norm) * ph_a * y_scale_b
        y2 = target_top_px + ((r.box[3] / ph_b) - lower_min_norm) * ph_a * y_scale_b
        if y2 <= y1 + 1.0:
            y2 = y1 + 1.0
        stitched_lower.append(
            PaddleRegion(
                0,
                r.text,
                (
                    round(max(0.0, min(pw_a - 2.0, x1)), 3),
                    round(max(0.0, min(ph_a - 2.0, y1)), 3),
                    round(max(1.0, min(pw_a, x2)), 3),
                    round(max(1.0, min(ph_a, y2)), 3),
                ),
            )
        )

    lower_and_rider_pages = [
        PaddlePage(0, pw_a, ph_a, tuple(stitched_lower)),
        *[
            PaddlePage(p_idx, float(p.width), float(p.height), p.regions)
            for p_idx, p in enumerate(pages_b[1:], start=1)
        ],
    ]

    # Guard 7: Verify Donor B's private shipper/consignee/notify never leak below seam
    # (including wrapped multi-line Consignee Marks in the left column).
    if _lower_has_donor_party_leak(lower_and_rider_pages, t_b.get("parties") or {}):
        return None

    # Rewrite repeated Donor B B/L, vessel, voyage, exporter country, and rider/COB ports to Host A.
    tr_a = t_a.get("transport") or {}
    tr_b = t_b.get("transport") or {}
    route_a = t_a.get("route") or {}
    route_b = t_b.get("route") or {}
    host_bl = str(t_a.get("billOfLadingNumber") or "")
    donor_bl = str(t_b.get("billOfLadingNumber") or "")
    pol_a = str((route_a.get("portOfLoading") or {}).get("name") or "")
    pol_b = str((route_b.get("portOfLoading") or {}).get("name") or "")
    pod_a = str((route_a.get("portOfDischarge") or {}).get("name") or "")
    pod_b = str((route_b.get("portOfDischarge") or {}).get("name") or "")
    del_a = str((route_a.get("placeOfDelivery") or {}).get("name") or "")
    del_b = str((route_b.get("placeOfDelivery") or {}).get("name") or "")
    poi_b_obj = t_b.get("placeOfIssue")
    poi_b = (
        str(poi_b_obj.get("name") or "") if isinstance(poi_b_obj, dict) else str(poi_b_obj or "")
    )
    protected_lits: list[str] = []
    for role in ("deliveryAgent", "forwardingAgent"):
        p_obj = (combined_target.get("parties") or {}).get(role)
        if isinstance(p_obj, dict):
            for fk in ("name", "addressLine"):
                if p_obj.get(fk):
                    protected_lits.append(str(p_obj[fk]))
    lower_and_rider_pages = _rewrite_stale_literals(
        lower_and_rider_pages,
        replacements=[
            (donor_bl, host_bl),
            (str(t_b.get("bookingNumber") or ""), str(t_a.get("bookingNumber") or "")),
            (str(tr_b.get("vesselName") or ""), str(tr_a.get("vesselName") or "")),
            (str(tr_b.get("voyageNumber") or ""), str(tr_a.get("voyageNumber") or "")),
        ],
        host_bl=host_bl or None,
        donor_bl=donor_bl or None,
        host_shipper_country=host_shipper_country,
        host_shipper_iso2=host_shipper_iso2,
        host_consignee_country=host_consignee_country,
        host_consignee_iso2=host_consignee_iso2,
        donor_pol=pol_b or None,
        host_pol=pol_a or None,
        donor_pod=pod_b or None,
        host_pod=pod_a or None,
        donor_place_of_delivery=del_b or None,
        host_place_of_delivery=del_a or None,
        lower_place_of_issue=poi_b or None,
        protected_literals=protected_lits,
    )

    page0_regions = rectangle_order(list(upper_regs) + list(lower_and_rider_pages[0].regions))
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
        and len(
            _detect_brands(
                full_text_post,
                exclude_vessel=str(tr_a.get("vesselName") or ""),
            )
        )
        >= 2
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

    # Track the exact post-jitter vertical seam midpoint so visual inspection overlays align.
    post_p0 = all_pages[0]
    if len(post_p0.regions) == len(pre_y1s) and pre_y1s:
        post_y1s = [r.box[1] / float(post_p0.height) for r in post_p0.regions]
        dy_med = float(np.median([a - b for a, b in zip(post_y1s, pre_y1s, strict=True)]))
        seam_y_final = round(max(0.05, min(0.95, pre_seam_norm + dy_med)), 4)
    else:
        seam_y_final = round(pre_seam_norm, 4)

    n_ctrs = len(canonical_target.get("containerInformation") or [])
    return {
        "documentId": document_id,
        "generator": "zone_mix_v2_3",
        "archetype": f"mix_p{len(all_pages)}_c{n_ctrs}",
        "upperDonorId": upper_donor["documentId"],
        "lowerDonorId": lower_donor["documentId"],
        "upperTemplateId": upper_donor.get("sourceDocumentId", upper_donor["documentId"]),
        "lowerTemplateId": lower_donor.get("sourceDocumentId", lower_donor["documentId"]),
        "seamAudit": {
            "seamYNorm": seam_y_final,
            "fontHeightRatio": round(font_ratio, 3),
            "marginScaleX": round(margin_scale_x, 3),
            "yScaleLower": round(y_scale_b, 3),
            "upperBrands": sorted(brands_upper),
            "lowerBrands": sorted(brands_lower),
            "upperCorridor": upper_corridor,
            "lowerHasEgyptCue": lower_has_egypt,
            "rewroteExporterCountry": bool(lower_has_exp_country and host_shipper_country),
            "rewroteConsigneeCountry": bool(lower_has_cons_country and host_consignee_country),
        },
        "pages": pages_to_dicts(all_pages),
        "joinedRawText": raw_text,
        "positionedText": serialize(all_pages, geometry="centroid"),
        "target": canonical_target,
        "ocrNoise": noise_receipt,
        "layoutJitter": jitter_receipt,
    }
