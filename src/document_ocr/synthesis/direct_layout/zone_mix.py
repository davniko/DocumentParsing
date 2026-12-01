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
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from document_ocr.hashing import canonical_json_bytes
from document_ocr.label_schemas.bill_of_lading_r33 import BillOfLadingR33DirectTarget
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

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_ALNUM_RE = re.compile(r"[^a-z0-9]")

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
    ("EMIRATES_SHIPPING", re.compile(r"\bEMIRATES\s+SHIPPING\b", re.I)),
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
    """Return True if any rider page (`pages[1:]`) prints a stale `B/L:` mismatching `host_bl`."""
    if not host_bl or len(pages) < 2:
        return False
    host_norm = _norm_alnum(host_bl)
    for rp in pages[1:]:
        for r in rp.regions:
            m_bl = _STALE_BL_LABEL_RE.search(r.text)
            if m_bl and _norm_alnum(m_bl.group(1)) != host_norm:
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
    r"\b(?:EGYPT\w*\s+IMPORTER|SOKHNA|ALEXANDRIA|DAMIETTA|"
    r"PORT\s+SAID|DEKHEILA|EGYPT)\b)",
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
_STALE_BL_LABEL_RE = re.compile(r"\bB/L\s*(?:NO\.?|#|:)\s*([A-Z0-9][A-Z0-9-]{4,})\b", re.I)
_EXPORTER_COUNTRY_CODE_RE = re.compile(
    r"((?:(?:FOREI\s*GN\s+)?EXPORTER|SHIPPER)\s+COUNTRY\s+CODE\s*:?\s*|COUNTRY\s+CODE\s*:\s*)([A-Z]{2,3})\b",
    re.I,
)
_EXPORTER_COUNTRY_NAME_RE = re.compile(
    r"((?:(?:FOREI\s*GN\s+)?EXPORTER(?:\s+REGISTRATION)?|SHIPPER)\s+COUNTRY\s*:?\s*)"
    r"([A-Z][A-Z .'\-&(),]{1,45})$",
    re.I,
)
_CONSIGNEE_VAT_COUNTRY_RE = re.compile(
    r"(VAT\s*ID\s+OF\s+)([A-Z][A-Z .'\-&(),]{2,50}?)(\s+CONSIGNEE[.:]?\s*)([A-Z]{2,3})\b",
    re.I,
)
_CLEAN_ON_BOARD_RE = re.compile(r"\b(?:CLEAN|SHIPPED)\s+ON\s+BOARD\b", re.I)


def _load_country_registry() -> Registry:
    return Registry.load(_PROJECT_ROOT)


def _resolve_party_country(target: dict[str, Any], role: str) -> tuple[str | None, str | None]:
    """Return `(preferred_country_name, iso2_code)` for a party (POD fallback for consignee)."""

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
    max_seam_y_frac: float = Field(default=0.52, ge=0.25, le=0.70)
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
    upper_end_y: float | None = None
    for reg in p0.get("regions") or []:
        txt = str(reg.get("text", ""))
        y1 = float(reg["box"][1]) / ph
        y2 = float(reg["box"][3]) / ph
        if y1 >= 0.54:
            continue  # Ignore footer repeats (placeOfIssue, freight payable at, etc.).
        na = _norm_alnum(txt)
        if any(nd in na for nd in upper_needles):
            # Ignore vessel/port inside an inline SHIPPED ON BOARD line at/below cargo start.
            if y1 >= cargo_start_y - 0.002 and _CARGO_BANNER_RE.search(txt):
                continue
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


def _upper_has_stale_cargo_residue(
    upper_regs: list[PaddleRegion],
    target_a: dict[str, Any],
) -> bool:
    """Fail-closed: zero containers, goods, weights, or cargo banners may remain in Upper A."""

    joined = " ".join(r.text for r in upper_regs)
    if _CARGO_BANNER_RE.search(joined):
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


def _rewrite_stale_literals(
    pages: list[PaddlePage],
    *,
    replacements: list[tuple[str, str]],
    host_bl: str | None = None,
    host_shipper_country: str | None = None,
    host_shipper_iso2: str | None = None,
    host_consignee_country: str | None = None,
    host_consignee_iso2: str | None = None,
    donor_pol: str | None = None,
    host_pol: str | None = None,
    lower_place_of_issue: str | None = None,
) -> list[PaddlePage]:
    """Rewrite Donor B B/L, vessel, voyage, exporter/consignee countries, and COB POL to Host A."""

    active: list[tuple[re.Pattern[str], str]] = []
    for old, new in replacements:
        if old and new and old.lower() != new.lower() and len(old) >= 5:
            active.append((re.compile(re.escape(old), re.I), new))
            old_compact = _norm_alnum(old)
            if len(old_compact) >= 6 and old_compact != old.lower():
                active.append((re.compile(re.escape(old_compact), re.I), new))

    # Optional Donor-B POL rewrite (for COB stamps) when safely distinct from placeOfIssue.
    pol_pat: re.Pattern[str] | None = None
    if (
        donor_pol
        and host_pol
        and len(donor_pol.strip()) >= 4
        and _norm_alnum(donor_pol) != _norm_alnum(host_pol)
        and (
            not lower_place_of_issue
            or _norm_alnum(donor_pol) not in _norm_alnum(lower_place_of_issue)
        )
    ):
        pol_pat = re.compile(rf"\b{re.escape(donor_pol.strip())}\b", re.I)

    out: list[PaddlePage] = []
    for p in pages:
        has_cob = any(_CLEAN_ON_BOARD_RE.search(r.text) for r in p.regions)
        new_regs = []
        for r in p.regions:
            txt = r.text
            for pat, repl in active:
                txt = pat.sub(repl, txt)
            if host_bl:

                def _sub_bl(m: re.Match[str]) -> str:
                    found = m.group(1)
                    if _norm_alnum(found) == _norm_alnum(host_bl):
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
            if (
                pol_pat is not None
                and has_cob
                and host_pol
                and len(txt.strip()) <= max(len(donor_pol or "") + 16, 36)
            ):
                repl_pol = host_pol.upper() if txt.isupper() else host_pol
                txt = pol_pat.sub(repl_pol, txt)
            box = r.box
            if txt != r.text and len(r.text.strip()) >= 4 and len(txt.strip()) >= 3:
                # Adjust x2 proportionally on rewritten literals so box width stays faithful.
                old_w = max(box[2] - box[0], 2.0)
                ratio = max(0.35, min(1.35, len(txt.strip()) / len(r.text.strip())))
                new_x2 = round(min(float(p.width), max(box[0] + 2.0, box[0] + old_w * ratio)), 3)
                box = (box[0], box[1], new_x2, box[3])
            new_regs.append(PaddleRegion(r.index, txt, box))
        out.append(PaddlePage(p.index, p.width, p.height, tuple(new_regs)))
    return out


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
    for k in ("portOfDischarge", "placeOfDelivery"):
        loc = route.get(k)
        if isinstance(loc, dict):
            parts.extend(str(loc.get(f) or "") for f in ("name", "country"))
    cons = (target_a.get("parties") or {}).get("consignee")
    if isinstance(cons, dict):
        parts.extend(str(cons.get(f) or "") for f in ("addressLine", "country"))
    blob = " ".join(parts)
    if _EGYPT_CORRIDOR_RE.search(blob):
        return "egypt"
    if _UAE_CORRIDOR_RE.search(blob):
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

    combined_target: dict[str, Any] = {}
    for k in (
        "billOfLadingNumber",
        "originalBillOfLadingNumber",
        "masterBillOfLadingNumber",
        "negotiability",
        "parties",
        "route",
        "transport",
    ):
        if k in t_a:
            combined_target[k] = copy.deepcopy(t_a[k])

    parties_out = combined_target.setdefault("parties", {})
    if da_a == "lower":
        parties_out.pop("deliveryAgent", None)
    if da_b == "lower" and isinstance((t_b.get("parties") or {}).get("deliveryAgent"), dict):
        parties_out["deliveryAgent"] = copy.deepcopy(t_b["parties"]["deliveryAgent"])
    if fa_a == "lower":
        parties_out.pop("forwardingAgent", None)
    if fa_b == "lower" and isinstance((t_b.get("parties") or {}).get("forwardingAgent"), dict):
        parties_out["forwardingAgent"] = copy.deepcopy(t_b["parties"]["forwardingAgent"])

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

    try:
        validated = BillOfLadingR33DirectTarget.model_validate_json(
            canonical_json_bytes(combined_target), strict=True
        )
        canonical_target = validated.canonical_target()
    except Exception:
        return None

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
    upper_text_blob = " ".join(r.text for r in upper_regs)
    if _upper_freight_conflict(upper_text_blob, t_b):
        return None
    lower_text_blob = (
        " ".join(r.text for r in lower_regs_raw)
        + " "
        + " ".join(r.text for p in pages_b[1:] for r in p.regions)
    )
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

    # Rewrite repeated Donor B B/L, vessel, voyage, exporter country, and COB POL to Host A.
    tr_a = t_a.get("transport") or {}
    tr_b = t_b.get("transport") or {}
    host_bl = str(t_a.get("billOfLadingNumber") or "")
    pol_a = str(((t_a.get("route") or {}).get("portOfLoading") or {}).get("name") or "")
    pol_b = str(((t_b.get("route") or {}).get("portOfLoading") or {}).get("name") or "")
    poi_b_obj = t_b.get("placeOfIssue")
    poi_b = (
        str(poi_b_obj.get("name") or "") if isinstance(poi_b_obj, dict) else str(poi_b_obj or "")
    )
    lower_and_rider_pages = _rewrite_stale_literals(
        lower_and_rider_pages,
        replacements=[
            (str(t_b.get("billOfLadingNumber") or ""), host_bl),
            (str(tr_b.get("vesselName") or ""), str(tr_a.get("vesselName") or "")),
            (str(tr_b.get("voyageNumber") or ""), str(tr_a.get("voyageNumber") or "")),
        ],
        host_bl=host_bl,
        host_shipper_country=host_shipper_country,
        host_shipper_iso2=host_shipper_iso2,
        host_consignee_country=host_consignee_country,
        host_consignee_iso2=host_consignee_iso2,
        donor_pol=pol_b or None,
        host_pol=pol_a or None,
        lower_place_of_issue=poi_b or None,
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
