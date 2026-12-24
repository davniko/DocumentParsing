"""Layer-3 physical document rendering effects shared across all structural engines.

Provides:
  - Asymmetric print margins in millimeters on the requested page (`PhysicalSheetFrame`).
  - Authentic subtle diagonal watermarks (`COPY NON-NEGOTIABLE`, `ORIGINAL`, `WAYBILL`, etc.)
    strictly coherent with `documentType`, `negotiability`, and `numberOfOriginals`.
  - Occasional authentic scanner edge strips (`Scanned with CamScanner`, fax header) on scans.
  - Authentic international/bilingual non-English field caption variants for global forwarders.
"""

from __future__ import annotations

import html as html_lib
import math
import random
import re
from dataclasses import dataclass

# Authentic international caption variants observed on real global B/Ls (strictly non-target labels!)
INTL_CAPTIONS: dict[str, tuple[str, ...]] = {
    "shipper": (
        "Shipper / Expéditeur",
        "Shipper / Gönderen",
        "Shipper / Embarcador",
        "Shipper / 托运人",
        "Absender / Shipper",
    ),
    "consignee": (
        "Consignee / Destinataire",
        "Consignee / Alıcı",
        "Consignee / Consignatario",
        "Consignee / 收货人",
        "Empfänger / Consignee",
    ),
    "notify": (
        "Notify Party / Partie à Notifier",
        "Notify Party / İhbar Adresi",
        "Notify Address / 通知方",
    ),
    "vessel": (
        "Ocean Vessel / Navire",
        "Vessel / Gemi Adı",
        "Vessel & Voyage / 船名航次",
        "Buque / Ocean Vessel",
    ),
    "pol": (
        "Port of Loading / Port de Chargement",
        "Yükleme Limanı / Port of Loading",
        "Puerto de Carga / Port of Loading",
        "Port of Loading / 装货港",
    ),
    "pod": (
        "Port of Discharge / Port de Déchargement",
        "Tahliye Limanı / Port of Discharge",
        "Puerto de Descarga / Port of Discharge",
        "Port of Discharge / 卸货港",
    ),
    "delivery": (
        "Place of Delivery / Lieu de Livraison",
        "Teslim Yeri / Place of Delivery",
        "Lugar de Entrega / Place of Delivery",
    ),
    "issue": (
        "Place and Date of Issue / Lieu et Date d'Émission",
        "Düzenleme Yeri ve Tarihi / Place & Date of Issue",
        "Place of Issue / 签发地",
    ),
    "delivery_agent": (
        "For Delivery of Goods Apply To / Teslimat Acentesi",
        "Delivery Agent / Agent à Destination",
        "Destination Office / 目的港代理",
    ),
}


@dataclass(frozen=True)
class PhysicalSheetFrame:
    """Writable extent inside the CSS print page, with physical units throughout."""

    page_w_mm: float
    page_h_mm: float
    margin_left_mm: float
    margin_right_mm: float
    margin_top_mm: float
    margin_bottom_mm: float
    tilt_deg: float

    def __post_init__(self) -> None:
        for size in (self.content_w_mm, self.content_h_mm):
            if not math.isfinite(size) or size <= 0:
                raise ValueError("Print margins require a finite, positive writable extent")

    @property
    def content_w_mm(self) -> float:
        return self.page_w_mm - self.margin_left_mm - self.margin_right_mm

    @property
    def content_h_mm(self) -> float:
        return self.page_h_mm - self.margin_top_mm - self.margin_bottom_mm


def sample_physical_sheet_frame(
    *,
    page_w_mm: float,
    page_h_mm: float,
    hull_x1: float,
    hull_x2: float,
    hull_y1: float,
    hull_y2: float,
    scan_profile: str,
    rng: random.Random,
) -> PhysicalSheetFrame:
    """Convert Flow's normalized ink hull to a proposal, then sample physical margins."""
    base_l = max(2.2, min(14.0, hull_x1 * page_w_mm))
    base_r = max(2.2, min(14.0, (1.0 - hull_x2) * page_w_mm))
    base_t = max(2.5, min(13.0, hull_y1 * page_h_mm))
    base_b = max(3.0, min(20.0, (1.0 - hull_y2) * page_h_mm))

    # Realistic printer/scanner margin variance (wider tail on scans/photocopies!)
    is_scan = scan_profile in ("scan", "photocopy", "noisy_scan_fax")
    j_x = rng.gauss(0.0, 3.2 if is_scan else 2.2)
    j_y = rng.gauss(0.0, 2.8 if is_scan else 2.0)
    asym_x = rng.gauss(0.0, 2.4 if is_scan else 1.4)

    ml = round(max(3.2, min(16.0, base_l + 0.8 + j_x + asym_x)), 2)
    mr = round(max(3.0, min(16.0, base_r + 0.6 + j_x - asym_x)), 2)
    mt = round(max(2.2, min(14.0, base_t + j_y)), 2)
    mb = round(max(1.8, min(8.0, base_b * 0.55 + rng.gauss(0.0, 1.5))), 2)

    # Subtle physical scanner skew (small enough that PP-OCRv6 stays >99% clean)
    tilt = round(rng.uniform(-0.45, 0.45), 2) if (is_scan and rng.random() < 0.35) else 0.0
    return PhysicalSheetFrame(
        page_w_mm=page_w_mm,
        page_h_mm=page_h_mm,
        margin_left_mm=ml,
        margin_right_mm=mr,
        margin_top_mm=mt,
        margin_bottom_mm=mb,
        tilt_deg=tilt,
    )


def build_tiled_diagonal_watermark_html(
    *,
    carrier_token: str,
    doc_type: str,
    neg: str,
    num_orig: int | None,
    scan_profile: str,
    rng: random.Random,
    bare_waybill: bool = False,
) -> str:
    """Render an authentic repeating diagonal background watermark (~2.8% of scanned/photocopy docs).

    Models real carrier security paper (e.g. tiled `"TARROS"` / `"NON-NEGOTIABLE"` background grids)
    so PP-OCRv6 emits occasional repeated watermark tokens in whitespace without occluding foreground
    target text. Strictly policy-coherent with `doc_type`/`negotiability`.
    """
    if scan_profile not in ("scan", "photocopy", "noisy_scan_fax"):
        return ""
    if rng.random() > 0.055:
        return ""
    clean_tok = " ".join(str(carrier_token or "").split()).strip().upper()
    brand_tok = clean_tok.split()[0][:10] if clean_tok else ""
    cands: list[str] = []
    if brand_tok and len(brand_tok) >= 3:
        cands.extend([brand_tok, brand_tok])
    if doc_type == "SEA_WAYBILL":
        cands.append("WAYBILL" if bare_waybill else "SEA WAYBILL")
    elif neg == "negotiable":
        cands.append("ORIGINAL")
    elif isinstance(num_orig, int) and num_orig >= 1:
        cands.append("COPY")
    else:
        cands.append("NON-NEGOTIABLE")
    tok = rng.choice(cands)
    angle = rng.uniform(-34.0, -24.0)
    # Light-medium cool gray so PP-OCRv6 surfaces occasional background repeats in open whitespace
    # while dark foreground ink (#111) stays 100% legible for Gate-0.
    opacity = rng.uniform(0.10, 0.14)
    color = rng.choice(["#9ca3af", "#a1a1aa", "#94a3b8"])
    cells: list[str] = []
    for row_i in range(5):
        top_pct = 9.0 + row_i * 19.5
        offset_x = 6.0 if (row_i % 2 == 0) else 16.0
        for col_i in range(3):
            left_pct = offset_x + col_i * 30.0
            cells.append(
                f'<span style="position:absolute;left:{left_pct:.1f}%;top:{top_pct:.1f}%;'
                f'transform:rotate({angle:.1f}deg);font-size:15pt;font-weight:800;'
                f'letter-spacing:3px;color:{color};opacity:{opacity:.3f};'
                f'font-family:Liberation Sans,sans-serif;white-space:nowrap;">'
                f"{html_lib.escape(tok)}</span>"
            )
    return (
        '<div class="wm-tiled" style="position:absolute;inset:0;overflow:hidden;'
        'pointer-events:none;z-index:0;">'
        + "".join(cells)
        + "</div>"
    )


def build_diagonal_watermark_html(
    *,
    doc_type: str,
    neg: str,
    num_orig: int | None,
    rng: random.Random,
    bare_waybill: bool = False,
) -> str:
    """Render a subtle authentic diagonal watermark (~18% of docs), strictly policy-coherent."""
    if rng.random() > 0.18:
        return ""
    if doc_type == "SEA_WAYBILL":
        txt = rng.choice(
            ["WAYBILL", "NON-NEGOTIABLE", "EXPRESS RELEASE"]
            if bare_waybill
            else ["SEA WAYBILL", "NON-NEGOTIABLE", "EXPRESS RELEASE"]
        )
    elif neg == "negotiable":
        txt = rng.choice(["ORIGINAL", "NEGOTIABLE", "BILL OF LADING"])
    elif isinstance(num_orig, int) and num_orig >= 1:
        txt = rng.choice(["COPY", "NON-NEGOTIABLE", "ORIGINAL"])
    else:
        txt = rng.choice(["COPY NON-NEGOTIABLE", "NON-NEGOTIABLE COPY", "SURRENDERED", "COPY"])

    angle = rng.uniform(-34.0, -22.0)
    # Keep subtle light ink so watermark is visible to humans without PP-OCRv6 reading stray letters
    opacity = rng.uniform(0.024, 0.038)
    top_pct = rng.uniform(36.0, 56.0)
    color = rng.choice(["#cbd5e1", "#d1d5db", "#d4d4d8", "#cbd5e1"])
    return (
        f'<div class="wm-diag" style="position:absolute;left:8%;top:{top_pct:.1f}%;width:84%;'
        f'text-align:center;transform:rotate({angle:.1f}deg);opacity:{opacity:.3f};'
        f'font-size:38pt;font-weight:900;letter-spacing:5px;color:{color};'
        f'font-family:Liberation Sans,sans-serif;pointer-events:none;z-index:0;'
        f'white-space:nowrap;">{html_lib.escape(txt)}</div>'
    )


def build_cargo_corner_stamp_html(
    *,
    doc_type: str,
    neg: str,
    num_orig: int | None,
    frt_arr: str,
    carrier_code: str | None,
    n_cargo_lines: int,
    rng: random.Random,
    bare_waybill: bool = False,
) -> str:
    """Render an authentic maritime ink stamp strictly inside open lower-right cargo whitespace.

    Positioned relative to the enclosing cargo wrapper (`position: relative`) so it NEVER
    collides with flowing footer fields (`Place & Date of Issue`, `Shipped on Board`, signature).
    """
    if n_cargo_lines > 16 or rng.random() > 0.20:
        return ""
    stamp_col = rng.choice(["#1d4ed8", "#b91c1c", "#1e3a8a", "#0f766e", "#374151"])
    angle = rng.uniform(-7.0, 5.5)
    cands: list[tuple[str, str]] = [
        ("SHIPPED ON BOARD", "CLEAN ON BOARD"),
        ("RECEIVED FOR SHIPMENT", "CARRIER TERMS APPLY"),
    ]
    if frt_arr == "PREPAID":
        cands.append(("FREIGHT PREPAID", "OCEAN FREIGHT"))
    elif frt_arr == "COLLECT":
        cands.append(("FREIGHT COLLECT", "DESTINATION CHARGES"))
    if doc_type == "SEA_WAYBILL":
        wb_lbl = "WAYBILL" if bare_waybill else "SEA WAYBILL"
        cands.extend([(wb_lbl, "NON-NEGOTIABLE"), ("EXPRESS RELEASE", "NON-NEGOTIABLE")])
    elif neg == "negotiable":
        cands.extend([("ORIGINAL", "NEGOTIABLE"), ("FIRST ORIGINAL", "BILL OF LADING")])
    elif isinstance(num_orig, int) and num_orig >= 1:
        cands.append(("ORIGINAL", "NON-NEGOTIABLE"))
    else:
        cands.extend([("COPY NON-NEGOTIABLE", "FOR CUSTOMS USE"), ("TELEX RELEASE", "SURRENDERED")])
    lbl, sub = rng.choice(cands)
    if carrier_code and rng.random() < 0.25:
        sub = f"{carrier_code} MARITIME AGENCY"
    right_pct = rng.uniform(3.0, 14.0)
    bot_pct = rng.uniform(6.0, 16.0)
    tall_stamp = rng.random() < 0.55
    lbl_pt = round(rng.uniform(18.0, 23.5), 1) if tall_stamp else 9.6
    sub_pt = 6.6 if tall_stamp else 5.8
    stamp_w = 30 if tall_stamp else 22
    return (
        f'<div class="cargo-corner-stamp" style="position:absolute;right:{right_pct:.1f}%;'
        f'bottom:{bot_pct:.1f}%;'
        f'width:{stamp_w}%;pointer-events:none;z-index:3;">'
        f'<div style="transform:rotate({angle:.1f}deg);opacity:0.38;'
        f'border:1.6px solid {stamp_col};border-radius:3px;padding:2.5px 5px;text-align:center;'
        f'color:{stamp_col};font-weight:800;font-family:Liberation Sans,sans-serif;background:transparent;">'
        f'<div style="font-size:{lbl_pt:.1f}pt;letter-spacing:0.5px;line-height:1.05;">{html_lib.escape(lbl)}</div>'
        f'<div style="font-size:{sub_pt:.1f}pt;margin-top:1px;border-top:0.8px solid {stamp_col};'
        f'padding-top:1px;">{html_lib.escape(sub)}</div>'
        f"</div></div>"
    )


def filter_short_export_refs(lines: tuple[str, ...] | list[str]) -> list[str]:
    """Return strictly genuine short reference strings (<=55 chars), never legal paragraphs."""
    return [str(x).strip() for x in lines if str(x).strip() and len(str(x).strip()) <= 55]


def estimate_wrapped_cargo_lines(
    cargo_col_specs: tuple[tuple[tuple[str, ...], float], ...] | list[tuple[tuple[str, ...], float]],
    *,
    is_mono: bool = False,
) -> int:
    """Accurately estimate maximum wrapped line count across all cargo table columns."""
    max_l = 0
    chars_full_w = 72 if is_mono else 84
    for ls, w_pct in cargo_col_specs:
        cpl = max(10, int((float(w_pct) / 100.0) * chars_full_w))
        tot = 0
        for item in ls:
            plain = str(item)
            while "<" in plain and ">" in plain:
                a = plain.find("<")
                c = plain.find(">", a)
                if c < 0:
                    break
                plain = plain[:a] + plain[c + 1 :]
            tot += max(1, (len(plain.strip()) + cpl - 1) // cpl)
        max_l = max(max_l, tot)
    return max_l


def estimate_wrapped_party_lines(
    *party_blocks: tuple[str, ...] | list[str],
    chars_per_line: int = 38,
) -> int:
    """Estimate wrapped line count across left-column party blocks."""
    cpl = max(16, chars_per_line)
    tot = 0
    for blk in party_blocks:
        for line in blk:
            tot += max(1, (len(str(line).strip()) + cpl - 1) // cpl)
    return tot


def clip_concise_legal_paragraphs(
    paragraphs: tuple[str, ...] | list[str],
    *,
    max_chars: int = 380,
) -> list[str]:
    """Keep upper-right receipt/legal notices authentic in length (4-6 lines, never a 16-line wall)."""
    out: list[str] = []
    used = 0
    for raw in paragraphs:
        txt = " ".join(str(raw or "").split()).strip()
        if not txt:
            continue
        if used + len(txt) <= max_chars:
            out.append(txt)
            used += len(txt)
        else:
            rem = max_chars - used
            # An optional receipt may be omitted. Never manufacture a sentence
            # ending by cutting an obligation, qualifier or release condition.
            ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", txt) if m.end() <= rem]
            if ends:
                out.append(txt[: ends[-1]])
            break
    return out


def build_scanner_artifact_strip_html(
    *,
    scan_profile: str,
    rng: random.Random,
) -> str:
    """Emit subtle mobile-scan / fax edge text (~4% of scanned/photocopied docs)."""
    if scan_profile not in ("scan", "photocopy", "noisy_scan_fax"):
        return ""
    if rng.random() > 0.05:
        return ""
    if rng.random() < 0.65:
        txt = rng.choice(["Scanned with CamScanner", "Scanned by TapScanner", "CS CamScanner"])
        return (
            f'<div style="position:absolute;right:2.5%;bottom:0.8%;font-size:5.4pt;'
            f'color:#666;font-family:Liberation Sans,sans-serif;opacity:0.72;'
            f'pointer-events:none;">{html_lib.escape(txt)}</div>'
        )
    # Subtle top fax transmission line
    hh = rng.randint(8, 19)
    mm = rng.randint(10, 58)
    fax_txt = f"FROM: SHIPPING OPS   FAX NO.: +{rng.randint(20,97)} {rng.randint(100,999)} {rng.randint(1000,9999)}   {hh:02d}:{mm:02d}   P.01"
    return (
        f'<div style="position:absolute;left:3.0%;top:0.6%;font-size:5.2pt;color:#555;'
        f'font-family:Liberation Mono,monospace;opacity:0.75;pointer-events:none;">'
        f"{html_lib.escape(fax_txt)}</div>"
    )


# Strictly non-target operational & tariff clauses observed in real global B/L lower zones
# (zero serviceMode / handlingInstructions / freight-arrangement / city-name leakage!).
_ADDITIONAL_OPERATIONAL_CLAUSES: tuple[str, ...] = (
    "3. Shore crane and stevedoring overtime charges at port of discharge for Merchant's account.",
    "4. Cargo awaiting clearance at port facility remains at Merchant's sole risk, expense, and responsibility.",
    "9. Local port dues, wharfage, and destination THC payable by Receiver as per applicable tariff.",
    "11. Devanning and inland haulage from container yard to final premises at Receiver's risk and expense.",
    "14. Empty container(s) to be returned clean, dry, odor-free, and free of dunnage to designated depot.",
    "18. Demurrage and container detention apply after expiry of tariff free period per published schedule.",
    "23. Merchant warrants verified gross mass (VGM) accuracy in accordance with SOLAS Chapter VI Reg. 2.",
    "27. Customs inspection, x-ray scanning, fumigation, and regulatory holds strictly for Merchant's account.",
    "31. Carrier accepts no liability for delay, consequential loss, or market fluctuation during transit.",
    "38. General Average shall be adjusted and settled under the York-Antwerp Rules 1994 or subsequent revision.",
    "44. Unclaimed cargo remaining at port beyond statutory period may be sold or disposed of per local rules.",
    "52. Electronic release and container pin issuance subject to settlement of all due charges and formalities.",
)

_FULL_WIDTH_CARRIER_TERMS: tuple[str, ...] = (
    "RECEIVED by the Carrier from the Shipper in apparent good order and condition unless otherwise stated herein, the total number of containers or other packages or units indicated above, to be carried from the Place of Receipt or Port of Loading to the Port of Discharge or Place of Delivery subject to all stipulations, exceptions, and conditions printed on the reverse side hereof.",
    "IN ACCEPTING THIS BILL OF LADING, the Merchant expressly accepts and agrees to all its stipulations, exceptions and conditions whether written, printed, stamped or otherwise incorporated, as fully as if signed by him. Neither the Carrier nor its agents make any representation as to the weight, contents, measure, quantity, quality, description, marks, or value declared by the Shipper.",
    "LIMITATION OF LIABILITY & CLAUSE PARAMOUNT: Except as otherwise compulsorily provided by the Hague Rules, Hague-Visby Rules, or applicable national enactment, the Carrier's liability for loss of or damage to the Goods shall not exceed statutory package or weight limits unless a higher ad valorem value has been declared in writing prior to shipment and extra freight paid.",
    "LAW AND JURISDICTION: Except where mandatory local statute dictates otherwise, any claim, dispute, or legal proceeding arising under or in connection with this contract of carriage shall be governed by maritime law and referred to the competent courts at the Carrier's principal place of business, or to maritime arbitration as set out in Clause 24.",
    "MERCHANT'S WARRANTY & LIEN: The Shipper, Consignee, Holder, and Owner of the Goods shall be jointly and severally liable for performance of all Merchant obligations hereunder. The Carrier shall have a lien over the Goods and any documents relating thereto for all freight, deadfreight, demurrage, detention, and other sums payable under this contract.",
)


def build_authentic_lower_clauses_html(
    *,
    doc_type: str,
    total_est: int,
    border_color: str,
    caption_color: str,
    font_pt: float,
    rng: random.Random,
    bare_waybill: bool = False,
) -> str:
    """Render authentic real-B/L lower-body / pre-footer clauses (`y ~ 0.60..0.84`).

    Eliminates artificial empty mid-page voids while matching REAL-749's full-width legal lines
    (`box_w_p90 ~ 0.42`, `regions_p0 ~ 115`) and two-column numbered `ADDITIONAL CLAUSES`.
    Automatically yields empty string on dense/tall-cargo documents (`total_est > 50`) so
    footers never clip.
    """
    if total_est > 64:
        return ""
    mode = rng.choices(
        ("full_width_terms", "two_col_clauses", "compact"),
        weights=(0.48, 0.44, 0.08) if total_est <= 54 else (0.42, 0.28, 0.30),
        k=1,
    )[0]
    if mode == "compact":
        return ""

    esc = html_lib.escape
    cl_pt = max(5.6, min(6.6, font_pt))
    parts: list[str] = []

    if mode == "two_col_clauses":
        n_cl = rng.randint(8, 10) if total_est <= 46 else rng.randint(6, 8)
        picked = rng.sample(_ADDITIONAL_OPERATIONAL_CLAUSES, k=min(n_cl, len(_ADDITIONAL_OPERATIONAL_CLAUSES)))
        mid = (len(picked) + 1) // 2
        left_cl = "<br/>".join(esc(x) for x in picked[:mid])
        right_cl = "<br/>".join(esc(x) for x in picked[mid:])
        hdr_lbl = rng.choice(["ADDITIONAL CLAUSES", "CARRIER SPECIAL CLAUSES & CONDITIONS", "OPERATIONAL CLAUSES"])
        parts.append(
            f'<div style="border-top:0.7px solid {border_color};border-bottom:0.7px solid {border_color};'
            f'padding:3px 4px;margin-top:2px;">'
            f'<div style="text-align:center;font-size:{cl_pt + 0.3:.2f}pt;font-weight:700;'
            f'color:{caption_color};letter-spacing:0.3px;margin-bottom:2px;">{esc(hdr_lbl)}</div>'
            f'<div style="display:flex;gap:10px;font-size:{cl_pt:.2f}pt;line-height:1.22;color:#222;">'
            f'<div style="flex:1 1 50%;">{left_cl}</div>'
            f'<div style="flex:1 1 50%;">{right_cl}</div>'
            f"</div></div>"
        )
        # Add 2-3 concise full-width receipt/jurisdiction paragraphs underneath (~85% when room permits)
        if total_est <= 52 and rng.random() < 0.85:
            paras = rng.sample(_FULL_WIDTH_CARRIER_TERMS, k=3 if total_est <= 44 else 2)
            parts.append(
                f'<div style="font-size:{cl_pt:.2f}pt;line-height:1.21;color:#1f2937;'
                f'padding:3px 4px;border-bottom:0.6px solid {border_color};">'
                f'{"<br/>".join(esc(p) for p in paras)}</div>'
            )
    else:
        # Full-width stacked Carrier Receipt, Delivery, Limitation & Jurisdiction notice (w ~ 0.90-0.96!)
        n_para = rng.randint(4, 5) if total_est <= 48 else 3
        paras = list(_FULL_WIDTH_CARRIER_TERMS[:n_para])
        if doc_type == "SEA_WAYBILL":
            if bare_waybill:
                paras.append(
                    "This non-negotiable Waybill is issued subject to the Carrier's standard Waybill Conditions and terms printed on reverse hereof."
                )
            else:
                paras.append(
                    "This non-negotiable Sea Waybill is issued subject to the CMI Uniform Rules for Sea Waybills and the Carrier's standard terms and conditions on reverse hereof."
                )
        else:
            paras.append(
                "(OTHER TERMS AND CONDITIONS OF THIS CONTRACT OF CARRIAGE ARE PRINTED ON THE REVERSE SIDE HEREOF)"
            )
        parts.append(
            f'<div style="font-size:{cl_pt:.2f}pt;line-height:1.20;color:#1f2937;'
            f'padding:3px 4px;border-top:0.7px solid {border_color};border-bottom:0.7px solid {border_color};'
            f'margin-top:2px;">'
            f'{"<br/>".join(esc(p) for p in paras)}</div>'
        )
    return "".join(parts)


_FREIGHT_COL0_HEADERS: tuple[str, ...] = (
    "Freight & Charges",
    "Freight Details",
    "Ocean Freight & Charges",
    "Charge Description",
    "Freight & Charges Details",
    "Revenue Tons / Freight",
)
_FREIGHT_COL0_WEIGHTS: tuple[float, ...] = (0.44, 0.18, 0.14, 0.10, 0.08, 0.06)


def build_full_width_freight_table_html(
    *,
    freight_arr: str,
    freight_place: str,
    freight_charge_rows: tuple[tuple[str, str, str, str, str, str], ...],
    n_frt_rows: int,
    table_cls: str,
    rng: random.Random,
    freight_cargo_only: bool = False,
) -> str:
    """Render an authentic full-width stacked liner Freight & Charges table spanning x=0.04..0.96.

    Breaks the rigid 50/50 split-footer wall (`grid(r=10, c=6)`) and restores right-side
    `Prepaid | Collect` freight table columns (`grid(r=9, c=8)`).
    When `freight_cargo_only=True`, prints the blank `Prepaid | Collect` headers with empty cells
    because `FREIGHT PREPAID`/`FREIGHT COLLECT` is printed strictly inside the cargo body.
    """
    esc = html_lib.escape
    col0_hdr = rng.choices(_FREIGHT_COL0_HEADERS, weights=_FREIGHT_COL0_WEIGHTS, k=1)[0]
    rows_slice = freight_charge_rows[: max(2, min(4, n_frt_rows))]
    tr_rows = "".join(
        f'<tr><td>{esc(r[0])}</td><td style="text-align:right;">{esc(r[1])}</td>'
        f'<td style="text-align:right;">{esc(r[2])}</td><td style="text-align:center;">{esc(r[3])}</td>'
        f'<td style="text-align:right;">{"" if freight_cargo_only else esc(r[4])}</td>'
        f'<td style="text-align:right;">{"" if freight_cargo_only else esc(r[5])}</td></tr>'
        for r in rows_slice
    )
    if not tr_rows:
        p_txt = "" if freight_cargo_only else ("PREPAID" if freight_arr == "PREPAID" else "")
        c_txt = "" if freight_cargo_only else ("COLLECT" if freight_arr == "COLLECT" else "")
        tr_rows = f'<tr><td>OCEAN FREIGHT</td><td></td><td></td><td></td><td style="text-align:right;">{p_txt}</td><td style="text-align:right;">{c_txt}</td></tr>'
    return f"""
    <table class="{table_cls}">
      <colgroup>
        <col style="width:32%;"/><col style="width:12%;"/><col style="width:13%;"/>
        <col style="width:11%;"/><col style="width:16%;"/><col style="width:16%;"/>
      </colgroup>
      <thead><tr>
        <th>{esc(col0_hdr)}</th><th style="text-align:right;">Revenue Tons</th>
        <th style="text-align:right;">Rate</th><th style="text-align:center;">Per</th>
        <th style="text-align:right;">Prepaid</th><th style="text-align:right;">Collect</th>
      </tr></thead>
      <tbody>{tr_rows}</tbody>
    </table>
    """


def build_varied_freight_block_html(
    *,
    freight_arr: str,
    freight_place: str,
    freight_checkbox_mode: bool,
    freight_charge_rows: tuple[tuple[str, str, str, str, str, str], ...],
    n_frt_rows: int,
    table_cls: str,
    cap_cls: str,
    micro_cls: str,
    rng: random.Random,
    freight_cargo_only: bool = False,
) -> str:
    """Render diverse real-B/L left-footer freight blocks without artificial 6-col or AS ARRANGED tells.

    Mixes authentic maritime paradigms:
      - Checkbox Prepaid/Collect grid (when `freight_checkbox_mode` active)
      - Sparse 3-col Charges table (~36%)
      - Stacked prose Freight + Declared Value + Law/Dispute panel (~34%, zero table grid!)
      - Classic 6-col ERP Freight & Charges table (~30%)
    """
    esc = html_lib.escape
    col0_hdr = rng.choices(_FREIGHT_COL0_HEADERS, weights=_FREIGHT_COL0_WEIGHTS, k=1)[0]
    if freight_checkbox_mode and freight_arr in ("PREPAID", "COLLECT") and not freight_place:
        pp_x = "<b>X</b>" if freight_arr == "PREPAID" else ""
        cc_x = "<b>X</b>" if freight_arr == "COLLECT" else ""
        chg2 = rng.choice(["BAF / BUNKER SURCHARGE", "ORIGIN THC", "ISPS SECURITY FEE", "SEAL FEE"])
        chg3 = rng.choice(["DOCUMENTATION FEE", "BL ISSUANCE FEE", "DESTINATION PORT DUES", "AGENCY FEE"])
        return f"""
        <table class="{table_cls}">
          <thead><tr><th>{esc(col0_hdr)}</th><th>Rate</th><th style="text-align:center;">Prepaid</th><th style="text-align:center;">Collect</th></tr></thead>
          <tbody>
            <tr><td>OCEAN FREIGHT</td><td></td><td style="text-align:center;">{pp_x}</td><td style="text-align:center;">{cc_x}</td></tr>
            <tr><td>{esc(chg2)}</td><td></td><td></td><td></td></tr>
            <tr><td>{esc(chg3)}</td><td></td><td></td><td></td></tr>
          </tbody>
        </table>
        """
    if not freight_arr and not freight_place:
        no_frt_clause = rng.choice(
            [
                "FREIGHT PAYABLE AS PER CHARTER PARTY / CONTRACT.<br/>ALL LOCAL PORT, DEMURRAGE AND DETENTION CHARGES FOR RECEIVER'S ACCOUNT.",
                "FREIGHT AS ARRANGED.<br/>IN ACCEPTING THIS TRANSPORT DOCUMENT, MERCHANT AGREES TO ALL TERMS AND CONDITIONS HEREOF.",
                "PAYABLE AS PER AGREEMENT.<br/>ALL DESTINATION CHARGES AND FREE TIME RULES AS PER APPLICABLE TARIFF.",
            ]
        )
        return (
            f'<div class="{cap_cls}">{esc(col0_hdr.upper())}</div>'
            f'<div class="{micro_cls}">{no_frt_clause}</div>'
        )

    if freight_cargo_only and freight_arr in ("PREPAID", "COLLECT") and not freight_place:
        # Mirror real liner B/Ls where `FREIGHT PREPAID`/`FREIGHT COLLECT` appears strictly inside the
        # cargo body while the footer `Freight & Charges | Prepaid | Collect` table cells remain blank!
        rows_blank = freight_charge_rows[: max(2, min(3, n_frt_rows))]
        tr_blank = "".join(
            f'<tr><td>{esc(r[0])}</td><td style="text-align:right;"></td><td style="text-align:right;"></td></tr>'
            for r in rows_blank
        ) or '<tr><td>OCEAN FREIGHT</td><td></td><td></td></tr>'
        return f"""
        <table class="{table_cls}">
          <thead><tr><th>{esc(col0_hdr)}</th><th style="text-align:right;">Prepaid</th><th style="text-align:right;">Collect</th></tr></thead>
          <tbody>{tr_blank}</tbody>
        </table>
        """

    style = rng.choices(("sparse_3col", "stacked_prose", "classic_6col"), weights=(0.36, 0.34, 0.30), k=1)[0]
    rows_slice = freight_charge_rows[: max(2, n_frt_rows)]
    if style == "stacked_prose":
        arr_lbl = f"FREIGHT {freight_arr}" if freight_arr else "FREIGHT PAYABLE PER CONTRACT"
        juris_hdr = rng.choice(["LAW AND DISPUTE RESOLUTION CLAUSE", "EXCESS VALUE & AD VALOREM NOTICE", "JURISDICTION & CARRIER CONDITIONS"])
        juris_body = rng.choice(
            [
                "Refer to reverse Clause 24 for governing maritime law and arbitration procedure. Excess value must be declared prior to loading.",
                "If Merchant enters declared value and pays applicable ad valorem rate, Carrier's statutory package limitation shall not apply.",
                "Freight and charges fully earned upon receipt of Goods and non-returnable ship and/or cargo lost or not lost.",
            ]
        )
        return (
            f'<div class="{cap_cls}">{esc(col0_hdr.upper())}</div>'
            f'<div class="{micro_cls}" style="margin-bottom:3px;"><b>{esc(arr_lbl)}</b> - SUBJECT TO CARRIER CONDITIONS OF CARRIAGE.</div>'
            f'<div class="{cap_cls}">{esc(juris_hdr)}</div>'
            f'<div class="{micro_cls}">{esc(juris_body)}</div>'
        )
    if style == "sparse_3col":
        tr_3 = "".join(
            f'<tr><td>{esc(r[0])}</td><td style="text-align:right;">{esc(r[2])}</td>'
            f'<td style="text-align:right;">{esc(r[4] or r[5])}</td></tr>'
            for r in rows_slice[: min(4, len(rows_slice))]
        )
        col3_hdr = "Prepaid" if freight_arr == "PREPAID" else ("Collect" if freight_arr == "COLLECT" else "Terms")
        return f"""
        <table class="{table_cls}">
          <thead><tr><th>{esc(col0_hdr)}</th><th style="text-align:right;">Rate / Basis</th><th style="text-align:right;">{esc(col3_hdr)}</th></tr></thead>
          <tbody>{tr_3}</tbody>
        </table>
        """
    tr_6 = "".join(
        f'<tr><td>{esc(r[0])}</td><td style="text-align:right;">{esc(r[1])}</td>'
        f'<td style="text-align:right;">{esc(r[2])}</td><td style="text-align:center;">{esc(r[3])}</td>'
        f'<td style="text-align:right;">{esc(r[4])}</td><td style="text-align:right;">{esc(r[5])}</td></tr>'
        for r in rows_slice
    )
    return f"""
    <table class="{table_cls}">
      <thead><tr><th>{esc(col0_hdr)}</th><th style="text-align:right;">Rev. Tons</th><th style="text-align:right;">Rate</th><th style="text-align:center;">Per</th><th style="text-align:right;">Prepaid</th><th style="text-align:right;">Collect</th></tr></thead>
      <tbody>{tr_6}</tbody>
    </table>
    """

