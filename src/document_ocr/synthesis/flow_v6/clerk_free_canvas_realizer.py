"""Stage 3 Absolute-Positioned Free-Canvas Realizer for ClerkGPT.

Cleanly separates Blank Form structure from Clerk typed content:
  1. Blank Form Layer (`_render_background_walls`):
     - Draws Flow v6.1's resolved Guillotine cell borders strictly as absolute-positioned lines.
     - Paints **exactly ONE** crisp, authentic printed form caption at the top-left of each
       non-empty Blank Form cell (matching real carrier/NVOCC B/Ls — never duplicate captions
       or contradicting `OCEAN BILL OF LADING` + `SEA WAYBILL` titles!).
  2. Clerk Foreground Layer (`_render_foreground_lines`):
     - `GROUNDED_TARGET_ATOM` -> 100% verbatim R35 `target` strings formatted via
       `DocSurfaceProfile` (proactively word-split across stacked lines when multi-line).
     - `BLANK_FORM_STATIC` -> keeps ClerkGPT's learned legal clauses (`footer_legal_prose`,
       `upper_legal_notice`, `legal_terms_page`), rotated margin stamps, freight table headers,
       and `bottom_terms_bar` while suppressing duplicate stochastic captions.
     - `CLERK_AUXILIARY_TYPED` -> strictly deduplicated, per-zone budgeted authentic logistics
       entries (eliminates all repetitive `PORT TO PORT / DIRECT / INVOICE NO. / AGENT /
       UNDER DECK / SEALED` word-salad confetti!).
"""

from __future__ import annotations

import html
import random
from collections.abc import Mapping
from typing import Any

from document_ocr.synthesis.direct_layout.open_vocab_entities import (
    compose_particulars_disclaimer,
    compose_witness_clause,
    sample_modular_legal_clauses,
)
from document_ocr.synthesis.flow_v6.clerk_autofit_js import CLERK_FREE_AUTOFIT_JS
from document_ocr.synthesis.flow_v6.clerk_canvas_renderer import _CLERK_PALETTES, _CLERK_TYPED_FONTS
from document_ocr.synthesis.flow_v6.clerk_gpt_decode import ClerkGeneratedLine, ClerkGeneratedPage
from document_ocr.synthesis.flow_v6.clerk_gpt_schema import InventorySlot
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    OUTER_BORDER_MAX,
    OUTER_BORDER_MIN,
    GuillotinePageRecord,
    resolve_flat_tree_boxes,
)
from document_ocr.synthesis.flow_v6.planner_6a_v61 import PlannedGuillotineDocument
from document_ocr.synthesis.flow_v6.renderer_6c_v61 import _CARRIER_HQ_LINES

__all__ = ["CLERK_FREE_AUTOFIT_JS", "render_clerk_free_canvas_html"]

_CAPTION_BY_GROUP_TAG: dict[str, tuple[str, ...]] = {
    "bl_number": ("B/L No.", "Bill of Lading No.", "Document No.", "B/L Number"),
    "booking_export_ref": ("Booking No.", "Export References", "Shipper's Reference", "Carrier's Reference"),
    "shipper": ("Shipper / Exporter", "1. Shipper", "Shipper (Complete Name and Address)"),
    "consignee": ("Consignee", "2. Consignee (Not Negotiable Unless Consigned To Order)", "Consignee / Importer"),
    "notify": ("Notify Party", "3. Notify Party (No claim shall attach for failure to notify)", "Notify Address"),
    "delivery_agent": ("For Delivery of Goods Please Apply To", "Delivery Agent", "Destination Agent"),
    "forwarding_agent": ("Forwarding Agent", "Forwarding Agent - References"),
    "consolidator": ("Consolidator / NVOCC", "Consolidation Agent"),
    "export_refs_aux": ("Export References", "Point and Country of Origin", "Domestic Routing / Export Instructions"),
    "carrier_notice_aux": ("Particulars Furnished by Shipper", "Carrier's Receipt & Terms"),
    "pre_carriage": ("Pre-Carriage By", "Pre-Carriage"),
    "place_of_receipt": ("Place of Receipt", "Receipt Place"),
    "vessel_voyage": ("Ocean Vessel / Voyage No.", "Vessel / Voyage", "Ocean Vessel"),
    "port_of_loading": ("Port of Loading", "Loading Port"),
    "port_of_discharge": ("Port of Discharge", "Discharge Port"),
    "place_of_delivery": ("Place of Delivery", "Final Destination"),
    "final_destination_aux": ("Final Destination (For Merchant's Reference)", "Onward Inland Routing"),
    "service_mode_aux": ("Type of Movement", "Service Mode", "Movement"),
    "transshipment_aux": ("Transshipment Port", "Via"),
    "cargo_col_marks": ("Marks & Numbers", "Marks & Nos. / Container No."),
    "cargo_col_container": ("Container No. / Seal No.", "Equipment No."),
    "cargo_col_seal": ("Seal No.", "Customs / Carrier Seal"),
    "cargo_col_packages": ("No. of Pkgs", "Quantity & Kind of Packages"),
    "cargo_col_description": ("Description of Packages and Goods", "Kind of Packages; Description of Goods"),
    "cargo_col_weight": ("Gross Weight", "Gross Weight (KGS)"),
    "cargo_col_measurement": ("Measurement", "Measurement (CBM)"),
    "cargo_col_other": ("Remarks", "Particulars"),
    "freight_table_band": ("Freight & Charges",),
    "freight_payable_at": ("Freight Payable At", "Payable At"),
    "freight_terms_cell": ("Freight Terms", "Prepaid / Collect"),
    "place_of_issue": ("Place of Issue", "Issued At"),
    "date_of_issue": ("Date of Issue", "Issued On"),
    "shipped_on_board": ("Shipped on Board Date", "Laden on Board"),
    "num_originals": ("No. of Original B(s)/L", "Number of Originals"),
    "place_and_date_combined": ("Place and Date of Issue", "Issued At / Date"),
    "witness_legal_footer": ("Carrier's Receipt & Witness Clause", "Jurisdiction and Law Clause"),
    "signature_stamp": ("Signed on Behalf of the Carrier", "Signed for the Carrier"),
    "cargo_totals_bar": ("Carrier's Receipt — Total Containers or Packages", "Total Packages / Weight"),
}

_COMMERCIAL_CLAUSES_CTR: tuple[str, ...] = (
    "SAID TO CONTAIN",
    "SHIPPER'S LOAD, STOW AND COUNT",
    "CLEAN ON BOARD",
    "FREIGHT AS ARRANGED",
    "14 DAYS COMBINED FREE DEMURRAGE & DETENTION AT DESTINATION",
    "ALL DESTINATION THC AND LOCAL CHARGES FOR CONSIGNEE'S ACCOUNT",
    "CARRIER NOT RESPONSIBLE FOR WEIGHT, QUALITY OR CONTENTS",
    "CONTAINERS TO BE RETURNED EMPTY & CLEAN TO CARRIER DEPOT",
    "SUBJECT TO CARRIER STANDARD TERMS AND CONDITIONS",
    "PARTICULARS AS FURNISHED AND DECLARED BY SHIPPER",
    "CARGO STOWED UNDER DECK AT CARRIER'S OPTION",
    "PACKED IN SEAWORTHY STANDARD EXPORT PACKAGING",
    "NON-HAZARDOUS GENERAL COMMERCIAL CARGO",
    "WOODEN PACKAGING ISPM-15 HEAT TREATED & STAMPED",
    "SHIPPER'S SEAL INTACT AT TIME OF LOADING",
    "WEIGHT AND MEASUREMENT AS DECLARED BY SHIPPER",
    "IMPORT CUSTOMS CLEARANCE FOR CONSIGNEE'S ACCOUNT",
    "CARGO INSURED BY MERCHANT AGAINST ALL RISKS",
    "CARRIER'S LIABILITY LIMITED AS PER CLAUSE 6 ON REVERSE",
    "SURRENDER OF ONE ORIGINAL BILL OF LADING ACCOMPLISHES ALL OTHERS",
)
_COMMERCIAL_CLAUSES_BB: tuple[str, ...] = (
    "SAID BY SHIPPER TO CONTAIN",
    "SHIPPER'S WEIGHT, MEASURE AND COUNT",
    "CLEAN ON BOARD",
    "FREIGHT AS ARRANGED",
    "ALL DESTINATION PORT & HANDLING CHARGES FOR RECEIVER'S ACCOUNT",
    "CARGO STOWED UNDER DECK SUBJECT TO CARRIER OPTION",
    "CARRIER NOT RESPONSIBLE FOR WEIGHT, QUALITY OR CONTENTS",
    "SUBJECT TO CARRIER STANDARD TERMS AND CONDITIONS",
    "PARTICULARS AS FURNISHED AND DECLARED BY SHIPPER",
    "PACKED IN SEAWORTHY EXPORT PACKAGING",
    "NON-HAZARDOUS GENERAL BREAKBULK CARGO",
    "WOODEN DUNNAGE AND CRATES ISPM-15 CERTIFIED",
    "IMPORT CUSTOMS CLEARANCE FOR CONSIGNEE'S ACCOUNT",
    "CARGO INSURED BY MERCHANT AGAINST ALL RISKS",
    "CARRIER'S LIABILITY LIMITED AS PER TERMS ON REVERSE",
    "WEIGHT AND MEASUREMENT AS DECLARED BY SHIPPER",
)

_FREIGHT_AUX_LABELS: tuple[str, ...] = (
    "OCEAN FREIGHT",
    "RATE AS ARRANGED",
    "BUNKER ADJUSTMENT FACTOR (BAF)",
    "ORIGIN TERMINAL HANDLING",
    "DESTINATION TERMINAL HANDLING",
    "DOCUMENTATION FEE",
    "BILL OF LADING FEE",
    "ISPS SECURITY SURCHARGE",
    "LOW SULPHUR FUEL SURCHARGE",
    "SEAL FEE",
    "PREPAID",
    "COLLECT",
    "CURRENCY: USD",
    "EXCHANGE RATE",
    "DECLARED VALUE: NIL",
    "TOTAL PREPAID",
    "TOTAL COLLECT",
    "REVENUE TONS",
    "BASIS: PER CONTAINER",
    "FREIGHT PAYABLE AS ARRANGED",
)

_RIDER_AUX_LABELS: tuple[str, ...] = (
    "PARTICULARS FURNISHED BY SHIPPER — CONTINUATION SHEET",
    "SHIPPER'S LOAD, STOW, WEIGHT AND COUNT",
    "ALL TERMS AND CONDITIONS OF ORIGINAL B/L APPLY HERETO",
    "CLEAN ON BOARD — ATTACHED CONTAINER SCHEDULE",
)

_ROTATED_MARGIN_POOL: tuple[str, ...] = (
    "FORM BL-2025-REV4 — SUBJECT TO CARRIER TERMS AND CONDITIONS ON REVERSE",
    "CARRIER HEAD OFFICE — MARITIME DOCUMENTATION CONTROL COPY",
    "COMBINED TRANSPORT OR PORT TO PORT SHIPMENT — ELECTRONICALLY ISSUED",
)

# Per-page budgets on CLERK_AUXILIARY_TYPED subkinds: zero fake party/route text, authentic cargo/freight/footer density!
_AUX_PAGE0_BUDGET: dict[str, int] = {
    "aux_route_value": 0,  # Real B/L route cells only hold caption + actual route atoms!
    "aux_party_body": 0,  # Real B/L party boxes never inject fake dept names!
    "aux_party_id_or_contact": 0,  # Real party IDs/contacts come verbatim from R35 target!
    "aux_upper_ref_code": 4,  # SCAC, Page 1/N, ORIGINAL/NON-NEGOTIABLE, Service Contract/FMC
    "aux_cargo_numeric_spec": 3,  # Unique P.O. / Invoice / L/C reference
    "aux_cargo_clause_caps": 5,  # Unique commercial clauses
    "aux_cargo_narrative": 7,  # Unique cargo disclaimers & packing notes
    "aux_cargo_short_mark": 2,  # Short STC / N/M marks
    "aux_freight_label_or_amt": 12,  # Full authentic freight & charges schedule
    "aux_footer_office_or_sig": 5,  # Carrier HQ lines, Authorized Signature, As Agent
    "aux_footer_ref_or_date": 3,  # Form rev, copy designation, page tag
    "aux_rider_body_line": 3,
}


def _esc(val: Any) -> str:
    return html.escape(str(val or "").strip(), quote=True)


def _pick_unique_phrase(
    pool: tuple[str, ...] | list[str],
    target_chars: int,
    doc_used: set[str],
    rng: random.Random,
) -> str:
    """Select the closest complete UNUSED phrase (returns empty string if pool exhausted — zero spam!)."""
    cands = [" ".join(str(c).split()) for c in pool if str(c).strip()]
    unused = [s for s in cands if s not in doc_used]
    if not unused:
        return ""
    best_s = min(
        unused,
        key=lambda s: abs(len(s) - target_chars)
        + (12.0 if len(s) > max(target_chars + 12, int(target_chars * 1.5)) else 0.0)
        + rng.uniform(0.0, 3.0),
    )
    doc_used.add(best_s)
    return best_s


def _fit_legal_sentence(text: str, target_chars: int) -> str:
    """Slice a legal clause cleanly on whole-word boundaries (NEVER mid-word!), min 12 chars."""
    s = " ".join(str(text or "").split())
    if not s:
        return ""
    lim = max(16, round(target_chars * 1.15))
    if len(s) <= lim:
        return s
    cut = s[:lim]
    sp = cut.rfind(" ")
    if sp >= 10:
        return cut[:sp].rstrip(",;:-")
    nxt_sp = s.find(" ", lim)
    return s if nxt_sp == -1 else s[:nxt_sp].rstrip(",;:-")


def _split_text_across_lines(text: str, widths: list[float]) -> list[str]:
    """Split a verbatim multi-line target string across `k` predicted lines proportionally to `widths`."""
    s = " ".join(str(text or "").split())
    k = len(widths)
    if k <= 1:
        return [s]
    words = s.split(" ")
    if len(words) <= 1:
        return [s] + [""] * (k - 1)
    tot_w = sum(max(0.02, w) for w in widths) or 1.0
    tot_chars = len(s)
    out: list[str] = []
    idx = 0
    for li in range(k):
        if li == k - 1:
            out.append(" ".join(words[idx:]))
            break
        if idx >= len(words):
            out.append("")
            continue
        budget = max(4, round(tot_chars * (max(0.02, widths[li]) / tot_w)))
        cur: list[str] = [words[idx]]
        idx += 1
        cur_len = len(cur[0])
        while idx < len(words) and (len(words) - idx) > (k - 1 - li):
            nxt = words[idx]
            if cur_len + 1 + len(nxt) <= budget + 3:
                cur.append(nxt)
                cur_len += 1 + len(nxt)
                idx += 1
            else:
                break
        out.append(" ".join(cur))
    return out


def _doc_title_for_target(target: Mapping[str, Any], rng: random.Random) -> str:
    """Return an authentic, 100% schema-consistent document title matching `documentType`."""
    dt = str(target.get("documentType") or "BILL_OF_LADING")
    if dt == "SEA_WAYBILL":
        return rng.choice(("SEA WAYBILL", "NON-NEGOTIABLE SEA WAYBILL", "OCEAN SEA WAYBILL"))
    if dt == "HOUSE_BILL_OF_LADING":
        return rng.choice(("HOUSE BILL OF LADING", "BILL OF LADING", "COMBINED TRANSPORT BILL OF LADING"))
    if dt == "MULTIMODAL_TRANSPORT_DOCUMENT":
        return rng.choice(("MULTIMODAL TRANSPORT BILL OF LADING", "COMBINED TRANSPORT BILL OF LADING"))
    return rng.choice(("BILL OF LADING", "OCEAN BILL OF LADING", "COMBINED TRANSPORT BILL OF LADING"))


def _next_stream_chunk(stream: str, cursor: list[int], target_chars: int) -> str:
    """Pull the next contiguous whole-word chunk from `stream` so multi-line legal clauses read naturally."""
    n = len(stream)
    if n == 0:
        return ""
    want = max(16, min(140, int(target_chars)))
    pos = cursor[0] % n
    # Skip leading spaces
    while pos < n and stream[pos] == " ":
        pos += 1
    if pos >= n:
        pos = 0
    end = min(n, pos + want)
    if end < n and stream[end] != " ":
        sp = stream.rfind(" ", pos + 10, end)
        if sp != -1:
            end = sp
        else:
            nxt_sp = stream.find(" ", end)
            end = n if nxt_sp == -1 else min(n, nxt_sp)
    chunk = stream[pos:end].strip()
    cursor[0] = (end + 1) % n
    return chunk


def _build_filler_text(
    *,
    ln: ClerkGeneratedLine,
    has_ctrs: bool,
    page_index: int,
    total_pages: int,
    doc_used: set[str],
    aux_counts: dict[str, int],
    doc_upper_refs: tuple[str, ...],
    doc_cargo_refs: tuple[str, ...],
    doc_footer_refs: tuple[str, ...],
    cargo_y_band: tuple[float, float],
    footer_y1: float,
    hq_a: str,
    hq_b: str,
    rng: random.Random,
) -> str:
    """Synthesize clean, unique, non-repetitive text for Clerk-typed AUX entries & margins (Blank Form handles captions & legal blocks!)."""
    sk = ln.subtype
    tc = max(3, ln.chars_est)
    y1_n = ln.box[1]

    if ln.layer == "BLANK_FORM_STATIC":
        # Blank Form layer renders deterministic 1-per-cell captions, headers, legal witness blocks, and legal-terms columns!
        if sk in ("box_caption", "header_banner", "cargo_col_header", "footer_legal_prose", "upper_legal_notice", "legal_terms_page", "freight_table_header"):
            return ""
        if sk == "rotated_margin":
            return _pick_unique_phrase(_ROTATED_MARGIN_POOL, max(tc, 45), doc_used, rng)
        if sk == "bottom_terms_bar":
            return _pick_unique_phrase(
                (
                    f"TERMS AND CONDITIONS CONTINUED ON REVERSE — PAGE {page_index + 1} OF {total_pages}",
                    f"PAGE {page_index + 1} OF {total_pages}",
                ),
                tc,
                doc_used,
                rng,
            )
        return ""

    # CLERK_AUXILIARY_TYPED: enforce strict per-subkind page budget + Flow v6.1 zone bounds + document-wide uniqueness!
    cap = _AUX_PAGE0_BUDGET.get(sk, 1) if page_index == 0 else (2 if sk == "aux_rider_body_line" else 0)
    if aux_counts.get(sk, 0) >= cap:
        return ""

    cy1, cy2 = cargo_y_band
    out = ""
    if sk in ("aux_cargo_clause_caps", "aux_cargo_narrative"):
        if y1_n < cy1 + 0.025 or y1_n > cy2 - 0.010:
            return ""
        pool = _COMMERCIAL_CLAUSES_CTR if has_ctrs else _COMMERCIAL_CLAUSES_BB
        out = _pick_unique_phrase(pool, tc, doc_used, rng)
    elif sk == "aux_cargo_numeric_spec":
        if y1_n < cy1 + 0.025 or y1_n > cy2 - 0.010:
            return ""
        out = _pick_unique_phrase(doc_cargo_refs, tc, doc_used, rng)
    elif sk == "aux_cargo_short_mark":
        if y1_n < cy1 + 0.025 or y1_n > cy2 - 0.010:
            return ""
        cands = ("N/M", "SAID TO CONTAIN", "CLEAN ON BOARD", "AS ADDRESSED", "STOWED UNDER DECK")
        out = _pick_unique_phrase(cands, tc, doc_used, rng)
    elif sk == "aux_freight_label_or_amt":
        if y1_n < max(0.58, footer_y1 - 0.04):
            return ""
        out = _pick_unique_phrase(_FREIGHT_AUX_LABELS, tc, doc_used, rng)
    elif sk == "aux_upper_ref_code":
        if y1_n > min(0.35, cy1 - 0.03):
            return ""
        cands = (*doc_upper_refs, f"PAGE {page_index + 1} OF {total_pages}")
        out = _pick_unique_phrase(cands, tc, doc_used, rng)
    elif sk == "aux_footer_ref_or_date":
        if y1_n < max(0.68, footer_y1 - 0.02):
            return ""
        cands = (*doc_footer_refs, f"PAGE {page_index + 1} OF {total_pages}")
        out = _pick_unique_phrase(cands, tc, doc_used, rng)
    elif sk == "aux_footer_office_or_sig":
        if y1_n < max(0.68, footer_y1 - 0.02):
            return ""
        cands = (
            "AS AGENT FOR THE CARRIER",
            "AUTHORIZED SIGNATURE",
            hq_a,
            hq_b,
            "CARRIER'S RECEIPT",
        )
        out = _pick_unique_phrase(cands, tc, doc_used, rng)
    elif sk == "aux_rider_body_line":
        if y1_n < 0.14:
            return ""
        out = _pick_unique_phrase(_RIDER_AUX_LABELS, tc, doc_used, rng)

    if out:
        aux_counts[sk] = aux_counts.get(sk, 0) + 1
    return out


def render_clerk_free_canvas_html(
    *,
    plan: PlannedGuillotineDocument,
    clerk_pages: list[ClerkGeneratedPage],
    target: Mapping[str, Any],
    seed: int = 42,
    blank_only: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Render a Flow v6.1 Blank Form + ClerkGPT Line-Level Plan as an absolute-positioned HTML document."""
    rng = random.Random(seed)
    pal = rng.choice(_CLERK_PALETTES)
    tf_name, tf_css, tf_wt = rng.choices(_CLERK_TYPED_FONTS, weights=(0.28, 0.32, 0.26, 0.14), k=1)[0]
    border_c = pal["border"]
    cap_c = pal["cap"]
    accent_c = pal["accent"]
    form_font = pal["form_font"]

    has_ctrs = bool(target.get("containerInformation"))
    doc_t_raw = str(target.get("documentType") or "BILL_OF_LADING")
    doc_title = _doc_title_for_target(target, rng)
    neg_raw = str(target.get("negotiability") or "non_negotiable")
    num_orig_raw = target.get("numberOfOriginals")

    hq_pool = _CARRIER_HQ_LINES if has_ctrs else tuple(
        pair for pair in _CARRIER_HQ_LINES if "CONTAINER" not in f"{pair[0]} {pair[1]}".upper()
    )
    hq_a, hq_b = rng.choice(hq_pool or _CARRIER_HQ_LINES)

    legal_clauses = sample_modular_legal_clauses(
        rng,
        count=140,
        is_waybill=(doc_t_raw == "SEA_WAYBILL"),
        is_negotiable=(neg_raw == "negotiable"),
        has_containers=has_ctrs,
    )
    wit = compose_witness_clause(
        rng,
        doc_type=doc_t_raw,
        neg=neg_raw,
        num_orig=num_orig_raw if isinstance(num_orig_raw, int) else None,
        has_containers=has_ctrs,
    )
    disc = compose_particulars_disclaimer(rng, has_containers=has_ctrs)
    legal_lines: list[str] = [wit, disc]
    for cl in legal_clauses:
        body = str(cl.get("body") or "").strip()
        if body:
            legal_lines.append(body)
    legal_stream = " ".join(" ".join(x.split()) for x in legal_lines if x.strip())
    legal_cursor = [0]
    doc_used: set[str] = set()

    # Pre-generate once-per-document unique numeric references so P.O./FMC/FORM never repeat with different numbers!
    doc_upper_refs: tuple[str, ...] = (
        f"SCAC: {str((target.get('transport') or {}).get('carrierCode') or 'MARL').upper()}",
        "NON-NEGOTIABLE" if (neg_raw == "non_negotiable" or doc_t_raw == "SEA_WAYBILL" or num_orig_raw == 0) else "ORIGINAL",
        f"S/C NO. SC{rng.randint(240000, 269999)}",
        f"FMC NO. 0{rng.randint(12000, 39999)}",
    )
    doc_cargo_refs: tuple[str, ...] = (
        f"P.O. NO. {rng.randint(100000, 999999)}",
        f"INVOICE NO. INV-{rng.randint(2024, 2026)}-{rng.randint(1000, 9999)}",
        f"L/C REF: LC-{rng.randint(10000, 99999)}",
        f"EXPORT LIC. EXP-{rng.randint(1000, 9999)}",
    )
    doc_footer_refs: tuple[str, ...] = (
        "NON-NEGOTIABLE COPY" if (neg_raw == "non_negotiable" or doc_t_raw == "SEA_WAYBILL" or num_orig_raw == 0) else "ORIGINAL B/L",
        f"FORM BL-{rng.randint(100, 999)}",
        "TERMS CONTINUED ON REVERSE",
    )

    page_w_mm = 210.0
    first_aspect = plan.pages[0].global_frame.aspect_ratio()
    page_h_mm = round(page_w_mm / max(0.62, min(0.82, first_aspect)), 1)
    page_w_pt = page_w_mm * (72.0 / 25.4)
    page_h_pt = page_h_mm * (72.0 / 25.4)
    multi_atom_sep = rng.choice((" / ", "  "))

    def _emit_wrapped_legal_block(
        divs_out: list[str],
        *,
        bx: tuple[float, float, float, float],
        top_offset: float,
        font_pt: float,
        max_lines: int,
    ) -> None:
        """Render clean, contiguous, non-overlapping printed legal receipt/witness lines inside a Blank Form cell."""
        x1, y1, x2, y2 = bx
        cell_w = x2 - x1 - 0.010
        cell_h = (y2 - y1) - top_offset - 0.004
        if cell_w < 0.10 or cell_h < 0.012:
            return
        line_h_n = (font_pt * 1.18) / page_h_pt
        n_fit = min(max_lines, max(1, int(cell_h / max(0.006, line_h_n))))
        chars_per_ln = max(24, int((cell_w * page_w_pt) / max(2.1, font_pt * 0.48)))
        for li_l in range(n_fit):
            chunk = _next_stream_chunk(legal_stream, legal_cursor, chars_per_ln)
            if not chunk:
                break
            yl = y1 + top_offset + li_l * line_h_n
            if yl + line_h_n > y2 - 0.002:
                break
            divs_out.append(
                f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-legal="1" '
                f'style="left:{(x1+0.005)*100:.3f}%;top:{yl*100:.3f}%;'
                f'width:{cell_w*100:.3f}%;height:{line_h_n*100:.3f}%;'
                f'font-family:{form_font};font-size:{font_pt:.2f}pt;font-weight:400;color:{cap_c};'
                f'text-align:left;overflow:hidden;">{_esc(chunk)}</div>'
            )

    def _render_background_walls_and_captions(g_pg: GuillotinePageRecord) -> str:
        """Draw Flow v6.1 cell walls, authentic 1-per-cell printed captions, legal witness blocks, and freight headers."""
        gf = g_pg.global_frame
        outer_bw = max(0.65, OUTER_BORDER_MIN + gf.outer_border_w_norm * (OUTER_BORDER_MAX - OUTER_BORDER_MIN))
        resolved = resolve_flat_tree_boxes(gf, g_pg.nodes)
        fstyle = plan.style.form_style
        divs: list[str] = []
        if fstyle != "open_text":
            divs.append(
                f'<div class="cf-wall" style="left:{gf.frame_x1*100:.3f}%;top:{gf.frame_y1*100:.3f}%;'
                f'width:{(gf.frame_x2-gf.frame_x1)*100:.3f}%;height:{(gf.frame_y2-gf.frame_y1)*100:.3f}%;'
                f'border:{outer_bw:.2f}px solid {border_c};"></div>'
            )

        cap_pt = round(rng.uniform(5.5, 6.3), 2)
        title_pt = round(rng.uniform(11.0, 13.8), 2)
        cap_dx_base = rng.uniform(0.004, 0.009)  # Natural doc-level caption margin variation!
        emitted_roles: set[str] = set()
        legal_cols_rendered = 0

        for ni, nd in enumerate(g_pg.nodes):
            if nd.node_kind != "leaf":
                continue
            bx = resolved[ni]
            x1, y1, x2, y2 = bx
            w_p = max(0.0, x2 - x1) * 100.0
            h_p = max(0.0, y2 - y1) * 100.0

            if nd.leaf_role not in ("bottom_terms_bar", "cont_footer_bar", "cont_legal_col"):
                if fstyle == "open_text":
                    b_css = f"border-top:0.55px solid {border_c};"
                elif fstyle == "semi_ruled" and nd.zone_type == "cargo":
                    b_css = f"border-top:0.7px solid {border_c};border-bottom:0.55px solid {border_c};"
                else:
                    b_css = f"box-shadow:inset 0 0 0 0.5px {border_c};"
                divs.append(
                    f'<div class="cf-wall" style="left:{x1*100:.3f}%;top:{y1*100:.3f}%;'
                    f'width:{w_p:.3f}%;height:{h_p:.3f}%;{b_css}"></div>'
                )

            lr = nd.leaf_role
            if (x2 - x1) < 0.04 or (y2 - y1) < 0.014:
                continue

            # Clean 2- or 3-column fine-print Terms & Conditions on legal_terms continuation pages!
            if lr == "cont_legal_col" and g_pg.page_index > 0:
                legal_cols_rendered += 1
                _emit_wrapped_legal_block(divs, bx=bx, top_offset=0.008, font_pt=5.1, max_lines=95)
                continue

            if lr in emitted_roles:
                continue

            if lr == "header_banner" and g_pg.page_index == 0:
                emitted_roles.add(lr)
                banner_w = x2 - x1
                title_w = (banner_w * 0.47) if banner_w >= 0.50 else max(0.05, banner_w - 0.012)
                t_align = rng.choices(("left", "center"), weights=(0.68, 0.32), k=1)[0]
                divs.append(
                    f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-caption="1" '
                    f'style="left:{(x1+0.006)*100:.3f}%;top:{(y1+0.004)*100:.3f}%;'
                    f'width:{title_w*100:.3f}%;height:2.0%;'
                    f'font-family:{form_font};font-size:{title_pt}pt;font-weight:700;color:{accent_c};'
                    f'text-align:{t_align};overflow:hidden;">{_esc(doc_title)}</div>'
                )
            elif lr == "cont_header_banner" and g_pg.page_index > 0:
                emitted_roles.add(lr)
                cont_hdr = f"{doc_title} — ATTACHMENT / CONTINUATION (PAGE {g_pg.page_index + 1} OF {len(plan.pages)})"
                divs.append(
                    f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-caption="1" '
                    f'style="left:{(x1+0.006)*100:.3f}%;top:{(y1+0.004)*100:.3f}%;'
                    f'width:{max(0.10, x2-x1-0.012)*100:.3f}%;height:1.6%;'
                    f'font-family:{form_font};font-size:8.5pt;font-weight:700;color:{accent_c};'
                    f'text-align:left;overflow:hidden;">{_esc(cont_hdr)}</div>'
                )
            elif lr in _CAPTION_BY_GROUP_TAG:
                emitted_roles.add(lr)
                cap_opts = _CAPTION_BY_GROUP_TAG[lr]
                if not has_ctrs and lr == "cargo_col_marks":
                    cap_txt = "Marks & Numbers"
                elif not has_ctrs and lr == "cargo_totals_bar":
                    cap_txt = "Carrier's Receipt — Total Packages"
                else:
                    cap_txt = rng.choice(cap_opts)
                is_col_hdr = lr.startswith("cargo_col_")
                c_wt = "700" if is_col_hdr else "600"
                c_txt = cap_txt.upper() if is_col_hdr else cap_txt
                dx_c = min(cap_dx_base, (x2 - x1) * 0.08)
                divs.append(
                    f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-caption="1" '
                    f'style="left:{(x1+dx_c)*100:.3f}%;top:{(y1+0.0018)*100:.3f}%;'
                    f'width:{max(0.03, x2-x1-dx_c-0.004)*100:.3f}%;height:0.88%;'
                    f'font-family:{form_font};font-size:{cap_pt}pt;font-weight:{c_wt};color:{cap_c};'
                    f'text-align:left;overflow:hidden;">{_esc(c_txt)}</div>'
                )
                # Populate authentic Blank Form printed legal blocks inside witness_legal_footer & carrier_notice_aux!
                if lr == "witness_legal_footer" and g_pg.page_index == 0:
                    _emit_wrapped_legal_block(divs, bx=bx, top_offset=0.0125, font_pt=5.15, max_lines=16)
                elif lr == "carrier_notice_aux" and g_pg.page_index == 0 and (y2 - y1) >= 0.045:
                    _emit_wrapped_legal_block(divs, bx=bx, top_offset=0.0125, font_pt=5.0, max_lines=10)
                elif lr == "freight_table_band" and g_pg.page_index == 0 and (x2 - x1) >= 0.30:
                    # Crisp Freight & Charges multi-column printed header + realistic schedule rows!
                    ft_cols = (
                        ("FREIGHT & CHARGES", 0.0, 0.42),
                        ("RATE", 0.42, 0.14),
                        ("BASIS", 0.56, 0.14),
                        ("PREPAID", 0.70, 0.15),
                        ("COLLECT", 0.85, 0.15),
                    )
                    ft_w = x2 - x1 - 0.008
                    for lbl, f0, fw_f in ft_cols[1:]:
                        divs.append(
                            f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-caption="1" '
                            f'style="left:{(x1+0.004+ft_w*f0)*100:.3f}%;top:{(y1+0.0018)*100:.3f}%;'
                            f'width:{(ft_w*fw_f-0.004)*100:.3f}%;height:0.88%;'
                            f'font-family:{form_font};font-size:{cap_pt}pt;font-weight:700;color:{cap_c};'
                            f'text-align:left;overflow:hidden;">{lbl}</div>'
                        )
                    # Add 2 authentic freight schedule rows if box height allows
                    if (y2 - y1) >= 0.042:
                        arr_u = str((target.get("freight") or {}).get("paymentArrangement") or "PREPAID").upper()
                        col_f0 = 0.70 if "PREPAID" in arr_u else 0.85
                        for r_i, (chg_lbl, rate_lbl) in enumerate((("OCEAN FREIGHT", "AS ARRANGED"), ("TERMINAL HANDLING", "AS ARRANGED"))):
                            ry_f = y1 + 0.015 + r_i * 0.0125
                            if ry_f + 0.010 > y2 - 0.003:
                                break
                            divs.append(
                                f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" '
                                f'style="left:{(x1+0.006)*100:.3f}%;top:{ry_f*100:.3f}%;width:{(ft_w*0.40)*100:.3f}%;height:0.95%;'
                                f'font-family:{tf_css};font-size:6.8pt;font-weight:{tf_wt};color:#222;overflow:hidden;">{chg_lbl}</div>'
                            )
                            divs.append(
                                f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" '
                                f'style="left:{(x1+0.004+ft_w*col_f0)*100:.3f}%;top:{ry_f*100:.3f}%;width:{(ft_w*0.14)*100:.3f}%;height:0.95%;'
                                f'font-family:{tf_css};font-size:6.8pt;font-weight:{tf_wt};color:#222;overflow:hidden;">{rate_lbl}</div>'
                            )
                elif lr == "signature_stamp" and g_pg.page_index == 0 and (y2 - y1) >= 0.045:
                    # Carrier office / execution signature furniture inside signature box (targets still take priority!)
                    divs.append(
                        f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" '
                        f'style="left:{(x1+0.006)*100:.3f}%;top:{(y2-0.019)*100:.3f}%;width:{max(0.08, x2-x1-0.012)*100:.3f}%;height:0.95%;'
                        f'font-family:{form_font};font-size:5.8pt;font-weight:600;color:{cap_c};overflow:hidden;">{_esc(hq_a)}</div>'
                    )
                    divs.append(
                        f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" '
                        f'style="left:{(x1+0.006)*100:.3f}%;top:{(y2-0.010)*100:.3f}%;width:{max(0.08, x2-x1-0.012)*100:.3f}%;height:0.90%;'
                        f'font-family:{form_font};font-size:5.4pt;font-weight:400;color:{cap_c};overflow:hidden;">AS AGENT FOR THE CARRIER — AUTHORIZED SIGNATURE</div>'
                    )

        # Fallback: if a legal_terms continuation page had no explicit cont_legal_col leaves, draw crisp 2-col Terms!
        if g_pg.page_index > 0 and g_pg.page_archetype == "legal_terms" and legal_cols_rendered == 0:
            mid_x = 0.5 * (gf.frame_x1 + gf.frame_x2)
            top_l = gf.frame_y1 + 0.055
            bot_l = gf.frame_y2 - 0.025
            _emit_wrapped_legal_block(divs, bx=(gf.frame_x1 + 0.008, top_l, mid_x - 0.008, bot_l), top_offset=0.004, font_pt=5.1, max_lines=95)
            _emit_wrapped_legal_block(divs, bx=(mid_x + 0.008, top_l, gf.frame_x2 - 0.008, bot_l), top_offset=0.004, font_pt=5.1, max_lines=95)

        return "".join(divs)

    def _render_foreground_lines(g_pg: GuillotinePageRecord, c_pg: ClerkGeneratedPage) -> str:
        inv_by_idx: dict[int, InventorySlot] = {s.slot_idx: s for s in c_pg.inventory}
        resolved_pg = resolve_flat_tree_boxes(g_pg.global_frame, g_pg.nodes)
        leaf_roles_present = {nd.leaf_role for nd in g_pg.nodes if nd.node_kind == "leaf"}
        cargo_ys = [
            (resolved_pg[ni][1], resolved_pg[ni][3])
            for ni, nd in enumerate(g_pg.nodes)
            if nd.node_kind == "leaf" and nd.zone_type == "cargo"
        ]
        cargo_y_band = (min(y[0] for y in cargo_ys), max(y[1] for y in cargo_ys)) if cargo_ys else (0.42, 0.78)
        footer_ys = [
            resolved_pg[ni][1]
            for ni, nd in enumerate(g_pg.nodes)
            if nd.node_kind == "leaf" and nd.zone_type in ("mid_freight", "footer")
        ]
        footer_y1 = min(footer_ys) if footer_ys else max(0.70, cargo_y_band[1])

        # Precompute word-boundary splits for any inventory slot emitted across k >= 2 lines!
        slot_line_indices: dict[int, list[int]] = {}
        for li, ln in enumerate(c_pg.lines):
            if ln.layer == "GROUNDED_TARGET_ATOM" and len(ln.slot_indices) == 1:
                slot_line_indices.setdefault(ln.slot_indices[0], []).append(li)
        split_text_for_line: dict[int, str] = {}
        for si, l_idxs in slot_line_indices.items():
            if len(l_idxs) >= 2 and si in inv_by_idx:
                widths = [c_pg.lines[i].box[2] - c_pg.lines[i].box[0] for i in l_idxs]
                chunks = _split_text_across_lines(inv_by_idx[si].display_text, widths)
                for i_ln, chunk_txt in zip(l_idxs, chunks, strict=True):
                    split_text_for_line[i_ln] = chunk_txt

        aux_counts: dict[str, int] = {}
        line_divs: list[str] = []

        # Emit ONE crisp column-header row directly above tabular container blocks ONLY when Flow v6.1
        # did NOT already print explicit equipment table column headers at that position!
        has_native_ctr_cols = "cargo_col_container" in leaf_roles_present
        if not blank_only:
            _ctr_col_hdrs = {
                "ctr_id": "CONTAINER NO.",
                "ctr_size_type": "TYPE",
                "ctr_seal": "SEAL NO.",
                "ctr_alloc": "PACKAGES / WEIGHT",
                "ctr_vgm": "VGM",
                "ctr_temp": "TEMP",
            }
            ctr_col_tracks: dict[str, tuple[float, float]] = {}
            min_ctr_y1 = 1.0
            for ln in c_pg.lines:
                if ln.layer == "GROUNDED_TARGET_ATOM" and len(ln.slot_indices) == 1:
                    s_obj = inv_by_idx.get(ln.slot_indices[0])
                    if s_obj is not None and s_obj.atom_type in _ctr_col_hdrs:
                        min_ctr_y1 = min(min_ctr_y1, ln.box[1])
                        if s_obj.atom_type not in ctr_col_tracks:
                            ctr_col_tracks[s_obj.atom_type] = (ln.box[0], max(0.06, ln.box[2] - ln.box[0]))
            need_sub_hdr = (not has_native_ctr_cols) or (g_pg.page_index == 0 and min_ctr_y1 > cargo_y_band[0] + 0.08)
            if need_sub_hdr and len(ctr_col_tracks) >= 2 and min_ctr_y1 >= 0.045:
                hdr_y = max(0.02, min_ctr_y1 - 0.0145)
                for at_k, (cx1, cw_c) in ctr_col_tracks.items():
                    line_divs.append(
                        f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-caption="1" '
                        f'style="left:{cx1*100:.3f}%;top:{hdr_y*100:.3f}%;'
                        f'width:{max(0.06, cw_c)*100:.3f}%;height:1.0%;'
                        f'font-family:{form_font};font-size:6.1pt;font-weight:700;color:{cap_c};'
                        f'border-bottom:0.5px solid {border_c};text-align:left;overflow:hidden;">'
                        f"{_esc(_ctr_col_hdrs[at_k])}</div>"
                    )

        for li, ln in enumerate(c_pg.lines):
            if blank_only and ln.layer != "BLANK_FORM_STATIC":
                continue
            x1, y1, x2, y2 = ln.box
            w_n = max(0.01, x2 - x1)
            h_n = max(0.003, y2 - y1)

            if ln.layer == "GROUNDED_TARGET_ATOM":
                if li in split_text_for_line:
                    txt = split_text_for_line[li]
                else:
                    parts = []
                    is_ctr_combo = False
                    for si in ln.slot_indices:
                        if si in inv_by_idx and inv_by_idx[si].display_text:
                            parts.append(inv_by_idx[si].display_text)
                            if inv_by_idx[si].atom_type.startswith("ctr_"):
                                is_ctr_combo = True
                    txt = (" / " if is_ctr_combo else multi_atom_sep).join(parts)
            else:
                txt = _build_filler_text(
                    ln=ln,
                    has_ctrs=has_ctrs,
                    page_index=c_pg.page_index,
                    total_pages=len(plan.pages),
                    doc_used=doc_used,
                    aux_counts=aux_counts,
                    doc_upper_refs=doc_upper_refs,
                    doc_cargo_refs=doc_cargo_refs,
                    doc_footer_refs=doc_footer_refs,
                    cargo_y_band=cargo_y_band,
                    footer_y1=footer_y1,
                    hq_a=hq_a,
                    hq_b=hq_b,
                    rng=rng,
                )

            if not txt.strip():
                continue

            if ln.is_rotated and ln.layer != "GROUNDED_TARGET_ATOM":
                f_pt = round(max(4.6, min(7.0, w_n * page_w_pt * 0.84)), 2)
                line_divs.append(
                    f'<div class="cf-line cf-rot" data-clk-fit="1" data-rotated="1" '
                    f'style="left:{x1*100:.3f}%;top:{y2*100:.3f}%;font-family:{form_font};font-size:{f_pt}pt;color:{cap_c};">'
                    f"{_esc(txt)}</div>"
                )
                continue

            raw_pt = h_n * page_h_pt * 0.84
            fr = ln.font_role
            if ln.layer == "GROUNDED_TARGET_ATOM":
                max_pt = 12.5 if fr == "logo_lg" else 9.6
                f_pt = round(max(6.8, min(max_pt, raw_pt)), 2)
            elif ln.subtype in ("footer_legal_prose", "upper_legal_notice", "legal_terms_page"):
                f_pt = round(max(4.6, min(6.0, raw_pt)), 2)
            elif ln.subtype in ("box_caption", "cargo_col_header"):
                f_pt = round(max(5.4, min(6.8, raw_pt)), 2)
            else:
                f_pt = round(max(5.4, min(9.2, raw_pt)), 2)

            if ln.layer != "GROUNDED_TARGET_ATOM" and not ln.is_rotated:
                box_char_cap = max(6, int((w_n * page_w_pt) / max(2.0, f_pt * 0.44)))
                if len(txt) > int(box_char_cap * 1.40):
                    txt = _fit_legal_sentence(txt, box_char_cap)

            if fr == "logo_lg":
                ff, fw, col = form_font, "700", accent_c
            elif fr == "legal_micro" or ln.subtype in ("footer_legal_prose", "upper_legal_notice", "legal_terms_page"):
                ff, fw, col = form_font, "400", cap_c
            elif fr == "cap_small" or ln.subtype in ("box_caption", "cargo_col_header"):
                ff, fw, col = form_font, "700" if ln.subtype == "cargo_col_header" else "600", cap_c
            elif fr == "mono_bold":
                ff, fw, col = "'DejaVu Sans Mono', 'Courier New', monospace", "600", "#111"
            elif fr == "typed_bold":
                ff, fw, col = tf_css, "700", "#111"
            else:
                ff, fw, col = tf_css, tf_wt, "#111"

            align_css = f"text-align:{ln.align};"
            ovf_css = "overflow:visible;" if ln.layer == "GROUNDED_TARGET_ATOM" else "overflow:hidden;"
            is_legal = ln.subtype in ("footer_legal_prose", "upper_legal_notice", "legal_terms_page")
            extra_attr = ' data-legal="1"' if is_legal else (' data-caption="1"' if ln.subtype in ("box_caption", "cargo_col_header") else "")
            line_divs.append(
                f'<div class="cf-line" data-clk-fit="1" data-layer="{ln.layer}"{extra_attr} '
                f'style="left:{x1*100:.3f}%;top:{y1*100:.3f}%;width:{w_n*100:.3f}%;height:{h_n*100:.3f}%;'
                f'font-family:{ff};font-size:{f_pt}pt;font-weight:{fw};color:{col};{align_css}{ovf_css}">'
                f"{_esc(txt)}</div>"
            )
        return "".join(line_divs)

    pages_html: list[str] = []
    for g_pg, c_pg in zip(plan.pages, clerk_pages, strict=True):
        bg = _render_background_walls_and_captions(g_pg)
        fg = _render_foreground_lines(g_pg, c_pg)
        pages_html.append(f"<section class='cf-page' data-page='{g_pg.page_index}'>{bg}{fg}</section>")

    doc_html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'/><style>"
        f"@page {{ size: {page_w_mm:.1f}mm {page_h_mm:.1f}mm; margin: 0; }}"
        "* { box-sizing: border-box; }"
        "html,body { margin:0; padding:0; background:#fff; color:#111; }"
        f"body {{ font-family: {form_font}; }}"
        f".cf-page {{ position:relative; width:{page_w_mm:.1f}mm; height:{page_h_mm:.1f}mm; page-break-after:always; overflow:hidden; }}"
        ".cf-page:last-child { page-break-after:auto; }"
        ".cf-wall { position:absolute; pointer-events:none; }"
        ".cf-line { position:absolute; line-height:1.06; white-space:nowrap; overflow:visible; }"
        ".cf-rot { transform:rotate(-90deg); transform-origin:left top; white-space:nowrap; }"
        "</style></head><body><!-- FLOW_V61_CLERK_GPT_FREE_CANVAS -->"
        f"{''.join(pages_html)}</body></html>"
    )
    meta = {
        "renderer": "clerk_gpt_free_canvas",
        "palette": pal["name"],
        "typed_font": tf_name,
        "total_pages": len(plan.pages),
        "p0_clerk_lines": len(clerk_pages[0].lines) if clerk_pages else 0,
        "p0_req_placed": clerk_pages[0].required_slots_placed if clerk_pages else 0,
        "p0_req_total": clerk_pages[0].required_slots_total if clerk_pages else 0,
    }
    return doc_html, meta
