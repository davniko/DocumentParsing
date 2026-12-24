"""Stage-2b Flow-guided continuation page (`p2..p5`) HTML renderer.

Replaces hardcoded `3%/7%/94%` continuation wrappers, synthetic `SUMMARY ITEM / DECLARED
PARTICULAR` rider tables, and sparse 10-clause legal pages with a Stage-2b Flow-faithful
renderer honoring:
  - `ContinuationPageBlueprint` normalized ink edges, `median_font_h`, `n_regions`,
    `is_two_column`, repeat-header hints, legal columns and signature placement.
    Body content and row layout come from the supplied continuation context.
  - Authentic dense 2-column / 3-column duplex Terms & Conditions reverse sheets
    (`15k-27k` chars, `220-320` OCR regions at `4.1-4.9pt`) matching real carrier T&C pages.
  - Authentic multi-page container manifests (including `ALL-containers-on-rider` mode and
    2-box split container IDs), freight tariff schedules, party/cargo continuation sheets,
    and varied `"Sheet N of M"` / `"Page N / M"` headers without synthetic crutch banners.
"""

from __future__ import annotations

import html as html_lib
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from document_ocr.synthesis.direct_layout.continuation_bounds import (
    BOTTOM_CLEARANCE,
    CONTINUATION_MARKER,
    SIDE_AND_TOP_CLEARANCE,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    ContinuationPageBlueprint,
)
from document_ocr.synthesis.direct_layout.open_vocab_entities import (
    PROCEDURAL_FREIGHT_CHARGE_ITEMS,
    sample_modular_legal_clauses,
)
from document_ocr.synthesis.direct_layout.seal_ownership import neutral_seal_text

# Synthetic donor-free maritime T&C sub-paragraphs combined dynamically to produce authentic
# 16k-27k character dense reverse-side Terms & Conditions pages (zero repeated boilerplate!).
_DENSE_TC_ARTICLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "DEFINITIONS AND INTERPRETATION",
        (
            'In this Contract of Carriage, "Carrier" means the party on whose behalf this transport document has been signed and issued. "Merchant" includes the Shipper, Holder, Consignee, Receiver of the Goods, any Person owning or entitled to the possession of the Goods or of this document, and anyone acting on behalf of any such Person.',
            '"Goods" means the whole or any part of the cargo received from the Shipper and includes any Container, trailer, transportable tank, flat or pallet not supplied by or on behalf of the Carrier. "Vessel" includes the vessel named on the face hereof and any substitute, feeder, barge, or lighter craft employed in performance of the Carriage.',
            '"Carriage" means the whole or any part of the operations and services undertaken by the Carrier in respect of the Goods covered by this document, including loading, stowage, lashing, sea transit, transshipment, discharge, storage, and inland haulage where Combined Transport is contracted.',
            '"Charges" includes freight, deadfreight, demurrage, detention, general average contributions, salvage, customs fines, inspection costs, terminal handling charges, and all sums payable to the Carrier under the applicable Tariff.',
        ),
    ),
    (
        "CARRIER'S TARIFF AND INCORPORATION",
        (
            "The terms and conditions of the Carrier's applicable Tariff in force on the date of shipment are incorporated herein by reference. Particular attention is drawn to the provisions therein relating to free storage time, container and vehicle demurrage, equipment detention, and destination port surcharges.",
            "Copies of the relevant provisions of the applicable Tariff may be obtained from the Carrier or its authorized agents upon request, or inspected electronically at the Carrier's published tariff portal. In the event of any inconsistency between this transport document and the applicable Tariff, the express terms of this document shall prevail.",
            "Where local port regulations, customs authorities, or terminal operators impose mandatory surcharges, scanning levies, security fees, or congestion assessments after booking, such charges shall be deemed incorporated into the Tariff and recoverable from the Merchant without prior written amendment.",
        ),
    ),
    (
        "WARRANTY OF AUTHORITY AND JOINT LIABILITY",
        (
            "The Merchant warrants that in agreeing to the terms and conditions hereof it is, or has the authority of, the Person owning or entitled to the possession of the Goods and this transport document. Every Person falling within the definition of Merchant shall be jointly and severally liable to the Carrier for the due fulfillment of all obligations assumed hereunder.",
            "No agent, employee, servant, or independent sub-contractor of the Carrier shall have power to waive, modify, or vary any term of this Contract of Carriage unless such waiver or modification is executed in writing and specifically authorized by an officer of the Carrier.",
        ),
    ),
    (
        "SUB-CONTRACTING, HIMALAYA CLAUSE AND INDEMNITY",
        (
            "The Carrier shall be entitled to sub-contract on any terms whatsoever the whole or any part of the Carriage, loading, unloading, storing, warehousing, handling, and any and all duties undertaken by the Carrier in relation to the Goods.",
            "The Merchant undertakes that no claim or allegation shall be made against any Person whomsoever by whom the Carriage is performed or undertaken (including all sub-contractors, terminal operators, stevedores, depot operators, inland hauliers, and agents of the Carrier) other than the Carrier, which imposes or attempts to impose upon any such Person any liability whatsoever in connection with the Goods or the Carriage.",
            "Without prejudice to the foregoing, every such sub-contractor, servant, and agent shall have the benefit of every exemption, limitation, condition, defense, and liberty herein contained as if such provisions were expressly made for its benefit; and in entering into this contract, the Carrier does so not only on its own behalf but also as agent and trustee for such Persons.",
            "The Merchant shall indemnify the Carrier against any claim, cost, fine, or expense (including reasonable legal fees) arising out of any breach of the undertaking in this clause or any claim brought by a third party in excess of the limits set forth herein.",
        ),
    ),
    (
        "CARRIER'S RESPONSIBILITY - PORT-TO-PORT SHIPMENT",
        (
            "Where the Carriage is Port-to-Port, the liability of the Carrier for loss of or damage to the Goods occurring between the time of loading onto the Vessel at the Port of Loading and the time of discharge from the Vessel at the Port of Discharge shall be determined in accordance with any national law making the Hague-Visby Rules compulsorily applicable, or where no such law applies, in accordance with the Hague Rules contained in the International Convention of 25 August 1924.",
            "The Carrier shall be under no liability whatsoever for loss of or damage to the Goods howsoever occurring prior to loading onto the Vessel at the Port of Loading or subsequent to discharge from the Vessel at the Port of Discharge, notwithstanding that the Goods may be in the custody of the Carrier, its agents, or terminal operators as bailees or warehousemen.",
            "Where the law of the Port of Loading or Port of Discharge requires the Carrier to hand over the Goods to a port authority, customs warehouse, or licensed terminal operator, such handover shall constitute due and complete delivery under this Contract of Carriage.",
        ),
    ),
    (
        "CARRIER'S RESPONSIBILITY - MULTIMODAL / COMBINED TRANSPORT",
        (
            "Where the Carriage is Combined Transport from a Place of Receipt or to a Place of Delivery named on the face hereof, the Carrier undertakes to perform or in its own name to procure performance of the entire Carriage and accepts liability as set out below.",
            "If the stage of Carriage during which loss or damage occurred is NOT known, the Carrier shall be relieved of liability where such loss or damage was caused by an act or omission of the Merchant, insufficiency or defective condition of packing or marks, inherent vice of the Goods, nuclear incident, strike or lockout, or any cause or event which the Carrier could not avoid and the consequences whereof it could not prevent by the exercise of reasonable diligence.",
            "If the stage of Carriage during which loss or damage occurred IS known, the liability of the Carrier shall be determined by the provisions contained in any international convention or mandatory national law which cannot be departed from by private contract to the detriment of the Merchant (including CMR for European road carriage, CIM for rail carriage, or applicable inland water statutes), or in the absence thereof, by the Hague-Visby Rules.",
        ),
    ),
    (
        "COMPENSATION AND PACKAGE / WEIGHT LIMITATION",
        (
            "Subject always to the Carrier's right to limit liability under any applicable convention or national statute, compensation shall be calculated by reference to the commercial invoice value of the Goods plus freight and insurance if paid, and in no event shall the Carrier be liable for any loss of profit, market deterioration, or consequential damages.",
            "Where the Hague-Visby Rules apply, neither the Carrier nor the Vessel shall in any event become liable for any loss or damage to or in connection with the Goods in an amount exceeding 666.67 Units of Account (Special Drawing Rights) per package or unit, or 2 Units of Account per kilogram of gross weight of the Goods lost or damaged, whichever is the higher.",
            "Where the United States Carriage of Goods by Sea Act (COGSA) applies compulsorily, the liability of the Carrier shall not exceed USD 500 per package or, for Goods not shipped in packages, per customary freight unit, unless the nature and higher value of the Goods have been declared in writing by the Shipper before shipment, inserted on the face hereof, and ad valorem freight paid.",
            "Where Goods are consolidated in a Container, pallet, or similar article of transport, the number of packages or shipping units enumerated on the face hereof as packed in such article of transport shall be deemed the number of packages for limitation purposes; otherwise the Container or article of transport itself shall constitute one single package.",
        ),
    ),
    (
        "MERCHANT-PACKED CONTAINERS AND SHIPPER'S LOAD & COUNT",
        (
            "If a Container has not been stuffed, packed, or sealed by or on behalf of the Carrier, this transport document shall be a receipt only for the number of sealed Containers received, and the Carrier shall not be liable for loss of or damage to the contents caused by the manner in which the Container was stuffed, stowed, lashed, or secured.",
            "The Merchant warrants that every Merchant-packed Container is structurally sound, wind- and water-tight, clean, odor-free, and suitable for carriage of the intended cargo, and that all cargo weights are evenly distributed within permissible road, rail, and vessel axle and stacking limits.",
            "The Carrier shall be under no liability for shortage, discrepancy, damage, or moisture condensation inside any Container delivered with its original Shipper seal or a verified Customs replacement seal intact.",
        ),
    ),
    (
        "VERIFIED GROSS MASS (SOLAS VGM) AND WEIGHT MISDECLARATION",
        (
            "Pursuant to the International Convention for the Safety of Life at Sea (SOLAS) Chapter VI, Regulation 2, the Shipper warrants that it shall obtain and communicate to the Carrier the accurate Verified Gross Mass (VGM) of every packed Container prior to the Carrier's published VGM cut-off time.",
            "The Carrier shall be entitled to rely exclusively upon the VGM supplied by the Shipper without independent weighing. If the Shipper fails to submit timely VGM or submits an inaccurate mass, the Carrier may refuse to load the Container, re-weigh it, restow it, or hold it at terminal entirely at the Merchant's risk and expense.",
            "Where actual gross weight exceeds declared weight or VGM, the Merchant shall immediately indemnify the Carrier against all terminal re-handling fees, vessel re-stowage expenses, regulatory fines, structural equipment damage, and tariff misdeclaration surcharges.",
        ),
    ),
    (
        "DESCRIPTION OF GOODS, PARTICULARS AND CUSTOMS ACCURACY",
        (
            "All particulars relating to description, marks, numbers, quantity, weight, measurement, HS tariff classification, quality, and value of the Goods appearing on the face hereof have been furnished solely by the Shipper and remain unknown to the Carrier.",
            "The Merchant warrants the completeness and strict regulatory accuracy of all cargo descriptions, Harmonized System codes, party tax identifiers, advance customs manifest filings (including AMS, ENS, ICS2, ACI, and MPCI declarations), and export/import licenses.",
            "The Merchant shall indemnify and hold harmless the Carrier against all customs penalties, detention, confiscation, demurrage, storage, administrative charges, and vessel delays resulting from inaccurate, incomplete, or late documentation supplied by the Merchant.",
        ),
    ),
    (
        "INSPECTION OF GOODS AND GOVERNMENTAL COMPLIANCE",
        (
            "The Carrier, the Master, or any Person authorized by the Carrier, as well as any Customs, Port, Quarantine, Veterinary, or Security authority, shall be entitled without prior notice to open any Container or package at any time and place to inspect, weigh, scan, fumigate, sample, or examine the Goods.",
            "If by order of any governmental or port authority a Container must be unstuffed, X-rayed, re-sealed, fumigated, or held for examination, the Carrier shall not be liable for any resulting delay, deterioration, or loss, and all opening, restuffing, re-sealing, storage, and escort costs shall be borne exclusively by the Merchant.",
        ),
    ),
    (
        "TEMPERATURE-CONTROLLED AND REFRIGERATED CARGO",
        (
            "The Merchant undertakes not to tender for Carriage any Goods requiring temperature, ventilation, humidity, or controlled-atmosphere regulation without previously giving written notice of their nature and exact numerical setpoint prior to booking and ensuring such parameters are clearly inserted on the face hereof.",
            "Where a refrigerated Container is packed by the Merchant, the Merchant warrants that the Goods were properly pre-cooled to the carrying temperature prior to stuffing, that cargo stowage allows unrestricted air circulation around and through the stack, and that thermostatic controls and air vents were set accurately prior to delivery to the Carrier.",
            "The Carrier does not warrant that any refrigerated Container will bring warm cargo down to carrying temperature or maintain zero variance during defrost cycles, port power transfers, customs inspections, or ambient thermal extremes, and shall not be liable for latent biological, ripening, or chilling disorders.",
        ),
    ),
    (
        "DANGEROUS, HAZARDOUS AND REGULATED GOODS",
        (
            "No Goods which are or may become inflammable, explosive, corrosive, toxic, radioactive, self-heating, infectious, marine-polluting, or otherwise dangerous shall be tendered for Carriage without the Carrier's express prior written approval and strict compliance with the IMDG Code, national transport regulations, and port authority restrictions.",
            "The Merchant shall furnish a complete, signed Multimodal Dangerous Goods Declaration stating the exact UN Number, Proper Shipping Name, Hazard Class, Subsidiary Risks, Packing Group, Flash Point, Emergency Schedule (EmS), and 24-hour emergency contact prior to gate-in, and shall ensure all packages and Containers are durably marked, labeled, and placarded.",
            "If any Goods tendered without full disclosure or consent become, in the reasonable opinion of the Master or Carrier, a danger to the Vessel, crew, terminal, environment, or other cargo, such Goods may at any time and place be landed, destroyed, jettisoned, or rendered innocuous without compensation to the Merchant, who shall remain liable for all resulting expenses, fines, and damages.",
        ),
    ),
    (
        "DECK CARGO, LIVE ANIMALS AND SPECIAL STOWAGE",
        (
            "Goods of any description, whether or not stuffed in Containers, flats, or trailers, may be stowed on deck or under deck at the Carrier's sole option without notice to the Merchant, and such on-deck carriage shall not constitute a deviation or breach of contract.",
            "Containerized Goods carried on deck shall participate in General Average and shall be subject to the same terms, defenses, and limitations as under-deck cargo. Non-containerized Goods stated on the face hereof as carried on deck and all live animals are carried solely at the Merchant's exclusive risk.",
        ),
    ),
    (
        "METHODS AND ROUTES OF CARRIAGE AND LIBERTIES",
        (
            "The Carrier may at any time and without notice to the Merchant use any means of transport or storage whatsoever, transfer the Goods from one conveyance to another including transshipping or carrying on another vessel than the Vessel named on the face hereof, unpack and remove Goods stuffed in a Container and forward them in any manner, and proceed by any route in its discretion whether or not the nearest or most direct or customary route.",
            "The Vessel may call at any port or place in any order, once or more often, for bunkering, loading, discharging, crew change, dry-docking, repairs, trials, adjusting compasses, or saving life or property at sea, and may comply with any orders, directions, or recommendations given by any government, port authority, or war-risk underwriters.",
            "Anything done or not done in accordance with this clause or any delay arising therefrom shall be deemed to be within the contractual Carriage and shall not constitute a deviation.",
        ),
    ),
    (
        "MATTERS AFFECTING PERFORMANCE AND FORCE MAJEURE",
        (
            "If at any time the Carriage is or is likely to be affected by any hindrance, risk, delay, difficulty, congestion, war, hostilities, piracy, blockade, embargo, sanctions, epidemic, strike, lockout, labor disturbance, ice, severe weather, canal closure, or official restraint of any kind which cannot be avoided by reasonable endeavors, the Carrier may without notice abandon the Carriage or discharge the Goods at any alternative safe port or place.",
            "Upon discharge at any such alternative port or place, the responsibility of the Carrier in respect of the Goods shall cease completely, full freight shall remain earned, and the Merchant shall pay all extra costs of forwarding, storage, lighterage, and delivery.",
        ),
    ),
    (
        "NOTIFICATION, DELIVERY, FREE TIME AND ABANDONMENT",
        (
            "Any mention in this transport document of parties to be notified of the arrival of the Goods is solely for information of the Carrier, and failure to give such notification shall not involve the Carrier in any liability nor relieve the Merchant of any obligation hereunder.",
            "The Merchant shall take delivery of the Goods within the free time provided in the Carrier's applicable Tariff. If the Merchant fails to take delivery within the prescribed free period, or if in the opinion of the Carrier the Goods are likely to deteriorate, decay, become worthless, or incur charges exceeding their value, the Carrier may without prejudice to any other rights unstuff the Container, store the Goods ashore or afloat, or sell, auction, or dispose of the Goods at the Merchant's sole risk and expense.",
            "Where the Carrier provides Containers for Merchant unpack at destination, the Merchant shall return all empty Containers clean, swept, odor-free, undamaged, and free of hazardous placards to the Carrier's nominated depot within allowed free days; all detention, cleaning, and repair charges accrue for the Merchant's account.",
        ),
    ),
    (
        "FREIGHT, CHARGES, CURRENCY AND GENERAL LIEN",
        (
            "Full freight and all Charges shall be deemed completely earned upon receipt of the Goods by the Carrier and shall be paid and non-returnable in any event, Vessel or Goods lost or not lost. All sums payable to the Carrier shall be settled in full in the agreed currency without any set-off, counterclaim, abatement, or deduction.",
            "Where freight or Charges are stated as Collect or payable at destination, the Shipper remains jointly and severally liable for payment thereof if the Consignee or Receiver fails or refuses to pay upon arrival or demand.",
            "The Carrier shall have a continuing general lien on the Goods and any documents relating thereto for all sums payable under this Contract of Carriage and for any prior unsatisfied balances, demurrage, detention, general average, salvage, and legal costs due from the Merchant, and may enforce such lien by public auction or private sale upon reasonable notice.",
        ),
    ),
    (
        "GENERAL AVERAGE, NEW JASON AND BOTH-TO-BLAME COLLISION",
        (
            "General Average shall be adjusted, stated, and settled at any port or place at the Carrier's option according to the York-Antwerp Rules 1994 or 2016 (at Carrier's election) in respect of all cargo whether carried on or under deck. Such cash deposit, average bond, or security as the Carrier or average adjusters deem sufficient shall be furnished by the Merchant prior to delivery of the Goods.",
            "In the event of accident, danger, damage, or disaster before or after commencement of the voyage resulting from any cause whatsoever, whether due to negligence or not, for which the Carrier is not responsible by statute, contract, or otherwise, the Goods and the Merchant shall contribute with the Carrier in General Average to the payment of any sacrifices, losses, or expenses of a General Average nature.",
            "If the Vessel comes into collision with another vessel as a result of the negligence of the other vessel and any act, neglect, or default of the Master, mariner, pilot, or servants of the Carrier in the navigation or management of the Vessel, the Merchant will indemnify the Carrier against all loss or liability to the other or non-carrying vessel insofar as such loss or liability represents loss of, or damage to, or any claim whatsoever of the Merchant paid or payable by the non-carrying vessel.",
        ),
    ),
    (
        "NOTICE OF LOSS, TIME BAR, SANCTIONS AND JURISDICTION",
        (
            "Unless written notice of loss or damage and the general nature thereof is given to the Carrier or its agent at the place of delivery before or at the time of removal of the Goods (or within three days if the loss or damage is not apparent), such removal shall be prima facie evidence of the delivery by the Carrier of the Goods in the condition described herein.",
            "In any event, the Carrier and the Vessel shall be discharged from all liability whatsoever in respect of the Goods unless legal proceedings are commenced and written notice thereof received within one (1) year after delivery of the Goods or the date when the Goods should have been delivered.",
            "The Merchant warrants full compliance with all applicable UN, EU, UK, US, and national trade sanctions, export controls, and anti-money-laundering laws. Except as otherwise mandatorily provided by statute, all disputes arising under or in connection with this transport document shall be governed by the law and determined exclusively by the competent maritime courts at the Carrier's principal place of business.",
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class ContinuationRenderContext:
    """Typed context passed from `html_realizer.py` to render Stage-2b continuation pages."""

    theme_accent: str
    theme_border: str
    theme_header_bg: str
    theme_caption_color: str
    theme_body_font: str
    theme_data_font: str
    show_page_frame: bool
    carrier_name: str
    hide_carrier_in_hdr: bool
    title_text: str
    bl_num: str
    voyage_num: str
    vessel_joined_html: str
    pol_str: str
    pod_str: str
    shipper_name: str
    consignee_name: str
    doc_type: str
    neg: str
    num_orig: int | None
    total_pages: int
    cont_page_style: str
    caption_casing: str
    frt_arr: str
    frt_place: str
    sm_str: str
    gw_str_unit: str
    vol_str_unit: str
    pkg_summary_bits: Sequence[str]
    primary_pkg_noun: str | None
    all_ctrs: Sequence[Mapping[str, Any]]
    split_qty_by_ctr: Mapping[str, int]
    per_ctr_measures: Mapping[str, Mapping[str, Any]]
    ctr_tare_by_id: Mapping[str, int]
    include_ctr_tare: bool
    has_per_ctr_m: bool
    eff_per_ctr_p0_rider_total: bool
    all_ctrs_on_rider: bool
    coherent_neg_pool: Sequence[str]
    phrase_bank: Mapping[str, Any]
    use_non_ascii_glyphs: bool
    split_ctr_id_2box: bool
    goods_desc_full: str
    page_h_mm: float
    bare_waybill: bool = False
    hs_codes_formatted: str = ""
    hs_label: str = "HS CODE:"
    repeat_desc_in_rider_rows: bool = False
    repeat_hs_in_rider_rows: bool = False


def _esc(val: Any) -> str:
    return html_lib.escape(str(val or ""))


def _nw(val: Any) -> str:
    return f'<span class="nw">{html_lib.escape(str(val or ""))}</span>'


def allocation_count_html(quantity: int | None, noun: str | None, *, in_column: bool) -> str:
    """Keep family-less allocations numeric in cells, labelled in free text."""
    if quantity is None:
        return ""
    if noun is None:
        return str(quantity) if in_column else f"QTY: {quantity:d}"
    return f"{quantity:d} {_esc(noun)}"


def _manifest_row(
    cells: Sequence[str], *, inline: bool, header: bool = False, total_span: int = 1
) -> str:
    """Keep the same ordered fields and owner in a ruled table or a running list."""
    if inline:
        # A visible placeholder keeps a missing quantity distinct from a
        # following mass. A total is a separate line outside the last record.
        text = " | ".join(value or "-" for value in cells)
        if header:
            return f'<div class="cap-inl"><b>{text}</b></div>'
        kind = "cont-total" if total_span > 1 else "cont-record"
        return f'<div class="{kind}" style="break-inside:avoid;">{text}</div>'
    tag = "th" if header else "td"
    span = f" colspan='{total_span}'" if total_span > 1 else ""
    tail = "".join(f"<{tag}>{value}</{tag}>" for value in cells[1:])
    return f"<tr><{tag}{span}>{cells[0]}</{tag}>{tail}</tr>"


def _setpoint_text(container: Mapping[str, Any], use_non_ascii: bool) -> str:
    setpoint = container.get("temperatureSetpoint")
    if setpoint is None:
        return ""
    if setpoint["unit"] == "celsius":
        unit = "°C" if use_non_ascii else "DEG C"
    elif setpoint["unit"] == "fahrenheit":
        unit = "DEG F"
    else:
        raise ValueError(f"Unknown temperature scale: {setpoint['unit']!r}")
    return f"{float(setpoint['value']):+} {unit}"


def _build_dense_legal_clauses(
    rng: random.Random,
    *,
    doc_type: str,
    neg: str,
    target_chars: int,
    use_non_ascii: bool,
    bare_waybill: bool = False,
    has_containers: bool = True,
) -> list[tuple[str, str]]:
    """Assemble authentic 14k-27k-char reverse-side maritime T&C clauses without copy-paste."""
    clauses: list[tuple[str, str]] = []
    # Shuffle optional clause order slightly while keeping Clause 1 (Definitions) first
    rest = [
        art
        for art in _DENSE_TC_ARTICLES[1:]
        if has_containers
        or ("CONTAINER" not in art[0].upper() and "VGM" not in art[0].upper())
    ]
    if rng.random() < 0.35:
        rng.shuffle(rest)
    ordered = [_DENSE_TC_ARTICLES[0], *rest]

    num_fmt = rng.choice(["num_dot", "clause_n", "art_n", "sec_n"])
    sec_sym = "§ " if (use_non_ascii and rng.random() < 0.50) else ""
    total_chars = 0
    clause_idx = 0

    for title, paras in ordered:
        clause_idx += 1
        if num_fmt == "num_dot":
            hdr = f"{sec_sym}{clause_idx}. {title}"
        elif num_fmt == "clause_n":
            hdr = f"CLAUSE {clause_idx} - {title}"
        elif num_fmt == "art_n":
            hdr = f"ARTICLE {clause_idx}. {title}"
        else:
            hdr = f"{clause_idx}) {title}"

        # Add sub-clause numbering (`(1)`, `(2)`, `(a)`, `(b)`) matching real carrier T&C sheets
        sub_bits: list[str] = []
        for p_idx, para in enumerate(paras):
            p_clean = para
            if doc_type == "SEA_WAYBILL":
                wb_word = "Waybill" if bare_waybill else "Sea Waybill"
                p_clean = p_clean.replace("Bill of Lading", wb_word).replace(
                    "this transport document", f"this non-negotiable {wb_word}"
                )
            elif neg == "negotiable" and p_idx == 0 and clause_idx == 1:
                p_clean = p_clean.replace("this transport document", "this Bill of Lading")
            prefix = f"({p_idx + 1}) " if len(paras) >= 2 else ""
            sub_bits.append(f"{prefix}{p_clean}")
        body = " ".join(sub_bits)
        clauses.append((hdr, body))
        total_chars += len(hdr) + len(body)
        if total_chars >= target_chars:
            break

    # If target_chars requires >20 articles (22k-28k ultra-dense sheets), append modular
    # supplementary clauses (`21..28`) from open_vocab_entities so there is zero repetition!
    if total_chars < target_chars:
        extra_mod = sample_modular_legal_clauses(
            rng,
            count=14,
            is_waybill=(doc_type == "SEA_WAYBILL"),
            is_negotiable=(neg == "negotiable"),
            bare_waybill=bare_waybill,
            has_containers=has_containers,
        )
        for mod in extra_mod:
            clause_idx += 1
            h_raw = str(mod.get("heading") or "SUPPLEMENTARY CLAUSE")
            h_clean = h_raw.split(".", 1)[-1].strip() if "." in h_raw[:6] else h_raw
            hdr = f"{sec_sym}{clause_idx}. {h_clean.upper()}"
            body = str(mod.get("body") or "").strip()
            if not body:
                continue
            clauses.append((hdr, body))
            total_chars += len(hdr) + len(body)
            if total_chars >= target_chars:
                break
    return clauses


def _format_ctr_id_cell_html(
    eq_id_display: str,
    *,
    split_2box: bool,
) -> str:
    """Render container ID normally or as an authentic 2-box split (`MSKU` | `1234567`)."""
    raw = str(eq_id_display or "").strip()
    compact = raw.replace(" ", "").replace("-", "")
    if split_2box and len(compact) == 11 and compact[:4].isalpha() and compact[4:].isdigit():
        return (
            f'<span style="display:inline-flex;gap:8px;">'
            f"<b>{_nw(compact[:4])}</b><b>{_nw(compact[4:])}</b></span>"
        )
    return f"<b>{_nw(raw)}</b>"


@dataclass(frozen=True, slots=True)
class ContinuationFrame:
    """Preferred writable edges, in fractions of the enclosing physical sheet.

    The historical margin fields are OCR extrema. The right and bottom values
    are already end coordinates. Preserve the renderer's minimum print clearance
    (1.4% on the sides and top, 1.8% below). Taller content can extend past the
    preferred bottom in normal flow. Never clip to a sparse observation.
    """

    left: float
    top: float
    right: float
    bottom: float

    @classmethod
    def from_blueprint(cls, bp: ContinuationPageBlueprint) -> ContinuationFrame:
        return cls(
            max(SIDE_AND_TOP_CLEARANCE, bp.left_margin),
            max(SIDE_AND_TOP_CLEARANCE, bp.top_margin),
            min(1 - SIDE_AND_TOP_CLEARANCE, bp.right_margin),
            min(1 - BOTTOM_CLEARANCE, bp.bottom_margin),
        )

    def horizontal(self, x1: float, x2: float) -> tuple[float, float]:
        """Return the visible slot's leading offset and width as frame percentages."""
        left, right = max(self.left, x1), min(self.right, x2)
        if right <= left:
            raise ValueError("continuation slot is outside the writable frame")
        scale = 100.0 / (self.right - self.left)
        return (left - self.left) * scale, (right - left) * scale

    def opening(self, bp: ContinuationPageBlueprint) -> str:
        # A flexible leading spacer lets taller content reclaim the space above
        # the proposed top. The frame cannot shrink below its intrinsic content
        # height. Report any remaining overflow through the print-time observer.
        printable = 1 - SIDE_AND_TOP_CLEARANCE - BOTTOM_CLEARANCE
        leading = (self.top - SIDE_AND_TOP_CLEARANCE) / printable
        height = (self.bottom - self.top) / printable
        return (
            f'<div class="page"><div style="position:absolute;display:flex;flex-direction:column;'
            f'left:{self.left:.4%};width:{self.right-self.left:.4%};'
            f'top:{SIDE_AND_TOP_CLEARANCE:.4%};bottom:{BOTTOM_CLEARANCE:.4%};">'
            f'<div style="flex:0 1 {leading:.4%};"></div>'
            f'<div class="cont-frame" {CONTINUATION_MARKER} '
            f'data-ink-edges="{bp.left_margin} {bp.top_margin} '
            f'{bp.right_margin} {bp.bottom_margin}" '
            f'data-preferred-edges="{self.left} {self.top} {self.right} {self.bottom}" '
            f'style="position:relative;display:flex;flex-direction:column;flex:none;'
            f'min-height:{height:.4%};">'
        )


# Inline rules supersede the shared stylesheet's absolute placeholders. The
# body consumes remaining space, expanding to its natural height when needed.
_BODY_STYLE = "position:static;width:auto;height:auto;flex:1 0 auto;"
# The short conditions block ends at the proposed bottom edge. Auto space
# above it yields to actual lines before the frame itself needs to grow.
_CONDITIONS_STYLE = "position:static;width:auto;height:auto;flex:none;margin-top:auto;"


def _render_cont_header(
    cbp: ContinuationPageBlueprint,
    ctx: ContinuationRenderContext,
    *,
    pg_num: int,
    rng: random.Random,
) -> str:
    """Reserve each header's preferred height but allow wrapped content to grow."""
    c_slots = cbp.slots
    hdr_brand = (
        f"<b>{_esc(ctx.carrier_name)}</b><br/>"
        if (ctx.carrier_name and not ctx.hide_carrier_in_hdr)
        else ""
    )
    # Match REAL-749: `"SHEET N OF M"` phrasing (~10.4% across docs)
    pg_tag = rng.choices(
        [
            f"SHEET {pg_num} OF {ctx.total_pages}",
            f"Page {pg_num} of {ctx.total_pages}",
            f"Page {pg_num} / {ctx.total_pages}",
            f"Page : {pg_num}",
            f"({pg_num}/{ctx.total_pages})",
        ],
        weights=[0.14, 0.28, 0.24, 0.20, 0.14],
        k=1,
    )[0]
    bl_lbl = rng.choice(["B/L NO.", "B/L-NO.", "BILL OF LADING NO.", "WAYBILL NO." if ctx.doc_type == "SEA_WAYBILL" else "DOCUMENT NO."])
    hdr_font_pt = round(max(6.2, min(8.2, (cbp.median_font_h * ctx.page_h_mm * 2.83465) / 1.25)), 2)

    parts: list[str] = []
    style_mode = ctx.cont_page_style
    header_band = {"cma_repeat_hdr": 0.046, "maersk_minimal": 0.038, "hapag_table": 0.044}
    hdr_mm = (header_band.get(style_mode, 0.048) + 0.006) * ctx.page_h_mm
    parts.append(
        f'<div style="min-height:{hdr_mm:.4f}mm;flex:none;">'
        f'<div class="cont-hdr" style="position:static;width:auto;font-size:{hdr_font_pt:.2f}pt;">'
    )
    if style_mode == "cma_repeat_hdr":
        cma_stat = (
            "WAYBILL"
            if ctx.doc_type == "SEA_WAYBILL"
            else (
                "ORIGINAL"
                if (ctx.neg == "negotiable" or (isinstance(ctx.num_orig, int) and ctx.num_orig >= 1 and rng.random() < 0.42))
                else "NON NEGOTIABLE"
            )
        )
        parts.append(
            f'<div style="width:28%;"><span class="cap-inl" style="font-size:5.2pt;">VOYAGE NUMBER</span><br/>'
            f"<b>{_esc(ctx.voyage_num)}</b></div>"
            f'<div style="width:36%;text-align:center;">{hdr_brand}'
            f'<span style="font-size:6.4pt;font-weight:700;">{_esc(cma_stat)}</span></div>'
            f'<div style="width:32%;text-align:right;"><span class="cap-inl" style="font-size:5.2pt;">{_esc(bl_lbl)}</span><br/>'
            f"<b>{_nw(ctx.bl_num)}</b> <span style='font-size:5.6pt;'>{_esc(pg_tag)}</span></div>"
            f"</div>"
        )
    elif style_mode == "maersk_minimal":
        parts.append(
            f'<div style="width:28%;">{_esc(pg_tag)}</div>'
            f'<div style="width:38%;text-align:center;"><b>{_esc(ctx.carrier_name if (ctx.carrier_name and not ctx.hide_carrier_in_hdr) else "")}</b></div>'
            f'<div style="width:32%;text-align:right;">{_esc(bl_lbl)} <b>{_nw(ctx.bl_num)}</b></div>'
            f"</div>"
        )
    elif style_mode == "hapag_table":
        parts.append(
            f'<div style="width:42%;">{hdr_brand}'
            f'<span style="font-size:5.8pt;color:#444;">ATTACHED SHEET</span></div>'
            f'<div style="width:24%;text-align:center;">{_esc(pg_tag)}</div>'
            f'<div style="width:32%;text-align:right;">{_esc(bl_lbl)} <b>{_nw(ctx.bl_num)}</b></div>'
            f"</div>"
        )
    else:
        parts.append(
            f'<div style="width:34%;">{hdr_brand}'
            f'<span style="font-size:6.0pt;color:#444;">ATTACHED SHEET - {_esc(ctx.title_text)}</span></div>'
            f'<div style="width:36%;"><span class="cap-inl" style="font-size:5.2pt;">VESSEL / VOYAGE</span><br/>'
            f"{ctx.vessel_joined_html}</div>"
            f'<div style="width:28%;text-align:right;"><span class="cap-inl" style="font-size:5.2pt;">{_esc(bl_lbl)} ({_esc(pg_tag)})</span><br/>'
            f"<b>{_nw(ctx.bl_num)}</b></div>"
            f"</div>"
        )
    parts.append("</div>")

    # Honor Stage-2b `party_repeat_header` and `vessel_route_repeat` when Flow places them!
    pr_slot = c_slots.get("party_repeat_header")
    vr_slot = c_slots.get("vessel_route_repeat")
    if pr_slot is not None and pr_slot.present and cbp.condition.archetype != "legal_terms":
        sub_mm = (pr_slot.height + 0.005) * ctx.page_h_mm
        parts.append(
            f'<div style="min-height:{sub_mm:.4f}mm;flex:none;'
            f'border-bottom:0.6px solid {ctx.theme_border};padding-bottom:2px;display:flex;gap:3%;'
            f'font-size:{max(5.8, hdr_font_pt - 0.8):.2f}pt;line-height:1.18;">'
            f'<div style="flex:1;"><span class="cap-inl" style="font-size:4.8pt;">SHIPPER</span><br/>{_esc(ctx.shipper_name)}</div>'
            f'<div style="flex:1;"><span class="cap-inl" style="font-size:4.8pt;">CONSIGNEE</span><br/>{_esc(ctx.consignee_name)}</div>'
            f"</div>"
        )
    elif vr_slot is not None and vr_slot.present and cbp.condition.archetype != "legal_terms":
        parts.append(
            f'<div style="min-height:{vr_slot.height * ctx.page_h_mm:.4f}mm;flex:none;'
            f'border-bottom:0.6px solid {ctx.theme_border};padding-bottom:2px;display:flex;justify-content:space-between;'
            f'font-size:{max(5.8, hdr_font_pt - 0.6):.2f}pt;">'
            f'<span><span class="cap-inl" style="font-size:4.8pt;">VESSEL/VOYAGE:</span> {ctx.vessel_joined_html}</span>'
            f'<span><span class="cap-inl" style="font-size:4.8pt;">POL:</span> {_esc(ctx.pol_str)}</span>'
            f'<span><span class="cap-inl" style="font-size:4.8pt;">POD:</span> {_esc(ctx.pod_str)}</span>'
            f"</div>"
        )
    return "".join(parts)


def render_continuation_page_html(
    cbp: ContinuationPageBlueprint,
    ctx: ContinuationRenderContext,
    *,
    r_idx: int,
    ctrs_here: Sequence[Mapping[str, Any]],
    last_ctr_rider_idx: int,
    rider_spillover_lines: Sequence[str],
    eq_disp_fn: Callable[[Mapping[str, Any]], str],
    row_eq_sz_fn: Callable[[Mapping[str, Any]], str],
    format_seal_fn: Callable[[Mapping[str, Any], random.Random], str],
    format_measure_fn: Callable[..., str],
    pick_witness_fn: Callable[[], str],
    word_trunc_fn: Callable[[str, int], str],
    rng: random.Random,
    spillover_r_idx: int = 0,
    section_seal_fn: Callable[[str, random.Random], str] | None = None,
) -> str:
    """Compile a single Stage-2b `ContinuationPageBlueprint` into print-grade HTML."""
    pg_num = r_idx + 2
    arch = cbp.condition.archetype
    c_slots = cbp.slots
    rider_titles = ctx.phrase_bank.get("rider_titles") or {}
    legal_sets_pb = ctx.phrase_bank.get("legal_clause_sets") or []

    if not math.isfinite(ctx.page_h_mm) or ctx.page_h_mm <= 0:
        raise ValueError("continuation sheet height must be positive in millimetres")
    frame = ContinuationFrame.from_blueprint(cbp)
    c_parts = [frame.opening(cbp)]
    if ctx.show_page_frame and arch != "legal_terms":
        # Expand the decorative rule around the actual frame, including any
        # extra height required by the contents. It does not consume writable space.
        border_x = 0.006 / (frame.right - frame.left)
        border_y = 0.006 * ctx.page_h_mm
        c_parts.append(
            f'<div class="page-frame" style="inset:-{border_y:.4f}mm -{border_x:.4%};'
            'width:auto;height:auto;"></div>'
        )

    # Dense duplex Terms & Conditions reverse sheet (matches REAL-749's 5.9% cont-page / 3.2% doc rate!)
    is_pure_legal = bool(
        arch == "legal_terms" and not ctrs_here and not (r_idx == spillover_r_idx and rider_spillover_lines)
    )
    is_dense_tc = bool(
        is_pure_legal
        and (cbp.n_regions >= 210 or (cbp.n_regions >= 135 and rng.random() < 0.22))
    )
    if is_dense_tc:
        # Authentic 15k-25k character dense 2-col or 3-col reverse T&C page (readable even at 165dpi scan)
        use_three_col = (not cbp.is_two_column and rng.random() < 0.55) or (rng.random() < 0.25)
        target_chars = rng.randint(16_500, 24_500) if use_three_col else rng.randint(14_500, 21_500)
        clauses_seq = _build_dense_legal_clauses(
            rng,
            doc_type=ctx.doc_type,
            neg=ctx.neg,
            target_chars=target_chars,
            use_non_ascii=ctx.use_non_ascii_glyphs,
            bare_waybill=ctx.bare_waybill,
            has_containers=bool(ctx.all_ctrs),
        )
        legal_hdr_txt = _esc(
            rng.choice(
                rider_titles.get("legal_terms")
                or ["STANDARD TERMS AND CONDITIONS OF CARRIAGE"]
            )
        )
        # Optional compact carrier/title bar at very top (~45% of real T&C reverse pages)
        if rng.random() < 0.45:
            tc_hdr_brand = f"{_esc(ctx.carrier_name)} - " if (ctx.carrier_name and not ctx.hide_carrier_in_hdr) else ""
            c_parts.append(
                f'<div style="min-height:{0.022 * ctx.page_h_mm:.4f}mm;flex:none;'
                f'font-size:6.2pt;font-weight:700;border-bottom:0.8px solid {ctx.theme_accent};'
                f'padding-bottom:1.5px;display:flex;justify-content:space-between;color:{ctx.theme_accent};">'
                f"<span>{tc_hdr_brand}{legal_hdr_txt}</span>"
                f"<span>{_esc(ctx.bl_num) if rng.random() < 0.40 else ''}</span></div>"
            )
        tc_font = round(rng.uniform(4.55, 5.05), 2) if use_three_col else round(rng.uniform(4.75, 5.35), 2)
        tc_lh = round(rng.uniform(1.18, 1.24), 2)
        # Let the browser balance measured lines. Equal paragraph counts can
        # leave one column well beyond the physical page while its neighbor is empty.
        clauses = "".join(f"<p><b>{_esc(h)}.</b> {_esc(t)}</p>" for h, t in clauses_seq)
        columns, gap = (3, 2.4) if use_three_col else (2, 2.8)
        c_parts.append(
            f'<div class="cont-legal" style="flex:none;column-count:{columns};'
            f'column-gap:{gap}%;font-family:{ctx.theme_body_font};'
            f'font-size:{tc_font:.2f}pt;line-height:{tc_lh:.2f};color:#1c1c1c;'
            f'text-align:justify;">{clauses}</div></div></div></div>'
        )
        return "".join(c_parts)

    # Render continuation header for non-dense pages
    c_parts.append(_render_cont_header(cbp, ctx, pg_num=pg_num, rng=rng))
    base_pt = round(max(6.2, min(8.6, (cbp.median_font_h * ctx.page_h_mm * 2.83465) / 1.25)), 2)

    # Spillover block on first non-legal continuation page — ZERO synthetic crutch banner!
    spill_block_html = ""
    if r_idx == spillover_r_idx and rider_spillover_lines:
        spill_hdr = rng.choice(
            [
                "PARTICULARS FURNISHED BY SHIPPER (CONTINUED)",
                "CONTINUED FROM PAGE 1",
                "SHIPPER'S PARTICULARS",
                "MARKS, DESCRIPTIONS & REMARKS",
                "",
            ]
        )
        spill_hdr_html = (
            f'<div style="font-size:{max(5.8, base_pt - 0.8):.2f}pt;font-weight:700;'
            f'color:{ctx.theme_caption_color};margin-bottom:2px;">{_esc(spill_hdr)}</div>'
            if spill_hdr
            else ""
        )
        spill_block_html = (
            f'<div style="margin-top:6px;padding:3px 5px;font-size:{base_pt:.2f}pt;line-height:1.28;'
            f'max-width:90%;">{spill_hdr_html}'
            + "<br/>".join(rider_spillover_lines)
            + "</div>"
        )

    if is_pure_legal:
        # Standard medium-density legal/endorsement sheet respecting Stage-2b legal columns
        c1 = c_slots.get("legal_clauses_col1")
        c2 = c_slots.get("legal_clauses_col2")
        n_legal_cl = rng.randint(14, 18)
        if rng.random() < 0.78 or not legal_sets_pb:
            mod_set = sample_modular_legal_clauses(
                rng,
                count=n_legal_cl,
                is_waybill=(ctx.doc_type == "SEA_WAYBILL"),
                is_negotiable=(ctx.neg == "negotiable"),
                bare_waybill=ctx.bare_waybill,
                has_containers=bool(ctx.all_ctrs),
            )
            clauses_seq = [(str(cl["heading"]), str(cl["body"])) for cl in mod_set]
        else:
            chosen_set = rng.choice(legal_sets_pb)
            clauses_seq = [
                (str(cl.get("heading") or ""), str(cl.get("body") or ""))
                for cl in chosen_set[:n_legal_cl]
            ]
        legal_hdr_txt = _esc(
            rng.choice(rider_titles.get("legal_terms") or ["TERMS AND CONDITIONS OF CARRIAGE"])
        )
        mid_pt = max(1, len(clauses_seq) // 2)
        c1_html = "".join(f"<p><b>{_esc(h)}.</b> {_esc(t)}</p>" for h, t in clauses_seq[:mid_pt])
        c2_html = "".join(f"<p><b>{_esc(h)}.</b> {_esc(t)}</p>" for h, t in clauses_seq[mid_pt:])
        if c1 is not None and c1.present and c2 is not None and c2.present:
            c1_l, c1_w = frame.horizontal(c1.x1, c1.x2)
            _, c2_w = frame.horizontal(c2.x1, c2.x2)
            # Compare touching edges in their source coordinates before conversion.
            if c2.x1 < c1.x2:
                raise ValueError("continuation legal columns overlap in the writable frame")
            gap = (c2.x1 - c1.x2) * 100.0 / (frame.right - frame.left)
            c_parts.append(
                f'<div class="cont-legal" style="display:grid;grid-template-columns:'
                f'{c1_l:.4f}% {c1_w:.4f}% {gap:.4f}% {c2_w:.4f}%;{_CONDITIONS_STYLE}">'
                f'<div class="legal-col" style="position:static;grid-column:2;font-size:5.6pt;">'
                f'<div class="legal-hdr">{legal_hdr_txt}</div>{c1_html}</div>'
                f'<div class="legal-col" style="position:static;grid-column:4;font-size:5.6pt;">'
                f'{c2_html}</div></div>'
            )
        else:
            c_parts.append(
                f'<div class="legal-two-col" style="{_CONDITIONS_STYLE}">'
                f'<div class="lcol"><div class="legal-hdr">{legal_hdr_txt}</div>{c1_html}</div>'
                f'<div class="lcol">{c2_html}</div></div>'
            )
    elif arch == "freight_schedule" and not ctrs_here:
        frt_pool_r = list(PROCEDURAL_FREIGHT_CHARGE_ITEMS) + list(
            ctx.phrase_bank.get("freight_charge_items") or []
        )
        picks = rng.sample(list(frt_pool_r), k=min(rng.randint(10, 16), len(frt_pool_r)))
        rate_vals = ("", "", "", "", "", "INCL.")
        rows = [
            (
                str(it.get("description") or "OCEAN FREIGHT"),
                f"PER {it.get('basis') or 'CNTR'}",
                rng.choice(rate_vals),
                ctx.frt_arr,
            )
            for it in picks
        ]
        tr_html = "".join(
            f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td><td>{_esc(c)}</td><td>{_esc(d)}</td></tr>"
            for a, b, c, d in rows
        )
        fs_hdr = _esc(
            rng.choice(rider_titles.get("freight_schedule") or ["FREIGHT & CHARGES SCHEDULE"])
        )
        neg_notes = rng.sample(list(ctx.coherent_neg_pool), k=min(4, len(ctx.coherent_neg_pool)))
        half_n = max(1, len(neg_notes) // 2)
        c_parts.append(
            f'<div class="cont-body" style="{_BODY_STYLE}font-size:{base_pt:.2f}pt;">'
            f'<div class="section-bar">{fs_hdr}</div>'
            '<table class="rider-tbl"><thead><tr>'
            "<th>CHARGE DESCRIPTION</th><th>BASIS</th>"
            "<th>RATE / AMOUNT</th><th>PAYMENT</th>"
            f"</tr></thead><tbody>{tr_html}</tbody></table>"
            f'<div style="font-size:6.2pt;margin-top:6px;max-width:56%;">'
            + (f"<b>PAYABLE AT:</b> {_esc(ctx.frt_place)}. " if ctx.frt_place else "")
            + "ALL CHARGES PAYABLE SUBJECT TO CARRIER TERMS AND CONDITIONS.</div>"
            + spill_block_html
            + '<div class="two-col-mid" style="margin-top:8px;">'
            + '<div class="mid-c1">' + "".join(f"<p>{_esc(n)}</p>" for n in neg_notes[:half_n]) + "</div>"
            + '<div class="mid-c2">' + "".join(f"<p>{_esc(n)}</p>" for n in neg_notes[half_n:]) + "</div>"
            + "</div></div>"
        )
    elif ctrs_here:
        # The cover may carry the shipment declaration alone. Where a rider
        # summary is requested, keep it on the final equipment sheet, including
        # when only some equipment has printed allocations. Nested package
        # levels describe the same goods and must not be added together.
        show_totals = r_idx == last_ctr_rider_idx and (
            ctx.has_per_ctr_m or ctx.eff_per_ctr_p0_rider_total or ctx.all_ctrs_on_rider
        )
        shipment_packages = _esc(" / ".join(ctx.pkg_summary_bits)) if show_totals else ""

        def row_seals(c: Mapping[str, Any], separator: str, *, running: bool) -> str:
            seals = c.get("seals") or ()
            # Only the single unassigned seal slot is exchangeable between
            # records. Named issuers and secondary seals carry distinct roles.
            if (
                running
                and section_seal_fn is not None
                and len(seals) == 1
                and seals[0].get("sealingParty") is None
            ):
                return section_seal_fn(str(seals[0]["sealNumber"]), rng)
            return separator.join(format_seal_fn(s, rng) for s in seals)

        if ctx.cont_page_style == "maersk_minimal":
            flat_lines: list[str] = []
            if spill_block_html:
                flat_lines.append(spill_block_html)
            flat_lines.append(
                '<div class="cap-inl" style="margin:5px 0 4px 0;">'
                "Container No. &nbsp; Seal No. &nbsp; Size/Type &nbsp; Packages &nbsp; Gross Weight</div>"
            )
            for c in ctrs_here:
                equipment_id = str(c["equipmentIdentifier"])
                seals_flat = row_seals(c, " / ", running=True)
                temp_f = _setpoint_text(c, ctx.use_non_ascii_glyphs)
                vgm_f = (
                    f"VGM: {format_measure_fn(c['verifiedGrossMass'], rng, style='space')}"
                    if c.get("verifiedGrossMass")
                    else ""
                )
                eq_sz_r = row_eq_sz_fn(c)
                quantity = ctx.split_qty_by_ctr.get(equipment_id)
                row_pkg = allocation_count_html(quantity, ctx.primary_pkg_noun, in_column=False)
                cm_r = ctx.per_ctr_measures.get(equipment_id) or {}
                cw_r = format_measure_fn(cm_r.get("grossWeight"), rng, style="space")
                cv_r = format_measure_fn(cm_r.get("volume"), rng, style="space")
                id_html = _format_ctr_id_cell_html(eq_disp_fn(c), split_2box=ctx.split_ctr_id_2box)
                # Flat columns collapse empty strings. A dash separates an
                # unreported package count from the following measurement.
                parts_f = [id_html, seals_flat, _esc(eq_sz_r), row_pkg or "-"]
                if cw_r:
                    parts_f.append(_esc(cw_r))
                if cv_r:
                    parts_f.append(_esc(cv_r))
                if temp_f:
                    parts_f.append(f"TEMP: {temp_f}")
                if vgm_f:
                    parts_f.append(_esc(vgm_f))
                if ctx.include_ctr_tare:
                    t_kg = ctx.ctr_tare_by_id.get(equipment_id)
                    if t_kg:
                        parts_f.append(f"TARE {t_kg}")
                row_pad_v = 6 if len(ctrs_here) <= 6 else (4 if len(ctrs_here) <= 12 else 2.5)
                row_pt_f = max(7.4, base_pt + 0.4) if len(ctrs_here) <= 10 else base_pt
                desc_sub_f = ""
                if ctx.repeat_desc_in_rider_rows and ctx.goods_desc_full and len(ctx.goods_desc_full) <= 130:
                    hs_rep_f = (
                        f" &nbsp;|&nbsp; {_esc(ctx.hs_label)} {ctx.hs_codes_formatted}"
                        if (ctx.repeat_hs_in_rider_rows and ctx.hs_codes_formatted)
                        else ""
                    )
                    desc_sub_f = (
                        f'<div style="font-size:{max(6.2, row_pt_f - 0.6):.2f}pt;color:#222;'
                        f'padding-left:10px;margin-top:1px;">{_esc(ctx.goods_desc_full)}{hs_rep_f}</div>'
                    )
                flat_lines.append(
                    f'<div style="font-size:{row_pt_f:.2f}pt;line-height:1.38;padding:{row_pad_v:.1f}px 0;max-width:92%;">'
                    + " &nbsp; ".join(p for p in parts_f if p)
                    + desc_sub_f
                    + "</div>"
                )
            if show_totals and (shipment_packages or ctx.gw_str_unit or ctx.vol_str_unit):
                tot_m_parts = []
                if shipment_packages:
                    tot_m_parts.append(f"<b>TOTAL NO. OF PACKAGES: {shipment_packages}</b>")
                if ctx.gw_str_unit:
                    tot_m_parts.append(f"<b>TOTAL GROSS WEIGHT: {_esc(ctx.gw_str_unit)}</b>")
                if ctx.vol_str_unit:
                    tot_m_parts.append(f"<b>TOTAL VOLUME: {_esc(ctx.vol_str_unit)}</b>")
                flat_lines.append(
                    f'<div style="font-size:{base_pt + 0.2:.2f}pt;margin-top:6px;padding-top:4px;'
                    f'border-top:0.8px solid {ctx.theme_border};max-width:80%;">'
                    + " &nbsp;|&nbsp; ".join(tot_m_parts)
                    + "</div>"
                )
            c_parts.append(
                f'<div class="cont-body" style="{_BODY_STYLE}">' + "".join(flat_lines) + "</div>"
            )
        else:
            # The Flow header slot supplies the distinction between aligned
            # columns and a schedule continuing as consecutive cargo records.
            # Keep all formatting draws shared so this choice cannot re-sample
            # seals, numbers, notes, later pages or the cover's stylesheet.
            inline = (
                c_slots["cargo_goods_body"].present
                and not c_slots["cargo_col_headers"].present
                and not cbp.cargo_columns.has_dedicated_seal_col
            )
            records = []
            separator = " / " if inline else "<br/>"
            for c in ctrs_here:
                equipment_id = str(c["equipmentIdentifier"])
                seals_s = row_seals(c, separator, running=inline)
                temp_s = _setpoint_text(c, ctx.use_non_ascii_glyphs)
                vgm_r = (
                    f"VGM: {format_measure_fn(c['verifiedGrossMass'], rng, style='space')}"
                    if c.get("verifiedGrossMass")
                    else ""
                )
                if vgm_r:
                    seals_s = f"{seals_s}{separator}{_esc(vgm_r)}" if seals_s else _esc(vgm_r)
                quantity = ctx.split_qty_by_ctr.get(equipment_id)
                row_pkg_html = allocation_count_html(
                    quantity, ctx.primary_pkg_noun, in_column=not inline
                )
                if ctx.repeat_desc_in_rider_rows and ctx.goods_desc_full and len(ctx.goods_desc_full) <= 130:
                    hs_rep_td = (
                        f"<br/><span>{_esc(ctx.hs_label)} {ctx.hs_codes_formatted}</span>"
                        if (ctx.repeat_hs_in_rider_rows and ctx.hs_codes_formatted)
                        else ""
                    )
                    row_pkg_html = (
                        f"<b>{row_pkg_html or '-'}</b><br/>"
                        f"<span>{_esc(ctx.goods_desc_full)}</span>{hs_rep_td}"
                    )
                eq_sz_r = row_eq_sz_fn(c)
                id_cell = _format_ctr_id_cell_html(eq_disp_fn(c), split_2box=ctx.split_ctr_id_2box)
                if ctx.has_per_ctr_m:
                    # The measured table has no SERVICE / TEMP column. Keep
                    # the setpoint in the same row as its size and equipment.
                    size_cell = _esc(eq_sz_r)
                    if temp_s:
                        if size_cell:
                            size_cell += separator
                        size_cell += f'<span class="nw">TEMP: {temp_s}</span>'
                    cm_r = ctx.per_ctr_measures.get(equipment_id) or {}
                    cw_r = format_measure_fn(cm_r.get("grossWeight"), rng, style="space") or "-"
                    cv_r = format_measure_fn(cm_r.get("volume"), rng, style="space") or "-"
                    cells = [
                        id_cell,
                        size_cell or "-",
                        seals_s or "-",
                        row_pkg_html,
                        _esc(cw_r),
                        _esc(cv_r),
                    ]
                else:
                    cells = [
                        id_cell,
                        _esc(eq_sz_r or "-"),
                        seals_s or "-",
                        temp_s or _esc(ctx.sm_str or "AS PER B/L"),
                        row_pkg_html,
                    ]
                if ctx.include_ctr_tare:
                    tare = ctx.ctr_tare_by_id[equipment_id]
                    cells.append(f"TARE: {tare} KG" if inline else str(tare))
                records.append(_manifest_row(cells, inline=inline))
            if show_totals and (
                shipment_packages or (ctx.has_per_ctr_m and (ctx.gw_str_unit or ctx.vol_str_unit))
            ):
                total_packages = f"<b>{shipment_packages}</b>" if shipment_packages else ""
                tot_lbl_r = rng.choice(
                    [
                        f"TOTAL ({len(ctx.all_ctrs)} CONTAINERS)",
                        "TOTAL NO. OF PACKAGES / WEIGHT" if shipment_packages else "TOTAL",
                        f"GRAND TOTAL ({len(ctx.all_ctrs)} CTRS)",
                    ]
                )
                totals = [f"<b>{_esc(tot_lbl_r)}</b>", total_packages]
                if ctx.has_per_ctr_m:
                    totals.extend(
                        (
                            f"<b>{_esc(ctx.gw_str_unit or '-')}</b>",
                            f"<b>{_esc(ctx.vol_str_unit or '-')}</b>",
                        )
                    )
                if ctx.include_ctr_tare:
                    totals.append("-")
                records.append(
                    _manifest_row(totals, inline=inline, total_span=3 if ctx.has_per_ctr_m else 4)
                )
            list_title = rng.choice(
                rider_titles.get("container_list") or ["CONTAINER AND SEAL MANIFEST CONTINUATION"]
            )
            cl_hdr = _esc(neutral_seal_text(list_title))
            # ZERO synthetic `"PACKAGE BASIS"` column header! Use authentic real-B/L `"NO. & KIND OF PACKAGES"` / `"PACKAGES"`!
            pkg_th = rng.choice(["NO. & KIND OF PACKAGES", "PACKAGES", "NO. OF PKGS"])
            headings = ["CONTAINER NO.", "SIZE / TYPE", "SEAL NUMBER(S)"]
            if ctx.has_per_ctr_m:
                headings.extend((pkg_th, "GROSS WEIGHT", "MEASUREMENT"))
            else:
                headings.extend(("SERVICE / TEMP", pkg_th))
            if ctx.include_ctr_tare:
                headings.append("TARE")
            header = _manifest_row(headings, inline=inline, header=True)
            rows_html = "".join(records)
            rider_notes_html = ""
            if rng.random() < 0.45 and ctx.coherent_neg_pool:
                extra_clauses = rng.sample(list(ctx.coherent_neg_pool), k=min(4, len(ctx.coherent_neg_pool)))
                hn = max(1, len(extra_clauses) // 2)
                rider_notes_html = (
                    '<div class="two-col-mid" style="margin-top:8px;">'
                    '<div class="mid-c1">' + "".join(f"<p>{_esc(nc)}</p>" for nc in extra_clauses[:hn]) + "</div>"
                    '<div class="mid-c2">' + "".join(f"<p>{_esc(nc)}</p>" for nc in extra_clauses[hn:]) + "</div>"
                    "</div>"
                )
            rider_tbl_pt = round(max(7.2, base_pt + (0.4 if len(ctrs_here) <= 8 else 0.0)), 2)
            if len(ctrs_here) <= 6:
                pad_y, pad_x = "6px", "5px"
            elif len(ctrs_here) <= 12:
                pad_y, pad_x = "4px", "4px"
            else:
                pad_y, pad_x = "2.5px", "3px"
            if inline:
                schedule = (
                    f'<div class="cont-schedule" style="font-size:{rider_tbl_pt:.2f}pt;'
                    f'display:flex;flex-direction:column;gap:{pad_y};line-height:1.34;">'
                    f"{header}{rows_html}</div>"
                )
            else:
                schedule = (
                    f'<table class="rider-tbl" style="font-size:{rider_tbl_pt:.2f}pt;">'
                    f"<thead>{header}</thead><tbody>{rows_html}</tbody></table>"
                )
            c_parts.append(
                f'<div class="cont-body" style="{_BODY_STYLE}font-size:{base_pt:.2f}pt;">'
                f'<div class="section-bar">{cl_hdr}</div>'
                f"<style>.rider-tbl td, .rider-tbl th {{ padding:{pad_y} {pad_x}; "
                "line-height:1.34; }</style>"
                + schedule
                + spill_block_html
                + rider_notes_html
                + "</div>"
            )
    else:
        # Authentic continuation sheet (`goods_desc_cont`, `party_cargo_cont`, `mixed_continuation`,
        # `sparse_overflow`) — ZERO fake `SUMMARY ITEM / DECLARED PARTICULAR` tables!
        end_mk = _esc(
            "*** END OF WAYBILL ***"
            if ctx.doc_type == "SEA_WAYBILL"
            else rng.choice(rider_titles.get("end_markers") or ["*** END OF BILL OF LADING ***"])
        )
        gc_hdr = _esc(
            rng.choice(
                rider_titles.get("goods_continuation")
                or ["CONTINUATION SHEET - DESCRIPTION OF GOODS"]
            )
        )
        # Authentic carrier remarks / cargo continuation narrative + contract clauses
        chosen_set = (
            sample_modular_legal_clauses(
                rng,
                count=rng.randint(14, 22),
                is_waybill=(ctx.doc_type == "SEA_WAYBILL"),
                is_negotiable=(ctx.neg == "negotiable"),
                bare_waybill=ctx.bare_waybill,
                has_containers=bool(ctx.all_ctrs),
            )
            if (rng.random() < 0.78 or not legal_sets_pb)
            else rng.choice(legal_sets_pb)
        )
        neg_sample = rng.sample(list(ctx.coherent_neg_pool), k=min(4, len(ctx.coherent_neg_pool)))
        wit_line = pick_witness_fn()
        cargo_ref_lines: list[str] = []
        spill_has_desc = bool(
            r_idx == spillover_r_idx
            and (
                any(
                    kw in ln
                    for ln in rider_spillover_lines
                    for kw in ("DESCRIPTION OF GOODS", "CARGO DESCRIPTION", "PARTICULARS OF GOODS", "GOODS DESCRIPTION")
                )
                or (ctx.goods_desc_full and ctx.goods_desc_full[:24] in " ".join(rider_spillover_lines))
            )
        )
        if ctx.goods_desc_full and (not spill_has_desc) and rng.random() < 0.35:
            cargo_ref_lines.append(
                f"<b>DESCRIPTION OF GOODS (CONTINUED):</b> {_esc(word_trunc_fn(ctx.goods_desc_full, 120))}"
            )
        if ctx.sm_str and rng.random() < 0.45:
            cargo_ref_lines.append(f"<b>MOVEMENT:</b> {_esc(ctx.sm_str)}")
        if ctx.frt_arr and rng.random() < 0.40:
            pay_s = f" - PAYABLE AT {_esc(ctx.frt_place)}" if ctx.frt_place else ""
            cargo_ref_lines.append(f"<b>FREIGHT:</b> {_esc(ctx.frt_arr)}{pay_s}")
        cargo_ref_html = (
            f'<div style="font-size:{base_pt:.2f}pt;line-height:1.30;margin-bottom:8px;">'
            + "<br/>".join(cargo_ref_lines)
            + "</div>"
            if cargo_ref_lines
            else ""
        )

        # Render sparse overflow naturally (~20-45 regions) or dense clauses (~70-120 regions)
        # strictly matching Stage-2b's `cbp.n_regions`!
        if arch == "sparse_overflow" and cbp.n_regions < 55:
            notes_html = "".join(f"<p style='margin:3px 0;'>{_esc(nc)}</p>" for nc in neg_sample[:2])
            c_parts.append(
                f'<div class="cont-body" style="{_BODY_STYLE}font-size:{base_pt:.2f}pt;">'
                f'<div class="section-bar">{gc_hdr}</div>'
                f"{cargo_ref_html}{spill_block_html}"
                f'<div style="font-size:{max(5.8, base_pt - 0.8):.2f}pt;color:#2a2a2a;margin-top:8px;max-width:74%;">'
                f"{notes_html}<p>{_esc(wit_line)}</p><p><b>{end_mk}</b></p></div>"
                f"</div>"
            )
        else:
            cl_pt_cont = round(rng.uniform(6.4, 7.3), 2)
            cl_lh_cont = round(rng.uniform(1.30, 1.44), 2)
            # A cargo grid can make the page multi-column without requesting
            # parallel paragraphs. Keep a single reading run in the cargo body.
            continuous = (
                c_slots["cargo_goods_body"].present
                and not c_slots["legal_clauses_col1"].present
                and not c_slots["legal_clauses_col2"].present
            )
            # One track now carries both sequences of paragraph gaps. Share the
            # two-column layout's vertical allowance without reducing type size.
            paragraph = '<p style="margin:0.5em 0;">' if continuous else "<p>"
            remarks = [
                f"{paragraph}<b>{_esc(cl.get('heading') or '')}.</b> "
                f"{_esc(cl.get('body') or '')}</p>"
                for cl in chosen_set
            ]
            split = max(1, len(remarks) // 2)
            remarks.append(f"{paragraph}<b>{end_mk}</b></p>")
            style = (
                f"font-size:{cl_pt_cont:.2f}pt;line-height:{cl_lh_cont:.2f};"
                "color:#222;margin-top:8px;"
            )
            if continuous:
                body = f'<div class="cont-remarks" style="{style}">{"".join(remarks)}</div>'
            else:
                body = (
                    f'<div class="two-col-mid" style="display:flex;gap:2.5%;{style}">'
                    f'<div style="flex:1;">{"".join(remarks[:split])}</div>'
                    f'<div style="flex:1;">{"".join(remarks[split:])}</div></div>'
                )
            c_parts.append(
                f'<div class="cont-body" style="{_BODY_STYLE}font-size:{base_pt:.2f}pt;">'
                f'<div class="section-bar">{gc_hdr}</div>'
                f"{cargo_ref_html}{spill_block_html}{body}</div>"
            )

    # Sample the ordinary footer independently of slot presence. Substituting
    # a signature must not change later pages or the shared document CSS.
    ordinary_footer = not is_pure_legal and rng.random() < 0.84
    if ordinary_footer:
        preferred_bottom = rng.uniform(0.86, 0.935)
        name_footer = bool(ctx.carrier_name and rng.random() < 0.55)
    sig_slot = c_slots["signature_stamp"]
    if sig_slot.present and not is_pure_legal:
        sig_l, sig_w = frame.horizontal(sig_slot.x1, sig_slot.x2)
        top, bottom = max(frame.top, sig_slot.y1), min(frame.bottom, sig_slot.y2)
        if bottom <= top:
            raise ValueError("continuation signature is outside the writable frame")
        # Reserve the proposed stamp region below the flow body. If the
        # lettering needs more room it can grow, displacing the preferred top.
        height = (bottom - top) * ctx.page_h_mm
        below = (frame.bottom - bottom) * ctx.page_h_mm
        c_parts.append(
            f'<div class="cont-signature" style="flex:none;margin-left:{sig_l:.4f}%;'
            f'width:{sig_w:.4f}%;min-height:{height:.4f}mm;margin-bottom:{below:.4f}mm;'
            f'overflow-wrap:anywhere;'
            f'border-top:0.7px solid {ctx.theme_border};padding-top:2px;font-size:6.2pt;color:#333;">'
            f"<b>{_esc(ctx.carrier_name or 'CARRIER')}</b><br/>AUTHORIZED SIGNATURE - ATTACHED SHEET"
            f"</div>"
        )
    elif ordinary_footer:
        below = max(0.0, frame.bottom - preferred_bottom) * ctx.page_h_mm
        ftr_doc_lbl = "WAYBILL NO." if (ctx.doc_type == "SEA_WAYBILL" and ctx.bare_waybill) else ("SEA WAYBILL NO." if ctx.doc_type == "SEA_WAYBILL" else "B/L NO.")
        ftr_left = f"{ftr_doc_lbl} {_esc(ctx.bl_num)}" if ctx.bl_num else "ATTACHED CONTINUATION SHEET"
        ftr_mid = (
            f"{_esc(ctx.carrier_name)} - AS AGENT FOR THE CARRIER"
            if name_footer
            else "ALL TERMS AND CONDITIONS OF PAGE 1 APPLY"
        )
        ftr_right = f"PAGE {pg_num} OF {ctx.total_pages}"
        c_parts.append(
            f'<div class="cont-footer" style="flex:none;margin-bottom:{below:.4f}mm;'
            f'border-top:0.7px solid {ctx.theme_border};padding-top:3px;font-size:6.4pt;color:#222;'
            f'display:flex;justify-content:space-between;align-items:baseline;">'
            f"<span><b>{ftr_left}</b></span>"
            f"<span>{ftr_mid}</span>"
            f"<span><b>{ftr_right}</b></span>"
            f"</div>"
        )

    return "".join(c_parts) + "</div></div></div>"
