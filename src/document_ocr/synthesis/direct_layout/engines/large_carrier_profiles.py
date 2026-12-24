"""Canonical Large-Carrier Profile Catalog & Unified 50:50 R37 Sampler (`large_carrier_profiles`).

Provides real ocean-liner carrier metadata (23 global, GCC/UAE, Mediterranean, and Ro-Ro liners
observed in `Real-Train-600` — zero validation docs!) paired cleanly with the validated
Large-Carrier Jinja2 template pool (`data/synthesis/r37_large_carrier_pool/validated/`).

Design invariants:
  - ZERO hardcoded shipment data: every document still generates 100% fresh synthetic parties,
    commodities, HS codes, 3-axis packages, containers, seals, weights, volumes, dates, and
    UAE/Egypt/Global routes, plus coupled LLM linguistics (`r35_llm_ling_v15`).
  - ZERO copied real B/L numbers: carrier B/L formats synthesize strictly fresh random stems.
  - Anti-fixation generalization (`brand_swap_prob=0.15`): 15% of Large-Carrier layout skeletons
    render with a 100% fictional carrier so the extractor learns carrier topologies without
    over-coupling layout geometry to a single carrier name.
  - Full Native R35 + Gate-0 + Gate-B purity (never mixes two conflicting real carrier brands in
    one document).
"""

from __future__ import annotations

import copy
import json
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from document_ocr.label_schemas.bill_of_lading_r35 import order_r35_target
from document_ocr.synthesis.direct_layout.engines.jinja_template_engine import (
    JinjaTemplateEntry,
    load_jinja_template_pool,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import LayoutCondition
from document_ocr.synthesis.direct_layout.open_vocab_entities import (
    sample_carrier_corporate_footer,
    sample_carrier_footer_contact,
    sample_carrier_hq_distractor,
    sample_carrier_local_office_distractor,
)
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import (
    compute_iso6346_check_digit,
    sample_r35_document_spec,
)

DEFAULT_LARGE_CARRIER_POOL_DIR = (
    Path(__file__).resolve().parents[5]
    / "data"
    / "synthesis"
    / "r37_large_carrier_pool"
    / "validated"
)

_SAFE_LETTERS = "ABCDEFGHJKLMNPQRSTWXYZ"


@dataclass(frozen=True, slots=True)
class LargeCarrierProfile:
    """Immutable metadata and structural-conditioning profile for one real ocean carrier."""

    carrier_id: str
    legal_names: tuple[str, ...]
    brand_banners: tuple[str, ...]
    scac: str
    hq_city: str
    hq_country: str
    ctr_prefixes: tuple[str, ...]
    bl_style: str
    sample_weight: float
    da_subsidiary_templates: tuple[str, ...] = ()
    prefer_footer_only_legal: bool = True
    prefer_tiled_watermark: bool = False
    roro_only: bool = False
    preferred_page_bucket: str | None = None
    emit_carrier_code_prob: float = 0.35
    hq_masthead_line: str = ""
    hq_corporate_lines: tuple[str, ...] = ()


LARGE_CARRIER_PROFILES: dict[str, LargeCarrierProfile] = {
    "maersk": LargeCarrierProfile(
        carrier_id="maersk",
        legal_names=("Maersk A/S", "MAERSK A/S"),
        brand_banners=("MAERSK", "MAERSK LINE"),
        scac="MAEU",
        hq_city="COPENHAGEN",
        hq_country="DENMARK",
        ctr_prefixes=("MRKU", "MSKU", "MAEU", "SUDU", "HASU"),
        bl_style="maersk_num9",
        sample_weight=16.5,
        da_subsidiary_templates=(
            "Maersk {country_title} Shipping Agency",
            "Maersk {city_title} Maritime Services Ltd.",
            "Maersk Kanoo ({country_title}) L.L.C.",
        ),
        prefer_footer_only_legal=True,
        emit_carrier_code_prob=0.55,
        hq_masthead_line="Head Office: Esplanaden 50, 1098 Copenhagen K, Denmark | Tel: +45 33 63 33 63 | www.maersk.com",
        hq_corporate_lines=(
            "{legal_name} - Esplanaden 50, 1098 Copenhagen K, Denmark",
            "Tel: +45 33 63 33 63 | CVR No. 22756214 | www.maersk.com",
        ),
    ),
    "sealand": LargeCarrierProfile(
        carrier_id="sealand",
        legal_names=("Maersk A/S", "Sealand Europe A/S", "Sealand - A Maersk Company"),
        brand_banners=("SEALAND", "Sealand"),
        scac="SEJJ",
        hq_city="COPENHAGEN",
        hq_country="DENMARK",
        ctr_prefixes=("SEAU", "MRKU", "MSKU"),
        bl_style="maersk_num9",
        sample_weight=2.2,
        da_subsidiary_templates=("Sealand {city_title} Maritime Agency",),
        prefer_footer_only_legal=True,
        emit_carrier_code_prob=0.45,
        hq_masthead_line="Head Office: Esplanaden 50, 1098 Copenhagen K, Denmark | www.sealandmaersk.com",
        hq_corporate_lines=(
            "{legal_name} - Esplanaden 50, 1098 Copenhagen K, Denmark",
            "Tel: +45 33 63 33 63 | www.sealandmaersk.com",
        ),
    ),
    "cma_cgm": LargeCarrierProfile(
        carrier_id="cma_cgm",
        legal_names=("CMA CGM S.A.", "CMA CGM Société Anonyme"),
        brand_banners=("CMA CGM",),
        scac="CMDU",
        hq_city="MARSEILLE",
        hq_country="FRANCE",
        ctr_prefixes=("CMAU", "ECMU", "TCNU", "CAIU", "APZU"),
        bl_style="cma_port3_num7",
        sample_weight=14.0,
        da_subsidiary_templates=(
            "CMA CGM {country_title} Shipping Services LLC",
            "CMA CGM ({city_title}) Maritime Agency",
        ),
        prefer_footer_only_legal=True,
        preferred_page_bucket="3plus_page",
        emit_carrier_code_prob=0.30,
        hq_masthead_line="Head Office: 4, quai d'Arenc - 13002 Marseille - France | Tel: (33) 4 88 91 90 00 - Fax: (33) 4 88 91 90 95",
        hq_corporate_lines=(
            "{legal_name} - Boulevard Jacques Saadé, 4 Quai d'Arenc, 13002 Marseille, France",
            "Tel: (33) 4 88 91 90 00 - Fax: (33) 4 88 91 90 95 | 562 024 422 R.C.S. Marseille",
        ),
    ),
    "apl": LargeCarrierProfile(
        carrier_id="apl",
        legal_names=("APL Co. Pte Ltd", "CMA CGM S.A."),
        brand_banners=("APL",),
        scac="APLU",
        hq_city="SINGAPORE",
        hq_country="SINGAPORE",
        ctr_prefixes=("APLU", "CMAU", "APZU"),
        bl_style="cma_port3_num7",
        sample_weight=1.8,
        da_subsidiary_templates=("APL ({country_title}) Agencies L.L.C.",),
        prefer_footer_only_legal=True,
        preferred_page_bucket="3plus_page",
    ),
    "anl": LargeCarrierProfile(
        carrier_id="anl",
        legal_names=("ANL Singapore Pte Ltd", "CMA CGM S.A."),
        brand_banners=("ANL",),
        scac="ANNU",
        hq_city="SINGAPORE",
        hq_country="SINGAPORE",
        ctr_prefixes=("ANLU", "CMAU"),
        bl_style="cma_port3_num7",
        sample_weight=1.4,
        da_subsidiary_templates=("ANL {city_title} Maritime Agency",),
        prefer_footer_only_legal=True,
    ),
    "msc": LargeCarrierProfile(
        carrier_id="msc",
        legal_names=("MEDITERRANEAN SHIPPING COMPANY S.A.", "Mediterranean Shipping Company S.A."),
        brand_banners=("MSC", "MSC MEDITERRANEAN SHIPPING COMPANY"),
        scac="MSCU",
        hq_city="GENEVA",
        hq_country="SWITZERLAND",
        ctr_prefixes=("MSCU", "MEDU", "MSDU", "MSMU"),
        bl_style="msc_medu",
        sample_weight=12.0,
        da_subsidiary_templates=(
            "Mediterranean Shipping Co. ({city_title} Maritime Agency)",
            "MSC {city_title} Mediterranean Shipping Co. (Maritime Agency)",
            "MSC Shipping Agency ({country_title}) L.L.C.",
        ),
        prefer_footer_only_legal=True,
        emit_carrier_code_prob=0.25,
        hq_masthead_line="Head Office: 12-14, chemin Rieu - CH-1208 GENEVA, Switzerland | Tel: +41 22 703 88 88 | www.msc.com",
        hq_corporate_lines=(
            "{legal_name} - 12-14, chemin Rieu, 1208 Geneva, Switzerland",
            "Tel: +41 22 703 88 88 | Fax: +41 22 703 87 87 | www.msc.com",
        ),
    ),
    "one": LargeCarrierProfile(
        carrier_id="one",
        legal_names=("OCEAN NETWORK EXPRESS PTE. LTD.", "Ocean Network Express Pte. Ltd."),
        brand_banners=("ONE", "OCEAN NETWORK EXPRESS"),
        scac="ONEY",
        hq_city="SINGAPORE",
        hq_country="SINGAPORE",
        ctr_prefixes=("ONEU", "NYKU", "KKFU", "MOLU"),
        bl_style="scac_alnum_bk",
        sample_weight=6.5,
        da_subsidiary_templates=("Ocean Network Express ({country_title}) L.L.C.",),
        prefer_footer_only_legal=True,
        emit_carrier_code_prob=0.35,
        hq_masthead_line="Head Office: 7 Straits View, #16-01 Marina One East Tower, Singapore 018936 | www.one-line.com",
        hq_corporate_lines=(
            "{legal_name} - 7 Straits View, Marina One East Tower, Singapore 018936",
            "Reg. No. 201708450C | Tel: +65 6922 4600 | www.one-line.com",
        ),
    ),
    "yang_ming": LargeCarrierProfile(
        carrier_id="yang_ming",
        legal_names=("Yang Ming (Singapore) Pte. Ltd.", "Yang Ming Marine Transport Corporation", "YANG MING MARINE TRANSPORT CORP."),
        brand_banners=("YANG MING",),
        scac="YMLU",
        hq_city="KEELUNG",
        hq_country="TAIWAN",
        ctr_prefixes=("YMLU", "YMMU", "SEGU", "TCNU"),
        bl_style="ym_alnum",
        sample_weight=5.8,
        da_subsidiary_templates=("Yang Ming ({country_title}) Shipping Agency",),
        prefer_footer_only_legal=True,
        emit_carrier_code_prob=0.30,
        hq_masthead_line="Head Office: 271 Ming De 1st Road, Cidu District, Keelung 20646, Taiwan | www.yangming.com",
        hq_corporate_lines=(
            "{legal_name} - 271 Ming De 1st Road, Keelung, Taiwan",
            "Tel: +886 2 2455 9988 | www.yangming.com",
        ),
    ),
    "cosco": LargeCarrierProfile(
        carrier_id="cosco",
        legal_names=("COSCO SHIPPING LINES CO., LTD.", "COSCO SHIPPING Lines Co., Ltd."),
        brand_banners=("COSCO SHIPPING", "COSCO"),
        scac="COSU",
        hq_city="SHANGHAI",
        hq_country="CHINA",
        ctr_prefixes=("CSNU", "CBHU", "CSLU", "COSU"),
        bl_style="scac_num10_bk",
        sample_weight=5.8,
        da_subsidiary_templates=("COSCO SHIPPING Lines ({country_title}) L.L.C.",),
        prefer_footer_only_legal=True,
        emit_carrier_code_prob=0.35,
        hq_masthead_line="Head Office: 378 Dong Da Ming Road, Shanghai 200080, China | Tel: +86 21 3512 4888 | lines.coscoshipping.com",
        hq_corporate_lines=(
            "{legal_name} - 378 Dong Da Ming Road, Shanghai 200080, China",
            "Tel: +86 21 3512 4888 | lines.coscoshipping.com",
        ),
    ),
    "hapag_lloyd": LargeCarrierProfile(
        carrier_id="hapag_lloyd",
        legal_names=("Hapag-Lloyd Aktiengesellschaft", "HAPAG-LLOYD AKTIENGESELLSCHAFT"),
        brand_banners=("Hapag-Lloyd", "HAPAG-LLOYD"),
        scac="HLCU",
        hq_city="HAMBURG",
        hq_country="GERMANY",
        ctr_prefixes=("HLXU", "HLBU", "HLCU", "FANU"),
        bl_style="hlcu_alnum",
        sample_weight=5.2,
        da_subsidiary_templates=("Hapag-Lloyd ({country_title}) Shipping L.L.C.",),
        prefer_footer_only_legal=True,
        emit_carrier_code_prob=0.35,
        hq_masthead_line="Carrier: Hapag-Lloyd Aktiengesellschaft, Ballindamm 25, 20095 Hamburg, Germany | Tel: +49 40 3001-0",
        hq_corporate_lines=(
            "Carrier: {legal_name}, Ballindamm 25, 20095 Hamburg, Germany",
            "HRB 97937 Hamburg | Tel: +49 40 3001-0 | www.hapag-lloyd.com",
        ),
    ),
    "turkon": LargeCarrierProfile(
        carrier_id="turkon",
        legal_names=(
            "TURKON KONTEYNER TASIMACILIK VE DENIZCILIK A.S.",
            "Turkon Konteyner Tasimacilik ve Denizcilik A.S.",
        ),
        brand_banners=("TURKON LINE", "TURKON"),
        scac="TRKU",
        hq_city="ISTANBUL",
        hq_country="TURKEY",
        ctr_prefixes=("TRKU", "TCKU", "GESU"),
        bl_style="turkon_num8",
        sample_weight=4.0,
        da_subsidiary_templates=("Turkon Shipping Agency ({city_title})",),
        prefer_footer_only_legal=True,
    ),
    "medkon": LargeCarrierProfile(
        carrier_id="medkon",
        legal_names=("MEDKON LINES", "Medkon Hat Isletmeciligi Denizcilik ve Ticaret A.S."),
        brand_banners=("MEDKON LINES", "MEDKON"),
        scac="MKLU",
        hq_city="ISTANBUL",
        hq_country="TURKEY",
        ctr_prefixes=("MKLU", "TLLU", "CAXU"),
        bl_style="medkon_port",
        sample_weight=3.2,
        preferred_page_bucket="1_page",
        prefer_footer_only_legal=False,
    ),
    "grimaldi": LargeCarrierProfile(
        carrier_id="grimaldi",
        legal_names=("Grimaldi Deep Sea S.p.A.", "Grimaldi Euromed S.p.A."),
        brand_banners=("GRIMALDI GROUP", "GRIMALDI LINES"),
        scac="GRIU",
        hq_city="NAPLES",
        hq_country="ITALY",
        ctr_prefixes=("GRIU",),
        bl_style="grimaldi_s9",
        sample_weight=3.5,
        roro_only=True,
        prefer_footer_only_legal=False,
    ),
    "bahri": LargeCarrierProfile(
        carrier_id="bahri",
        legal_names=(
            "THE NATIONAL SHIPPING COMPANY OF SAUDI ARABIA (BAHRI)",
            "Bahri",
            "Bahri General Cargo",
        ),
        brand_banners=("BAHRI", "BAHRI LOGISTICS"),
        scac="NSCA",
        hq_city="RIYADH",
        hq_country="SAUDI ARABIA",
        ctr_prefixes=("NSAU", "BMOU", "TEMU"),
        bl_style="scac_alnum",
        sample_weight=3.5,
        da_subsidiary_templates=("Bahri Shipping Agency ({city_title}) L.L.C.",),
        prefer_footer_only_legal=True,
    ),
    "evergreen": LargeCarrierProfile(
        carrier_id="evergreen",
        legal_names=("EVERGREEN LINE", "Evergreen Marine Corp. (Taiwan) Ltd."),
        brand_banners=("EVERGREEN", "EVERGREEN LINE"),
        scac="EGLV",
        hq_city="TAIPEI",
        hq_country="TAIWAN",
        ctr_prefixes=("EGHU", "EMCU", "EISU", "EITU"),
        bl_style="scac_num12_bk",
        sample_weight=3.2,
        da_subsidiary_templates=("Evergreen Shipping Agency ({country_title}) L.L.C.",),
        prefer_footer_only_legal=True,
        emit_carrier_code_prob=0.40,
    ),
    "tarros": LargeCarrierProfile(
        carrier_id="tarros",
        legal_names=("TARROS S.p.A.", "TARROS S.P.A."),
        brand_banners=("TARROS",),
        scac="TRRU",
        hq_city="LA SPEZIA",
        hq_country="ITALY",
        ctr_prefixes=("TARU", "GETU", "TGHU"),
        bl_style="tarros_alnum",
        sample_weight=2.4,
        prefer_tiled_watermark=True,
        prefer_footer_only_legal=False,
    ),
    "emirates": LargeCarrierProfile(
        carrier_id="emirates",
        legal_names=("Emirates Shipping Line DMCEST", "EMIRATES SHIPPING LINE DMCEST"),
        brand_banners=("EMIRATES SHIPPING LINE", "ESL"),
        scac="ESPU",
        hq_city="DUBAI",
        hq_country="UNITED ARAB EMIRATES",
        ctr_prefixes=("ESPU", "EMCU", "TEMU"),
        bl_style="scac_port_num",
        sample_weight=3.2,
        da_subsidiary_templates=("Emirates Shipping Agencies ({city_title}) L.L.C.",),
        prefer_footer_only_legal=True,
    ),
    "sea_lead": LargeCarrierProfile(
        carrier_id="sea_lead",
        legal_names=("Sea Lead Shipping Pte. Ltd.", "SEA LEAD SHIPPING PTE. LTD."),
        brand_banners=("SEA LEAD",),
        scac="SLSU",
        hq_city="SINGAPORE",
        hq_country="SINGAPORE",
        ctr_prefixes=("SLSU", "FCIU", "TGBU"),
        bl_style="scac_port_num",
        sample_weight=2.6,
        da_subsidiary_templates=("Sea Lead Maritime Agency ({city_title}) L.L.C.",),
        prefer_footer_only_legal=True,
    ),
    "transmar": LargeCarrierProfile(
        carrier_id="transmar",
        legal_names=("Transmar International Shipping Company", "TRANSMAR INTERNATIONAL SHIPPING", "Transmar International Shipping Co."),
        brand_banners=("TRANSMAR",),
        scac="TMSU",
        hq_city="CAIRO",
        hq_country="EGYPT",
        ctr_prefixes=("TMSU", "GESU", "CAXU"),
        bl_style="scac_port_num",
        sample_weight=2.0,
        da_subsidiary_templates=("Transmar Shipping Agency ({city_title})",),
        prefer_footer_only_legal=False,
    ),
    "dsv": LargeCarrierProfile(
        carrier_id="dsv",
        legal_names=("DSV Ocean Transport A/S", "DSV Air & Sea"),
        brand_banners=("DSV",),
        scac="DSVU",
        hq_city="HEDEHUSENE",
        hq_country="DENMARK",
        ctr_prefixes=("TCKU", "MSCU", "CMAU"),
        bl_style="cma_port3_num7",
        sample_weight=2.2,
        da_subsidiary_templates=("DSV Air & Sea ({country_title}) L.L.C.",),
        prefer_footer_only_legal=True,
    ),
    "pil": LargeCarrierProfile(
        carrier_id="pil",
        legal_names=("PACIFIC INTERNATIONAL LINES (PTE) LTD", "Pacific International Lines (Pte) Ltd"),
        brand_banners=("PIL",),
        scac="PCIU",
        hq_city="SINGAPORE",
        hq_country="SINGAPORE",
        ctr_prefixes=("PCIU", "PILU", "TRHU"),
        bl_style="scac_port_num",
        sample_weight=2.2,
        da_subsidiary_templates=("PIL ({country_title}) Shipping Agency L.L.C.",),
        prefer_footer_only_legal=True,
    ),
    "arkas": LargeCarrierProfile(
        carrier_id="arkas",
        legal_names=("ARKAS CONTAINER TRANSPORT S.A.", "Arkas Container Transport S.A."),
        brand_banners=("ARKAS LINE", "ARKAS"),
        scac="ARKU",
        hq_city="IZMIR",
        hq_country="TURKEY",
        ctr_prefixes=("ARKU", "EMAU", "TLLU"),
        bl_style="turkon_num8",
        sample_weight=2.0,
        prefer_footer_only_legal=True,
    ),
    "hmm": LargeCarrierProfile(
        carrier_id="hmm",
        legal_names=("HMM Co., Ltd.", "HMM CO., LTD."),
        brand_banners=("HMM",),
        scac="HDMU",
        hq_city="SEOUL",
        hq_country="SOUTH KOREA",
        ctr_prefixes=("HDMU", "HMMU", "FCIU"),
        bl_style="scac_alnum_bk",
        sample_weight=2.0,
        da_subsidiary_templates=("HMM ({country_title}) Shipping Agency L.L.C.",),
        prefer_footer_only_legal=True,
    ),
    "zim": LargeCarrierProfile(
        carrier_id="zim",
        legal_names=("ZIM Integrated Shipping Services Ltd.", "ZIM INTEGRATED SHIPPING SERVICES LTD."),
        brand_banners=("ZIM",),
        scac="ZIMU",
        hq_city="HAIFA",
        hq_country="ISRAEL",
        ctr_prefixes=("ZIMU", "ZCSU", "GESU"),
        bl_style="scac_alnum_bk",
        sample_weight=1.8,
        prefer_footer_only_legal=True,
    ),
    "oocl": LargeCarrierProfile(
        carrier_id="oocl",
        legal_names=("ORIENT OVERSEAS CONTAINER LINE LTD.", "Orient Overseas Container Line Ltd."),
        brand_banners=("OOCL",),
        scac="OOLU",
        hq_city="HONG KONG",
        hq_country="HONG KONG",
        ctr_prefixes=("OOLU", "OOCU", "CBHU"),
        bl_style="scac_num10_bk",
        sample_weight=1.8,
        da_subsidiary_templates=("OOCL ({country_title}) Ltd.",),
        prefer_footer_only_legal=True,
    ),
    "wan_hai": LargeCarrierProfile(
        carrier_id="wan_hai",
        legal_names=("WAN HAI LINES LTD.", "Wan Hai Lines (Singapore) Pte. Ltd."),
        brand_banners=("WAN HAI",),
        scac="WHLC",
        hq_city="TAIPEI",
        hq_country="TAIWAN",
        ctr_prefixes=("WHLU", "WHSU", "TGHU"),
        bl_style="scac_port_num",
        sample_weight=1.6,
        prefer_footer_only_legal=True,
    ),
}


def _synth_carrier_bl_and_booking(
    profile: LargeCarrierProfile,
    pol_name: str,
    rng: random.Random,
    *,
    want_booking: bool,
) -> tuple[str, str | None]:
    """Synthesize a strictly fresh, carrier-authentic B/L number (and optional linked Booking No)."""

    def digs(n: int) -> str:
        return "".join(str(rng.randint(1 if i == 0 else 0, 9)) for i in range(n))

    def lets(n: int) -> str:
        return "".join(rng.choice(_SAFE_LETTERS) for _ in range(n))

    pol3 = re.sub(r"[^A-Z]", "", pol_name.upper()).translate(str.maketrans({"O": "X", "I": "K"}))[:3].ljust(3, "X")
    st = profile.bl_style
    if st == "maersk_num9":
        bl = digs(9) if rng.random() < 0.85 else f"{lets(3)}{digs(6)}"
        bk = bl if (want_booking and rng.random() < 0.55) else (digs(9) if want_booking else None)
        return bl, bk
    if st == "cma_port3_num7":
        bl = f"{pol3}{digs(7)}"
        bk = bl if (want_booking and rng.random() < 0.45) else (f"{pol3}{digs(7)}" if want_booking else None)
        return bl, bk
    if st == "msc_medu":
        bl = f"MEDU{lets(2)}{digs(6)}"
        bk = f"{rng.choice(['177', 'EBKG'])}{digs(7)}" if want_booking else None
        return bl, bk
    if st == "scac_alnum_bk":
        stem = f"{pol3}{lets(2)}{digs(7)}"
        bl = f"{profile.scac}{stem}"
        bk = stem if want_booking else None
        return bl, bk
    if st == "ym_alnum":
        stem = f"{lets(1)}{rng.choice(['24', '25', '26'])}{digs(7)}"
        bl = f"{rng.choice(['YMLU', 'YMJA'])}{stem}"
        bk = stem if want_booking else None
        return bl, bk
    if st == "scac_num10_bk":
        stem = digs(10)
        bl = f"{profile.scac}{stem}"
        bk = stem if want_booking else None
        return bl, bk
    if st == "scac_num12_bk":
        stem = digs(12)
        bl = f"{profile.scac}{stem}"
        bk = stem if want_booking else None
        return bl, bk
    if st == "hlcu_alnum":
        stem = f"{pol3}{rng.choice(['24', '25', '26'])}{digs(7)}"
        bl = f"HLCU{stem}"
        bk = digs(8) if want_booking else None
        return bl, bk
    if st == "grimaldi_s9":
        bl = f"S{digs(9)}"
        bk = bl if (want_booking and rng.random() < 0.65) else (f"S{digs(9)}" if want_booking else None)
        return bl, bk
    if st == "turkon_num8":
        bl = digs(8) if rng.random() < 0.65 else f"{pol3}0000{digs(5)}"
        bk = digs(8) if want_booking else None
        return bl, bk
    if st == "medkon_port":
        bl = f"MED{pol3}{lets(3)}{digs(6)}"
        bk = f"BK{digs(8)}" if want_booking else None
        return bl, bk
    if st == "tarros_alnum":
        bl = f"{digs(3)}T{pol3}{lets(3)}{digs(3)}"
        bk = digs(7) if want_booking else None
        return bl, bk
    bl = f"{profile.scac}{pol3}{digs(7)}"
    bk = f"{pol3}{digs(7)}" if want_booking else None
    return bl, bk


def load_large_carrier_template_pool(
    pool_dir: Path | None = None,
) -> list[JinjaTemplateEntry]:
    """Load validated Large-Carrier Jinja2 templates from `r37_large_carrier_pool/validated/`."""
    target_dir = pool_dir or DEFAULT_LARGE_CARRIER_POOL_DIR
    return list(load_jinja_template_pool(target_dir))


def _resolve_carrier_id_for_entry(entry: JinjaTemplateEntry) -> str:
    """Resolve the canonical `carrier_id` stored in template metadata (fallback to template_id prefix)."""
    meta_cid = str((entry.meta or {}).get("carrier_id") or "").strip().lower()
    if meta_cid in LARGE_CARRIER_PROFILES:
        return meta_cid
    tid_l = entry.template_id.lower()
    for cid in sorted(LARGE_CARRIER_PROFILES.keys(), key=len, reverse=True):
        if f"_{cid}" in tid_l or tid_l.startswith(cid):
            return cid
    raise ValueError(f"Large-carrier template {entry.template_id!r} has unknown carrier_id={meta_cid!r}")


def sample_large_carrier_document_spec(
    *,
    seed: int,
    pool_entries: Sequence[JinjaTemplateEntry],
    phrase_bank: Mapping[str, Any] | None = None,
    pool_dir: Path | None = None,
    brand_swap_prob: float = 0.15,
) -> tuple[LayoutCondition, dict[str, Any], dict[str, Any]]:
    """Sample a paired `(LayoutCondition, scenario, render_meta)` rendered on a validated
    Large-Carrier Jinja2 template with 100% freshly synthesized shipment data.

    - `1 - brand_swap_prob` (~85%): uses the template's authentic real ocean carrier identity,
      SCAC, B/L format, intra-carrier variant conditioning (B/L vs Sea Waybill, Ro-Ro 0-ctr,
      CMA CGM 3-page, Tarros tiled watermark), and subsidiary deliveryAgent naming.
    - `brand_swap_prob` (~15%): keeps the Large-Carrier structural layout skeleton but swaps in
      a 100% fictional carrier so the extractor generalizes layout geometry without carrier fixation!
    """
    if not pool_entries:
        raise ValueError("pool_entries must be non-empty for sample_large_carrier_document_spec")
    lc_rng = random.Random(seed ^ 0x4C433337)

    # Weight each template by its carrier's calibrated sample_weight divided across its variants
    counts_by_cid: dict[str, int] = {}
    entry_cids: list[str] = []
    for ent in pool_entries:
        cid = _resolve_carrier_id_for_entry(ent)
        entry_cids.append(cid)
        counts_by_cid[cid] = counts_by_cid.get(cid, 0) + 1
    weights = [
        LARGE_CARRIER_PROFILES[cid].sample_weight / max(1, counts_by_cid[cid]) * float(ent.weight or 1.0)
        for ent, cid in zip(pool_entries, entry_cids, strict=True)
    ]
    chosen_entry = lc_rng.choices(list(pool_entries), weights=weights, k=1)[0]
    cid = _resolve_carrier_id_for_entry(chosen_entry)
    profile = LARGE_CARRIER_PROFILES[cid]
    tmeta = dict(chosen_entry.meta or {})
    variant_hint = str(tmeta.get("carrier_variant") or chosen_entry.archetype or "").lower()

    # Sample fresh base R35 scenario (keeping 100% of our v36 Native R35 bugfixes intact!)
    cond, scenario, render_meta = sample_r35_document_spec(
        seed=seed,
        phrase_bank=phrase_bank,
        form_style_override=chosen_entry.form_style if chosen_entry.form_style in ("ruled_grid", "semi_ruled", "open_text") else None,
    )
    tgt = copy.deepcopy(scenario["target"])
    opts = dict(scenario["render_options"])
    ctx = dict(render_meta["linguistic_context"])

    # Pin this document strictly to the selected validated Large-Carrier template
    eff_pool_dir = pool_dir or DEFAULT_LARGE_CARRIER_POOL_DIR
    opts["structural_engine"] = "jinja_pool"
    opts["jinja_pool_dir"] = str(eff_pool_dir)
    opts["jinja_template_id"] = chosen_entry.template_id

    # Respect variant-specific structural conditioning (Ro-Ro 0-ctr, Waybill vs Orig B/L, page bucket)
    is_roro_variant = profile.roro_only or ("roro" in variant_hint)
    if is_roro_variant and tgt.get("containerInformation"):
        # Re-draw with a deterministic 0-ctr Ro-Ro seed so packageFamily/VIN/headers are 100% coherent!
        found_zero_ctr = False
        for retry_k in range(1, 300):
            c_r, sc_r, rm_r = sample_r35_document_spec(
                seed=seed + retry_k * 10007,
                phrase_bank=phrase_bank,
                form_style_override=chosen_entry.form_style if chosen_entry.form_style in ("ruled_grid", "semi_ruled", "open_text") else None,
            )
            if not (sc_r["target"].get("containerInformation") or []):
                cond, tgt, opts, ctx = (
                    c_r,
                    copy.deepcopy(sc_r["target"]),
                    dict(sc_r["render_options"]),
                    dict(rm_r["linguistic_context"]),
                )
                render_meta = rm_r
                opts["structural_engine"] = "jinja_pool"
                opts["jinja_pool_dir"] = str(eff_pool_dir)
                opts["jinja_template_id"] = chosen_entry.template_id
                found_zero_ctr = True
                break
        if not found_zero_ctr:
            raise RuntimeError(
                f"Failed to draw a coherent 0-container Ro-Ro scenario for {profile.carrier_id} (seed={seed})"
            )

    if "waybill" in variant_hint and tgt.get("documentType") != "SEA_WAYBILL":
        tgt["documentType"] = "SEA_WAYBILL"
        tgt["negotiability"] = "non_negotiable"
        tgt["numberOfOriginals"] = 0 if lc_rng.random() < 0.78 else None
        if tgt["numberOfOriginals"] is None:
            tgt.pop("numberOfOriginals", None)
        render_meta["document_type"] = "SEA_WAYBILL"
    elif "orig_bl" in variant_hint and tgt.get("documentType") == "SEA_WAYBILL":
        tgt["documentType"] = "BILL_OF_LADING"
        tgt["numberOfOriginals"] = 3 if lc_rng.random() < 0.85 else 1
        render_meta["document_type"] = "BILL_OF_LADING"

    if profile.preferred_page_bucket and not is_roro_variant and lc_rng.random() < 0.65:
        cond = LayoutCondition(
            carrier_tier="major_liner",
            page_bucket=profile.preferred_page_bucket,
            container_bucket=cond.container_bucket,
            negotiability=str(tgt.get("negotiability") or cond.negotiability),
            corridor=cond.corridor,
            form_style=cond.form_style,
        )
    else:
        cond = LayoutCondition(
            carrier_tier="major_liner",
            page_bucket=cond.page_bucket,
            container_bucket=cond.container_bucket,
            negotiability=str(tgt.get("negotiability") or cond.negotiability),
            corridor=cond.corridor,
            form_style=cond.form_style,
        )

    # Anti-fixation ~15% fictional-carrier brand swap on Large-Carrier layouts!
    do_brand_swap = lc_rng.random() < brand_swap_prob
    if not do_brand_swap:
        legal_name = lc_rng.choice(profile.legal_names)
        pol_name = str(((tgt.get("route") or {}).get("portOfLoading") or {}).get("name") or "SHANGHAI")
        want_bl = bool(tgt.get("billOfLadingNumber"))
        want_bk = bool(tgt.get("bookingNumber"))
        new_bl, new_bk = _synth_carrier_bl_and_booking(profile, pol_name, lc_rng, want_booking=want_bk)
        if want_bl:
            tgt["billOfLadingNumber"] = new_bl
        else:
            tgt.pop("billOfLadingNumber", None)
        if new_bk:
            tgt["bookingNumber"] = new_bk
        else:
            tgt.pop("bookingNumber", None)
        # Re-sync bl_bare_numeric_ref if SCAC+digits and billOfLadingNumber is present
        if want_bl and re.fullmatch(r"[A-Z]{4}\d{7,12}", new_bl) and new_bl[4:] != str(new_bk or "") and lc_rng.random() < 0.35:
            opts["bl_bare_numeric_ref"] = new_bl[4:]
        else:
            opts["bl_bare_numeric_ref"] = ""

        tr = dict(tgt.get("transport") or {})
        tr["carrierName"] = legal_name
        if lc_rng.random() < profile.emit_carrier_code_prob:
            tr["carrierCode"] = profile.scac
        else:
            tr.pop("carrierCode", None)
        tgt["transport"] = tr

        # Refresh container owner prefixes (~45% carrier-owned, ~55% leasing) preserving ISO 6346 check digit!
        if tgt.get("containerInformation") and profile.ctr_prefixes:
            old_to_new_eq: dict[str, str] = {}
            new_ctrs = []
            used_eq = {str(c["equipmentIdentifier"]) for c in tgt["containerInformation"]}
            for c_item in tgt["containerInformation"]:
                c_copy = dict(c_item)
                old_eq = str(c_copy["equipmentIdentifier"])
                if lc_rng.random() < 0.45:
                    pref = lc_rng.choice(profile.ctr_prefixes)
                    while True:
                        ser6 = f"{lc_rng.randint(0, 999999):06d}"
                        cand_eq = f"{pref}{ser6}{compute_iso6346_check_digit(pref, ser6)}"
                        if cand_eq not in used_eq:
                            break
                    used_eq.add(cand_eq)
                    old_to_new_eq[old_eq] = cand_eq
                    c_copy["equipmentIdentifier"] = cand_eq
                else:
                    old_to_new_eq[old_eq] = old_eq
                new_ctrs.append(c_copy)
            tgt["containerInformation"] = new_ctrs
            g0 = tgt["goodsItemDetails"][0]
            if g0.get("splitGoodsPlacement"):
                g0["splitGoodsPlacement"] = [
                    {**sp, "equipmentIdentifier": old_to_new_eq[str(sp["equipmentIdentifier"])]}
                    for sp in g0["splitGoodsPlacement"]
                ]
            for field in ("per_ctr_measures", "ctr_tare_by_id"):
                if opts.get(field):
                    opts[field] = {old_to_new_eq[k]: v for k, v in opts[field].items()}

        # Synchronize carrier HQ, corporate footer, carrier contact, and carrier-office distractors
        carrier_stub = {
            "name": legal_name,
            "scac": profile.scac,
            "hq_city": profile.hq_city,
            "hq_country": profile.hq_country,
        }
        opts["unbranded_logo_only"] = False
        if profile.prefer_footer_only_legal:
            opts["carrier_placement_style"] = lc_rng.choices(
                ["brand_logo_plus_sig_legal", "signature_only", "header_and_sig"],
                weights=[0.56, 0.24, 0.20],
                k=1,
            )[0]
        else:
            opts["carrier_placement_style"] = lc_rng.choices(
                ["header_and_sig", "brand_logo_plus_sig_legal", "header_only"],
                weights=[0.48, 0.32, 0.20],
                k=1,
            )[0]
        opts["carrier_in_signature_only"] = opts["carrier_placement_style"] == "signature_only"
        if profile.brand_banners:
            opts["carrier_brand_banner_override"] = lc_rng.choice(profile.brand_banners)
        # Bug A fix: ALWAYS inject authentic Carrier Head Office masthead & corporate HQ block (address +
        # Tel/Fax + RCS/registry) on Large-Carrier docs — INCLUDING when deliveryAgent is present — so the
        # extractor learns Marseille/Geneva/Copenhagen/Hamburg HQ is NEVER `parties.deliveryAgent`!
        opts["show_carrier_hq_distractor"] = True
        opts["carrier_hq_line"] = (
            profile.hq_masthead_line
            if profile.hq_masthead_line
            else sample_carrier_hq_distractor(carrier_stub, lc_rng)
        )
        if profile.hq_corporate_lines and lc_rng.random() < 0.88:
            opts["footer_corporate_lines"] = [
                ln.format(legal_name=legal_name) for ln in profile.hq_corporate_lines
            ]
        elif opts.get("footer_corporate_lines") or lc_rng.random() < 0.65:
            opts["footer_corporate_lines"] = sample_carrier_corporate_footer(
                carrier_stub, pol_name, str(ctx.get("orig_cc") or "CN"), lc_rng
            )
        if opts.get("footer_carrier_contact"):
            opts["footer_carrier_contact"] = sample_carrier_footer_contact(carrier_stub, lc_rng)
        if opts.get("carrier_office_distractor_lines"):
            cap_co, lines_co = sample_carrier_local_office_distractor(
                carrier_stub, pol_name, str(ctx.get("orig_cc") or "CN"), lc_rng
            )
            opts["carrier_office_distractor_cap"] = cap_co
            opts["carrier_office_distractor_lines"] = lines_co

        # Authentic carrier-subsidiary deliveryAgent naming (~55% when DA exists, e.g. MSC Misr/Dubai Maritime Agency!)
        da_obj = (tgt.get("parties") or {}).get("deliveryAgent")
        preserve_da_name = False
        if isinstance(da_obj, dict) and profile.da_subsidiary_templates and lc_rng.random() < 0.55:
            da_meta = (ctx.get("party_meta") or {}).get("deliveryAgent") or {}
            dest_city_t = str(da_meta.get("city") or ctx.get("pod_name") or "Dubai").title()
            dest_cty_raw = str(da_meta.get("country") or ctx.get("dest_country") or "UAE").title()
            dest_cty_t = "U.A.E." if dest_cty_raw.lower() in ("united arab emirates", "uae", "u.a.e.") else dest_cty_raw
            da_name = lc_rng.choice(profile.da_subsidiary_templates).format(
                city_title=dest_city_t,
                country_title=dest_cty_t,
            )
            if da_name.lower() != legal_name.lower():
                da_obj["name"] = da_name
                preserve_da_name = True

        # Tarros-style tiled watermark boost on scanned/photocopy docs
        if profile.prefer_tiled_watermark and render_meta.get("scan_profile") == "digital" and lc_rng.random() < 0.65:
            render_meta["scan_profile"] = "scan"
            render_meta["dpi"] = lc_rng.choice([185, 200, 210])

        ctx["carrier_unbranded"] = False
        ctx["preserve_carrier_name"] = True
        ctx["preserve_delivery_agent_name"] = preserve_da_name
        ctx["carrier_hq_city"] = profile.hq_city
        ctx["carrier_hq_country"] = profile.hq_country
        render_meta["carrier_scac"] = profile.scac
        render_meta["large_carrier_id"] = profile.carrier_id
        render_meta["large_carrier_brand_swapped"] = False
    else:
        ctx["preserve_carrier_name"] = False
        ctx["preserve_delivery_agent_name"] = False
        render_meta["large_carrier_id"] = f"swap_{profile.carrier_id}"
        render_meta["large_carrier_brand_swapped"] = True

    render_meta["linguistic_context"] = ctx
    render_meta["pool_kind"] = "large_carrier"
    render_meta["large_carrier_template_id"] = chosen_entry.template_id
    out_scenario = {"target": order_r35_target(tgt), "render_options": opts}
    return cond, out_scenario, render_meta
