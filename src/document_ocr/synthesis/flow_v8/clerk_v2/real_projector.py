"""Deterministic real-document projector for `extraction-12823` (strictly `train`-only).

Projects real `extraction-12823` Bills of Lading into:
  1. `RealBlankGeometry` (exact cover/rider geometry, borders, static captions, cargo columns)
  2. `BlankFormSummary` (compact LLM-facing blank form contract)
  3. `ClerkExecutionPlan` (lossless symbolic ground-truth plan of the real human clerk)
  4. `ClerkPersona` (inferred real clerk formatting conventions & verbosity)
  5. `PrivateEntitySet` (private tokens/names for the DSPy GEPA Zero-Private-Leak Firewall)

Hard-enforces ZERO overlap with `Val-60`, `Ext-89`, and `real-train-600`, and strictly disjoint
`isolation_group_id` splits across train / gepa_val / dev_extra / unseen_carrier_test.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from document_ocr.synthesis.flow_v8.clerk_v2.schema import (
    AnchorMode,
    BlankCargoColumn,
    BlankFormRegion,
    BlankFormSummary,
    CargoBlock,
    CargoBottomPinMode,
    CargoRecordType,
    CasingStyle,
    CellEntry,
    ClerkConvention,
    ClerkExecutionPlan,
    ClerkPersona,
    ColumnCell,
    ContainerSizeStyle,
    DateFormatStyle,
    ErpProfile,
    FormStyleName,
    FreightPlan,
    OperationalVerbosity,
    OriginalsFormatStyle,
    PartyIdPlacement,
    PortCountryStyle,
    RiderDisclosureMode,
    RiderPlan,
    SealLabelStyle,
    TextAlign,
    VesselPrefixStyle,
    VolumeFormatStyle,
    WeightFormatStyle,
)
from document_ocr.synthesis.vector_pdf.schema import BorderWeight, RegionBorders

_REPO_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_CORPUS_DIR = _REPO_ROOT / "data/corpora/r38-flow-v7-20261223"
DEFAULT_VAL60_PATH = _REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl"
DEFAULT_EXT89_PATH = _REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35.jsonl"
DEFAULT_REAL600_PATH = _REPO_ROOT / "data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl"

_STATIC_ONLY_ROLES: frozenset[str] = frozenset(
    {
        "brand_logo",
        "carrier_header_info",
        "document_title",
        "legal_clauses",
        "legal_prose",
        "legal_col_1",
        "legal_col_2",
        "legal_col_3",
        "legal_clause",
        "boilerplate_clause",
        "terms_conditions",
        "terms_clause",
        "received_clause",
        "carrier_receipt",
        "witness_clause",
        "disclaimer_clause",
        "legal_notice",
        "cargo_header",
        "container_header",
        "container_schedule_band",
        "freight_header",
        "particulars_header",
        "table_header",
        "page_footer",
        "footer_static",
        "margin_sidebar",
        "sidebar",
        "form_code",
        "other_static_box",
        "watermark",
    }
)

_INLINE_ELIGIBLE_ROLES: frozenset[str] = frozenset(
    {
        "bl_number",
        "booking_ref",
        "export_refs",
        "consignee_ref",
        "service_contract",
        "scac_code",
        "other_ref_box",
        "port_loading",
        "port_discharge",
        "place_receipt",
        "place_delivery",
        "vessel_voyage",
        "vessel_only",
        "voyage_only",
        "num_originals",
        "issue_place_date",
        "issue_date",
        "place_issue",
        "on_board_date",
        "signature",
        "freight_payable",
        "movement_or_service_type",
        "page_number",
        "declared_value",
    }
)

_ISO_CONTAINER_RE = re.compile(r"\b([A-Z]{3}[UJZ]\s*\d{7})\b")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s().-]{7,}\d)")


@dataclass(frozen=True, slots=True)
class StaticTextSpan:
    """One preprinted static line on a blank cover or rider page."""

    text: str
    box: tuple[float, float, float, float]  # normalized (x0, y0, x1, y1)
    region_id: str = ""
    bold: bool = False


@dataclass(frozen=True, slots=True)
class BlankColumnGeom:
    """Exact horizontal geometry of one cargo column on a blank page."""

    col_idx: int
    x0: float
    x1: float
    header_text: str
    role_hint: str
    has_left_divider: bool


@dataclass(frozen=True, slots=True)
class BlankRegionGeom:
    """Exact normalized geometry + static captions of one region on a blank page."""

    region_id: str
    semantic_role: str
    box: tuple[float, float, float, float]
    borders: RegionBorders
    caption_text: str
    static_spans: tuple[StaticTextSpan, ...]
    caption_bottom_y: float
    caption_right_x: float
    is_fillable: bool
    allows_inline_beside_caption: bool


@dataclass(frozen=True, slots=True)
class BlankPageGeometry:
    """Unified blank-page geometry consumed by our Calibrated Vector Executor (real OR synthetic!)."""

    page_id: str
    aspect_ratio: float
    form_style: FormStyleName
    page_role: str
    regions: tuple[BlankRegionGeom, ...]
    cargo_region_id: str | None
    cargo_columns: tuple[BlankColumnGeom, ...]
    freight_region_id: str | None
    freight_columns: tuple[str, ...]
    extra_static_spans: tuple[StaticTextSpan, ...] = ()
    page_width_pt: float = 595.28
    prebuilt_blank_page: Any = None  # Optional verbatim Layer 1C `VectorPageSpec` static paper layer
    cargo_reserved_top_y: float | None = None
    cargo_reserved_bot_y: float | None = None
    freight_column_geoms: tuple[BlankColumnGeom, ...] = ()
    prebuilt_legal_pages: tuple[Any, ...] = ()  # Optional verbatim Layer 1C reverse `legal_terms` pages
    duplex_legal_after_cover: bool = False
    prebuilt_rider_geometries: tuple[BlankPageGeometry, ...] = ()  # Optional verbatim Layer 1C Flow V8.3 rider sheets


@dataclass(frozen=True, slots=True)
class ProjectedRealDocument:
    """Complete strictly-train projected real B/L for Reverse-KIE benchmarking and DSPy GEPA."""

    pdf_id: str
    source_sha256: str
    isolation_group_id: str
    doc_type_hint: str
    n_pages: int
    cover_geometry: BlankPageGeometry
    blank_summary: BlankFormSummary
    gold_plan: ClerkExecutionPlan
    inferred_persona: ClerkPersona
    full_ocr_pages: tuple[dict[str, Any], ...]  # Kept strictly in local data/, never in prompts!
    gold_stats: dict[str, Any] = field(default_factory=dict)


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def load_forbidden_eval_ids(
    *,
    val60_path: Path = DEFAULT_VAL60_PATH,
    ext89_path: Path = DEFAULT_EXT89_PATH,
    real600_path: Path = DEFAULT_REAL600_PATH,
) -> tuple[set[str], set[str]]:
    """Load every document/pdf ID and SHA-256 from Val-60, Ext-89, and real-train-600."""
    ids: set[str] = set()
    shas: set[str] = set()
    for path in (val60_path, ext89_path, real600_path):
        if not path.is_file():
            continue
        for row in _iter_jsonl(path):
            for key in ("document_id", "pdf_id", "source_id", "doc_id", "id"):
                val = row.get(key)
                if isinstance(val, str) and val.strip():
                    ids.add(val.strip())
                    ids.add(Path(val.strip()).stem)
            for key in ("source_sha256", "pdf_sha256", "sha256"):
                val = row.get(key)
                if isinstance(val, str) and val.strip():
                    shas.add(val.strip().lower())
            meta = row.get("metadata") or {}
            if isinstance(meta, Mapping):
                for key in ("document_id", "pdf_id", "source_pdf", "source_sha256"):
                    val = meta.get(key)
                    if isinstance(val, str) and val.strip():
                        ids.add(val.strip())
                        ids.add(Path(val.strip()).stem)
                        if "sha" in key:
                            shas.add(val.strip().lower())
    return ids, shas


def _map_border_weight(raw: Any) -> BorderWeight:
    if not raw or raw in ("none", "absent", "false", False):
        return "none"
    s = str(raw).lower()
    if "dash" in s:
        return "dashed"
    if "med" in s or "thick" in s or "heavy" in s:
        return "medium"
    if "hair" in s:
        return "hairline"
    if s in ("present", "thin", "solid", "true", "rule", "line"):
        return "thin"
    return "thin"


def _parse_region_borders(raw_borders: Any, form_style: FormStyleName) -> RegionBorders:
    if isinstance(raw_borders, Mapping):
        return RegionBorders(
            top=_map_border_weight(raw_borders.get("top")),
            right=_map_border_weight(raw_borders.get("right")),
            bottom=_map_border_weight(raw_borders.get("bottom")),
            left=_map_border_weight(raw_borders.get("left")),
        )
    if form_style == "full_ruled":
        return RegionBorders(top="thin", right="thin", bottom="thin", left="thin")
    if form_style == "semi_ruled":
        return RegionBorders(top="thin", bottom="thin")
    return RegionBorders()


def _normalize_form_style(raw: Any) -> FormStyleName:
    s = str(raw or "").lower()
    if "borderless" in s or "unruled" in s or "open" in s:
        return "borderless"
    if "semi" in s or "horiz" in s:
        return "semi_ruled"
    return "full_ruled"


def _normalize_doc_type(raw: Any) -> str:
    s = str(raw or "").upper().replace("-", "_").replace(" ", "_")
    if "WAYBILL" in s or "SWB" in s:
        return "SEA_WAYBILL"
    if "HOUSE" in s or "HBL" in s:
        return "HOUSE_BILL_OF_LADING"
    if "MASTER" in s or "MBL" in s:
        return "MASTER_BILL_OF_LADING"
    if "MULTIMODAL" in s or "COMBINED" in s or "MTD" in s:
        return "MULTIMODAL_TRANSPORT_DOCUMENT"
    return "BILL_OF_LADING"


def _zone_tag(box: tuple[float, float, float, float]) -> str:
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    v_band = "top" if cy < 0.20 else ("upper_mid" if cy < 0.42 else ("mid" if cy < 0.72 else "lower"))
    h_band = "left" if cx < 0.36 else ("center" if cx < 0.64 else "right")
    if (box[2] - box[0]) >= 0.70:
        h_band = "full_width"
    return f"{v_band}_{h_band}"


def _infer_col_role_hint(header: str, col_idx: int, n_cols: int) -> str:
    low = header.lower()
    if any(k in low for k in ("mark", "container", "seal", "cntr")):
        return "marks" if "mark" in low else "container"
    if any(k in low for k in ("pkg", "pack", "kind", "no. of", "qty", "quantity", "pcs")):
        return "packages"
    if any(k in low for k in ("desc", "good", "particular", "commodity")):
        return "description"
    if any(k in low for k in ("weight", "gross", "wt", "kg", "mass")):
        return "gross_weight"
    if any(k in low for k in ("meas", "vol", "cbm", "m3", "cubic")):
        return "measurement"
    # Positional fallback when headers are blank
    if n_cols == 5:
        return ("marks", "packages", "description", "gross_weight", "measurement")[col_idx]
    if n_cols == 4:
        return ("marks", "packages", "description", "gross_weight")[col_idx]
    if n_cols == 3:
        return ("marks", "description", "gross_weight")[col_idx]
    if n_cols == 2:
        return ("marks", "description")[col_idx]
    return "other"


def _infer_line_align(
    line_box: tuple[float, float, float, float],
    container_x0: float,
    container_x1: float,
) -> TextAlign:
    cw = max(1e-4, container_x1 - container_x0)
    lw = max(0.0, line_box[2] - line_box[0])
    if lw >= 0.78 * cw:
        return "left"
    left_gap = max(0.0, line_box[0] - container_x0)
    right_gap = max(0.0, container_x1 - line_box[2])
    if right_gap < 0.08 * cw and left_gap > 0.20 * cw:
        return "right"
    if left_gap > 0.14 * cw and right_gap > 0.14 * cw and abs(left_gap - right_gap) < 0.15 * cw:
        return "center"
    return "left"


def _infer_clerk_convention(
    all_clerk_texts: Sequence[str],
    vessel_texts: Sequence[str],
    party_texts: Sequence[str],
    cargo_texts: Sequence[str],
    originals_texts: Sequence[str],
    doc_type: str,
) -> ClerkConvention:
    """Infer document-wide clerk formatting conventions from observed real clerk lines."""
    joined_all = "\n".join(all_clerk_texts)
    joined_party = "\n".join(party_texts)
    joined_cargo = "\n".join(cargo_texts)
    joined_vessel = " ".join(vessel_texts).upper()
    joined_orig = " ".join(originals_texts).upper()

    # Casing
    alpha_chars = [c for c in joined_party + " " + joined_cargo if c.isalpha()]
    upper_frac = (sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)) if alpha_chars else 0.9
    if upper_frac >= 0.85:
        casing: CasingStyle = "ALL_CAPS"
    elif upper_frac >= 0.45:
        casing = "TITLE_MIXED"
    else:
        casing = "MIXED_NORMAL"

    # Vessel prefix (real is 98.1% bare!)
    vessel_prefix: VesselPrefixStyle = (
        "mv_prefix" if re.search(r"\bM\s*[/.]?\s*V\.?\b", joined_vessel) else "bare"
    )

    # Date style
    if re.search(r"\b\d{4}-\d{2}-\d{2}\b", joined_all):
        date_style: DateFormatStyle = "YYYY_MM_DD"
    elif re.search(r"\b\d{1,2}/\d{1,2}/\d{4}\b", joined_all):
        date_style = "DD_SLASH_MM_SLASH_YYYY"
    elif re.search(r"\b[A-Z]{3}\s+\d{1,2},?\s+\d{4}\b", joined_all, re.I):
        date_style = "MON_DD_YYYY"
    elif re.search(r"\b\d{1,2}[\s-][A-Z]{3}[\s-]\d{2}\b", joined_all, re.I):
        date_style = "DD_MON_YY"
    else:
        date_style = "DD_MMM_YYYY"

    # Weight style
    if re.search(r"\d,\d{3}\.\d+\s*KGS?\b", joined_all, re.I):
        weight_style: WeightFormatStyle = "KGS_COMMA_DEC"
    elif re.search(r"\d,\d{3}\s*KGS?\b", joined_all, re.I):
        weight_style = "KGS_COMMA_INT"
    elif re.search(r"\d+\.?\d*\s*KG\b", joined_all, re.I):
        weight_style = "KG_PLAIN"
    else:
        weight_style = "KGS_SPACE"

    # Volume style
    if re.search(r"\d+\.\d{3}\s*M3\b", joined_all, re.I):
        vol_style: VolumeFormatStyle = "M3_3DEC"
    elif re.search(r"\d+\.\d{2}\s*M3\b", joined_all, re.I):
        vol_style = "M3_2DEC"
    elif re.search(r"\d+\.\d{2}\s*CBM\b", joined_all, re.I):
        vol_style = "CBM_2DEC"
    else:
        vol_style = "CBM_3DEC"

    # Container size style
    if re.search(r"\b(?:40|20)\s*['\"]?\s*HIGH\s*CUBE\b", joined_all, re.I):
        size_style: ContainerSizeStyle = "40_HIGH_CUBE"
    elif re.search(r"\b(?:40|20)\s*FT\b", joined_all, re.I):
        size_style = "40FT_HC"
    elif re.search(r"\b40\s*DRY\s*9", joined_all, re.I):
        size_style = "40_DRY_9_6"
    elif re.search(r"\b(?:40HQ|20GP|40GP)\b", joined_all, re.I):
        size_style = "40GP_40HQ"
    else:
        size_style = "40HC"

    # Seal label style
    if re.search(r"\bSL\s*:", joined_all, re.I):
        seal_style: SealLabelStyle = "SL_COLON"
    elif re.search(r"\bSEAL\s*NO\b", joined_all, re.I):
        seal_style = "SEAL_NO"
    elif re.search(r"\bSEAL\s*:", joined_all, re.I):
        seal_style = "SEAL_COLON"
    elif re.search(r"[A-Z]{4}\d{7}\s*/\s*[A-Z0-9]{5,}", joined_all):
        seal_style = "SLASH_BARE"
    else:
        seal_style = "BARE"

    # Originals style
    if doc_type == "SEA_WAYBILL" or re.search(r"\b(?:ZERO|0)\b", joined_orig):
        orig_style: OriginalsFormatStyle = "ZERO_SWB"
    elif re.search(r"THREE\s*\(3\)", joined_orig):
        orig_style = "THREE_WORDS_DIGITS"
    elif re.search(r"\b3\s*/\s*3\b", joined_orig):
        orig_style = "THREE_SLASH_THREE"
    elif re.search(r"\bTHREE\b", joined_orig):
        orig_style = "THREE_WORDS"
    else:
        orig_style = "DIGIT_ONLY"

    # Party tax/VAT ID placement
    tax_re = re.compile(r"\b(?:VAT|TAX\s*ID|TIN|TRN|EORI|CNPJ|USCI|RFC|GSTIN|NIT|CUIT)\b", re.I)
    in_party = bool(tax_re.search(joined_party))
    in_cargo = bool(tax_re.search(joined_cargo))
    if in_party and in_cargo:
        party_id_mode: PartyIdPlacement = "both"
    elif in_party:
        party_id_mode = "party_box_only"
    else:
        party_id_mode = "cargo_only"

    port_style: PortCountryStyle = "same_line_comma"
    return ClerkConvention(
        casing_style=casing,
        vessel_prefix_style=vessel_prefix,
        date_style=date_style,
        weight_style=weight_style,
        volume_style=vol_style,
        container_size_style=size_style,
        seal_label_style=seal_style,
        port_country_style=port_style,
        originals_style=orig_style,
        party_id_placement=party_id_mode,
    )


class Extraction12823Projector:
    """Strictly `train`-only loader and symbolic projector for `extraction-12823`."""

    def __init__(self, corpus_dir: Path = DEFAULT_CORPUS_DIR) -> None:
        self.corpus_dir = corpus_dir
        self.ext_dir = corpus_dir / "extraction-12823"
        self.native_dir = corpus_dir / "native"
        self._native_index: dict[tuple[str, int], dict[str, Any]] = {}
        for row in _iter_jsonl(self.native_dir / "pages.jsonl"):
            self._native_index[(str(row.get("pdf_id")), int(row.get("page_index") or 0))] = row
        self._fh_cache: dict[Path, Any] = {}
        self._forbidden_ids, self._forbidden_shas = load_forbidden_eval_ids()

    def close(self) -> None:
        for fh in self._fh_cache.values():
            fh.close()
        self._fh_cache.clear()

    def _load_native_page(
        self,
        pdf_id: str,
        page_index: int,
        w_fallback: float = 1.0,
        h_fallback: float = 1.0,
    ) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
        meta = self._native_index.get((pdf_id, page_index))
        if not meta:
            return {}, []
        rel_f = str(meta["file"])
        fp = self.native_dir / rel_f if not Path(rel_f).is_absolute() else Path(rel_f)
        if not fp.is_file():
            fp = self.corpus_dir / rel_f
        if fp not in self._fh_cache:
            self._fh_cache[fp] = fp.open("rb")
        fh = self._fh_cache[fp]
        fh.seek(int(meta["offset"]))
        rec = json.loads(fh.read(int(meta["length"])).decode("utf-8"))
        w = float(rec.get("width_raw") or w_fallback or 1.0)
        h = float(rec.get("height_raw") or h_fallback or 1.0)
        by_id: dict[int, dict[str, Any]] = {}
        ordered: list[dict[str, Any]] = []
        for ln in rec.get("ocr_lines") or []:
            ni = int(ln.get("native_idx", ln.get("detection_index", -1)))
            bb = ln.get("box_raw") or [0, 0, 0, 0]
            if len(bb) != 4:
                continue
            x0, y0, x1, y1 = [float(v) for v in bb]
            if max(x1, y1) > 1.5:
                x0 /= max(1.0, w)
                x1 /= max(1.0, w)
                y0 /= max(1.0, h)
                y1 /= max(1.0, h)
            x0, x1 = max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))
            y0, y1 = max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))
            if x1 <= x0 or y1 <= y0:
                continue
            item = {
                "id": ni,
                "box": (x0, y0, x1, y1),
                "text": str(ln.get("text") or "").strip(),
            }
            if item["text"]:
                by_id[ni] = item
                ordered.append(item)
        ordered.sort(key=lambda it: (round(it["box"][1], 3), it["box"][0]))
        return by_id, ordered

    def _project_cover_and_riders(
        self,
        doc_meta: Mapping[str, Any],
        pages: Sequence[Mapping[str, Any]],
    ) -> ProjectedRealDocument | None:
        pdf_id = str(doc_meta["pdf_id"])
        sha = str(doc_meta.get("source_sha256") or "").lower()
        if pdf_id in self._forbidden_ids or Path(pdf_id).stem in self._forbidden_ids or (sha and sha in self._forbidden_shas):
            raise RuntimeError(f"Leakage guard triggered: {pdf_id} overlaps Val-60/Ext-89/Real-600!")

        pages_sorted = sorted(pages, key=lambda p: int(p.get("page_index") or 0))
        cover = pages_sorted[0]
        aspect_ratio = float(cover.get("aspect_ratio") or (595.28 / 841.89))
        if not (0.45 <= aspect_ratio <= 1.2):
            aspect_ratio = 595.28 / 841.89
        form_style = _normalize_form_style(cover.get("form_style"))
        doc_type = _normalize_doc_type(cover.get("doc_type"))
        page_w_pt = 595.28
        page_h_pt = page_w_pt / aspect_ratio

        native_by_id, ordered_cover_lines = self._load_native_page(
            pdf_id,
            int(cover.get("page_index") or 0),
            float(cover.get("width_raw") or 1.0),
            float(cover.get("height_raw") or 1.0),
        )
        if len(ordered_cover_lines) < 12:
            return None

        raw_regions = cover.get("regions") or []
        if not raw_regions:
            return None

        blank_region_geoms: list[BlankRegionGeom] = []
        summary_regions: list[BlankFormRegion] = []
        cover_entries: list[CellEntry] = []
        cargo_region_id: str | None = None
        cargo_box: tuple[float, float, float, float] | None = None
        cargo_raw_region: Mapping[str, Any] | None = None
        freight_region_id: str | None = None
        freight_raw_region: Mapping[str, Any] | None = None

        all_clerk_texts: list[str] = []
        vessel_texts: list[str] = []
        party_texts: list[str] = []
        cargo_texts: list[str] = []
        originals_texts: list[str] = []

        # Collect static lines outside regions too so blank form fidelity is near 100%
        claimed_line_ids: set[int] = set()

        for idx, reg in enumerate(raw_regions):
            bb = reg.get("box_norm_canonical") or reg.get("box_norm_raw_vlm")
            if not bb or len(bb) != 4:
                continue
            x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in bb]
            if x1 - x0 < 0.015 or y1 - y0 < 0.008:
                continue
            rid = str(reg.get("id") or f"r{idx}")
            role = str(reg.get("semantic_role") or "other_box")
            borders = _parse_region_borders(reg.get("borders") or reg.get("vlm_borders"), form_style)

            static_ids = [int(i) for i in (reg.get("static_line_ids") or [])]
            clerk_ids = [int(i) for i in (reg.get("clerk_line_ids") or [])]
            mixed_splits = reg.get("mixed_line_splits") or []
            mixed_ids = [int(i) for i in (reg.get("mixed_line_ids") or [])]
            claimed_line_ids.update(static_ids)
            claimed_line_ids.update(clerk_ids)
            claimed_line_ids.update(mixed_ids)

            static_spans: list[StaticTextSpan] = []
            for lid in static_ids:
                ln = native_by_id.get(lid)
                if ln:
                    static_spans.append(StaticTextSpan(text=ln["text"], box=ln["box"], region_id=rid))

            mixed_clerk_items: list[tuple[tuple[float, float, float, float], str]] = []
            for ms in mixed_splits:
                if not isinstance(ms, Mapping):
                    continue
                lid = int(ms.get("line_id", -1))
                ln = native_by_id.get(lid)
                st_txt = str(ms.get("static_text") or "").strip()
                cl_txt = str(ms.get("clerk_text") or "").strip()
                if ln is not None:
                    lx0, ly0, lx1, ly1 = ln["box"]
                    lw = max(1e-4, lx1 - lx0)
                    tot_ch = max(1, len(st_txt) + len(cl_txt) + 1)
                    split_x = lx0 + lw * (len(st_txt) / tot_ch)
                    if st_txt:
                        static_spans.append(
                            StaticTextSpan(text=st_txt, box=(lx0, ly0, max(lx0 + 0.01, split_x), ly1), region_id=rid)
                        )
                    if cl_txt:
                        mixed_clerk_items.append(((min(lx1 - 0.01, split_x + 0.004), ly0, lx1, ly1), cl_txt))
                elif cl_txt:
                    mixed_clerk_items.append(((x0, y0, x1, y1), cl_txt))

            static_spans.sort(key=lambda sp: (round(sp.box[1], 3), sp.box[0]))
            caption_text = " ".join(sp.text for sp in static_spans).strip()
            cap_bottom = max((sp.box[3] for sp in static_spans), default=y0)
            cap_right = max((sp.box[2] for sp in static_spans), default=x0)

            is_cargo = role == "cargo_canvas"
            is_freight = role in ("freight_charges", "freight_table", "freight_panel")
            is_fillable = (role not in _STATIC_ONLY_ROLES) and (not is_cargo) and (not is_freight)
            if is_cargo and (
                cargo_box is None
                or ((x1 - x0) * (y1 - y0)) > ((cargo_box[2] - cargo_box[0]) * (cargo_box[3] - cargo_box[1]))
            ):
                cargo_region_id = rid
                cargo_box = (x0, y0, x1, y1)
                cargo_raw_region = reg
            if is_freight and freight_region_id is None:
                freight_region_id = rid
                freight_raw_region = reg

            allows_inline = bool(
                role in _INLINE_ELIGIBLE_ROLES
                or ((y1 - y0) * page_h_pt <= 28.0 and caption_text)
                or bool(mixed_clerk_items)
            )
            geom = BlankRegionGeom(
                region_id=rid,
                semantic_role=role,
                box=(x0, y0, x1, y1),
                borders=borders,
                caption_text=caption_text[:140],
                static_spans=tuple(static_spans),
                caption_bottom_y=min(y1, max(y0, cap_bottom)),
                caption_right_x=min(x1, max(x0, cap_right)),
                is_fillable=is_fillable,
                allows_inline_beside_caption=allows_inline,
            )
            blank_region_geoms.append(geom)

            if is_fillable:
                w_pt = max(12.0, (x1 - x0) * page_w_pt - 6.0)
                h_pt = max(9.0, (y1 - y0) * page_h_pt - (8.0 if caption_text else 3.0))
                width_chars = max(4, int(w_pt / 4.5))
                max_lines = max(1, int(h_pt / 9.4))
                summary_regions.append(
                    BlankFormRegion(
                        region_id=rid,
                        semantic_role=role,
                        caption=caption_text[:110],
                        zone=_zone_tag((x0, y0, x1, y1)),
                        width_chars=width_chars,
                        max_lines=max_lines,
                        has_box_borders=borders.any_drawn(),
                        allows_inline_beside_caption=allows_inline,
                    )
                )

                # Extract real clerk lines inside this bounded box
                box_clerk_items: list[tuple[tuple[float, float, float, float], str]] = []
                for lid in clerk_ids:
                    ln = native_by_id.get(lid)
                    if ln:
                        box_clerk_items.append((ln["box"], ln["text"]))
                box_clerk_items.extend(mixed_clerk_items)
                box_clerk_items.sort(key=lambda it: (round(it[0][1], 3), it[0][0]))

                entry_lines = [txt for _, txt in box_clerk_items]
                anchor_mode: AnchorMode = (
                    "inline_beside_caption"
                    if (mixed_clerk_items and not clerk_ids)
                    or (
                        box_clerk_items
                        and static_spans
                        and abs(box_clerk_items[0][0][1] - static_spans[0].box[1]) < 0.008
                        and box_clerk_items[0][0][0] > static_spans[0].box[2] - 0.01
                    )
                    else "below_caption"
                )
                align: TextAlign = (
                    _infer_line_align(box_clerk_items[0][0], x0, x1) if box_clerk_items else "left"
                )
                cover_entries.append(
                    CellEntry(
                        region_id=rid,
                        lines=entry_lines,
                        anchor_mode=anchor_mode,
                        align=align,
                    )
                )
                all_clerk_texts.extend(entry_lines)
                if role in ("shipper", "consignee", "notify", "also_notify", "forwarding_agent", "delivery_agent"):
                    party_texts.extend(entry_lines)
                if role in ("vessel_voyage", "vessel_only"):
                    vessel_texts.extend(entry_lines)
                if role == "num_originals":
                    originals_texts.extend(entry_lines)

        if cargo_box is None or cargo_region_id is None or cargo_raw_region is None:
            return None

        # Build exact cargo columns
        cx0, cy0, cx1, cy1 = cargo_box
        raw_cols = cover.get("cargo_columns") or []
        sorted_cols = sorted(
            [c for c in raw_cols if isinstance(c, Mapping) and c.get("x_start") is not None],
            key=lambda c: float(c["x_start"]),
        )
        # Extract column header texts from any cargo_header region
        cargo_hdr_spans: list[StaticTextSpan] = []
        for g in blank_region_geoms:
            if g.semantic_role == "cargo_header":
                cargo_hdr_spans.extend(g.static_spans)

        col_geoms: list[BlankColumnGeom] = []
        col_summaries: list[BlankCargoColumn] = []
        if sorted_cols:
            xs = [max(cx0, min(cx1 - 0.02, float(c["x_start"]))) for c in sorted_cols]
            # Snap first column to cargo left edge if very close
            if abs(xs[0] - cx0) < 0.03:
                xs[0] = cx0
            for ci, col_d in enumerate(sorted_cols):
                col_x0 = xs[ci]
                col_x1 = xs[ci + 1] if ci + 1 < len(xs) else cx1
                if col_x1 - col_x0 < 0.025:
                    continue
                hdr_parts = [
                    sp.text
                    for sp in cargo_hdr_spans
                    if (0.5 * (sp.box[0] + sp.box[2])) >= col_x0 - 0.015
                    and (0.5 * (sp.box[0] + sp.box[2])) <= col_x1 + 0.015
                ]
                hdr_txt = " ".join(hdr_parts).strip()
                div = str(col_d.get("body_left_divider") or "none").lower()
                has_div = div not in ("none", "absent", "false", "")
                role_hint = _infer_col_role_hint(hdr_txt, len(col_geoms), len(sorted_cols))
                col_idx = len(col_geoms)
                col_geoms.append(
                    BlankColumnGeom(
                        col_idx=col_idx,
                        x0=col_x0,
                        x1=col_x1,
                        header_text=hdr_txt[:60],
                        role_hint=role_hint,
                        has_left_divider=has_div,
                    )
                )
                col_w_pt = max(18.0, (col_x1 - col_x0) * page_w_pt - 5.0)
                col_summaries.append(
                    BlankCargoColumn(
                        col_idx=col_idx,
                        header_text=hdr_txt[:60],
                        role_hint=role_hint,
                        width_chars=max(4, int(col_w_pt / 4.5)),
                        has_left_divider=has_div,
                    )
                )
        if not col_geoms:
            col_geoms.append(
                BlankColumnGeom(
                    col_idx=0,
                    x0=cx0,
                    x1=cx1,
                    header_text="PARTICULARS FURNISHED BY SHIPPER",
                    role_hint="description",
                    has_left_divider=False,
                )
            )
            col_summaries.append(
                BlankCargoColumn(
                    col_idx=0,
                    header_text="PARTICULARS FURNISHED BY SHIPPER",
                    role_hint="description",
                    width_chars=max(20, int(((cx1 - cx0) * page_w_pt - 6.0) / 4.5)),
                    has_left_divider=False,
                )
            )

        # Project real cargo_logical_records into symbolic CargoBlocks!
        cargo_blocks, bottom_pinned_count = self._project_cargo_blocks(
            cover=cover,
            cargo_raw_region=cargo_raw_region,
            cargo_box=cargo_box,
            col_geoms=col_geoms,
            native_by_id=native_by_id,
        )
        if not cargo_blocks:
            return None

        for blk in cargo_blocks:
            cargo_texts.extend(blk.span_lines)
            for cc in blk.column_cells:
                cargo_texts.extend(cc.lines)
        all_clerk_texts.extend(cargo_texts)

        # Project freight region
        freight_plan = FreightPlan(mode="empty")
        freight_cols: list[str] = []
        if freight_raw_region is not None:
            f_hdrs = freight_raw_region.get("table_column_headers") or []
            freight_cols = [str(h)[:30] for h in f_hdrs if isinstance(h, str) and h.strip()]
            f_lines: list[str] = []
            for lid in freight_raw_region.get("clerk_line_ids") or []:
                ln = native_by_id.get(int(lid))
                if ln:
                    f_lines.append(ln["text"])
            if f_lines:
                freight_plan = FreightPlan(mode="text_only", summary_lines=f_lines)
                all_clerk_texts.extend(f_lines)

        # Build rider plan + collect full OCR across all pages for Stage 2.0 R35 extraction
        rider_pages = [p for p in pages_sorted[1:] if str(p.get("page_role") or "") != "legal_terms"]
        full_ocr_pages: list[dict[str, Any]] = [
            {
                "page_index": int(cover.get("page_index") or 0),
                "page_role": str(cover.get("page_role") or "cover_bl"),
                "lines": [
                    {"text": it["text"], "box": [round(v, 4) for v in it["box"]]}
                    for it in ordered_cover_lines
                ],
            }
        ]
        rider_repeat_roles: set[str] = set()
        rider_extra_clauses: list[str] = []
        for rp in rider_pages:
            rp_idx = int(rp.get("page_index") or 0)
            _rp_nat, rp_ordered = self._load_native_page(
                pdf_id, rp_idx, float(rp.get("width_raw") or 1.0), float(rp.get("height_raw") or 1.0)
            )
            full_ocr_pages.append(
                {
                    "page_index": rp_idx,
                    "page_role": str(rp.get("page_role") or "rider"),
                    "lines": [
                        {"text": it["text"], "box": [round(v, 4) for v in it["box"]]}
                        for it in rp_ordered
                    ],
                }
            )
            for rr in rp.get("regions") or []:
                rrole = str(rr.get("semantic_role") or "")
                if rrole and rrole != "cargo_canvas" and (rr.get("clerk_line_ids") or rr.get("mixed_line_ids")):
                    rider_repeat_roles.add(rrole)

        # Count containers on cover vs riders to classify real disclosure mode
        cover_ctrs = set(_ISO_CONTAINER_RE.findall(" ".join(cargo_texts).upper()))
        rider_text_all = " ".join(
            ln["text"] for pg in full_ocr_pages[1:] for ln in pg["lines"]
        ).upper()
        rider_ctrs = set(_ISO_CONTAINER_RE.findall(rider_text_all))
        if not rider_pages or not rider_ctrs:
            disc_mode: RiderDisclosureMode = "cover_only"
        elif not cover_ctrs:
            disc_mode = "rider_only"
        elif cover_ctrs & rider_ctrs:
            disc_mode = "cover_preview_plus_rider"
        else:
            disc_mode = "genuine_split"

        rider_plan = RiderPlan(
            disclosure_mode=disc_mode,
            repeat_header_roles=sorted(rider_repeat_roles) or ["bl_number", "page_number"],
            rider_extra_clauses=rider_extra_clauses,
        )

        # Infer conventions & persona
        conv = _infer_clerk_convention(
            all_clerk_texts=all_clerk_texts,
            vessel_texts=vessel_texts,
            party_texts=party_texts,
            cargo_texts=cargo_texts,
            originals_texts=originals_texts,
            doc_type=doc_type,
        )
        n_clerk_lines = len(all_clerk_texts)
        verbosity: OperationalVerbosity = (
            "terse" if n_clerk_lines < 28 else ("detailed" if n_clerk_lines > 55 else "standard")
        )
        bottom_pin_mode: CargoBottomPinMode = (
            "totals_and_terms" if bottom_pinned_count > 0 else "none"
        )
        erp_profile: ErpProfile = (
            "minimalist_line"
            if verbosity == "terse"
            else ("dense_forwarder" if verbosity == "detailed" else "standard_carrier")
        )
        persona = ClerkPersona(
            erp_profile=erp_profile,
            casing_style=conv.casing_style,
            vessel_prefix_style=conv.vessel_prefix_style,
            date_style=conv.date_style,
            weight_style=conv.weight_style,
            volume_style=conv.volume_style,
            container_size_style=conv.container_size_style,
            seal_label_style=conv.seal_label_style,
            port_country_style=conv.port_country_style,
            originals_style=conv.originals_style,
            party_id_placement=conv.party_id_placement,
            cargo_bottom_pin_mode=bottom_pin_mode,
            prefer_single_page=(len(rider_pages) == 0),
            rider_disclosure_mode=disc_mode,
            operational_verbosity=verbosity,
        )

        # Any unclaimed static lines outside regions (e.g. top carrier title / form footer)
        # Exclude clerk lines from outside regions
        extra_static: list[StaticTextSpan] = []
        for it in ordered_cover_lines:
            if it["id"] not in claimed_line_ids and (it["box"][1] < 0.12 or it["box"][3] > 0.90):
                extra_static.append(StaticTextSpan(text=it["text"], box=it["box"], region_id="outer_chrome"))

        cargo_max_lines = max(6, int(((cy1 - cy0) * page_h_pt - 4.0) / 9.4))
        cover_geom = BlankPageGeometry(
            page_id=f"{pdf_id}_p0",
            aspect_ratio=aspect_ratio,
            form_style=form_style,
            page_role="cover_bl",
            regions=tuple(blank_region_geoms),
            cargo_region_id=cargo_region_id,
            cargo_columns=tuple(col_geoms),
            freight_region_id=freight_region_id,
            freight_columns=tuple(freight_cols),
            extra_static_spans=tuple(extra_static),
            page_width_pt=page_w_pt,
        )
        blank_summary = BlankFormSummary(
            form_id=f"real_{pdf_id[:16]}",
            form_style=form_style,
            doc_type_expected=doc_type,
            aspect_ratio=round(aspect_ratio, 4),
            regions=summary_regions,
            cargo_region_id=cargo_region_id,
            cargo_columns=col_summaries,
            cargo_max_lines=cargo_max_lines,
            freight_region_id=freight_region_id,
            freight_columns=freight_cols,
            supports_rider_pages=True,
            rider_header_roles=sorted(rider_repeat_roles) or ["bl_number", "page_number", "vessel_voyage"],
        )
        gold_plan = ClerkExecutionPlan(
            clerk_convention=conv,
            cover_entries=cover_entries,
            cargo_blocks=cargo_blocks,
            freight_plan=freight_plan,
            rider_plan=rider_plan,
            free_stamps=[],
        )
        n_empty_boxes = sum(1 for ce in cover_entries if not ce.lines)
        gold_stats = {
            "n_fillable_boxes": len(cover_entries),
            "n_empty_boxes": n_empty_boxes,
            "n_cargo_blocks": len(cargo_blocks),
            "n_bottom_pinned_blocks": bottom_pinned_count,
            "n_span_blocks": sum(1 for b in cargo_blocks if b.layout_mode == "span_band"),
            "n_columnar_blocks": sum(1 for b in cargo_blocks if b.layout_mode == "columnar_row"),
            "n_cover_clerk_lines": n_clerk_lines,
            "n_rider_pages": len(rider_pages),
            "n_cover_containers": len(cover_ctrs),
            "n_rider_containers": len(rider_ctrs),
        }
        return ProjectedRealDocument(
            pdf_id=pdf_id,
            source_sha256=sha,
            isolation_group_id=str(
                doc_meta.get("isolation_group_id") or doc_meta.get("family_group_id") or pdf_id
            ),
            doc_type_hint=doc_type,
            n_pages=1 + len(rider_pages),
            cover_geometry=cover_geom,
            blank_summary=blank_summary,
            gold_plan=gold_plan,
            inferred_persona=persona,
            full_ocr_pages=tuple(full_ocr_pages),
            gold_stats=gold_stats,
        )

    def _project_cargo_blocks(
        self,
        *,
        cover: Mapping[str, Any],
        cargo_raw_region: Mapping[str, Any],
        cargo_box: tuple[float, float, float, float],
        col_geoms: Sequence[BlankColumnGeom],
        native_by_id: Mapping[int, dict[str, Any]],
    ) -> tuple[list[CargoBlock], int]:
        """Project real cargo_logical_records into columnar_row + span_band + bottom_pinned blocks."""
        _cx0, cy0, _cx1, cy1 = cargo_box
        ch = max(1e-4, cy1 - cy0)
        n_cols = len(col_geoms)

        def _col_span_for_box(bb: tuple[float, float, float, float]) -> tuple[int, int]:
            lx0, _, lx1, _ = bb
            lw = max(1e-4, lx1 - lx0)
            overlapped: list[int] = []
            for cg in col_geoms:
                ov = max(0.0, min(lx1, cg.x1) - max(lx0, cg.x0))
                if ov >= 0.18 * min(lw, max(1e-4, cg.x1 - cg.x0)) or ov >= 0.015:
                    overlapped.append(cg.col_idx)
            if not overlapped:
                # Nearest column by center
                cx = 0.5 * (lx0 + lx1)
                best = min(col_geoms, key=lambda g: abs(0.5 * (g.x0 + g.x1) - cx))
                return best.col_idx, best.col_idx
            return min(overlapped), max(overlapped)

        raw_recs = cover.get("cargo_logical_records") or []
        rec_items: list[tuple[float, float, CargoRecordType, list[dict[str, Any]]]] = []
        used_lids: set[int] = set()
        for rec in raw_recs:
            lids = [int(i) for i in (rec.get("line_ids") or [])]
            lines = [native_by_id[i] for i in lids if i in native_by_id]
            if not lines:
                continue
            used_lids.update(lids)
            rtype_raw = str(rec.get("record_type") or "clause")
            rtype: CargoRecordType = (
                rtype_raw
                if rtype_raw in ("goods_item", "container_row", "clause", "summary")
                else "clause"
            )  # type: ignore[assignment]
            y_min = min(ln["box"][1] for ln in lines)
            y_max = max(ln["box"][3] for ln in lines)
            rec_items.append((y_min, y_max, rtype, lines))

        # Catch any leftover cargo clerk lines not assigned to a logical record
        leftover = [
            native_by_id[int(i)]
            for i in (cargo_raw_region.get("clerk_line_ids") or [])
            if int(i) in native_by_id and int(i) not in used_lids
        ]
        if leftover:
            leftover.sort(key=lambda ln: (round(ln["box"][1], 3), ln["box"][0]))
            rec_items.append(
                (
                    min(ln["box"][1] for ln in leftover),
                    max(ln["box"][3] for ln in leftover),
                    "clause",
                    leftover,
                )
            )

        if not rec_items:
            return [], 0

        rec_items.sort(key=lambda it: it[0])

        # Detect clear bottom-pinned gap (matching our audit: gap >= 15% of cargo height & y_rel >= 65%)
        bottom_start_idx: int | None = None
        for idx in range(1, len(rec_items)):
            prev_ymax = max(r[1] for r in rec_items[:idx])
            curr_ymin = rec_items[idx][0]
            gap_rel = (curr_ymin - prev_ymax) / ch
            y_rel = (curr_ymin - cy0) / ch
            if gap_rel >= 0.15 and y_rel >= 0.65:
                bottom_start_idx = idx
                break

        blocks: list[CargoBlock] = []
        bottom_count = 0
        prev_ymax_seen = cy0
        for idx, (y_min, y_max, rtype, lines) in enumerate(rec_items):
            is_bottom = bottom_start_idx is not None and idx >= bottom_start_idx
            if is_bottom:
                bottom_count += 1
            gap_lines = 0
            if idx > 0 and not is_bottom:
                gap_rel = (y_min - prev_ymax_seen) / ch
                if gap_rel >= 0.055:
                    gap_lines = 2
                elif gap_rel >= 0.022:
                    gap_lines = 1
            prev_ymax_seen = max(prev_ymax_seen, y_max)

            # Classify each line's column span
            lines_sorted = sorted(lines, key=lambda ln: (round(ln["box"][1], 3), ln["box"][0]))
            spans = [_col_span_for_box(ln["box"]) for ln in lines_sorted]
            any_multi = any(s0 != s1 for s0, s1 in spans)

            if n_cols == 1 or (any_multi and (rtype in ("clause", "summary", "container_row") or len(lines_sorted) <= 4)):
                s_start = min(s0 for s0, _ in spans)
                s_end = max(s1 for _, s1 in spans)
                sx0 = col_geoms[s_start].x0
                sx1 = col_geoms[s_end].x1
                align = _infer_line_align(lines_sorted[0]["box"], sx0, sx1)
                blocks.append(
                    CargoBlock(
                        record_type=rtype,
                        layout_mode="span_band",
                        vertical_anchor="bottom_pinned" if is_bottom else "top_flow",
                        gap_lines_before=gap_lines,
                        span_col_start=s_start,
                        span_col_end=s_end,
                        span_lines=[ln["text"] for ln in lines_sorted],
                        span_align=align,
                    )
                )
            else:
                by_col: dict[int, list[dict[str, Any]]] = defaultdict(list)
                for ln, (s0, _) in zip(lines_sorted, spans, strict=True):
                    by_col[s0].append(ln)
                col_cells: list[ColumnCell] = []
                for c_idx in sorted(by_col):
                    clines = sorted(by_col[c_idx], key=lambda ln: (round(ln["box"][1], 3), ln["box"][0]))
                    cg = col_geoms[c_idx]
                    c_align = _infer_line_align(clines[0]["box"], cg.x0, cg.x1)
                    col_cells.append(
                        ColumnCell(
                            col_idx=c_idx,
                            lines=[ln["text"] for ln in clines],
                            align=c_align,
                        )
                    )
                if col_cells:
                    blocks.append(
                        CargoBlock(
                            record_type=rtype,
                            layout_mode="columnar_row",
                            vertical_anchor="bottom_pinned" if is_bottom else "top_flow",
                            gap_lines_before=gap_lines,
                            column_cells=col_cells,
                        )
                    )
        return blocks, bottom_count

    def sample_stratified_splits(
        self,
        *,
        n_train: int = 120,
        n_gepa_val: int = 32,
        n_dev_extra: int = 28,
        n_test: int = 80,
        seed: int = 20261227,
    ) -> dict[str, list[ProjectedRealDocument]]:
        """Project rich `extraction-12823` train bills and split by strictly disjoint carrier groups."""
        total_needed = n_train + n_gepa_val + n_dev_extra + n_test
        docs_by_pid = {
            str(d["pdf_id"]): d
            for d in _iter_jsonl(self.ext_dir / "documents.jsonl")
            if d.get("split") == "train"
        }
        props_by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in _iter_jsonl(self.ext_dir / "proposals.jsonl"):
            if p.get("split") == "train":
                pid = str(p.get("pdf_id"))
                if pid in docs_by_pid:
                    props_by_pid[pid].append(p)

        # Group rich candidates by isolation_group_id (max 2 docs per carrier group for diversity!)
        rng = random.Random(seed)
        group_to_pids: dict[str, list[str]] = defaultdict(list)
        for pid, plist in props_by_pid.items():
            plist.sort(key=lambda x: int(x.get("page_index") or 0))
            cov = plist[0]
            if cov.get("page_role") != "cover_bl" and int(cov.get("page_index") or 0) != 0:
                continue
            regs = cov.get("regions") or []
            roles_with_clerk = {
                r.get("semantic_role")
                for r in regs
                if r.get("clerk_line_ids") or r.get("mixed_line_ids")
            }
            if not ({"shipper", "consignee"} <= roles_with_clerk):
                continue
            if not cov.get("cargo_logical_records"):
                continue
            n_cl = sum(len(r.get("clerk_line_ids") or []) for r in regs)
            if n_cl < 15:
                continue
            grp = str(
                docs_by_pid[pid].get("isolation_group_id")
                or docs_by_pid[pid].get("family_group_id")
                or pid
            )
            group_to_pids[grp].append(pid)

        groups = sorted(group_to_pids.keys())
        rng.shuffle(groups)

        # Project at most 1 doc per group first, then a 2nd doc if needed, preserving strict group disjointness!
        projected_by_group: dict[str, list[ProjectedRealDocument]] = defaultdict(list)
        for cap_per_group in (1, 2):
            for grp in groups:
                if sum(len(v) for v in projected_by_group.values()) >= int(total_needed * 1.15):
                    break
                if len(projected_by_group[grp]) >= cap_per_group:
                    continue
                pids = list(group_to_pids[grp])
                rng.shuffle(pids)
                for pid in pids:
                    if any(d.pdf_id == pid for d in projected_by_group[grp]):
                        continue
                    proj = self._project_cover_and_riders(docs_by_pid[pid], props_by_pid[pid])
                    if proj is not None:
                        projected_by_group[grp].append(proj)
                        break

        # Assign entire carrier groups to disjoint splits!
        avail_groups = [g for g, docs in projected_by_group.items() if docs]
        rng.shuffle(avail_groups)

        splits: dict[str, list[ProjectedRealDocument]] = {
            "train": [],
            "gepa_val": [],
            "dev_extra": [],
            "test_unseen_carriers": [],
        }
        quotas = [
            ("test_unseen_carriers", n_test),
            ("gepa_val", n_gepa_val),
            ("dev_extra", n_dev_extra),
            ("train", n_train),
        ]
        used_groups: dict[str, set[str]] = {k: set() for k, _ in quotas}
        g_idx = 0
        for split_name, target_n in quotas:
            while len(splits[split_name]) < target_n and g_idx < len(avail_groups):
                grp = avail_groups[g_idx]
                g_idx += 1
                for doc in projected_by_group[grp]:
                    if len(splits[split_name]) < target_n:
                        splits[split_name].append(doc)
                        used_groups[split_name].add(grp)

        # Hard assert disjoint groups across ALL splits
        all_split_names = list(used_groups.keys())
        for i in range(len(all_split_names)):
            for j in range(i + 1, len(all_split_names)):
                ov = used_groups[all_split_names[i]] & used_groups[all_split_names[j]]
                if ov:
                    raise RuntimeError(f"Group overlap between {all_split_names[i]} and {all_split_names[j]}: {ov}")

        return splits


def extract_private_entity_terms(docs: Sequence[ProjectedRealDocument]) -> set[str]:
    """Extract distinctive private multi-word company names & alphanumeric IDs for the Privacy Firewall.

    Avoids single generic English/maritime words (which would false-positive on normal instructions)
    while strictly blocking any real company phrase, B/L or booking ID, ISO container ID, or email.
    """
    terms: set[str] = set()
    generic_business_words = {
        "SHIPPER", "CONSIGNEE", "NOTIFY", "PARTY", "CARRIER", "FREIGHT", "PREPAID", "COLLECT",
        "CONTAINER", "CONTAINERS", "SEAL", "SEALS", "PACKAGES", "CARTONS", "PALLETS", "DRUMS",
        "GROSS", "WEIGHT", "MEASUREMENT", "DESCRIPTION", "GOODS", "BILL", "LADING", "WAYBILL",
        "ORIGINAL", "ORIGINALS", "VESSEL", "VOYAGE", "PORT", "LOADING", "DISCHARGE", "DELIVERY",
        "RECEIPT", "MARKS", "NUMBERS", "TOTAL", "SAID", "CONTAIN", "CLEAN", "BOARD", "SHIPPED",
        "ISSUED", "SIGNED", "AGENT", "AGENCY", "AGENCIES", "COMPANY", "LIMITED", "TRADING",
        "LOGISTICS", "SHIPPING", "LINES", "LINE", "INTERNATIONAL", "GLOBAL", "GROUP", "CORP",
        "CORPORATION", "INCORPORATED", "SERVICES", "SERVICE", "SOLUTIONS", "PRODUCTS", "INDUSTRY",
        "INDUSTRIAL", "INDUSTRIES", "ENTERPRISE", "ENTERPRISES", "MATERIAL", "MATERIALS",
        "TRANSPORT", "TRANSPORTATION", "MARITIME", "OCEAN", "FORWARDING", "FORWARDER", "EXPORT",
        "EXPORTS", "IMPORT", "IMPORTS", "COMMERCIAL", "EQUIPMENT", "TERMINAL", "OVERSEAS",
        "NATIONAL", "GENERAL", "STANDARD", "SYSTEMS", "SUPPLY", "CHAIN", "MANAGEMENT", "HOLDINGS",
        "CHEMICAL", "CHEMICALS", "TEXTILE", "TEXTILES", "ELECTRIC", "ELECTRONICS",
        "ENGINEERING", "MANUFACTURING", "DISTRIBUTION", "EXPRESS", "CARGO", "WORLDWIDE",
        "STREET", "ROAD", "AVENUE", "FLOOR", "BUILDING", "SUITE", "DISTRICT", "PARK", "CENTER",
        "CHINA", "INDIA", "GERMANY", "UNITED", "STATES", "KINGDOM", "NETHERLANDS", "SINGAPORE",
        "KOREA", "JAPAN", "VIETNAM", "TURKEY", "ITALY", "SPAIN", "FRANCE", "BRAZIL", "MEXICO",
        "CANADA", "AUSTRALIA", "BELGIUM", "POLAND", "SHANGHAI", "NINGBO", "SHENZHEN", "QINGDAO",
        "ROTTERDAM", "HAMBURG", "ANTWERP", "BUSAN", "DUBAI", "MUMBAI", "HOUSTON", "SAVANNAH",
        "RELEASE", "TELEX", "SURRENDER", "TERMS", "CONDITIONS", "CARRIAGE", "DOCUMENT", "ORDER",
        "NEGOTIABLE", "COMBINED", "MULTIMODAL", "PARTICULARS", "FURNISHED", "CHARGES", "PAYABLE",
    }
    for doc in docs:
        for entry in doc.gold_plan.cover_entries:
            reg_role = next(
                (r.semantic_role for r in doc.blank_summary.regions if r.region_id == entry.region_id),
                "",
            )
            joined = " ".join(entry.lines)
            for m in _ISO_CONTAINER_RE.findall(joined.upper()):
                terms.add(m.replace(" ", ""))
            for m in _EMAIL_RE.findall(joined):
                terms.add(m.lower())
            if reg_role in ("bl_number", "booking_ref"):
                for tok in re.findall(r"[A-Z0-9]{8,}", joined.upper()):
                    if any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok):
                        terms.add(tok)
            if reg_role in ("shipper", "consignee", "notify", "forwarding_agent", "delivery_agent") and entry.lines:
                # Require distinctive multi-word company phrase (>= 12 chars, >= 2 non-generic words!)
                comp = re.sub(r"[^A-Z0-9 ]+", " ", entry.lines[0].upper()).strip()
                distinctive = [
                    w
                    for w in comp.split()
                    if len(w) >= 4 and w.isalpha() and w not in generic_business_words
                ]
                if len(distinctive) >= 2:
                    phrase = " ".join(distinctive[:2])
                    if len(phrase) >= 12:
                        terms.add(phrase)
    return terms
