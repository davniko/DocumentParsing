"""Unified Intermediate Representation (OcrLayoutBlueprint) & deterministic OCR-box realizer.

Every direct OCR-region template generator (Zone-Mix, Parametric Grammar, LLM-DSL, or
learned Macro-LayoutFlow / NDN) emits an `OcrLayoutBlueprint`. The realizer deterministically
lays out wrapped text lines into collision-free `PaddlePage` rectangles using measured glyph
widths, applies optional calibrated OCR box noise and v2 affine jitter, and runs fail-closed
Gate 0 structural and target-grounding checks.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from document_ocr.hashing import canonical_json_bytes
from document_ocr.label_schemas.bill_of_lading_r34 import BillOfLadingR34DirectTarget
from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion, serialize, validate
from document_ocr.spatial_inputs.paddle_layout_jitter import (
    PaddleLayoutJitterPolicy,
    apply_paddle_layout_jitter,
    pages_to_dicts,
)
from document_ocr.synthesis.direct_layout.ocr_noise import (
    PaddleOcrBoxNoisePolicy,
    apply_paddle_ocr_box_noise,
)
from document_ocr.synthesis.paddle_reflow import rectangle_order

_ALNUM_RE = re.compile(r"[^a-z0-9]")


def _norm_alnum(text: str) -> str:
    return _ALNUM_RE.sub("", text.lower())


class OcrTableColumnSpec(BaseModel):
    """Column track inside a tabular OCR macro-zone (normalized 0..1 coordinates)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    header_text: str | None = None
    x1: float = Field(ge=0.0, lt=1.0)
    x2: float = Field(gt=0.0, le=1.0)
    align: Literal["left", "right", "center"] = "left"


class OcrZoneSpec(BaseModel):
    """Typed rectangular macro-zone on a page (normalized 0..1 coordinates)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    zone_id: str
    zone_type: Literal[
        "title",
        "header_bl",
        "party_shipper",
        "party_consignee",
        "party_notify",
        "party_second_notify",
        "party_delivery_agent",
        "party_forwarding_agent",
        "route_cell",
        "cargo_table",
        "container_rider",
        "freight_distractor",
        "legal_clause",
        "footer_issue",
        "stamp",
        "boilerplate",
    ]
    x1: float = Field(ge=0.0, lt=1.0)
    y1: float = Field(ge=0.0, lt=1.0)
    x2: float = Field(gt=0.0, le=1.0)
    y2: float = Field(gt=0.0, le=1.0)
    caption: str | None = None
    inline_caption: bool = False
    line_height_norm: float = Field(default=0.0092, gt=0.003, le=0.04)
    line_pitch_ratio: float = Field(default=1.22, ge=1.0, le=2.5)
    lines: tuple[str, ...] = ()
    columns: tuple[OcrTableColumnSpec, ...] = ()
    table_rows: tuple[tuple[str, ...], ...] = ()


class OcrPageSpec(BaseModel):
    """One logical page in an OcrLayoutBlueprint."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page_index: int = Field(ge=0)
    width: float = Field(default=1654.0, gt=100.0)
    height: float = Field(default=2339.0, gt=100.0)
    zones: tuple[OcrZoneSpec, ...] = ()


class OcrLayoutBlueprint(BaseModel):
    """Hashable, generator-agnostic IR for a multi-page direct OCR-region B/L layout."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    archetype: str
    generator: str
    document_id: str
    pages: tuple[OcrPageSpec, ...] = Field(min_length=1)


def _wrap_text_to_width(
    text: str,
    *,
    max_width_px: float,
    char_width_px: float,
) -> list[str]:
    """Deterministic glyph-budget line wrapping preserving all non-whitespace tokens."""

    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    max_chars = max(8, int(max_width_px / max(char_width_px, 1.0)))
    if len(cleaned) <= max_chars:
        return [cleaned]
    words = cleaned.split(" ")
    lines: list[str] = []
    cur = ""
    for word in words:
        trial = f"{cur} {word}".strip() if cur else word
        if len(trial) <= max_chars:
            cur = trial
            continue
        if cur:
            lines.append(cur)
        # Keep indivisible tokens (container IDs, numbers, long codes) intact when reasonable.
        if len(word) <= max_chars:
            cur = word
        else:
            pos = 0
            while pos < len(word):
                lines.append(word[pos : pos + max_chars])
                pos += max_chars
            cur = ""
    if cur:
        lines.append(cur)
    return lines


def _place_line_box(
    *,
    text: str,
    x1_px: float,
    x2_limit_px: float,
    y1_px: float,
    height_px: float,
    char_width_px: float,
    align: Literal["left", "right", "center"] = "left",
    page_width: float,
    page_height: float,
) -> tuple[float, float, float, float]:
    est_w = max(8.0, min(x2_limit_px - x1_px, len(text) * char_width_px))
    if align == "right":
        bx2 = min(page_width - 2.0, x2_limit_px)
        bx1 = max(x1_px, bx2 - est_w)
    elif align == "center":
        mid = 0.5 * (x1_px + x2_limit_px)
        bx1 = max(x1_px, mid - 0.5 * est_w)
        bx2 = min(x2_limit_px, bx1 + est_w)
    else:
        bx1 = max(2.0, x1_px)
        bx2 = min(page_width - 2.0, max(bx1 + 4.0, bx1 + est_w))
    by1 = max(2.0, min(page_height - height_px - 2.0, y1_px))
    by2 = min(page_height - 1.0, by1 + height_px)
    return (round(bx1, 3), round(by1, 3), round(bx2, 3), round(by2, 3))


def verify_target_grounding(
    raw_text: str,
    target: dict[str, Any],
    *,
    pages: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Gate 0/B check: verify critical target leaf values are grounded in realized OCR text.

    When `pages` with region coordinates are provided, also checks column-coherent vertical
    streams so multi-line wrapped names/descriptions in multi-column B/L tables are not
    falsely flagged as ungrounded due to cross-column OCR reading-order interleaving.
    """

    haystacks = [_norm_alnum(raw_text)]
    if pages:
        for pg in pages:
            pw = max(float(pg.get("width") or 1000.0), 1.0)
            regs = [r for r in (pg.get("regions") or []) if str(r.get("text") or "").strip()]
            if not regs:
                continue
            # Build 4 overlapping horizontal column bands so narrow wrapped columns join cleanly
            bands = [(0.0, 0.55), (0.45, 1.01), (0.0, 0.38), (0.28, 0.72), (0.62, 1.01)]
            for bx1, bx2 in bands:
                band_txts = []
                for rg in regs:
                    bb = rg.get("box") or rg.get("bbox")
                    if isinstance(bb, (list, tuple)) and len(bb) >= 4:
                        cx = 0.5 * (float(bb[0]) + float(bb[2]))
                        cx_n = cx / pw if cx > 1.5 else cx
                        if bx1 <= cx_n <= bx2:
                            band_txts.append(str(rg.get("text") or ""))
                if band_txts:
                    haystacks.append(_norm_alnum(" ".join(band_txts)))
    missing: list[str] = []

    def _req(path: str, val: Any) -> None:
        if val is None:
            return
        needle = _norm_alnum(str(val))
        if len(needle) < 3:
            return
        if any(needle in hs for hs in haystacks):
            return
        # Fallback for narrow 3+ line column wraps where all constituent words (>=3 chars) survive
        words = [w for w in re.findall(r"[A-Za-z0-9]{3,}", str(val).upper())]
        if len(words) >= 2 and all(w in haystacks[0] for w in words):
            return
        missing.append(f"{path}:{val}")

    _req("billOfLadingNumber", target.get("billOfLadingNumber"))
    _req("originalBillOfLadingNumber", target.get("originalBillOfLadingNumber"))
    _req("masterBillOfLadingNumber", target.get("masterBillOfLadingNumber"))
    _req("bookingNumber", target.get("bookingNumber"))
    parties = target.get("parties") or {}
    for role in ("shipper", "consignee", "deliveryAgent", "forwardingAgent"):
        party = parties.get(role)
        if isinstance(party, dict):
            _req(f"parties.{role}.name", party.get("name"))
    for n_idx, nparty in enumerate(parties.get("notifyParties") or []):
        if isinstance(nparty, dict) and nparty.get("name"):
            _req(f"parties.notifyParties[{n_idx}].name", nparty.get("name"))
    route = target.get("route") or {}
    for k in ("portOfLoading", "portOfDischarge", "placeOfReceipt", "placeOfDelivery"):
        loc = route.get(k)
        if isinstance(loc, dict):
            _req(f"route.{k}.name", loc.get("name"))
    transport = target.get("transport") or {}
    if isinstance(transport, dict):
        _req("transport.vesselName", transport.get("vesselName"))
        _req("transport.voyageNumber", transport.get("voyageNumber"))
        _req("transport.vesselImoNumber", transport.get("vesselImoNumber"))
    place_of_issue = target.get("placeOfIssue")
    if isinstance(place_of_issue, dict):
        _req("placeOfIssue.name", place_of_issue.get("name"))
    elif isinstance(place_of_issue, str):
        _req("placeOfIssue", place_of_issue)
    for idx, ctr in enumerate(target.get("containerInformation") or []):
        _req(f"container[{idx}].equipmentIdentifier", ctr.get("equipmentIdentifier"))
        for s_idx, seal in enumerate(ctr.get("sealNumbers") or []):
            _req(f"container[{idx}].seal[{s_idx}]", seal)
    for idx, goods in enumerate(target.get("goodsItemDetails") or []):
        desc = str(goods.get("description") or "")
        if desc:
            _req(f"goods[{idx}].description_head", desc[:28])
    return missing


def realize_blueprint(
    blueprint: OcrLayoutBlueprint,
    *,
    target: dict[str, Any],
    ocr_noise_policy: PaddleOcrBoxNoisePolicy | None = None,
    jitter_policy: PaddleLayoutJitterPolicy | None = None,
    validate_target_schema: bool = True,
) -> dict[str, Any]:
    """Compile an OcrLayoutBlueprint into a validated PaddlePage document + Gate 0 receipt."""

    if validate_target_schema:
        BillOfLadingR34DirectTarget.model_validate_json(canonical_json_bytes(target), strict=True)

    built_pages: list[PaddlePage] = []
    for pspec in blueprint.pages:
        pw, ph = float(pspec.width), float(pspec.height)
        regions: list[PaddleRegion] = []

        for zone in pspec.zones:
            zx1 = zone.x1 * pw
            zx2 = zone.x2 * pw
            zy1 = zone.y1 * ph
            zy2 = zone.y2 * ph
            line_h = zone.line_height_norm * ph
            pitch = line_h * zone.line_pitch_ratio
            # Empirical average character width ~0.54 * line height on standard B/L sans/mono fonts.
            char_w = line_h * 0.54
            cursor_y = zy1

            # 1. Tabular zone (multi-column header + aligned rows)
            if zone.columns:
                header_h = line_h * 0.92
                has_hdr = any(col.header_text for col in zone.columns)
                if has_hdr:
                    for col in zone.columns:
                        if not col.header_text:
                            continue
                        cx1, cx2 = col.x1 * pw, col.x2 * pw
                        box = _place_line_box(
                            text=col.header_text,
                            x1_px=cx1,
                            x2_limit_px=cx2,
                            y1_px=cursor_y,
                            height_px=header_h,
                            char_width_px=header_h * 0.52,
                            align=col.align,
                            page_width=pw,
                            page_height=ph,
                        )
                        regions.append(PaddleRegion(0, col.header_text, box))
                    cursor_y += header_h * 1.45

                for row in zone.table_rows:
                    max_lines_in_row = 1
                    for col, cell_text in zip(zone.columns, row, strict=False):
                        if not cell_text or not cell_text.strip():
                            continue
                        cx1, cx2 = col.x1 * pw, col.x2 * pw
                        wrapped = _wrap_text_to_width(
                            cell_text,
                            max_width_px=max(20.0, cx2 - cx1),
                            char_width_px=char_w,
                        )
                        max_lines_in_row = max(max_lines_in_row, len(wrapped))
                        for w_idx, w_line in enumerate(wrapped):
                            ly = cursor_y + w_idx * pitch
                            if ly + line_h > ph - 4.0:
                                break
                            box = _place_line_box(
                                text=w_line,
                                x1_px=cx1,
                                x2_limit_px=cx2,
                                y1_px=ly,
                                height_px=line_h,
                                char_width_px=char_w,
                                align=col.align,
                                page_width=pw,
                                page_height=ph,
                            )
                            regions.append(PaddleRegion(0, w_line, box))
                    cursor_y += max_lines_in_row * pitch + line_h * 0.25
                    if cursor_y + line_h > zy2:
                        break
                continue

            # 2. Textual / key-value zone
            lines_to_render = list(zone.lines)
            if zone.caption:
                if zone.inline_caption and lines_to_render:
                    lines_to_render[0] = f"{zone.caption} {lines_to_render[0]}"
                else:
                    cap_h = line_h * 0.88
                    cap_box = _place_line_box(
                        text=zone.caption,
                        x1_px=zx1,
                        x2_limit_px=zx2,
                        y1_px=cursor_y,
                        height_px=cap_h,
                        char_width_px=cap_h * 0.52,
                        page_width=pw,
                        page_height=ph,
                    )
                    regions.append(PaddleRegion(0, zone.caption, cap_box))
                    cursor_y += cap_h * 1.25

            for raw_line in lines_to_render:
                if not raw_line or not raw_line.strip():
                    continue
                wrapped = _wrap_text_to_width(
                    raw_line,
                    max_width_px=max(24.0, zx2 - zx1),
                    char_width_px=char_w,
                )
                for w_line in wrapped:
                    if cursor_y + line_h > zy2:
                        break
                    box = _place_line_box(
                        text=w_line,
                        x1_px=zx1,
                        x2_limit_px=zx2,
                        y1_px=cursor_y,
                        height_px=line_h,
                        char_width_px=char_w,
                        page_width=pw,
                        page_height=ph,
                    )
                    regions.append(PaddleRegion(0, w_line, box))
                    cursor_y += pitch

        ordered = rectangle_order(regions)
        built_pages.append(PaddlePage(pspec.page_index, pw, ph, tuple(ordered)))

    pages_tuple = tuple(built_pages)
    validate(pages_tuple)

    noise_receipt: dict[str, Any] | None = None
    if ocr_noise_policy is not None:
        pages_tuple, noise_receipt = apply_paddle_ocr_box_noise(
            pages_tuple, policy=ocr_noise_policy, identity=blueprint.document_id
        )

    jitter_receipt: dict[str, Any] | None = None
    if jitter_policy is not None:
        pages_tuple, jitter_receipt = apply_paddle_layout_jitter(
            pages_tuple, policy=jitter_policy, identity=blueprint.document_id
        )

    raw_text = serialize(pages_tuple, geometry="none")
    missing_grounding = verify_target_grounding(raw_text, target)
    if missing_grounding:
        raise ValueError(
            f"Gate 0 grounding failure on {blueprint.document_id}: {missing_grounding[:6]}"
        )

    return {
        "documentId": blueprint.document_id,
        "generator": blueprint.generator,
        "archetype": blueprint.archetype,
        "pages": pages_to_dicts(pages_tuple),
        "joinedRawText": raw_text,
        "positionedText": serialize(pages_tuple, geometry="centroid"),
        "target": target,
        "ocrNoise": noise_receipt,
        "layoutJitter": jitter_receipt,
    }
