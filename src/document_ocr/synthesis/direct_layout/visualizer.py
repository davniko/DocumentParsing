"""Visual OCR-box renderer for inspecting synthetic B/L templates and descendants as PNGs.

Draws pixel-accurate PaddleOCR bounding boxes and text onto a clean page canvas, color-coding
semantic zones (Header/B/L, Parties/Contacts, Route/Vessel, Containers/Seals, Goods/Weights,
Auxiliary/Marks/VAT/Freight, Boilerplate) plus an optional dashed horizontal Zone-Mix seam so
visual quality, margins, headers, and cross-seam alignment can be audited directly.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

_ALNUM_RE = re.compile(r"[^a-z0-9]")
_AUX_RE = re.compile(
    r"\b(?:VAT|TAX\s*ID|EORI|ACID|MARKS|N/M|FREIGHT|PREPAID|COLLECT|BOOKING|INVOICE|"
    r"P/C\s*NO|L/C\s*NO|TEL|FAX|EMAIL|CONTRACT|HS\s*CODE|TARIFF|CY/CY|FCL)\b",
    re.I,
)

# RGB border + subtle fill colors per visual category
_PALETTE: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "header_bl": ((25, 118, 210), (227, 242, 253)),
    "parties": ((46, 125, 50), (232, 245, 233)),
    "route": ((0, 131, 143), (224, 247, 250)),
    "containers": ((230, 81, 0), (255, 243, 224)),
    "goods": ((123, 31, 162), (243, 229, 245)),
    "dates_footer": ((198, 40, 40), (255, 235, 238)),
    "auxiliary": ((180, 120, 0), (255, 248, 225)),
    "boilerplate": ((195, 200, 208), (249, 250, 252)),
}


def _norm_alnum(text: str) -> str:
    return _ALNUM_RE.sub("", text.lower())


def _resolve_font_path() -> str | None:
    for candidate in (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ):
        if candidate.exists():
            return str(candidate)
    return None


def _build_zone_needles(target: dict[str, Any]) -> list[tuple[str, str]]:
    if "documentPatch" in target:
        target = target["documentPatch"]
    needles: list[tuple[str, str]] = []

    def _add(cat: str, val: Any, *, max_chars: int | None = None) -> None:
        if val is None:
            return
        raw = str(val)[:max_chars] if max_chars else str(val)
        n = _norm_alnum(raw)
        if len(n) >= 3:
            needles.append((cat, n))

    _add("header_bl", target.get("billOfLadingNumber"))
    _add("header_bl", target.get("masterBillOfLadingNumber"))
    parties = target.get("parties") or {}
    for role in ("shipper", "consignee", "deliveryAgent", "forwardingAgent"):
        p = parties.get(role)
        if isinstance(p, dict):
            _add("parties", p.get("name"))
            _add("parties", p.get("addressLine"), max_chars=24)
    for np_item in parties.get("notifyParties") or []:
        if isinstance(np_item, dict):
            _add("parties", np_item.get("name"))
            _add("parties", np_item.get("addressLine"), max_chars=24)
    route = target.get("route") or {}
    for rk in ("placeOfReceipt", "portOfLoading", "portOfDischarge", "placeOfDelivery"):
        loc = route.get(rk)
        if isinstance(loc, dict):
            _add("route", loc.get("name"))
    tr = target.get("transport") or {}
    _add("route", tr.get("vesselName"))
    _add("route", tr.get("voyageNumber"))
    for ctr in target.get("containerInformation") or []:
        _add("containers", ctr.get("equipmentIdentifier"))
        for seal in ctr.get("sealNumbers") or []:
            _add("containers", seal)
    for g in target.get("goodsItemDetails") or []:
        _add("goods", g.get("description"), max_chars=26)
        for hs in g.get("harmonizedSystemCodes") or []:
            _add("goods", hs)
    _add("dates_footer", target.get("issueDate"))
    _add("dates_footer", target.get("shippedOnBoardDate"))
    if isinstance(target.get("placeOfIssue"), dict):
        _add("dates_footer", target["placeOfIssue"].get("name"))
    return needles


def _classify_region(text: str, needles: list[tuple[str, str]]) -> str:
    na = _norm_alnum(text)
    for cat, needle in needles:
        if needle in na:
            return cat
    if _AUX_RE.search(text):
        return "auxiliary"
    return "boilerplate"


def render_page_image(
    rec: dict[str, Any],
    *,
    page_index: int = 0,
    canvas_width: int = 920,
    header_title: str = "",
) -> Image.Image:
    """Render one PaddlePage into a readable, color-annotated PIL Image."""

    page = rec["pages"][page_index]
    pw, ph = float(page["width"]), float(page["height"])
    scale = canvas_width / max(pw, 1.0)
    page_h_px = round(ph * scale)
    banner_h = 54
    legend_h = 26
    img = Image.new("RGB", (canvas_width, banner_h + page_h_px + legend_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_path = _resolve_font_path()
    font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

    def _font(px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        px = max(7, min(22, px))
        if px not in font_cache:
            font_cache[px] = (
                ImageFont.truetype(font_path, px) if font_path else ImageFont.load_default()
            )
        return font_cache[px]

    # Top title banner
    draw.rectangle([0, 0, canvas_width, banner_h], fill=(24, 32, 46))
    title = header_title or f"{rec['documentId']}  |  Page {page_index + 1}/{len(rec['pages'])}"
    draw.text((12, 8), title[:115], fill=(245, 248, 252), font=_font(13))
    seam_audit = rec.get("seamAudit") or {}
    sub = (
        f"regions={len(page['regions'])}  pages={len(rec['pages'])}  "
        f"seam_y={seam_audit.get('seamYNorm', '-')}  "
        f"h_ratio={seam_audit.get('fontHeightRatio', '-')}  "
        f"x_scale={seam_audit.get('marginScaleX', '-')}"
    )
    draw.text((12, 30), sub, fill=(176, 200, 224), font=_font(11))

    # Page canvas border
    draw.rectangle(
        [0, banner_h, canvas_width - 1, banner_h + page_h_px - 1],
        outline=(180, 186, 196),
        width=1,
    )

    needles = _build_zone_needles(rec.get("target") or {})
    for reg in page["regions"]:
        x1, y1, x2, y2 = (
            reg["box"][0] * scale,
            banner_h + reg["box"][1] * scale,
            reg["box"][2] * scale,
            banner_h + reg["box"][3] * scale,
        )
        cat = _classify_region(str(reg["text"]), needles)
        border_rgb, fill_rgb = _PALETTE[cat]
        draw.rectangle(
            [x1, y1, max(x1 + 2, x2), max(y1 + 2, y2)], fill=fill_rgb, outline=border_rgb
        )
        box_h = max(y2 - y1, 6.0)
        fnt = _font(int(box_h * 0.82))
        txt = str(reg["text"])
        # Clip display string softly to fit inside box width for clean legibility.
        approx_chars = max(3, int((x2 - x1) / max(box_h * 0.44, 3.0)))
        if len(txt) > approx_chars + 2:
            txt = txt[: max(1, approx_chars)] + "…"
        text_rgb = (25, 28, 34) if cat != "boilerplate" else (95, 102, 114)
        draw.text((x1 + 2, y1 + 0.5), txt, fill=text_rgb, font=fnt)

    # Dashed cyan Zone-Mix seam line on page 0
    if page_index == 0 and seam_audit.get("seamYNorm") is not None:
        sy = banner_h + float(seam_audit["seamYNorm"]) * page_h_px
        for sx in range(4, canvas_width - 4, 14):
            draw.line([(sx, sy), (min(sx + 8, canvas_width - 4), sy)], fill=(0, 172, 193), width=2)
        draw.text(
            (canvas_width - 150, max(banner_h + 2, sy - 13)),
            "ZONE-MIX SEAM",
            fill=(0, 131, 143),
            font=_font(10),
        )

    # Bottom color legend
    ly = banner_h + page_h_px + 5
    lx = 10
    for lbl, (brgb, frgb) in _PALETTE.items():
        draw.rectangle([lx, ly + 2, lx + 12, ly + 14], fill=frgb, outline=brgb)
        draw.text((lx + 16, ly + 1), lbl, fill=(50, 55, 65), font=_font(10))
        lx += 16 + len(lbl) * 6 + 14

    return img


def render_descendant_pair_sheet(
    *,
    descendant_1: dict[str, Any],
    descendant_2: dict[str, Any],
    template_label: str,
    out_path: Path,
    page_index: int = 0,
    per_page_width: int = 820,
) -> Path:
    """Render Descendant 1 and Descendant 2 of the SAME hybrid template side-by-side as one PNG."""

    img1 = render_page_image(
        descendant_1,
        page_index=page_index,
        canvas_width=per_page_width,
        header_title=f"{template_label} — DESCENDANT 1 ({descendant_1['documentId']})",
    )
    img2 = render_page_image(
        descendant_2,
        page_index=page_index,
        canvas_width=per_page_width,
        header_title=f"{template_label} — DESCENDANT 2 ({descendant_2['documentId']})",
    )
    gap = 18
    total_w = img1.width + img2.width + gap
    total_h = max(img1.height, img2.height)
    sheet = Image.new("RGB", (total_w, total_h), (236, 240, 245))
    sheet.paste(img1, (0, 0))
    sheet.paste(img2, (img1.width + gap, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG", optimize=True)
    return out_path
