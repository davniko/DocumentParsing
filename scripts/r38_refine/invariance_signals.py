"""Private predicates on original, development-only observations.

A disjoint set of observed equipment or a different labeled reference supports
contrast. Neither proves shipment identity. A repeated address, quantity or
copy mark can be exact across many bills. Never export extracted strings,
derive a reusable caption, or infer ownership here.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from document_ocr.label_schemas.mpci_bill_of_lading import iso6346_expected_check_digit
from scripts.r38_supervision import vectors_native
from scripts.r38_supervision.store import check, sha

# Keep original Unicode offsets. Even normalization to uppercase can change
# lengths, so apply it only after matching ASCII identifiers.
_EQUIPMENT = re.compile(
    r"(?<![A-Z0-9])([A-Z]{3}[UJZ])[- ]?([0-9]{6})[- ]?([0-9])(?![A-Z0-9])",
    re.ASCII | re.I,
)
_BILL = re.compile(
    r"\s*(?:B\s*/?\s*L|BILL\s*OF\s*LADING|SEA\s*WAYBILL|WAYBILL)"
    r"\s*(?:NO\.?|NUMBER|#)\s*[:.]?\s*",
    re.ASCII | re.I,
)
# Narrow whole-line vocabulary used to prioritize repeated generic headings
# for a reviewer. No suffix text, optional digits or partial prefix acceptance.
_HEADING = re.compile(
    r"\s*(?:shipper|consignee|notify(?: party)?|delivery agent|forwarding agent|"
    r"pre[- ]?carriage|place of receipt|(?:ocean )?vessel|voyage|port of loading|"
    r"port of discharge|place of delivery|final destination|marks(?: and numbers)?|"
    r"packages|description of goods|gross weight|measurement|freight|"
    r"place and date of issue|number of originals|booking no\.?)\s*[:.]?\s*",
    re.ASCII | re.I,
)
# Explicit labels can be fused to other content. Bare fractions remain
# ambiguous even if their digits happen to fit the selected occurrence order.
_COUNTER = re.compile(
    r"(?<!\w)(?:page|pg)\.?\s*[:#-]?\s*([0-9]+)"
    r"(?:\s*(?:/|of)\s*([0-9]+))?(?!\w)",
    re.I,
)
_FRACTION = re.compile(r"\s*([0-9]+)\s*(?:/|of)\s*([0-9]+)\s*", re.I)


def counters(page):
    """Report numeric spans and independent sequence checks without supplying values."""
    result = []
    for line in page["ocr_lines"]:
        text = line["text"]
        bare = _FRACTION.fullmatch(text)
        for m in [bare] if bare else _COUNTER.finditer(text):
            spans = [m.span(1)]
            if m[2]:
                spans.append(m.span(2))
            # Compare strings so even a long digit run remains a negative
            # observation. Local annex numbering can differ legitimately.
            result.append(
                dict(
                    native_idx=line["native_idx"],
                    syntax="bare_fraction" if bare else "page_label",
                    standalone=text.strip() == m[0].strip(),
                    numeric_spans=spans,
                    span=m.span(),
                    ordinal_matches=m[1].lstrip("0") == str(page["page_index"] + 1),
                    total_matches=m[2].lstrip("0") == str(page["n_pages"]) if m[2] else None,
                )
            )
    return result


def _reference(page):
    """Conservative candidate beneath one explicit bill-number label on the face.

    Use the label as the ruler. Require its horizontal span to contain the
    value's left edge and the next line to fit within the one-line entry area
    (up to three label heights of gap, including intervening vertical padding).
    Restrict to a standalone mixed identifier with a serial of at least four
    digits. Ambiguity at any label or value suppresses this signal.
    """
    lines = page["ocr_lines"]
    labels = [r for r in lines if _BILL.fullmatch(r["text"])]
    if len(labels) != 1:
        return None
    label = labels[0]
    x, y, u, v = label["box_raw"]
    below = []
    for r in lines:
        left, top, *_ = r["box_raw"]
        if x <= left <= u and 0 <= top - v <= 3 * (v - y) and r["text"].strip():
            below.append(r)
    if len(below) != 1:
        return None
    row = below[0]
    value = row["text"].strip()
    if not (
        re.fullmatch("[a-zA-Z0-9]+", value)
        and re.search("[a-zA-Z]", value)
        and len(re.findall("[0-9]", value)) >= 4
    ):
        return None
    return value.upper(), dict(label=label["native_idx"], value=row["native_idx"])


@dataclass
class Witness:
    equipment: dict
    reference: tuple | None
    content: str

    def citations(self):
        return dict(
            equipment=list(self.equipment.values()),
            bill=self.reference[1] if self.reference else None,
        )


def witness(face, pages):
    """Cite the first exact occurrence per checksum-valid code in the packet."""
    equipment = {}
    content = []
    for key, page in pages:
        if page["role"] not in ("F", "R"):
            continue
        for line in page["ocr_lines"]:
            content.append(re.sub("[^a-zA-Z0-9]", "", line["text"]).upper())
            for found in _EQUIPMENT.finditer(line["text"]):
                body = found[1].upper() + found[2]
                if iso6346_expected_check_digit(body) == int(found[3]):
                    equipment.setdefault(
                        body + found[3],
                        dict(page=key, native_idx=line["native_idx"], span=found.span()),
                    )
    return Witness(equipment, _reference(face), "\n".join(content))


def _one_edit(a, b):
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) <= 1
    if len(a) > len(b):
        a, b = b, a
    i = next((i for i, x in enumerate(a) if b[i] != x), len(a))
    return a[i:] == b[i + 1 :]


def contrast(a, b):
    """Veto common identifiers even if a separate signal would pass."""
    if a.equipment.keys() & b.equipment.keys():
        return []
    if any(w.reference and w.reference[0] in peer.content for w, peer in ((a, b), (b, a))):
        return []
    signals = []
    if a.equipment and b.equipment:
        signals.append("disjoint_observed_equipment")
    if a.reference and b.reference and not _one_edit(a.reference[0], b.reference[0]):
        signals.append("different_labeled_references")
    return signals


def _caption(text):
    return bool(_BILL.fullmatch(text) or _HEADING.fullmatch(text))


@dataclass
class Line:
    index: int
    text: str
    box: tuple
    landmark: bool

    @property
    def caption(self):
        return _caption(self.text)


def positions(page):
    """Use only unambiguous original line starts and heights. Never realign by OCR."""
    lines = [r for r in page["ocr_lines"] if r["text"].strip()]
    frequency = Counter(r["text"] for r in lines)
    groups = defaultdict(list)
    for r in lines:
        box = tuple(r["box_raw"])
        text = r["text"]
        # Unique, alphabetic whole lines only for registration. Avoid
        # single-glyph marks, counters and identifiers as tie points.
        landmark = (
            frequency[text] == 1
            and re.fullmatch(r"[a-zA-Z ./,()&:'-]+", text)
            and sum(c.isalpha() for c in text) >= 4
        )
        groups[box[0], box[1], box[3]].append(Line(r["native_idx"], text, box, bool(landmark)))
    return {k: rows[0] for k, rows in groups.items() if len(rows) == 1}


def shared(left, right):
    for pos, a in left.items():
        b = right.get(pos)
        if b:
            x, y, v = pos
            yield a, b, (x, y, min(a.box[2], b.box[2]), v)


def landmarks(left, right, width, height, inks=None):
    """Require independent spatial support even after withholding a queried line.

    Each page quadrant needs two distinct line observations. Removing one
    leaves a separate witness in each quadrant. No fitted alignment or scaling.
    """
    points = defaultdict(list)
    for a, b, box in shared(left, right):
        if not (a.landmark and b.landmark and a.box == b.box and a.text == b.text):
            continue
        if inks and not (inks[0][box] and inks[0][box] == inks[1][box]):
            continue
        points[2 * box[0] >= width, 2 * box[1] >= height].append((a.index, b.index))
    if len(points) != 4 or min(map(len, points.values())) < 2:
        return []
    return sorted(item for group in points.values() for item in group)


def patches(image, boxes):
    """Exact decoded BGR crop agreement. Never persist image or content hashes."""
    result = {}
    for x, y, u, v in boxes:
        check(0 <= x < u <= image.shape[1] and 0 <= y < v <= image.shape[0], "Bad original crop")
        crop = image[y:v, x:u]
        result[x, y, u, v] = sha(crop.tobytes()) if np.any(crop != crop[0, 0]) else None
    return result


def compare(left, right, ink_a, ink_b):
    """Keep lexical and raster disagreements apart. Unequal widths use common ink only."""
    findings = defaultdict(list)
    for a, b, box in shared(left, right):
        h, k = ink_a[box], ink_b[box]
        if not h or not k:
            continue
        exact = a.box == b.box
        if exact and h == k:
            if a.text != b.text:
                outcome = "ocr_disagreement"
            elif a.caption:
                outcome = "repeated_caption_candidate"
            else:
                outcome = "repeated_print"
        elif h != k:
            if "".join(a.text.split()).casefold() != "".join(b.text.split()).casefold():
                outcome = "changed_print" if exact else "changed_overlap"
            else:
                outcome = "ink_change"
        else:
            continue
        findings[outcome].append((a.index, b.index))
    return dict(findings)


def _dark_run(light, p, q, vertical, shift, minimum):
    """Longest continuous original dark run at the declared rule centre.

    Apply R38's 12 encoded Lab luminance step to BOTH perpendicular samples.
    No closing or continuation across intersections. A clipped path may have
    ink along a shorter interval. Only that interval counts as support.
    """
    if vertical:
        light = light.T
        p, q = p[::-1], q[::-1]
    row = math.floor(p[1])
    lo, hi = math.ceil(p[0]), math.floor(q[0])
    if row < shift or row + shift >= light.shape[0] or hi - lo < minimum:
        return None
    flank = np.minimum(light[row - shift, lo:hi], light[row + shift, lo:hi])
    contrast = flank.astype(np.int16) - light[row, lo:hi]
    changes = np.diff((contrast >= 12).astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(changes == 1)
    if not starts.size:
        return None
    lengths = np.flatnonzero(changes == -1) - starts
    best = lengths.argmax()
    start = lo + int(starts[best])
    length = int(lengths[best])
    return (start, start + length) if length >= minimum else None


def rules(data, dpi, image):
    """Collect original axis-aligned PDF rule declarations in the raw raster frame.

    Same minimum lengths and maximum thickness as the R38 200 dpi line probe.
    Keep the original clipping flag. A matching dark run does not attribute
    the ink to a particular object or establish a wall.
    """
    if not data["frame"] or dpi is None:
        return {}
    check(math.isfinite(dpi) and dpi > 0, "Invalid native DPI")
    result = {}
    light = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]
    scale = dpi / 200
    shift = max(7, round(9 * scale) | 1)
    for r in vectors_native.iter_rules(data):
        color = r["rgba"]
        if r["dashed"] or not color or not color[3] or min(color[:3]) == 255:
            continue
        p, q = sorted((r["p1"], r["p2"]))
        vertical = p[0] == q[0]
        if (not vertical and p[1] != q[1]) or not (
            0 <= p[0] <= q[0] <= data["width_raw"] and 0 <= p[1] <= q[1] <= data["height_raw"]
        ):
            continue
        minimum = math.ceil(max(20, 26 * scale) if vertical else max(28, 36 * scale))
        if math.dist(p, q) < minimum or (r["width_px"] or 0) >= shift:
            continue
        key = (*p, *q, r["kind"], r["width_px"], r["width_pt"], *color, r["clipped"])
        if key not in result:
            result[key] = dict(
                endpoints_px=(*p, *q),
                kind=r["kind"],
                width_pt=r["width_pt"],
                width_px=r["width_px"],
                rgba=color,
                clipped=r["clipped"],
                minimum_px=minimum,
                object_ids=[],
                dark_run_px=_dark_run(light, p, q, vertical, shift, minimum),
            )
        result[key]["object_ids"].append(r["object_id"])
    return result


def coincident(a, b):
    x, y = a["dark_run_px"], b["dark_run_px"]
    return bool(
        x and y and min(x[1], y[1]) - max(x[0], y[0]) >= max(a["minimum_px"], b["minimum_px"])
    )
