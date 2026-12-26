"""PDFium paint observations for subsequent pixel verification.

Matrices use PDF order [a,b,c,d,e,f], x'=ax+cy+e and y'=bx+dy+f.
Paths retain the native segment sequence [operator,x,y,close] in object space,
including cubic control points, unrounded. Bounds, text quads and clip paths
returned by PDFium are already in the enclosing form's space. They only need
the ancestor matrix. No native paint operation alone establishes visibility.
"""

from __future__ import annotations

import ctypes as ct
import math
from collections import Counter

from pypdfium2 import raw

IDENTITY = (1, 0, 0, 1, 0, 0)
KINDS = {
    raw.FPDF_PAGEOBJ_FORM: "form",
    raw.FPDF_PAGEOBJ_PATH: "path",
    raw.FPDF_PAGEOBJ_TEXT: "text",
    raw.FPDF_PAGEOBJ_IMAGE: "image",
    raw.FPDF_PAGEOBJ_SHADING: "shading",
}
OPS = {
    raw.FPDF_SEGMENT_MOVETO: "M",
    raw.FPDF_SEGMENT_LINETO: "L",
    raw.FPDF_SEGMENT_BEZIERTO: "C",
}


def point(m, x, y):
    a, b, c, d, e, f = m
    return [a * x + c * y + e, b * x + d * y + f]


def compose(parent, child):
    """Apply child first, then parent."""
    a, b, c, d, *_ = parent
    u, v, w, z, x, y = child
    return (a * u + c * v, b * u + d * v, a * w + c * z, b * w + d * z, *point(parent, x, y))


def _det(m):
    return m[0] * m[3] - m[1] * m[2]


def _inverse(m):
    a, b, c, d, e, f = m
    det = _det(m)
    if not det:
        raise ValueError("Degenerate PDF display matrix")
    return (d / det, -b / det, -c / det, a / det, (c * f - d * e) / det, (b * e - a * f) / det)


def display_frame(page, width, height, clockwise):
    """Map PDF canvas units to the selected raster's continuous pixel edges.

    The native /Rotate is already in PDFium's displayed page size. Selection
    rotation is applied once, after display. Check our analytical transform
    against PDFium's device mapping including non-zero crop box origins.
    """
    if clockwise not in (0, 90, 180, 270) or min(width, height) <= 0:
        raise ValueError("Invalid raster dimensions or rotation")
    x0, y0, x1, y1 = page.get_bbox()
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Empty PDF display box")
    rotate = page.get_rotation()
    w, h = page.get_size()
    if clockwise % 180:
        w, h = h, w
    # Rendering rounds each axis independently to a whole pixel.
    if abs(width * h - height * w) > w + h:
        raise ValueError("Raster dimensions disagree with selected PDF orientation")
    x_scale, y_scale = 1 / (x1 - x0), 1 / (y1 - y0)
    unit = (x_scale, 0, 0, y_scale, -x_scale * x0, -y_scale * y0)
    to_px = {
        0: (width, 0, 0, -height, 0, height),
        90: (0, height, width, 0, 0, 0),
        180: (-width, 0, 0, height, width, 0),
        270: (0, -height, -width, 0, width, height),
    }[(clockwise + rotate) % 360]
    m = compose(to_px, unit)
    for x, y in ((x0, y0), (x0, y1), (x1, y0), (x1, y1)):
        px, py = ct.c_int(), ct.c_int()
        ok = raw.FPDF_PageToDevice(page, 0, 0, width, height, clockwise // 90, x, y, px, py)
        if not ok or [round(z) for z in point(m, x, y)] != [px.value, py.value]:
            raise ValueError("PDFium device mapping disagrees with crop/rotation transform")
    return {
        "pdf_rotate_meta": rotate,
        "display_box": (x0, y0, x1, y1),
        "pdf_to_raster": m,
        "raster_to_pdf": _inverse(m),
    }


def _segment(seg):
    x, y = ct.c_float(), ct.c_float()
    if not seg or not raw.FPDFPathSegment_GetPoint(seg, x, y):
        raise ValueError("Unreadable PDF path point")
    return (
        OPS[raw.FPDFPathSegment_GetType(seg)],
        x.value,
        y.value,
        bool(raw.FPDFPathSegment_GetClose(seg)),
    )


def _clips(obj):
    clip = raw.FPDFPageObj_GetClipPath(obj)
    n = raw.FPDFClipPath_CountPaths(clip) if clip else 0
    # PDFium returns -1 for a native clip handle with no clip data.
    paths = []
    for i in range(n):
        size = raw.FPDFClipPath_CountPathSegments(clip, i)
        if size < 0:
            raise ValueError("Unreadable PDF clip")
        paths.append([_segment(raw.FPDFClipPath_GetPathSegment(clip, i, j)) for j in range(size)])
    return paths


def _rgba(obj, fn, issues):
    channels = [ct.c_uint() for _ in range(4)]
    if not fn(obj, *channels):
        issues.add("native_color_unavailable")
        return None
    return [v.value for v in channels]


def _float(obj, fn):
    value = ct.c_float()
    if not fn(obj, value):
        raise ValueError(f"{fn.__name__} failed")
    return value.value


def _path(obj, issues):
    fill, stroke = ct.c_int(), ct.c_int()
    n = raw.FPDFPath_CountSegments(obj)
    if n < 0 or not raw.FPDFPath_GetDrawMode(obj, fill, stroke):
        raise ValueError("Unreadable PDF path")
    props = {
        "segments": [_segment(raw.FPDFPath_GetPathSegment(obj, i)) for i in range(n)],
        "fill_mode": fill.value,
        "stroked": bool(stroke.value),
    }
    if fill.value:
        props["fill_rgba"] = _rgba(obj, raw.FPDFPageObj_GetFillColor, issues)
    if stroke.value:
        size = raw.FPDFPageObj_GetDashCount(obj)
        if size < 0:
            raise ValueError("Unreadable PDF dash count")
        dash = (ct.c_float * size)()
        if size and not raw.FPDFPageObj_GetDashArray(obj, dash, size):
            raise ValueError("Unreadable PDF dash pattern")
        props.update(
            stroke_rgba=_rgba(obj, raw.FPDFPageObj_GetStrokeColor, issues),
            stroke_width=_float(obj, raw.FPDFPageObj_GetStrokeWidth),
            dash_array=list(dash),
            dash_phase=_float(obj, raw.FPDFPageObj_GetDashPhase),
            line_cap=raw.FPDFPageObj_GetLineCap(obj),
            line_join=raw.FPDFPageObj_GetLineJoin(obj),
        )
    return props


def _font_name(font, fn, issues):
    size = fn(font, None, 0)
    if not size:
        return None
    buf = ct.create_string_buffer(size)
    if fn(font, buf, size) != size:
        raise ValueError("Inconsistent PDF font name size")
    try:
        return buf.value.decode()
    except UnicodeDecodeError:
        issues.add("font_name_encoding")
        return {"bytes_hex": buf.value.hex()}


def _font(font, issues):
    if not font:
        issues.add("font_unavailable")
        return None
    base = _font_name(font, raw.FPDFFont_GetBaseFontName, issues)
    family = _font_name(font, raw.FPDFFont_GetFamilyName, issues)
    if not base and not family:
        issues.add("font_name_unavailable")
    return {
        "base": base,
        "family": family,
        "flags": raw.FPDFFont_GetFlags(font),
        "weight": raw.FPDFFont_GetWeight(font),
        "embedded": raw.FPDFFont_GetIsEmbedded(font),
    }


def _text(obj, textpage, fonts, issues):
    mode = raw.FPDFTextObj_GetTextRenderMode(obj)
    if mode == raw.FPDF_TEXTRENDERMODE_UNKNOWN:
        issues.add("text_render_mode_unknown")
    font = raw.FPDFTextObj_GetFont(obj)
    key = ct.cast(font, ct.c_void_p).value
    if key not in fonts:
        fonts[key] = (len(fonts), _font(font, issues))
    size = raw.FPDFTextObj_GetText(obj, textpage, None, 0)
    text = None
    if size < 2 or size % 2:
        issues.add("native_text_unavailable")
    else:
        buf = (raw.FPDF_WCHAR * (size // 2))()
        if raw.FPDFTextObj_GetText(obj, textpage, buf, size) != size or buf[-1]:
            raise ValueError("Inconsistent PDFium text size")
        try:
            text = bytes(buf)[:-2].decode("utf-16-le")
        except UnicodeDecodeError:
            issues.add("native_text_encoding")
            text = {"utf16le_hex": bytes(buf)[:-2].hex()}
    props = {
        "font_index": fonts[key][0],
        "font_size": _float(obj, raw.FPDFTextObj_GetFontSize),
        "render_mode": mode,
        "text": text,
    }
    if mode in (0, 2, 4, 6):
        props["fill_rgba"] = _rgba(obj, raw.FPDFPageObj_GetFillColor, issues)
    if mode in (1, 2, 5, 6):
        props["stroke_rgba"] = _rgba(obj, raw.FPDFPageObj_GetStrokeColor, issues)
    return props


def _paint(page, textpage, frame, issues):
    objects, fonts = [], {}
    counts = Counter()
    ancestors = [((), IDENTITY, False, True)]
    indices = [0]
    # PDFium helper traversal stops at max_depth. Fail closed if there are
    # unvisited children rather than accepting a truncated object tree.
    expected = raw.FPDFPage_CountObjects(page)
    for obj in page.get_objects(textpage=textpage):
        depth = obj.level
        del ancestors[depth + 1 :]
        del indices[depth + 1 :]
        prefix, parent, clipped, active = ancestors[depth]
        identity = (*prefix, indices[depth])
        indices[depth] += 1
        kind = KINDS[obj.type]
        counts[kind] += 1
        matrix = obj.get_matrix().get()
        ctm = compose(parent, matrix)
        enabled = ct.c_int()
        if not raw.FPDFPageObj_GetIsActive(obj, enabled):
            raise ValueError("Unknown paint state")
        active = active and bool(enabled.value)
        clips = _clips(obj)
        clipped = clipped or bool(clips)
        data = {
            "object_id": identity,
            "kind": kind,
            "active": active,
            "matrix": matrix,
            "ctm": ctm,
            "bounds_parent": obj.get_bounds(),
            "clipped": clipped,
        }
        if clips:
            data["clips_parent"] = clips
            counts["clip_objects"] += 1
        if kind == "form":
            children = raw.FPDFFormObj_CountObjects(obj)
            if children < 0:
                raise ValueError("Unknown form child count")
            expected += children
            data["children"] = children
            ancestors.append((identity, ctm, clipped, active))
            indices.append(0)
        elif kind == "path":
            data.update(_path(obj, issues))
            counts["segments"] += len(data["segments"])
            counts["filled_paths"] += bool(data["fill_mode"])
            counts["stroked_paths"] += data["stroked"]
            counts["dashed_paths"] += bool(data.get("dash_array"))
        elif kind == "text":
            data.update(_text(obj, textpage, fonts, issues))
            if data["render_mode"] in (3, 7):
                counts["invisible_text"] += 1
            if data["render_mode"] >= 4:
                counts["text_clip"] += 1
        if kind in ("image", "text"):
            m = compose(frame["pdf_to_raster"], parent)
            data["quad_raster"] = [point(m, x, y) for x, y in obj.get_quad_points()]
        if not _det(ctm):
            counts["singular_ctm"] += 1
        objects.append(data)
    if expected != len(objects):
        raise ValueError("Incomplete PDFium object traversal")
    counts["fonts"] = len(fonts)
    return objects, [v for _, v in fonts.values()], dict(counts)


def observe_pdf(page, width, height, clockwise):
    frame = display_frame(page, width, height, clockwise)
    issues = set()
    textpage = page.get_textpage()
    try:
        objects, fonts, counts = _paint(page, textpage, frame, issues)
    finally:
        textpage.close()
    limits = []
    if not counts.get("path"):
        limits.append("no_native_paths")
    if not counts.get("text"):
        limits.append("no_native_text")
    if counts.get("invisible_text"):
        limits.append("nonpainting_text")
    if counts.get("singular_ctm"):
        issues.add("singular_ctm")
    return {
        "frame": frame,
        "counts": counts,
        "fonts": fonts,
        "objects": objects,
        "review_reasons": sorted(issues),
        "limitations": limits,
    }


def _lines(segments):
    """Enumerate just the straight edges. Preserve curves on the source path."""
    start = prev = None
    for op, x, y, close in segments:
        xy = (x, y)
        if op == "M":
            start = xy
        elif op == "L" and prev is not None and prev != xy:
            yield prev, xy
        prev = xy
        if close and start is not None:
            if xy != start:
                yield xy, start
            prev = start


def _quad(segments):
    # PDF fill implicitly closes the last edge. Only take single closed
    # parallelograms; compound shapes and curved logos stay raw evidence.
    if len(segments) not in (4, 5) or segments[0][0] != "M":
        return None
    if any(s[0] != "L" for s in segments[1:]) or any(s[3] for s in segments[:-1]):
        return None
    pts = [(s[1], s[2]) for s in segments]
    if len(pts) == 5 and pts.pop() != pts[0]:
        return None
    a, b, c, d = pts
    # Opposite corners must have the same midpoint within float32 precision.
    for i in (0, 1):
        err = abs(a[i] + c[i] - b[i] - d[i])
        if err > 2**-23 * sum(abs(q[i]) for q in pts):
            return None
    if (b[0] - a[0]) * (d[1] - a[1]) == (b[1] - a[1]) * (d[0] - a[0]):
        return None
    return pts


def _paints(payload, color):
    for obj in payload["objects"]:
        if obj["kind"] != "path" or not obj["active"] or color not in obj:
            continue
        rgba = obj[color]
        if rgba is not None and not rgba[3]:
            continue
        yield obj, {"rgba": rgba, "object_id": obj["object_id"], "clipped": obj["clipped"]}


def iter_fills(payload):
    """Yield candidate filled quadrilaterals in selected raster pixel coordinates."""
    for obj, props in _paints(payload, "fill_rgba"):
        quad = _quad(obj["segments"])
        if quad:
            m = compose(payload["frame"]["pdf_to_raster"], obj["ctm"])
            yield dict(props, quad=[point(m, *q) for q in quad])


def _normal_scale(matrix, dx, dy):
    # Area divided by transformed tangent length gives the perpendicular
    # thickness of an affine-transformed strip, even under shear.
    a, b, c, d, *_ = matrix
    length = math.hypot(a * dx + c * dy, b * dx + d * dy)
    if not length:
        return 0.0
    return abs(_det(matrix)) * math.hypot(dx, dy) / length


def _stripe(quad):
    a, b, c, d = quad
    if math.dist(a, b) < math.dist(b, c):
        a, b, c, d = b, c, d, a
    p = [(u + v) / 2 for u, v in zip(a, d, strict=True)]
    q = [(u + v) / 2 for u, v in zip(b, c, strict=True)]
    area = abs((b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0]))
    return p, q, area / math.dist(p, q) if p != q else 0.0


def iter_rules(payload):
    """Yield raw line candidates, before any screen for length, clipping or color.

    Width in pt follows PDFium's default canvas units. A zero PDF stroke
    requests the device hairline, whose width in pixels is not fixed.
    Filled quads are also presented as candidate stripes, including large fills.
    """
    for obj, props in _paints(payload, "stroke_rgba"):
        ctm = obj["ctm"]
        m = compose(payload["frame"]["pdf_to_raster"], ctm)
        stroke = obj["stroke_width"]
        if not _det(m):
            continue
        for p, q in _lines(obj["segments"]):
            dx, dy = q[0] - p[0], q[1] - p[1]
            yield dict(
                props,
                kind="stroke",
                p1=point(m, *p),
                p2=point(m, *q),
                width_pt=stroke * _normal_scale(ctm, dx, dy),
                width_px=stroke * _normal_scale(m, dx, dy) if stroke else None,
                dashed=bool(obj["dash_array"]),
            )
    for fill in iter_fills(payload):
        quad = fill.pop("quad")
        p, q, width = _stripe(quad)
        if width:
            inv = payload["frame"]["raster_to_pdf"]
            yield dict(
                fill,
                kind="fill",
                p1=p,
                p2=q,
                width_px=width,
                width_pt=_stripe([point(inv, *pt) for pt in quad])[2],
                dashed=False,
            )
