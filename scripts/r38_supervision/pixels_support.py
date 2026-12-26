"""Cross-check measured edges with the source drawing and wired detector."""

from __future__ import annotations

import math

import numpy as np

from .pixels_lines import stroke


def _box_iou(a, b):
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return area / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area)


class Corroboration:
    """Independent witnesses. Neither a detector nor a PDF path proves visible ink."""

    def __init__(self, page, vectors, wired):
        self.rules = ([], [])
        self.fills = []
        self.wired = wired
        if wired is not None:
            for cell in wired:
                x, y, u, v = cell["box_norm"]
                if not (0 <= x < u <= 1 and 0 <= y < v <= 1 and 0 <= cell["score"] <= 1):
                    raise ValueError("Invalid wired proposal")
        if vectors is None:
            return

        from .vectors_native import iter_fills, iter_rules

        for key in ("sha256", "page_index", "raster_sha256", "width_raw", "height_raw"):
            field = f"source_{key}" if key in ("sha256", "page_index") else key
            if key not in vectors or vectors[key] != page[field]:
                raise ValueError(f"Vector/raster identity mismatch: {key}")
        m = np.asarray(page["deskew_M_fwd"], dtype=float)
        if m.shape != (2, 3) or not np.isfinite(m).all():
            raise ValueError("Invalid vector transform")
        a, b, tx, c, d, ty = m.ravel().tolist()

        def apply(p):
            x, y = p
            return a * x + b * y + tx, c * x + d * y + ty

        for rule in iter_rules(vectors):
            p, q = apply(rule["p1"]), apply(rule["p2"])
            # Normal axis 0 for vertical lines and 1 for horizontal lines.
            n = int(abs(q[0] - p[0]) > abs(q[1] - p[1]))
            start, end = sorted([p[1 - n], q[1 - n]])
            # At least 8 pixels are required by the short-tick measurement.
            if end - start >= 8 and abs(q[n] - p[n]) <= 2:
                self.rules[n].append((start, end, (p[n] + q[n]) / 2, rule))
        for fill in iter_fills(vectors):
            x, y = zip(*(apply(p) for p in fill["quad"]), strict=True)
            box = (min(x), min(y), max(x), max(y))
            if box[2] - box[0] > 0 and box[3] - box[1] > 0:
                self.fills.append((box, fill))

    def compare_rule(self, axis, detail):
        if detail["status"] != "observed":
            return
        lo, hi = detail["span_px"]
        peak = detail["measured_px"]
        width = detail["width_px"]
        matched = []
        for start, end, coord, rule in self.rules[axis]:
            if abs(coord - peak) > 1 + width / 2:
                continue
            overlap = min(hi, end) - max(lo, start)
            if overlap < (hi - lo) / 2:
                continue
            # A broad painted panel cannot be treated as a line. Allow
            # rasterization and antialiasing of up to one pixel per side.
            width_px = rule["width_px"]
            if width_px is None:
                if width > 2:
                    continue
            elif abs(width_px - width) > 2:
                continue
            matched.append(
                {
                    "object_id": rule["object_id"],
                    "width_pt": round(rule["width_pt"], 5),
                    "dashed": rule["dashed"],
                    "clipped": rule["clipped"],
                    "offset_px": round(coord - peak, 3),
                    "overlap": round(overlap / (hi - lo), 4),
                }
            )
        if not matched:
            return
        detail["vector_matches"] = matched
        # Resolve width only for a unique, unclipped physical match with
        # independent pixel support. Conflicting paths are evidence for review.
        unique = {(r["width_pt"], r["dashed"]) for r in matched if not r["clipped"]}
        if len(unique) == 1:
            points, dashed = unique.pop()
            if dashed == (detail["weight"] == "dashed"):
                detail["raster_weight"] = detail["weight"]
                detail["weight"] = "dashed" if dashed else stroke(points)
                detail["corroborated_pt"] = points
            else:
                detail["vector_conflict"] = "dash"
        elif len(unique) > 1:
            detail["vector_conflict"] = "multiple_widths"

    def compare_region(self, box, extent):
        audit = {}
        if self.wired:
            score, i = max(
                (_box_iou(box, cell["box_norm"]), i) for i, cell in enumerate(self.wired)
            )
            if score > 0:
                cell = self.wired[i]
                audit["wired"] = {
                    "index": i,
                    "score": cell["score"],
                    "iou": round(score, 5),
                    "edge_deltas_px": [
                        round((b - a) * n, 3)
                        for a, b, n in zip(box, cell["box_norm"], extent, strict=True)
                    ],
                }
        if self.fills:
            region = [v * n for v, n in zip(box, extent, strict=True)]
            # Report area agreement only. Overpainting and clipping mean
            # PDF fill declarations cannot stand in for observed colour.
            score, i = max((_box_iou(region, b), i) for i, (b, _) in enumerate(self.fills))
            if math.isfinite(score) and score > 0:
                fill = self.fills[i][1]
                audit["pdf_fill"] = {
                    "object_id": fill["object_id"],
                    "bbox_iou": round(score, 5),
                    "rgba": fill["rgba"],
                    "clipped": fill["clipped"],
                }
        return audit
