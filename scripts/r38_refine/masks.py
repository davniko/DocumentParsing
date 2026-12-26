"""Wire representation and consumer invariants for masked Flow V7 measurements.

Unknown values are JSON null. Their masks must be false, including unobserved
trailing slots. No model input can silently convert a null to measured absence.
All head names are flat within each token, with scalar boolean masks.

Column 'used' is presence evidence, independent of coordinates or line visibility.
True can be the sole observation. False requires two [UNUSED] tokens and no start.
Null means all four fields are withheld. A run of positive groups can end in
either an unknown suffix or a proven unused suffix.
"""

from __future__ import annotations

import math
from typing import get_args

from scripts.r38_supervision import reader_schema as schema
from scripts.r38_supervision.store import check

SIDES = ("left", "top", "right", "bottom")
XY = ("x1", "y1", "x2", "y2")
REGION_COUNT = 52
TABLES = ("cargo", "container", "freight")
TRACK_COUNT = 7
DIVIDERS = ("hdr_left_divider", "body_left_divider")
MARGINS = tuple("margin_" + s for s in SIDES)
WEIGHTS = {"none", "hairline", "thin", "medium"}
RULES = WEIGHTS | {"dashed"}


def classes(model, name):
    (enum,) = [t for t in get_args(model.model_fields[name].annotation) if t is not type(None)]
    result = set(get_args(enum))
    check(result, "Empty class set")
    return result


CONDITION = {
    name: classes(schema.Observation, name)
    for name in ("page_role", "form_style", "carrier_tier", "doc_type")
}
CONDITION["has_freight_table"] = bool
PAGE = dict(
    aspect_ratio="positive",
    base_font_family={"Courier", "Helvetica", "Times-Roman"},
    default_border_weight=WEIGHTS,
    **dict.fromkeys(MARGINS, "unit"),
)
REGION = {
    name: classes(schema.Region, name)
    for name in ("region_kind", "orientation", "static_chrome_kind", "caption_placement")
}
REGION.update(
    semantic_role=set(schema.SEMANTIC_ROLES) | {"[EMPTY]"},
    fill_style={"none", "light_tint", "shaded_header"},
    n_static_lines_bucket={"0", "1", "2", "3_5", "6_15", "16_plus"},
    caption_h_norm="unit",
)
REGION.update(dict.fromkeys(XY, "unit"))
REGION.update({"border_" + s: RULES for s in SIDES})
COLUMN = dict(used=bool, x_start="unit", **dict.fromkeys(DIVIDERS, RULES | {"[UNUSED]"}))
check(
    len(REGION) == 16 and len(PAGE) == 7 and len(COLUMN) == 4 and len(CONDITION) == 5,
    "Wrong V7 inventory",
)


def _field(key, v, kind):
    if v is None:
        return
    if isinstance(kind, set):
        ok = isinstance(v, str) and v in kind
    elif kind is bool:
        ok = type(v) is bool
    else:
        ok = (
            type(v) in (float, int)
            and math.isfinite(v)
            and ((kind == "unit" and 0 <= v <= 1) or (kind == "positive" and v > 0))
        )
    check(ok, "Invalid value for " + key)


def token(values, spec):
    check(values.keys() == spec.keys(), "Missing or extra head")
    for key, v in values.items():
        _field(key, v, spec[key])
    return dict(values=values, mask={key: v is not None for key, v in values.items()})


def _require(row, spec):
    check(
        row.keys() == {"values", "mask"}
        and row["values"].keys() == row["mask"].keys() == spec.keys(),
        "Malformed token",
    )
    values = row["values"]
    for k, v in values.items():
        check(row["mask"][k] is (v is not None), "Mask disagrees with observation")
        _field(k, v, spec[k])
    return values


def _column(v, i, previous, prior_x):
    used = v["used"]
    x, hdr, body = v["x_start"], v["hdr_left_divider"], v["body_left_divider"]
    check(previous is True or previous is used, "Inconsistent column suffix")
    if used is None:
        check(x is hdr is body is None, "Value without active column")
    elif used is False:
        check(x is None and hdr == body == "[UNUSED]", "Unpaired column absence")
    else:
        check(hdr != "[UNUSED]" and body != "[UNUSED]", "Active column marked unused")
        if not i:
            check(
                hdr in (None, "none") and body in (None, "none"),
                "Initial column cannot have an internal divider",
            )
        if x is not None:
            check(prior_x is None or x > prior_x, "Non-monotonic column starts")
            prior_x = x
    return used, prior_x


def validate(data):
    check(
        data.keys() == {"conditioning", "page", "regions", "tables", "region_order"},
        "Unexpected payload fields",
    )
    _require(data["conditioning"], CONDITION)
    page = _require(data["page"], PAGE)
    for k in (0, 1):
        a, b = page[MARGINS[k]], page[MARGINS[k + 2]]
        check(a is None or b is None or a + b < 1, "Collapsed margins")
    slots = data["region_order"]
    check(
        isinstance(slots, list)
        and 0 < len(slots) <= REGION_COUNT
        and sorted(slots) == [f"R{n + 1:02d}" for n in range(len(slots))]
        and len(data["regions"]) == REGION_COUNT,
        "Bad region order or count",
    )
    for i, r in enumerate(data["regions"]):
        v = _require(r, REGION)
        # Re-reading labels for proposed cells cannot prove that no physical
        # cell was missed. This observation format never claims empty padding.
        check(
            v["semantic_role"] != "[EMPTY]" and (i < len(slots) or not any(r["mask"].values())),
            "Unproven empty slot or padding signal",
        )
        for j in (0, 1):
            a, b = v[XY[j]], v[XY[j + 2]]
            check(a is None or b is None or a < b, "Collapsed region")
        for name, side in zip(XY, SIDES, strict=True):
            check(v["border_" + side] is None or v[name] is not None, "Detached border class")
        height, bucket = v["caption_h_norm"], v["n_static_lines_bucket"]
        if height is not None:
            check(
                bucket is not None
                and (height == 0) == (bucket == "0")
                and (height == 0 or v["orientation"] is not None),
                "Detached caption height",
            )
        if bucket == "0":
            check(height == 0, "Missing proof of zero height")
    check(data["tables"].keys() == set(TABLES), "Wrong table set")
    for cols in data["tables"].values():
        check(len(cols) == TRACK_COUNT, "Lost column slot")
        previous, prior_x = True, None
        for i, col in enumerate(cols):
            previous, prior_x = _column(_require(col, COLUMN), i, previous, prior_x)
    return data


def table(track):
    """Translate verified_columns slots before any independent closure of the suffix."""
    result = []
    slots, status = track["slots"], track["status"]
    check(len(slots) == TRACK_COUNT, "Wrong track length")
    if status == "supported_groups":
        check(slots[0]["used"] is True, "Missing first verified column")
    elif status != "supported_empty":
        check(
            status in {"proposed_empty", "unresolved", "disputed_groups", "reader_failed"},
            "Unknown column evidence",
        )
    previous, prior_x = True, None
    for j, s in enumerate(slots):
        used = s["used"]
        mask = s["masks"]
        check(
            type(s["k"]) is int
            and s["k"] == j
            and mask.keys() == COLUMN.keys()
            and all(mask[k] is (s[k] is not None) for k in COLUMN),
            "Detached track masks",
        )
        check((used is False) == (status == "supported_empty"), "Unverified column absence")
        if used is False:
            check(
                s["x_start"] is s["hdr_left_divider"] is s["body_left_divider"] is None,
                "Unexpected geometry on unused column",
            )
            v = dict(used=False, x_start=None, **dict.fromkeys(DIVIDERS, "[UNUSED]"))
        else:
            check(used is None or status == "supported_groups", "Unproven grouping")
            v = {k: s[k] for k in COLUMN}
        # An entirely unobserved slot has no fields to classify. Reuse its
        # checked source mask by value. _column still rejects any stray value.
        row = dict(values=v, mask=mask.copy()) if used is None else token(v, COLUMN)
        previous, prior_x = _column(v, j, previous, prior_x)
        result.append(row)
    return result
