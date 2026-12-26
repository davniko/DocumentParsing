"""Review a net mass separated from its heading by OCR from a different column."""

from __future__ import annotations

import re
from decimal import Decimal

# The unit beneath a header can be a region by itself. Read by column
# within the same page. Require the companion column and the net mass to
# establish both the channel and the decimal convention of this schedule.
_STACKED_NUMBER = re.compile(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)\.[0-9]{3}")


def _track(regions, heading, unit, value):
    x1, _, x2, y2 = heading["box"]
    # Require two consecutive rows below the heading in the same column.
    below = sorted(
        (r for r in regions if r["box"][1] >= y2 and x1 <= (r["box"][0] + r["box"][2]) / 2 <= x2),
        key=lambda r: r["box"][1],
    )
    if len(below) < 2 or below[0]["text"].strip().upper() != unit:
        return None
    u, v = below[:2]
    hbox, ubox, vbox = (r["box"] for r in (heading, u, v))
    if ubox[1] - hbox[3] > ubox[3] - ubox[1] or not 0 <= vbox[1] - ubox[3] <= vbox[3] - vbox[1]:
        return None
    if max(hbox[0], ubox[0], vbox[0]) >= min(hbox[2], ubox[2], vbox[2]):
        return None
    text = v["text"].strip()
    if not _STACKED_NUMBER.fullmatch(text) or Decimal(text.replace(",", "")) != Decimal(str(value)):
        return None
    return (heading, u, v)


def _grid(page, gross, net, volume):
    if not volume or volume["unit"] != "cubic_metre":
        return None
    regions = page["regions"]
    tracks = {}
    for title, unit, measure in (
        ("GROSS WEIGHT", "KGS", gross),
        ("MEASUREMENT", "CBM(M3)", volume),
        ("NET WEIGHT", "KGS", net),
    ):
        headings = [r for r in regions if r["text"].strip().upper() == title]
        if len(headings) != 1:
            return None
        track = _track(regions, headings[0], unit, measure["value"])
        if not track:
            return None
        tracks[title] = track
    for a, b in zip(tracks["GROSS WEIGHT"], tracks["MEASUREMENT"], strict=True):
        x, y = a["box"], b["box"]
        if x[2] > y[0] or max(x[1], y[1]) >= min(x[3], y[3]):
            return None
    x, y = tracks["GROSS WEIGHT"][-1]["box"], tracks["NET WEIGHT"][0]["box"]
    if x[3] > y[1] or max(x[0], y[0]) >= min(x[2], y[2]):
        return None
    return {
        "proof": "aligned_gross_volume_net",
        "page": page["index"],
        "columns": {k: [r["index"] for r in rs] for k, rs in tracks.items()},
    }


def review(record: dict, issue: str) -> dict | None:
    goods = record["target"].get("goodsItemDetails", [])
    if len(goods) != 1:
        return None
    gross, net = (goods[0].get(k) for k in ("grossWeight", "netWeight"))
    if (
        not gross
        or not net
        or any(m["unit"] != "kilogram" for m in (gross, net))
        or not 0 < net["value"] <= gross["value"]
    ):
        return None
    net_issue = f"net_weight_cue_missing:goods[0]:val={float(net['value'])}"
    if issue not in (
        net_issue,
        "measure_unit_missing:goods[0].netWeight:kilogram",
        "measure_unit_missing:goods[0].grossWeight:kilogram",
        "measure_unit_missing:goods[0].volume:cubic_metre",
    ):
        return None
    page = record["pages"][0]
    return _grid(page, gross, net, goods[0].get("volume"))
