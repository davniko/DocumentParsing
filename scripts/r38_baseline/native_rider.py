"""Interpret explicit rider-local counters separately from a bill's global pagination."""

from __future__ import annotations

import re
from decimal import Decimal

_COUNTER = "stale_page_counter:p1:got=1/1:exp=2/2"
_LOAD = "serviceMode_loadMode_missing:FULL_CONTAINER_LOAD"
_SIZE = re.compile(
    r"container_sizeType_missing:container\[(\d+)\]:FORTY_FOOT_HIGH_CUBE/REFRIGERATED"
)
_NET = re.compile(r"NET WEIGHT\s*:\s*([0-9]{1,3}(?:\.[0-9]{3})*,[0-9]+)\s*KGS?", re.I)
_GROSS = re.compile(r"([0-9]{1,3}(?:,[0-9]{3})*\.[0-9]+)\s*KGS\.")
_REFERENCE = re.compile(
    r"PLEASE SEE ATTACHED RIDER(?: PAGE\(S\) FOR DESCRIPTION OF PACKAGES AND GOODS|"
    r" FOR CONTAINER / CARGO DESCRIPTION\(S\)\.)",
    re.I,
)


def _line(region):
    return " ".join(region["text"].upper().split())


def _one(regions, text):
    hits = [r for r in regions if _line(r) == text]
    return hits[0] if len(hits) == 1 else None


def _bill(regions, number):
    label = _one(regions, "BILL OF LADING NO.")
    if not label or label["index"] + 1 >= len(regions):
        return None
    cell = regions[label["index"] + 1]
    if cell["text"].strip() != number:
        return None
    _, a, b, c = label["box"]
    left, top, _, bottom = cell["box"]
    if left < b or max(a, top) >= min(c, bottom):
        return None
    return [label["index"], cell["index"]]


def _rider(target, pages):
    if len(pages) != 2 or target.get("documentType") != "BILL_OF_LADING":
        return None
    cover, rider = pages
    if cover["index"] != 0 or rider["index"] != 1:
        return None
    front, back = cover["regions"], rider["regions"]
    number = target.get("billOfLadingNumber")
    if not number:
        return None
    a, b = _bill(front, number), _bill(back, number)
    if not a or not b:
        return None
    count = _one(front, "NO. OF RIDER PAGES")
    heading = _one(back, "RIDER PAGE")
    mentions = [r for r in front if _REFERENCE.fullmatch(_line(r))]
    counters = [r for r in back if re.search(r"\bPAGE\s*\d+\s*(?:OF|/)\s*\d+", _line(r))]
    if not count or not heading or len(mentions) != 1 or len(counters) != 1:
        return None
    counter = counters[0]
    if _line(counter) != "PAGE 1 OF 1":
        return None
    if not (
        a[-1] < count["index"] < mentions[0]["index"]
        and b[-1] < heading["index"] < counter["index"]
    ):
        return None
    # Cover count must be directly under its own heading. The adjacent
    # originals box has a different count and must never stand in for it.
    x, y, u, v = count["box"]
    values = [
        r
        for r in front
        if x <= (r["box"][0] + r["box"][2]) / 2 <= u and v <= r["box"][1] <= v + (v - y)
    ]
    if len(values) != 1 or _line(values[0]) not in {"1", "1 ONE"}:
        return None
    x, y, u, v = heading["box"]
    lft, top, right, _ = counter["box"]
    if not (x <= (lft + right) / 2 <= u and 0 <= top - v <= 2 * (v - y)):
        return None
    return {
        "rule": "local_rider_sequence",
        "cover": [*a, count["index"], values[0]["index"], mentions[0]["index"]],
        "rider": [*b, heading["index"], counter["index"]],
    }


def _anchors(target, back):
    ids = [c["equipmentIdentifier"] for c in target.get("containerInformation", [])]
    cells = [r for r in back if r["text"].strip() in ids]
    if not ids or len(ids) != len(set(ids)) or [r["text"].strip() for r in cells] != ids:
        return []
    return cells


def _fcl(record):
    if record["target"].get("serviceMode", {}).get("loadMode") != "FULL_CONTAINER_LOAD":
        return None
    cover = record["pages"][0]["regions"]
    headings = [r for r in cover if _line(r).startswith("CARRIER'S AGENTS ENDORSEMENTS:")]
    modes = [
        r
        for pg in record["pages"]
        for r in pg["regions"]
        if re.search(r"\b(?:FCLFCL|LCLLCL|LCLFCL|FCLLCL|FCL|LCL)\b", _line(r))
    ]
    if len(headings) != 1 or len(modes) != 1 or modes[0] not in cover:
        return None
    heading, entry = headings[0], modes[0]
    if _line(entry) not in {"FCLFCL", "SHIPPER'S LOAD, STOW AND COUNT;FCLFCL;SAID TO CONTAIN"}:
        return None
    x, y, _, v = heading["box"]
    left, top, _, _ = entry["box"]
    if (
        heading["index"] >= entry["index"]
        or abs(left - x) > v - y
        or top < y
        or top - v > 2 * (v - y)
    ):
        return None
    return {
        "rule": "explicit_fused_fcl_endorsement",
        "page": 0,
        "regions": [heading["index"], entry["index"]],
    }


def _reefer(record, idx):
    target = record["target"]
    back = record["pages"][1]["regions"]
    cells = _anchors(target, back)
    if idx >= len(cells):
        return None
    ctr = target["containerInformation"][idx]
    if (
        ctr.get("sizeCategory") != "FORTY_FOOT_HIGH_CUBE"
        or ctr.get("typeCategory") != "REFRIGERATED"
    ):
        return None
    cell = cells[idx]
    i = cell["index"]
    if i + 1 >= len(back):
        return None
    label = back[i + 1]
    if _line(label) != "40' HIGH CUBE REEFER":
        return None
    left, top, _, bottom = cell["box"]
    x, y, _, _ = label["box"]
    if abs(left - x) > bottom - top or y < bottom or y - bottom > bottom - top:
        return None
    return {"rule": "explicit_reefer_below_identifier", "page": 1, "regions": [i, i + 1]}


def review(record, issue):
    match = _SIZE.fullmatch(issue)
    if issue not in (_COUNTER, _LOAD) and not match:
        return None
    sequence = _rider(record["target"], record["pages"])
    if not sequence:
        return None
    if issue == _COUNTER:
        return sequence
    if issue == _LOAD:
        return _fcl(record)
    return _reefer(record, int(match[1]))


def mass_precision_hold(record):
    """Unrounded generated mass lines can split before KGS.

    The observed unit is kg, for which even milligrams fit six places.
    Test the whole numeric fragment, not generic punctuation in IDs.
    """
    pages = record["pages"]
    if len(pages) != 2:
        return False
    return any(
        re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})*\.[0-9]{7,}(?: KGS\.)?", _line(r))
        for r in pages[1]["regions"]
    ) and bool(_rider(record["target"], pages))


def row_net_witness(target, pages):
    """Refuse an arithmetic aggregate without a dedicated total, even if it equals gross.

    Only applicable to the observed two-page ledger with a full European
    decimal-comma net reading inside every equipment band. A missed row, a
    second net heading or a disagreement leaves the general evidence veto intact.
    """
    goods = target.get("goodsItemDetails", [])
    if len(goods) != 1 or len(pages) != 2:
        return None
    mass = goods[0].get("netWeight")
    gross = goods[0].get("grossWeight")
    if not mass or mass["unit"] != "kilogram" or not gross or gross["unit"] != "kilogram":
        return None
    if not _rider(target, pages):
        return None
    regions = pages[1]["regions"]
    anchors = _anchors(target, regions)
    if len(anchors) < 2:
        return None
    net = [
        (p["index"], r)
        for p in pages
        for r in p["regions"]
        if re.search(r"\b(?:NET|NETT|N\.?\s*W\.?)\b", _line(r))
    ]
    if len(net) != len(anchors):
        return None
    heading = _one(regions, "GROSS CARGO")
    if not heading:
        return None
    weights = [
        (r, Decimal(m[1].replace(",", ""))) for r in regions if (m := _GROSS.fullmatch(_line(r)))
    ]
    if len(weights) != len(anchors) + 1:
        return None
    total, amount = weights.pop()
    if amount != sum(v for _, v in weights) or amount != Decimal(str(gross["value"])):
        return None
    x, _, u, _ = heading["box"]
    if not x <= (total["box"][0] + total["box"][2]) / 2 <= u:
        return None
    values = []
    witnesses = []
    for i, ((page, row), anchor) in enumerate(zip(net, anchors, strict=True)):
        end = anchors[i + 1]["index"] if i + 1 < len(anchors) else len(regions)
        if page != 1 or not anchor["index"] < row["index"] < end:
            return None
        parsed = _NET.fullmatch(_line(row))
        if not parsed:
            return None
        value = Decimal(parsed[1].replace(".", "").replace(",", "."))
        line, weight = weights[i]
        left, top, right, _ = line["box"]
        if (
            not x <= (left + right) / 2 <= u
            or abs(top - anchor["box"][1]) > anchor["box"][3] - anchor["box"][1]
        ):
            return None
        if not 0 < value <= weight:
            return None
        values.append(value)
        witnesses.append([anchor["index"], row["index"], line["index"]])
    if sum(values) != Decimal(str(mass["value"])) or total["index"] <= weights[-1][0]["index"]:
        return None
    return {
        "rule": "remove_unprinted_sum_of_rider_nets",
        "page": 1,
        "rows": witnesses,
        "grossTotal": total["index"],
    }


def _row_center(region):
    return (region["box"][1] + region["box"][3]) / 2


def omit_mixed_sums(target, pages, reviews):
    """Retain every equipment link and every printed package row.

    Remove only an unprinted aggregate over explicit '+' components. The
    independent ledger is bound to the exact render by bind_placement.
    Validate the full ordered component inventory and its position before
    mutating any row, including those with no omission.
    """
    goods = target.get("goodsItemDetails", [])
    if not reviews or len(goods) != 1 or not _rider(target, pages):
        raise ValueError("unverified rider package scope")
    back = pages[1]["regions"]
    anchors = _anchors(target, back)
    splits = goods[0]["splitGoodsPlacement"]
    if len(anchors) < 2 or [s["equipmentIdentifier"] for s in splits] != [
        r["text"].strip() for r in anchors
    ]:
        raise ValueError("reviewed rider membership changed")
    packages = [p["packageQuantity"] for p in goods[0]["numberAndTypeOfPackages"]]
    consumed = 0
    witnessed = []
    for ordinal, (anchor, allocation) in enumerate(zip(anchors, splits, strict=True)):
        qty = allocation["packageQuantity"]
        parts = []
        while sum(parts) < qty and consumed < len(packages):
            parts.append(packages[consumed])
            consumed += 1
        if not parts or sum(parts) != qty:
            raise ValueError("package component inventory incomplete")
        if len(parts) == 1:
            continue
        if len(witnessed) >= len(reviews):
            raise ValueError("unreviewed aggregate in rider")
        observed = reviews[len(witnessed)]
        ref = observed["descriptionRegion"]
        if (
            observed["page"] != 1
            or observed["ordinal"] != ordinal
            or observed["idRegion"] != anchor["index"]
            or observed["qty"] != qty
            or observed["parts"] != parts
            or not 0 <= ref < len(back)
            or back[ref]["index"] != ref
        ):
            raise ValueError("rider package proof changed")
        row = back[ref]
        # Nearest unique equipment row, irrespective of interleaving in OCR order.
        distance = abs(_row_center(row) - _row_center(anchor))
        if any(
            other is not anchor and abs(_row_center(row) - _row_center(other)) <= distance
            for other in anchors
        ):
            raise ValueError("rider package association changed")
        line = _line(row)
        printed = [int(v) for v in re.findall(r"(?:^|\+\s*)(\d+)\s+[A-Z]", line)]
        if printed != parts or re.search(rf"(?<![\d.,]){qty}(?![\d.,])", line):
            raise ValueError("rider package components changed")
        witnessed.append(ordinal)
    if consumed != len(packages) or len(witnessed) != len(reviews):
        raise ValueError("unaccounted rider components")
    for ordinal in witnessed:
        del splits[ordinal]["packageQuantity"]
