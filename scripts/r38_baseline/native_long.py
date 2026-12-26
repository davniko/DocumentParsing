"""Audit the originals count cell and the two inventories in a bag-marked annexure."""

from __future__ import annotations

import re
from decimal import Decimal
from itertools import pairwise

_ORIGINALS = re.compile(r"No\.?\s*(?:of\s+)?Ori?ginal Bills of Lading:?", re.I)
_MASS = r"([0-9]+(?:\.[0-9]+)?)"
_NET = re.compile(rf"NET WT\. {_MASS} KGS")
_GROSS = re.compile(rf"{_MASS} KGS")
_PACKED = re.compile(rf"PACKING\s*:\s*IN {_MASS} KG (?:NET )?(?:JUMBO |PLASTIC )?BAGS\b")
_BAG_MASS = re.compile(rf"NET WT\. {_MASS} KGS PER (?:JUMBO |PLASTIC )?BAG")
_UNITS = {"metric_tonne": 1000, "kilogram": 1}


def review(record, issue):
    """Use the next same-column label as the physical boundary of a tall originals cell."""
    total = record["target"].get("numberOfOriginals")
    if type(total) is not int or issue != f"numberOfOriginals_unwitnessed:expected={total}":
        return None
    cover = record["pages"][0]["regions"]
    labels = [r for r in cover if _ORIGINALS.fullmatch(r["text"].strip())]
    stops = [r for r in cover if r["text"].strip().upper() == "SHIPPED ON BOARD DATE"]
    if len(labels) != 1 or len(stops) != 1:
        return None
    label, stop = labels[0], stops[0]
    left, _, right, top = label["box"]
    x, bottom, u, _ = stop["box"]
    cell = []
    for r in cover:
        a, b, c, d = r["box"]
        if min(d, bottom) > max(b, top) and min(right, c) > max(left, a):
            cell.append(r)
    if len(cell) != 1:
        return None
    value = cell[0]
    a, b, c, d = value["box"]
    if (
        value["text"].strip() != str(total)
        or not max(left, x) <= a < c <= min(right, u)
        or not top <= b < d <= bottom
    ):
        return None
    return {
        "rule": "bounded_originals_count",
        "page": 0,
        "regions": [label["index"], value["index"], stop["index"]],
    }


def _kg(mass):
    if not mass or mass["unit"] not in _UNITS:
        return None
    return Decimal(str(mass["value"])) * _UNITS[mass["unit"]]


def _inventory(lines, ids, pattern):
    """Bound each row by the next equipment ID before interpreting weight or package tokens."""
    starts = [
        (i, s.split("/", 1)[0]) for i, s in enumerate(lines) if re.match(r"[A-Z]{4}[0-9]{7}/", s)
    ]
    if [ident for _, ident in starts] != ids:
        return None
    rows = []
    for start, end in pairwise([i for i, _ in starts] + [len(lines)]):
        cells = lines[start + 1 : end]
        weights = [Decimal(m[1]) for s in cells if (m := pattern.fullmatch(s))]
        if len(weights) != 1:
            return None
        rows.append((weights[0], cells))
    return rows


def bag_review(record):
    """A fixed 'marks on bags' legend cannot be reused with arbitrary cargo.

    This is the two-list annexure convention: per-unit net masses followed by a
    second inventory of the same equipment with seals, gross masses and counts.
    Check printed figures against each other even when all extracted leaves match.
    """
    raw = record["joinedRawText"]
    if "MARKS ON BAGS" not in raw or "ANNEXURE SHEET FOR B/L NO:" not in raw:
        return None
    target = record["target"]
    items = target.get("goodsItemDetails", [])
    if len(items) != 1:
        return "bag_marks_ambiguous_scope"
    goods = items[0]
    packages = goods.get("numberAndTypeOfPackages", [])
    bags = [p for p in packages if p["packageFamily"] == "BAG"]
    if not bags:
        return "bag_marks_without_declared_bags"
    pages = record["pages"]
    if len(pages) != 2:
        return "bag_annexure_pages"
    cover, annex = [[r["text"].strip() for r in page["regions"]] for page in pages]
    heading = "ANNEXURE SHEET FOR B/L NO: " + target["billOfLadingNumber"]
    if annex.count(heading) != 1 or annex.count("Container No") != 1:
        return "bag_annexure_heading"
    split = annex.index("Container No")
    if annex[split : split + 4] != ["Container No", "Seal No", "Gross Wt.", "Packages"]:
        return "bag_annexure_columns"
    equipment = target.get("containerInformation", [])
    ids = [e["equipmentIdentifier"] for e in equipment]
    placement = goods.get("splitGoodsPlacement", [])
    if not ids or len(set(ids)) != len(ids) or [a["equipmentIdentifier"] for a in placement] != ids:
        return "bag_annexure_placement"
    # Slash-delimited ID/type rows recur in both lists. Commercial references
    # elsewhere on the cover also contain slashes, so start at the inventory caption.
    if cover.count("Container No.") != 1:
        return "bag_inventory_heading"
    first = cover[cover.index("Container No.") + 1 :] + annex[annex.index(heading) + 1 : split]
    net = _inventory(first, ids, _NET)
    gross = _inventory(annex[split + 4 :], ids, _GROSS)
    if not net or not gross:
        return "bag_inventory_incomplete"
    if sum(v for v, _ in net) != _kg(goods.get("netWeight")) or sum(v for v, _ in gross) != _kg(
        goods.get("grossWeight")
    ):
        return "bag_inventory_mass_disagrees"
    single = len(packages) == 1
    mass = None
    if single:
        rates = [Decimal(m[1]) for s in cover if (m := _BAG_MASS.fullmatch(s))]
        if len(rates) != 1 or any(Decimal(m[1]) != rates[0] for m in _PACKED.finditer(raw)):
            return "bag_unit_mass_disagrees"
        mass = rates[0]
    kind = r"(?:PLASTIC )?(?:BAG(?:S|\(S\))?|BGS)" if single else r"(?:PACKAGE(?:S|\(S\))?|PKGS?)"
    quantity = re.compile(rf"([0-9]+) {kind}")
    total = 0
    for eq, allocation, (n, _), (g, cells) in zip(equipment, placement, net, gross, strict=True):
        counts = [int(m[1]) for s in cells if (m := quantity.fullmatch(s))]
        seals = [s["sealNumber"] for s in eq.get("seals", [])]
        if len(seals) != 1 or cells.count(seals[0]) != 1:
            return "bag_inventory_seal"
        if len(counts) != 1 or counts[0] != allocation.get("packageQuantity"):
            return "bag_inventory_count"
        if g < n or (mass is not None and mass * counts[0] != n):
            return "bag_inventory_row_mass"
        total += counts[0]
    if any("packageQuantity" not in p for p in packages) or total != sum(
        p["packageQuantity"] for p in packages
    ):
        return "bag_package_total"
    return None
