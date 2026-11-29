"""Bounded measured five-row MSC rider extension, not a generic page cloner."""

import argparse
import json
import re
from copy import deepcopy
from dataclasses import asdict, replace
from decimal import Decimal
from math import lcm
from pathlib import Path

from document_ocr.atomic import atomic_publish_json
from document_ocr.hashing import canonical_json_sha256, sha256_file
from document_ocr.label_schemas.bill_of_lading_r32 import project_printed_target
from document_ocr.spatial_inputs.paddle import pages_from_record, serialize, validate
from document_ocr.synthesis.generators import DeterministicStream, generate_container_number
from document_ocr.synthesis.paddle_reflow import PaddleBlock
from document_ocr.synthesis.paddle_templates import PaddleTemplateCatalog
from document_ocr.synthesis.paddle_validation import check_synthetic_relations
from document_ocr.training.tasks import get_training_task

PARENT = "doc_2418b6d957d1890eff921ae6c0478684de60942b4dad336beea09f2cc170d8cf"
ROOT = Path(__file__).resolve().parents[2]


def require(test, why):
    if not test:
        raise ValueError(why)


def one(values, label):
    values = list(values)
    require(len(values) == 1, f"{label}: expected exactly one owner; found {len(values)}")
    return values[0]


def integer(x):
    require(x == int(x), "printed whole-kilogram presentation cannot represent this mass")
    return int(x)


def continental(x):
    return f"{integer(x):,}".replace(",", ".")


def balanced_counts(qty, capacity, unit_gross, unit_net, unit_volume, multiple, sheets, stream):
    """Redistribute whole packing lots, preserving all measured widths and the shipment total."""
    lot = lcm(multiple, unit_net.as_integer_ratio()[1], unit_gross.as_integer_ratio()[1])
    if any(n % lot for n in qty):
        raise ValueError("printed net/gross precision is incompatible with the packing lattice")
    values = qty * sheets
    indices = sorted(
        range(len(values)), key=lambda ix: stream.derive(str(ix)).bytes(counter=0, length=8)
    )
    before = list(values)
    for left, right in zip(indices[::2], indices[1::2], strict=False):

        def bounds(i):
            lo = 10 ** (len(str(before[i])) - 1)
            c = capacity[i % len(qty)]
            hi = min(
                int(Decimal(c["payloadKg"]) / unit_gross),
                int(Decimal(c["volumeM3"]) / unit_volume),
                10 * lo - 1,
            )
            return (lo + lot - 1) // lot, hi // lot

        lo1, hi1 = bounds(left)
        lo2, hi2 = bounds(right)
        total = (values[left] + values[right]) // lot
        lower = max(lo1, total - hi2)
        upper = min(hi1, total - lo2)
        require(lower <= upper, "infeasible paired lot distribution")
        v = lower + stream.derive(f"pair:{left}:{right}").randbelow(upper - lower + 1)
        values[left], values[right] = lot * v, lot * (total - v)
    require(
        values != before and sum(values) == sum(before),
        "no independent load variability at this capacity",
    )
    return values


def extend(native, candidate, engine, *, riders, seed, redistribute=False):
    require(2 <= riders <= 4, "five-document-page limit allows two through four five-row riders")
    require(
        native["sourceDocumentId"] == candidate["sourceDocumentId"] == PARENT, "unreviewed layout"
    )
    require(native["documentId"] == candidate["documentId"], "mismatched donor-free shipment")
    pages = pages_from_record(native)
    require(len(pages) == 2, "expected cover and one rider")
    src = [[x.text for x in page.regions] for page in pages]
    fact = deepcopy(native["target"])
    (g,) = fact["goodsItemDetails"]
    equip = fact["containerInformation"]
    placement = g["splitGoodsPlacement"]
    (group,) = g["numberAndTypeOfPackages"]
    ids = [e["equipmentIdentifier"] for e in equip]
    require(
        len(ids) == 5 and all("sealNumbers" not in e for e in equip),
        "not a five-row unsealed source",
    )
    require(
        ids == [x["equipmentIdentifier"] for x in placement], "inventory/placement order mismatch"
    )
    plan = candidate["scenario"]["provenance"]
    require(plan["method"] == "independent_full_registry_flat_v1", "not an independent goods draw")
    profile = plan["registryLoadProfile"]
    unitg = Decimal(profile["unit_gross_kg"])
    unitn = Decimal(profile["unit_net_kg"])
    require(
        profile["package_category"] == group["typeCategory"]
        and g["grossWeight"]["unit"] == g["netWeight"]["unit"] == "kilogram",
        "unexpected physical accounting",
    )
    qty = [x["packageQuantity"] for x in placement]
    total = sum(qty)
    n = 5 * riders
    require(
        total == group["packageQuantity"]
        and unitg * total == Decimal(str(g["grossWeight"]["value"]))
        and unitn * total == Decimal(str(g["netWeight"]["value"])),
        "incoherent reference shipment",
    )
    for i, k in enumerate(qty):
        capacity = plan["physicalRows"][i]["capacity"]
        require(
            k * unitg <= Decimal(capacity["payloadKg"])
            and k * Decimal(profile["unit_volume_m3"]) <= Decimal(capacity["volumeM3"]),
            "reference row capacity exceeded",
        )
    first = [one([j for j, t in enumerate(src[1]) if t == id_], "container row") for id_ in ids]
    summary = one(
        [j for j, t in enumerate(src[1]) if t.startswith("SHIPPER DECLARES FOR HIS EXCLUSIVE USE")],
        "rider summary",
    )
    footer = one(
        [j for j, t in enumerate(src[1]) if t == "PLACE AND DATE OF ISSUE"], "rider footer"
    )
    require(first == sorted(first) and first[-1] < summary < footer, "rider sections out of order")
    neweq = []
    newalloc = []
    result = []
    proofs = []
    ledger = []
    occupied = set(ids)
    stream = DeterministicStream(seed, "r32-unsealed-rider", native["documentId"])
    draw = plan["independentDraw"]["provenance"]
    require(
        draw["fixedQuantity"] is None and plan["freshPrivatePacking"]["relation"] == "NONE",
        "a fixed quantity or nested ledger cannot be rescaled by this rider",
    )
    balanced = (
        balanced_counts(
            qty,
            [r["capacity"] for r in plan["physicalRows"]],
            unitg,
            unitn,
            Decimal(profile["unit_volume_m3"]),
            int(draw["quantityMultiple"]),
            riders,
            stream.derive("fresh-loads"),
        )
        if redistribute
        else None
    )
    start = None
    for sheet in range(riders):
        edits = {}

        def setrow(p, i, old, new, edits=edits):
            require(src[p][i] == old and (p, i) not in edits, "ambiguous rider source cell")
            edits[p, i] = (old, new)

        def exact(p, old, new, lo=0, hi=None):
            ix = one(
                [i for i in range(lo, len(src[p]) if hi is None else hi) if src[p][i] == old], old
            )
            setrow(p, ix, old, new)

        def after(p, caption, old, new, offset=1):
            ix = one([i for i, t in enumerate(src[p]) if t == caption], caption) + offset
            setrow(p, ix, old, new)

        after(0, "NO. OF RIDER PAGES", "1", str(riders))
        after(0, "NO. OF RIDER PAGES", "One", {2: "Two", 3: "Three", 4: "Four"}[riders], 2)
        desc = one([t for t in src[0] if re.match(r"5\s*[Xx]\s*", t)], "equipment subtotal")
        exact(0, desc, re.sub(r"^5", str(n), desc))
        after(0, "Total Items :", str(total), str(total * riders))
        after(
            0,
            "Total Gross Weight :",
            f"{unitg * total:.3f} Kgs.",
            f"{unitg * total * riders:.3f} Kgs.",
        )
        exact(
            0,
            "5",
            str(n),
            lo=one([i for i, t in enumerate(src[0]) if t == "cntrs"], "carrier receipt") - 1,
            hi=one([i for i, t in enumerate(src[0]) if t == "cntrs"], "carrier receipt"),
        )
        exact(1, "Page 1 of 1", f"Page {sheet + 1} of {riders}", hi=first[0])
        for i, (lo, hi) in enumerate(zip(first, [*first[1:], summary], strict=True)):
            prefix = ids[i][:4]
            identifier = generate_container_number(
                owner_and_category=prefix,
                stream=stream.derive(f"equipment:{sheet}:{i}"),
                excluded=occupied,
            )
            occupied.add(identifier)
            new_eq = {**equip[i], "equipmentIdentifier": identifier}
            neweq.append(new_eq)
            # Permute complete, already capacity-checked loads within one homogeneous
            # equipment family, preserving the five-row total on every rider.
            # These are narrow rows: transfer loads within the same count width
            # so a new digit cannot push the adjacent commodity onto a new line.
            peers = [h for h, num in enumerate(qty) if len(str(num)) == len(str(qty[i]))]
            j = peers[(peers.index(i) + sheet + 1) % len(peers)]
            require(
                (equip[j]["typeCategory"], equip[j]["sizeCategory"])
                == (equip[i]["typeCategory"], equip[i]["sizeCategory"])
                and plan["physicalRows"][i]["capacity"] == plan["physicalRows"][j]["capacity"],
                "nonexchangeable rider equipment",
            )
            k = qty[j] if balanced is None else balanced[5 * sheet + i]
            newalloc.append({"equipmentIdentifier": identifier, "packageQuantity": k})
            setrow(1, lo, ids[i], identifier)
            cell = one(
                [x for x in range(lo, hi) if re.match(rf"^{qty[i]}\s+[^\d]", src[1][x])],
                "row quantity",
            )
            setrow(1, cell, src[1][cell], re.sub(r"^\d+", str(k), src[1][cell]))
            exact(1, f"{unitg * qty[i]:,.3f}", f"{unitg * k:,.3f}", lo, hi)
            exact(
                1,
                f"NET KGS: {continental(unitn * qty[i])} KG",
                f"NET KGS: {continental(unitn * k)} KG",
                lo,
                hi,
            )
            idx = one(
                [
                    ix
                    for ix in range(lo, hi)
                    if re.fullmatch(r".+ NOS\. [0-9]+ - [0-9]+", src[1][ix])
                ],
                "package serial range",
            )
            prefix_, ab = src[1][idx].rsplit(" NOS. ", 1)
            a, b = map(int, ab.split(" - "))
            require(b - a + 1 == qty[i], "source range does not match row")
            if start is None:
                start = a
            setrow(1, idx, src[1][idx], f"{prefix_} NOS. {start} - {start + k - 1}")
            ledger.append(
                {
                    "page": sheet + 2,
                    "id": identifier,
                    "quantity": k,
                    "grossKg": str(unitg * k),
                    "netKg": str(unitn * k),
                    "serialRange": [start, start + k - 1],
                    **({"fromPhysicalRow": j} if balanced is None else {"equipmentCapacityRow": i}),
                }
            )
            start += k
        exact(
            1,
            "QUANTITY NET KILO:" + continental(unitn * total) + " KG",
            "QUANTITY NET KILO:" + continental(unitn * total * riders) + " KG",
            summary,
            footer,
        )
        subtotal = one(
            [t for t in src[1][summary:footer] if re.fullmatch(rf"TOTAL .+: {total}", t)],
            "cargo package total",
        )
        exact(1, subtotal, subtotal.rsplit(" ", 1)[0] + " " + str(total * riders), summary, footer)
        exact(
            1,
            "TOTAL GROSS KGS: " + continental(unitg * total),
            "TOTAL GROSS KGS: " + continental(unitg * total * riders),
            summary,
            footer,
        )
        exact(
            1,
            f"TOTAL NET KGS: {integer(unitn * total):,}",
            f"TOTAL NET KGS: {integer(unitn * total * riders):,}",
            summary,
            footer,
        )
        decl = one(
            [t for t in src[1][summary:footer] if t.startswith(str(total) + " ")],
            "repeated cargo declaration",
        )
        exact(1, decl, re.sub(r"^\d+", str(total * riders), decl), summary, footer)
        exact(1, f"{unitg * total:,.3f}", f"{unitg * total * riders:,.3f}", summary, footer)
        blocks = tuple(
            PaddleBlock(f"rider:{p}:{i}", p, (i,), (old,), new)
            for (p, i), (old, new) in edits.items()
            if old != new
        )
        fitted, geometry = engine.render(
            pages, blocks, identity=native["documentId"], reading_order="source"
        )
        # A split scalar or extra fragment needs a different measured source.
        for p, bp in enumerate(fitted):
            expected = [edits.get((p, i), (t, t))[1] for i, t in enumerate(src[p])]
            split = [
                b["owner"]
                for b in geometry["pages"][p]["blocks"]
                if [f["text"] for f in b["physicalFragments"]] != [b["text"]]
            ]
            require(
                [r.text for r in bp.regions] == expected,
                f"page {p + 1} source-order or one-cell fit changed: {split}",
            )
        if sheet == 0:
            result.append(fitted[0])
        regs = (
            fitted[1].regions
            if sheet == riders - 1
            else fitted[1].regions[:summary] + fitted[1].regions[footer:]
        )
        result.append(
            replace(
                fitted[1],
                index=sheet + 1,
                regions=tuple(replace(r, index=i) for i, r in enumerate(regs)),
            )
        )
        proofs.append(
            {
                "page": sheet + 2,
                "sourceOwnedEdits": len(blocks),
                "geometrySha256": canonical_json_sha256(geometry),
            }
        )
    fact["containerInformation"] = neweq
    g["splitGoodsPlacement"] = newalloc
    group["packageQuantity"] = total * riders
    for key, value in [("grossWeight", unitg), ("netWeight", unitn)]:
        g[key]["value"] = float(value * total * riders)
    validate(tuple(result))
    fact = project_printed_target(fact)
    get_training_task("bill_of_lading_extraction_r32_reduced_direct").canonicalize(fact)
    check_synthetic_relations(fact)
    text = serialize(tuple(result), geometry="none")
    require(
        all(text.count(e["equipmentIdentifier"]) == 1 and not e.get("sealNumbers") for e in neweq),
        "ID/seal readback",
    )
    return (
        {
            "documentId": "syn_r32_rider_"
            + canonical_json_sha256(
                [native["documentId"], seed, riders]
                + (["balanced-loads-v1"] if redistribute else [])
            )[:24],
            "sourceDocumentId": PARENT,
            "target": fact,
            "pages": [asdict(p) for p in result],
            "joinedRawText": text,
            "positionedText": serialize(tuple(result)),
            "bboxText": serialize(tuple(result), geometry="bbox"),
        },
        ledger,
        proofs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--riders", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    work = ROOT / "artifacts/synthesis-campaigns/r32-20261128"
    cf = work / "catalog.json"
    cat = PaddleTemplateCatalog(
        ROOT, {"path": str(cf.relative_to(ROOT)), "sha256": sha256_file(cf)}
    )
    path = one((a.control / "native").glob("syn*.json"), "reference")
    cp = a.control / "sampling/candidates" / path.name
    row, rows, proof = extend(
        json.loads(path.read_bytes()),
        json.loads(cp.read_bytes()),
        cat.engine,
        riders=a.riders,
        seed=a.seed,
    )
    dst = a.control / f"rider-{a.riders}-seed-{a.seed}"
    atomic_publish_json(dst / "record.json", row)
    atomic_publish_json(
        dst / "ledger.json",
        {
            "status": "staged_for_review",
            "baseNativeSha256": sha256_file(path),
            "baseCandidateSha256": sha256_file(cp),
            "rows": rows,
            "proof": proof,
        },
    )
    print(row["documentId"], len(rows), len(row["pages"]))
