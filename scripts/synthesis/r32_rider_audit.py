"""Read every printed rider inventory row back independently of the extension code."""

import argparse
import re
from decimal import Decimal
from itertools import pairwise
from pathlib import Path

from tokenizers import Tokenizer

from document_ocr.atomic import atomic_publish_json
from document_ocr.spatial_inputs.paddle import pages_from_record, serialize, serialize_pages
from document_ocr.spatial_inputs.page_budget import PageBudget
from document_ocr.synthesis.generators import validate_container_number
from document_ocr.training.tasks import canonical_json
from scripts.synthesis.r32_cohort_gate import TOK
from scripts.synthesis.r32_native_batch import pin
from scripts.synthesis.r32_pilot import read


def audit(directory):
    nf = directory / "record.json"
    lf = directory / "ledger.json"
    r = read(nf)
    led = read(lf)["rows"]
    p = pages_from_record(r)
    t = r["target"]
    (g,) = t["goodsItemDetails"]
    (pkg,) = g["numberAndTypeOfPackages"]

    def check(value, err):
        if not value:
            raise ValueError(err)

    check(
        all(
            serialize(p, geometry=mode) == r[key]
            for mode, key in [
                ("none", "joinedRawText"),
                ("centroid", "positionedText"),
                ("bbox", "bboxText"),
            ]
        ),
        "text/coordinates",
    )
    expected = [v["id"] for v in led]
    check(10 <= len(led) <= 20 and len(led) == (len(p) - 1) * 5, "unreviewed sheet count")
    check(
        len(set(expected)) == len(led) and all(validate_container_number(i) for i in expected),
        "invalid or repeated ID",
    )
    check(
        [x["equipmentIdentifier"] for x in t["containerInformation"]] == expected
        and all(not x.get("sealNumbers") for x in t["containerInformation"]),
        "seal or inventory mismatch",
    )
    check(
        g["splitGoodsPlacement"]
        == [{"equipmentIdentifier": v["id"], "packageQuantity": v["quantity"]} for v in led],
        "wrong visible allocation",
    )
    check(sum(v["quantity"] for v in led) == pkg["packageQuantity"], "shipment count")
    for k, role in [("grossKg", "grossWeight"), ("netKg", "netWeight")]:
        check(sum(Decimal(v[k]) for v in led) == Decimal(str(g[role]["value"])), "shipment mass")
    for a, b in pairwise(led):
        check(a["serialRange"][1] + 1 == b["serialRange"][0], "broken package range")
    for i, page in enumerate(p[1:]):
        lines = [r.text for r in page.regions]
        rs = led[i * 5 : i * 5 + 5]
        check(
            [x for x in lines if re.fullmatch(r"[A-Z]{4}[0-9]{7}", x)] == [v["id"] for v in rs],
            "page order",
        )
        check(
            f"Page {i + 1} of {len(p) - 1}" in lines and "Container Numbers, Seal" in lines,
            "heading",
        )
        check(
            any(line.startswith("SHIPPER DECLARES FOR HIS EXCLUSIVE USE") for line in lines)
            == (i == len(p) - 2),
            "duplicated or missing summary",
        )
        for j, v in enumerate(rs):
            start = lines.index(v["id"])
            stop = lines.index(rs[j + 1]["id"]) if j < 4 else len(lines)
            cells = lines[start:stop]
            check(re.match(rf"^{v['quantity']}\s", cells[1]), "row count")
            check(f"{Decimal(v['grossKg']):,.3f}" in cells, "row gross")
            check(
                ("NET KGS: " + f"{Decimal(v['netKg']):,.0f}".replace(",", ".") + " KG") in cells,
                "row net",
            )
            a, b = v["serialRange"]
            check(
                b - a + 1 == v["quantity"] and any(x.endswith(f" NOS. {a} - {b}") for x in cells),
                "serial-range witness",
            )
    tokenizer = Tokenizer.from_file(str(TOK))
    frames = serialize_pages(p)
    (bounded,) = PageBudget(tokenizer).apply([frames])
    length = len(tokenizer.encode(canonical_json(t), add_special_tokens=False)) + 1
    check(
        not bounded.cuts and bounded.tokens <= 19200 and length + 1 <= 3329, "token-budget overflow"
    )
    proof = {
        "record": pin(nf),
        "ledger": pin(lf),
        "rowsRead": len(led),
        "pages": len(p),
        "seals": 0,
        "targetTokensIncludingEOS": length,
        "positionedTokens": bounded.tokens,
        "pageTokens": [len(tokenizer.encode(f)) for f in frames],
    }
    atomic_publish_json(directory / "readback.json", proof)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(audit(parser.parse_args().directory))
