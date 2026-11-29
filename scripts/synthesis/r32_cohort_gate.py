"""Screen final-native R32 examples against their stratum, evidence and token limits."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from document_ocr.atomic import atomic_publish_json
from document_ocr.spatial_inputs.paddle import pages_from_record, serialize_pages
from document_ocr.spatial_inputs.page_budget import PageBudget
from document_ocr.synthesis.generators import validate_container_number
from document_ocr.training.tasks import canonical_json
from scripts.synthesis.r32_native_batch import pin
from scripts.synthesis.r32_pilot import BASE, ROOT, read

TOK = ROOT / "artifacts/kie-training/r31-r64-local-e10-smooth001-v1/final-adapter/tokenizer.json"


def mask(t):
    es = t.get("containerInformation", [])
    groups = t.get("goodsItemDetails", [{}])
    placement = {x["equipmentIdentifier"]: x for x in groups[0].get("splitGoodsPlacement", [])}
    return tuple(
        (
            e["equipmentIdentifier"] in placement,
            "packageQuantity" in placement.get(e["equipmentIdentifier"], {}),
            bool(e.get("sealNumbers")),
        )
        for e in es
    )


def shapes():
    out = defaultdict(set)
    for split in ("real-train", "synthetic-train"):
        with (BASE / (split + ".jsonl")).open() as f:
            for line in f:
                r = json.loads(line)
                out[r["sourceDocumentId"]].add(mask(r["target"]))
    return out


def normalized(s):
    return "".join(ch for ch in s.upper() if ch.isalnum())


def gate(d, supported, budget):
    records = []
    for r in read(d / "cohort-readback.json"):
        n = read(ROOT / r["rendered"]["path"])
        t = n["target"]
        g = t["goodsItemDetails"][0]
        pg = pages_from_record(n)
        txt = normalized(n["joinedRawText"])
        es = t.get("containerInformation", [])
        # A column's short continuation can follow other columns in Paddle
        # order. Join only fragments from the same reviewed physical owner.
        blocks = [
            normalized("".join(f["text"] for f in b["physicalFragments"]))
            for page in n["geometry"]["pages"]
            for b in page["blocks"]
        ]
        placed = {x["equipmentIdentifier"]: x for x in g.get("splitGoodsPlacement", [])}
        q = sum(x["packageQuantity"] for x in g["numberAndTypeOfPackages"])
        diagnostics = []

        def test(ok, why, diagnostics=diagnostics):
            if not ok:
                diagnostics.append(why)

        test(mask(t) in supported[r["parent"]], "new native visibility shape needs source review")
        for e in es:
            i = e["equipmentIdentifier"]
            test(
                validate_container_number(i) and (i in txt or any(i in b for b in blocks)),
                "ID invalid or lacks visible digits",
            )
            for seal in e.get("sealNumbers", []):
                literal = normalized(seal)
                test(
                    literal in txt or any(literal in b for b in blocks),
                    "seal lacks literal witness",
                )
        if (
            placed
            and len(placed) == len(es)
            and all("packageQuantity" in p for p in placed.values())
        ):
            test(
                sum(p["packageQuantity"] for p in placed.values()) == q,
                "complete quantities do not conserve declared total",
            )
        co = r["cohort"]
        shape = r["shape"]
        if co == "inventory":
            test(
                bool(es)
                and (
                    r["sealed"] == 0
                    if shape == "short-unsealed"
                    else r["sealed"] == len(es) and len(es) >= 8
                ),
                "inventory shape not observed",
            )
        elif co == "allocation":
            test(len(es) > 1 and len(placed) == len(es), "needs identified memberships")
            test(
                {
                    "membership-only": r["quantified"] == 0,
                    "partial": 0 < r["quantified"] < len(es),
                    "complete": r["quantified"] == len(es),
                }[shape],
                "quantity visibility did not materialize",
            )
        elif co == "mixed":
            if shape == "public-groups":
                test(
                    r["publicGroups"] > 1
                    and r["distinctCategories"] > 1
                    and len(es) > 1
                    and r["packageProjection"] == "shipment",
                    "not distinct shipment-level declarations",
                )
            elif shape == "nested-control":
                test(
                    r["publicGroups"] == 1
                    and r["privatePackingRelation"] in {"CONTAINS", "ON_SUPPORT", "SUPPORTS"},
                    "no distinct inner/support ledger",
                )
            else:
                test(r["publicGroups"] == 1, "single-group control contains additional public rows")
        elif co == "boundary":
            test(bool(r["observedBoundaries"]), "no matched boundary readback")
            if r.get("contrast"):
                test(
                    bool(r["contrastWitness"]),
                    "requested opposite owner not observed on shared line",
                )
        # Keep budget breaches separate from geometry errors and from actual model recall.
        frames = serialize_pages(pg)
        (view,) = budget.apply([frames])
        target_tokens = (
            len(budget.tokenizer.encode(canonical_json(t), add_special_tokens=False)) + 1
        )
        test(len(pg) <= 5 and view.tokens <= 19200, "document exceeds page/input budget")
        test(target_tokens + 1 <= 3329, "target plus EOS and decoder start exceeds generation cap")
        test(not view.cuts, "new clipped tail needs explicit independent evidence review")
        records.append(
            {
                **r,
                "screen": diagnostics,
                "targetTokensIncludingEOS": target_tokens,
                "positionedTokens": view.tokens,
                "pages": len(pg),
                "newPageCuts": len(view.cuts),
            }
        )
    atomic_publish_json(
        d / "eligibility-v2.json",
        {
            "records": records,
            "nativeReadback": pin(d / "cohort-readback.json"),
            "tokenizer": pin(TOK),
            "scope": "screen, not release authorization",
        },
    )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories", nargs="+", type=Path)
    args = p.parse_args()
    sh = shapes()
    budget = PageBudget(Tokenizer.from_file(str(TOK)))
    for directory in args.directories:
        rows = gate(directory.resolve(), sh, budget)
        print(directory.name, len(rows), sum(not r["screen"] for r in rows))
