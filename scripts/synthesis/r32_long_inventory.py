"""Generate at most one bounded long-inventory replacement per fresh short shipment."""

import argparse
from pathlib import Path

from document_ocr.atomic import atomic_publish_json
from document_ocr.synthesis.paddle_templates import PaddleTemplateCatalog
from scripts.synthesis.r32_native_batch import pin
from scripts.synthesis.r32_pilot import ROOT, WORK, read
from scripts.synthesis.r32_rider_audit import audit
from scripts.synthesis.r32_unsealed_rider import PARENT, extend


def run(directory):
    catalog = PaddleTemplateCatalog(ROOT, pin(WORK / "catalog.json"))
    report = []
    candidates = [
        r
        for r in read(directory / "eligibility-v2.json")["records"]
        if r["parent"] == PARENT and not r["screen"] and r["shape"] == "short-unsealed"
    ]
    for i, r in enumerate(candidates):
        evidence = read(ROOT / r["candidate"]["path"])
        native = read(ROOT / r["rendered"]["path"])
        # Four riders is the tested five-page limit. Also retain a shorter control.
        riders = 3 if i % 3 == 1 else 4
        save = directory / "long-inventories" / r["id"]
        try:
            row, led, proof = extend(
                native,
                evidence,
                catalog.engine,
                riders=riders,
                seed=evidence["seed"],
                redistribute=True,
            )
        except ValueError as e:
            report.append({"source": r["id"], "held": str(e)})
            continue
        atomic_publish_json(save / "record.json", row)
        atomic_publish_json(
            save / "ledger.json",
            {
                "underlyingShipment": r["id"],
                "native": r["rendered"],
                "candidate": r["candidate"],
                "sampling": "whole-lot budget-preserving exchanges",
                "rows": led,
                "proof": proof,
            },
        )
        receipt = audit(save)
        report.append(
            {"source": r["id"], "receipt": pin(save / "readback.json"), "rows": receipt["rowsRead"]}
        )
    atomic_publish_json(directory / "long-inventory-results.json", report)
    print([(r.get("rows"), r.get("held")) for r in report])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    run(p.parse_args().directory)
