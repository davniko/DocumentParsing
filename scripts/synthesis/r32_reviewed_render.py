"""Render one personally reviewed set of native proposals, keeping all failures."""

import argparse
from pathlib import Path

from tokenizers import Tokenizer

from document_ocr.spatial_inputs.page_budget import PageBudget
from scripts.synthesis.r32_cohort_gate import TOK, gate, shapes
from scripts.synthesis.r32_long_inventory import run as extend_riders
from scripts.synthesis.r32_native_batch import approve, native, readback
from scripts.synthesis.r32_pilot import read


def reviewed(d, digest, suffixes):
    props = sorted((d / "native-wording").glob("syn*.json"))
    reject = []
    for suffix in suffixes:
        ids = [p.stem for p in props if p.stem.endswith(suffix)]
        if len(ids) != 1:
            raise ValueError("ambiguous reviewed proposal: " + suffix)
        reject.extend(ids)
    approve(d, digest, reject)
    try:
        native(d, "render")
    except ValueError:
        receipt = d / "native/campaign.json"
        if not receipt.exists() or not read(receipt)["failures"]:
            raise
    readback(d)
    records = gate(d, shapes(), PageBudget(Tokenizer.from_file(str(TOK))))
    extend_riders(d)
    print("screened", len(records), "eligible", sum(not r["screen"] for r in records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("digest")
    p.add_argument("reject", nargs="*")
    a = p.parse_args()
    reviewed(a.directory, a.digest, a.reject)
