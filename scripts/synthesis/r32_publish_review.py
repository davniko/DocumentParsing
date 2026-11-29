"""Select from reviewed pools across attempts, excluding every earlier decision."""

import argparse
from collections import Counter

from document_ocr.hashing import canonical_json_sha256
from scripts.synthesis.r32_pilot import WORK
from scripts.synthesis.r32_release_batch import publish, select

# Individually examined proposals excluded from this targeted training increment.
# Neither retaining a proposal on disk nor passing the typed schema certifies it.
EXCLUDE = {
    "364c55b2": "unrelated crude bulk oil/machinery/tea list; poor packing control",
    "821f1be1": "outside ordinary cargo emphasis",
    "6dc2ab06": "waste oils/food seasonings make a poor shared packing control",
    "adc47dc9": "unintended DRYED token",
    "6b43e945": "unintended CARDIED token",
    "79f7ed69": "outside selected ordinary mixed controls",
    "6d7e4fb": "outside selected ordinary allocation controls",
    "860dcd5": "implausible personal-use toilet brush wording",
    "fc09bb0": "cured crab and wool packaging is not a useful absence control",
    "3709d1f": "PETROLE OILS wording needs fresh generation",
    "98432d62": "outside selected ordinary allocation controls",
    "6b424b6": "unintended ORTHOPEAEDIC token",
    "a46d99d": "ambiguous repeated jumbo bag inside jumbo bag for flat packing",
    "2166818": "ambiguous repeated jumbo bag inside jumbo bag for flat packing",
    "4abdd44": "unintended ROSIN OLI spelling",
    "8aecf58": "doubled non-compressed bale phrase",
    "bcf68b5": "strained combined ambient shipment; use clearer boundary control",
    "3732e99": "use ordinary civilian cargo for the new nested-control selection",
    "507637b": "outside selected ordinary inventory controls",
    "45ad738": "outside selected ordinary mixed controls",
    "df2eb20": "unintended PALLETTIZED spelling in an already strained combined shipment",
    "9e0c82f": "outside selected ordinary boundary controls",
    "2c65e6ac": "three-digit B/L serial independently reused from another new shipment",
}


def pools(number):
    dirs = [WORK / d for d in ("pilot", "pilot-supplement", "pilot-reserve")]
    dirs += sorted(
        d for d in WORK.glob("batch-*") if d.is_dir() and int(d.name.split("-")[1]) <= number
    )
    if any(not (d / "eligibility-v2.json").exists() for d in dirs):
        raise ValueError("an included attempt is not yet reviewed")
    riders = sorted({f.parent for d in dirs for f in d.glob("long-inventories/*/readback.json")})
    return dirs, riders


def proposed(number):
    dirs, riders = pools(number)
    return select(number, dirs, EXCLUDE, riders)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("number", type=int)
    p.add_argument("--approve")
    a = p.parse_args()
    rows = proposed(a.number)
    digest = canonical_json_sha256(rows)
    print(digest, dict(Counter((r["cohort"] + "/" + r["shape"]) for r in rows)))
    if a.approve:
        if a.approve != digest:
            raise ValueError("batch changed since review")
        print(publish(a.number, rows)["counts"])
