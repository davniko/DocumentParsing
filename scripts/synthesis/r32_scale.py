"""Book additions by observed source capabilities, not by generated document count alone."""

import argparse
import hashlib
import json
from collections import Counter

from document_ocr.atomic import atomic_publish_json
from scripts.synthesis.r32_campaign_plan import write_plan
from scripts.synthesis.r32_pilot import BASE, ROOT, WORK, read
from scripts.synthesis.r32_release_batch import QUOTAS, STORE


def compact(text):
    return "".join(c for c in text.upper() if c.isalnum())


def discover():
    cap = read(WORK / "capability-matrix.json")
    count = Counter()
    provenance = {}
    old = set()
    for rr in (ROOT / "artifacts/synthesis-campaigns/r31-boundaries-20261109").glob(
        "batch-*/native-review.json"
    ):
        old.update(v["source"] for v in read(rr)["results"])
    for split in ["real-train", "synthetic-train"]:
        for line in (BASE / (split + ".jsonl")).open():
            r = json.loads(line)
            s = r["sourceDocumentId"]
            if s not in cap or count[s] >= 3:
                continue
            hits = []
            roles = r["target"].get("parties", {})
            for role, party in roles.items():
                for v in party if isinstance(party, list) else [party]:
                    if not isinstance(v, dict):
                        continue
                    n = compact(v.get("name", ""))
                    a = compact(v.get("addressLine", ""))
                    if len(n) < 6 or len(a) < 6:
                        continue
                    suffix = n[-10:]
                    prefix = a[:10]
                    if any(
                        suffix + join + prefix in compact(raw)
                        for raw in r["joinedRawText"].splitlines()
                        for join in ("", "ADDRESS", "ADDR")
                    ):
                        hits.append(role)
            if hits:
                count[s] += 1
                provenance.setdefault(s, {"previousR31BoundaryCohort": s in old, "examples": []})[
                    "examples"
                ].append({"id": r["documentId"], "roles": sorted(set(hits)), "split": split})
    atomic_publish_json(WORK / "shared-source-screen.json", provenance)
    print(
        "shared parent candidates",
        len(provenance),
        "outside prior cohort",
        sum(not v["previousR31BoundaryCohort"] for v in provenance.values()),
    )


def schedule(number, revision=0, deficits=None, *, book_ahead=False):
    matrix = read(WORK / "capability-matrix.json")
    screen = read(WORK / "shared-source-screen.json")
    contracts = read(
        ROOT
        / read(ROOT / "configs/synthesis/mpci_bl_curated_v7_paddle.json")["declared_packages"][
            "contracts"
        ]["path"]
    )["sources"]
    slots = []
    used = Counter()
    current = Counter()
    new = Counter()
    for b in range(1, number):
        receipt = STORE / f"batch-{b:02d}" / "certificate.json"
        if receipt.exists() or not book_ahead:
            for x in read(receipt)["selected"]:
                used[x["cohort"], x["parent"]] += 1
        else:
            # Reservations affect selection weight only; they never earn release credit.
            for x in read(WORK / f"batch-{b:02d}" / "slot-assignments.json"):
                used[x["cohort"], x["source"]] += 1
    name = f"batch-{number:02d}" + (f"-replacement-{revision}" if revision else "")
    seed = 2026120000 + number * 100 + revision

    def draw(cohort, shape, count, pred, source_contrasts=None, prefer_dg=False):
        sources = [
            s
            for s, d in matrix.items()
            if d["prerequisite"] == "ready_source" and pred(s, d["prior"])
        ]
        if not sources and count:
            raise ValueError(f"no qualified sources for {cohort}/{shape}")
        for i in range(count):

            def key(s, i=i):
                prioritize = prefer_dg and i % 2 == 0
                return (
                    new[s],
                    int(prioritize and not matrix[s]["family"].startswith("dg")),
                    used[cohort, s],
                    current[cohort, s],
                    hashlib.sha256(f"{seed}:{len(slots)}:{s}".encode()).digest(),
                )

            s = min(sources, key=key)
            new[s] += 1
            current[cohort, s] += 1
            contrast = None
            if source_contrasts:
                role, n, a = source_contrasts[s[4:12]]
                side = "name_end" if (i + number + revision) % 2 == 0 else "address_start"
                word = ["HOUSE", "EXPORT", "TRADING", "CENTRE"][(i // 2 + number + revision) % 4]
                contrast = (side, n if side == "name_end" else a, word, "/parties/" + role)
            slots.append((cohort, shape, s[4:12], contrast))

    desired = deficits or QUOTAS[number - 1]
    # Whole name/postal owners were verified in the pilot audit on final native lines.
    pairs = {
        "2c30f72b": ("consignee", "name_7", "postal_2"),
        "bbbb29ef": ("consignee", "v003", "v004"),
        "e827ecdd": ("consignee", "v001", "v002"),
        "9d4a6b90": ("consignee", "v003", "v004"),
        "0ad3c6b5": ("consignee", "v015", "v014"),
        "630cd159": ("consignee", "recipient_name", "recipient_postal"),
        "dd69725e": ("shipper", "name_13", "postal_0"),
        "49feedab": ("consignee", "v003", "lexical_00"),
        "b8544221": ("consignee", "v003", "v004"),
        "f1f044b2": ("consignee", "name_3", "postal_2"),
    }
    b = desired["boundary"]
    steered = (b + 1) // 2
    control = b // 10
    draw("boundary", "opposite-ownership", steered, lambda s, d: s[4:12] in pairs, pairs)
    draw("boundary", "shared", b - steered - control, lambda s, d: s in screen, prefer_dg=True)
    draw(
        "boundary",
        "clear",
        control,
        lambda s, d: d.get("boundary_separate", 0) and not d.get("incompleteSamplingEquipment"),
        prefer_dg=True,
    )
    i = desired["inventory"]
    short = (i + 1) // 2
    draw(
        "inventory",
        "short-unsealed",
        short,
        lambda s, d: d.get("allSealsAbsent") and d.get("samplingEquipment", 0) > 0,
    )
    draw(
        "inventory",
        "longer-sealed-control",
        i - short,
        lambda s, d: (
            d.get("samplingEquipment", 0) >= 8
            and not d.get("allSealsAbsent")
            and not d.get("incompleteSamplingEquipment")
        ),
    )
    a = desired["allocation"]
    partial = min(2, a // 5)
    missing = (a - partial) // 2
    draw(
        "allocation",
        "partial",
        partial,
        lambda s, d: d.get("partialQuantity") and d.get("samplingEquipment", 0) > 1,
    )
    draw(
        "allocation",
        "membership-only",
        missing,
        lambda s, d: d.get("noQuantity") and d.get("samplingEquipment", 0) > 1,
    )
    draw(
        "allocation",
        "complete",
        a - partial - missing,
        lambda s, d: d.get("completeQuantity") and d.get("samplingEquipment", 0) > 1,
        prefer_dg=True,
    )
    m = desired["mixed"]
    nested = (m + 2) // 3
    ns = {"1149521e", "f1f044b2", "b8544221", "2b88d69f"}
    # These additional nested sources are only screened; final ledger/printed
    # hierarchy is checked before any record can enter this cohort.
    nums = read(
        ROOT
        / read(ROOT / "configs/synthesis/mpci_bl_curated_v7_paddle.json")["independent"][
            "numeric_certificates"
        ]["path"]
    )["sources"]
    ns.update(
        s[4:12]
        for s, n in nums.items()
        if any(
            x["role"] in {"packing_clause", "subset_component_packing", "parent_child_count"}
            for x in n["regions"]
        )
    )
    if revision:
        # A supplementary draw is for a measured shortfall. Reuse demonstrated
        # packing presentations, not a second draw from the loose source screen.
        ns = {
            r["parent"][4:12]
            for f in sorted(WORK.glob("*/eligibility-v2.json"))
            for r in read(f)["records"]
            if not r["screen"]
            and r["publicGroups"] == 1
            and r["privatePackingRelation"] in {"CONTAINS", "ON_SUPPORT", "SUPPORTS"}
        }
    draw("mixed", "nested-control", nested, lambda s, d: s[4:12] in ns, prefer_dg=True)
    draw(
        "mixed",
        "public-groups",
        m - nested,
        lambda s, d: (
            d.get("multiRowMultiContainer") and contracts.get(s, {}).get("projection") == "shipment"
        ),
        prefer_dg=True,
    )
    write_plan(name, seed, slots)
    print(name, len(slots), len(new))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["discover", "plan"])
    p.add_argument("--number", type=int)
    p.add_argument("--revision", type=int, default=0)
    p.add_argument("--book-ahead", action="store_true")
    p.add_argument("--deficits", type=json.loads)
    a = p.parse_args()
    if a.action == "discover":
        discover()
    else:
        schedule(a.number, a.revision, a.deficits, book_ahead=a.book_ahead)
