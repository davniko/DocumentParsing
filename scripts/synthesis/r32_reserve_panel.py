"""Reserve original PDFs before any R32 wording. Never use reservations as parents."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from document_ocr.atomic import atomic_publish_json
from document_ocr.synthesis.generators import validate_container_number

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "artifacts/synthesis-campaigns/r32-20261128"


def main():
    release = json.loads(
        (ROOT / "data/curated/mpci-bl-r31-paddle-centroids-v1/manifest.json").read_bytes()
    )
    catalog = json.loads((ROOT / release["templateCatalog"]["path"]).read_bytes())
    known = set(
        json.loads(
            (
                ROOT / "docs/analysis/r27-validation-real-overlap-20261016/source-pdf-hashes.json"
            ).read_bytes()
        ).values()
    )
    for entry in catalog["templates"].values():
        template = json.loads((ROOT / entry["template"]["path"]).read_bytes())
        known.add(
            json.loads((ROOT / template["source"]["path"]).read_bytes())["source"]["source_sha256"]
        )
    pool = ROOT / "artifacts/paddle-ocr/filtered-bl-swb-max5-1918-ppocr6-v1"
    pages = {
        (r["document_id"], r["page_index"]): r
        for r in pq.read_table(pool / "pages.parquet").to_pylist()
    }
    ids, features, signatures, sizes = (defaultdict(set) for _ in range(4))
    tokens = defaultdict(Counter)
    ids_re = re.compile(r"(?<![A-Z0-9])([A-Z]{3}[UJZ])[ .-]*([0-9]{6})[ .-]*([0-9])(?![0-9])")
    for b in pq.ParquetFile(pool / "lines.parquet").iter_batches(
        columns=["document_id", "page_index", "text", "x1", "y1"]
    ):
        for line in b.to_pylist():
            page = pages[line["document_id"], line["page_index"]]
            sha = page["source_sha256"]
            t = line["text"].upper()
            ids[sha].update(
                c for match in ids_re.findall(t) if validate_container_number(c := "".join(match))
            )
            # Rare long mixed alphanumerics catch copied B/L, booking and other shipment references.
            signatures[sha].update(
                w
                for w in re.findall(r"\b[A-Z0-9]{8,25}\b", t)
                if re.search("[A-Z]", w) and re.search("[0-9]{4}", w)
            )
            sizes[sha].add(page["page_index"])
            tokens[sha][page["page_index"]] += len(t)
            if line["page_index"] == 0 and re.search(
                r"SHIPPER|CONSIGN|NOTIFY|DELIVERY|FREIGHT|VESSEL|LOADING|DISCHARGE|MARKS", t
            ):
                caption = re.sub(r"[^A-Z]+", " ", t).strip()
                if 3 <= len(caption) <= 85:
                    features[sha].add(
                        (
                            caption,
                            round(10 * line["x1"] / page["width"]),
                            round(10 * line["y1"] / page["height"]),
                        )
                    )
    freq = Counter(w for values in signatures.values() for w in values)
    training_signature = {w for h in known for w in signatures[h] if freq[w] <= 5}
    training_ids = {v for h in known for v in ids[h]}
    selected = {}
    claims = set()
    panel_ids = set()
    families = []

    def sim(a, b):
        return len(a & b) / len(a | b) if a and b else 0

    usable = [
        h
        for h in sizes
        if h not in known
        and ids[h].isdisjoint(training_ids)
        and signatures[h].isdisjoint(training_signature)
        and len(features[h]) >= 4
    ]
    ordered = sorted(
        usable, key=lambda h: hashlib.sha256(("R32/20261128/" + h).encode()).hexdigest()
    )
    for purpose, count, pred in [
        ("long_inventory_seals_review_required", 4, lambda h: len(ids[h]) >= 20),
        ("medium_inventory", 5, lambda h: 8 <= len(ids[h]) < 20),
        ("dense_continuation", 4, lambda h: len(sizes[h]) >= 2 and max(tokens[h].values()) >= 8000),
        ("ordinary_party_and_cargo", 12, lambda h: len(ids[h]) <= 5),
    ]:
        n = 0
        for h in ordered:
            if h in selected or not pred(h) or not panel_ids.isdisjoint(ids[h]):
                continue
            sig = {w for w in signatures[h] if freq[w] <= 5}
            if sig & claims or any(sim(features[h], f) >= 0.65 for f in families):
                continue
            nearest = max(known, key=lambda k: (sim(features[h], features[k]), k))
            selected[h] = {
                "selectionStratum": purpose,
                "validIdsScreen": len(ids[h]),
                "pages": len(sizes[h]),
                "nearestKnownCaptionGeometry": nearest,
                "captionGeometryJaccard": round(sim(features[h], features[nearest]), 4),
            }
            families.append(features[h])
            claims.update(sig)
            panel_ids.update(ids[h])
            n += 1
            if n == count:
                break
    atomic_publish_json(
        WORK / "panel-reservation.json",
        {
            "eligibility": (
                "Existing 456-template catalog only for this pilot. Reserve every "
                "wider-pool selection here as test-only. No selection based on model output."
            ),
            "scope": (
                "Reservation, not gold annotation or proof of unseen layout. Shared equipment "
                "and rare reference veto; caption+geometry deduplication is an additional "
                "screen, not manual family certification."
            ),
            "sourceShards": release["aggregateRecords"],
            "catalog": release["templateCatalog"],
            "knownOriginalHashes": len(known),
            "eligibleAfterReferenceScreen": len(usable),
            "selection": selected,
        },
    )
    print(Counter(v["selectionStratum"] for v in selected.values()))


if __name__ == "__main__":
    main()
