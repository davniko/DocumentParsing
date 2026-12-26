"""Reopen the frozen OCR observations to retrieve close cross-source comparisons.

Run with the project's train environment (SciPy). Similarity schedules review.
It never certifies that two shipments are identical or independent.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby, pairwise
from pathlib import Path

import numpy as np
from scipy import sparse

from document_ocr.atomic import atomic_publish_bytes, atomic_publish_json
from scripts.r37_rebuild.local import LEDGER, ROOT, UNTAPPED, lines, verified
from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.triage import RELEASE, address, digest, key_index, unique_sources
from scripts.r37_rebuild.verify import require, verify_files

# Readings, including the review budget for high-similarity pairs, are bound
# to this exact inventory. Do not silently use them on a new acquisition.
INTAKE_SHA = "659a199e8c4e8698d053833ff0a26b00d9d83a378921d903d42b9622fe91831d"
WORK = ROOT / "recovery_comparisons"
READINGS = ROOT / "recovery_readings"
PAIR_REVIEW = 0.90
# Titles and supporting cues for a second look at the negative queues.
TITLES = ("billoflading", "seawaybill", "oceanbill")
CUES = (
    "oceanbl",
    "portofdischarge",
    "portofloading",
    "notifyparty",
    "placeofreceipt",
    "vesselvoyage",
    "oceanfreight",
    "shippedonboard",
    "shipper",
    "consignee",
    "foreignport",
    "negotiable",
    "freightpayable",
    "shippersexport",
)
OTHER = (
    "airwaybill",
    "airbill",
    "dhlglobalforwarding",
    "awb",
    "airport",
    "commercialinvoice",
    "proformainvoice",
    "packinglist",
    "certificateoforigin",
    "invoice",
    "flight",
    "originairport",
)
NEGATIVE_QUEUES = {"other_document", "terms_or_attachment", "format_hold"}


def intake():
    summary = json.loads(verified(RELEASE / "summary.json", INTAKE_SHA))
    verify_files(summary)
    return (
        unique_sources(rows(RELEASE / "sources.jsonl")),
        key_index(rows(RELEASE / "pages.jsonl")),
        key_index(rows(RELEASE / "reference_and_candidate_pages.jsonl")),
        key_index(rows(ROOT / "signals/reference.jsonl") + rows(ROOT / "signals/candidates.jsonl")),
    )


def controls(source_ids):
    """Use original indices also for the clipped control aliases."""
    original = json.loads((ROOT / "local/inputs.json").read_bytes())
    lineage = json.loads(verified(UNTAPPED, original[UNTAPPED]))
    aliases = {d["original_sha256"]: d["staged_sha256"] for d in lineage["documents"]}
    staged = {aliases.get(s, s): s for s in source_ids}
    require(len(staged) == len(source_ids), "Ambiguous control alias")
    groups = LEDGER + "/ledger/groups.json"
    hashes = json.loads(verified(groups, original[groups]))["inputs"]
    for folder in ("filtered-bl-swb-max5-1918-ppocr6-v1", "untapped-bl-swb-v4-clipped5-ppocr6-v1"):
        base = Path("artifacts/paddle-ocr") / folder
        manifest = str(base / "manifest.json")
        catalog = json.loads(verified(manifest, hashes[manifest]))
        for entry in catalog["artifacts"]:
            path = Path(entry["path"])
            sid = path.parent.name.removeprefix("pdf_")
            if path.parts[0] != "pages" or sid not in staged:
                continue
            receipt = json.loads(verified(base / path, entry["sha256"]))
            require(
                receipt["source_sha256"] == sid
                and receipt["page_index"] == int(path.stem) - 1
                and receipt["pipeline_fingerprint"] == catalog["pipeline_fingerprint"],
                "Control mismatch",
            )
            yield (staged[sid], receipt["page_index"]), receipt


def historical(reference_ids):
    baseline = ROOT / "baseline"
    hashes = json.loads((baseline / "summary.json").read_bytes())["checksums"]
    bills = unique_sources(
        map(
            json.loads, verified(baseline / "manifest.jsonl", hashes["manifest.jsonl"]).splitlines()
        )
    )
    require(bills.keys() <= reference_ids, "Baseline outside reference set")
    for split in ("train", "val"):
        path = baseline / f"pages-{split}.zip"
        require(digest(path) == hashes[path.name], "Changed baseline")
        with zipfile.ZipFile(path) as archive:
            for s, row in bills.items():
                if row["split"] != split:
                    continue
                for obs in row["observations_by_page"]:
                    receipt = json.loads(archive.read(obs["receipt"]))
                    require(receipt["page_index"] == obs["original_index"], "Archive index drift")
                    yield (s, receipt["page_index"]), receipt
    yield from controls(reference_ids - bills.keys())


def read_page(page):
    obs = json.loads(verified(page["ocr_page_path"], page["ocr_page_sha256"]))
    require(address(obs) == address(page), "Candidate receipt substitution")
    return address(page), obs


def extract(key, receipt, evidence):
    # New297 and expansion records put the digest on the receipt. Older
    # Paddle ledgers bind the image inside the normalized result.
    result = receipt["result"]
    observed = [
        row[field]
        for row, field in ((result, "coordinate_image_sha256"), (receipt, "raster_sha256"))
        if field in row
    ]
    require(set(observed) == {evidence[key]["raster_sha256"]}, "Rendition changed")
    texts = []
    for i, line in enumerate(result["lines"]):
        require(i == line["index"], "Unexpected line order")
        texts.append(line["text"])
    normalized = "".join(ch for line in texts for ch in line.casefold() if ch.isalnum())
    actual = hashlib.sha256(normalized.encode()).hexdigest() if normalized else None
    require(actual == evidence[key]["text_sha256"], "OCR content changed")
    return texts


def load_text(pages, signals):
    all_text = {}

    def add(records):
        for k, r in records:
            require(k in signals and k not in all_text, "Invalid OCR membership")
            all_text[k] = extract(k, r, signals)

    add(historical({k[0] for k in signals.keys() - pages.keys()}))
    with ThreadPoolExecutor(max_workers=4) as pool:
        # Keep the read-ahead bounded on Python versions without map buffersize.
        data = list(pages.values())
        for start in range(0, len(data), 64):
            add(pool.map(read_page, data[start : start + 64]))
    require(all_text.keys() == signals.keys(), "Missing OCR evidence")
    return all_text


def features(texts):
    """Use binary occurrence, so repeated boilerplate does not multiply the weight."""
    out = set()
    for line in texts:
        words = ["".join(v) for yes, v in groupby(line.casefold(), str.isalnum) if yes]
        if words:
            out.add("".join(words))
            out.update(x + y for x, y in pairwise(words))
            out.update(w for w in words if any(ch.isdigit() for ch in w))
    return out


def matrix(keys, text):
    vocab = {}
    indices = []
    indptr = [0]
    for k in keys:
        indices.extend(vocab.setdefault(w, len(vocab)) for w in sorted(features(text[k])))
        indptr.append(len(indices))
    m = sparse.csr_matrix((np.ones(len(indices)), indices, indptr), shape=(len(keys), len(vocab)))
    freq = np.ravel(m.sum(axis=0))
    m.data *= np.log(len(keys) / freq[m.indices])
    norms = np.sqrt(np.ravel(m.multiply(m).sum(axis=1)))
    return m.multiply((1 / np.where(norms > 0, norms, 1))[:, None]).tocsr()


def nearest(value, keys):
    j = int(np.argmax(value))
    if value[j] <= 0:
        return None
    return dict(other=keys[j], score=round(float(value[j]), 8))


def retrieve(text, pages):
    """Compare every expansion page to every indexed page, excluding its own source."""
    keys = sorted(text)
    locations = defaultdict(list)
    for i, k in enumerate(keys):
        locations[k[0]].append(i)
    fronts = np.array(
        [
            i
            for i, k in enumerate(keys)
            if (k not in pages and k[1] == 0) or (k in pages and pages[k]["role"] == "F")
        ],
        dtype=int,
    )
    lookup = [keys[i] for i in fronts]
    m = matrix(keys, text)
    targets = m.T.tocsr()
    indices = [i for i, k in enumerate(keys) if k in pages]
    # At most 64 dense rows at once (4.1 MiB in this snapshot).
    for pos in range(0, len(indices), 64):
        block = indices[pos : pos + 64]
        scores = (m[block] @ targets).toarray()
        for i, arr in zip(block, scores, strict=True):
            s, j = keys[i]
            arr[locations[s]] = 0
            near = [
                dict(other=keys[t], score=round(float(arr[t]), 8))
                for t in np.flatnonzero(arr >= PAIR_REVIEW)
            ]
            yield dict(
                sha256=s,
                page_index=j,
                closest=nearest(arr, keys),
                closest_cover=nearest(arr[fronts], lookup),
                high_overlap=near,
            )


def compact(texts):
    return "".join(ch for line in texts for ch in line.casefold() if ch.isalpha())


def rescreen(record, texts, source):
    v = compact(texts)
    titles = [w for w in TITLES if w in v]
    cues = [w for w in CUES if w in v]
    others = [w for w in OTHER if w in v]
    close = record["closest_cover"]
    # Reproduce the broad manual inspection panel. Neither the presence of
    # a transport word nor the absence of a match changes a source label.
    broad = (
        (close is not None and close["score"] >= 0.08)
        or titles
        or len(cues) >= 2
        or source["cohort"] == "maritime"
    )
    chosen = bool(broad and (not others or titles or len(cues) >= 5))
    return dict(
        sha256=record["sha256"],
        page_index=record["page_index"],
        titles=titles,
        cues=cues,
        other=others,
        inspected=chosen,
    )


def run():
    os.umask(0o077)
    sources, pages, physical, signals = intake()
    text = load_text(pages, signals)
    comparisons = list(retrieve(text, pages))
    negatives = [
        rescreen(r, text[address(r)], sources[r["sha256"]])
        for r in comparisons
        if sources[r["sha256"]]["disposition"] in NEGATIVE_QUEUES
        and pages[address(r)]["role"] != "L"
    ]
    audit = [
        dict(sha256=s, page_index=i, cohort=physical[s, i]["cohort"])
        for (s, i), v in sorted(text.items())
        if i == 0 and "airwaybill" in compact(v)
    ]
    hashes = {}
    for filename, records in [
        ("neighbors.jsonl", comparisons),
        ("negative_checks.jsonl", negatives),
        ("air_title.jsonl", audit),
    ]:
        path = WORK / filename
        atomic_publish_bytes(path, lines(records))
        hashes[filename] = digest(path)
    atomic_publish_json(
        WORK / "summary.json",
        dict(
            intake_sha256=INTAKE_SHA,
            code_sha256=digest(Path(__file__)),
            files=hashes,
            observations=len(text),
            expansion=len(comparisons),
            negative_panel=sum(r["inspected"] for r in negatives),
        ),
    )
    print(len(text), len(comparisons), len(negatives), sum(r["inspected"] for r in negatives))


if __name__ == "__main__":
    run()
