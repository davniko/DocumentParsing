"""Re-read intake against its physical originals, queues and split exclusions."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.r37_rebuild.local import REVIEW, ROOT
from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.triage import RELEASE, address, digest, key_index, unique_sources


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_files(receipt):
    for group, base in (("inputs", Path(".")), ("outputs", RELEASE)):
        for path, h in receipt[group].items():
            require(digest(base / path) == h, f"Changed {group} file {path}")


def verify_original(r):
    path = Path(r["path"])
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == r["size"]
        and digest(path) == r["sha256"],
        "Original missing, changed or misidentified",
    )


def verify_queues(originals, pages, sources, queues, baseline, reference):
    candidates = {s for s, r in originals.items() if r["cohort"] in REVIEW}
    excluded = set(originals) - candidates
    expected = {(s, i) for s in candidates for i in range(originals[s]["pages"])}
    require(set(pages) == expected, "Missing expansion page or reference overlap")
    require(set(sources) == candidates and queues == sources, "Source or queue coverage failure")
    require(
        set(baseline) == {s for s, r in originals.items() if r["cohort"] in {"train", "val"}},
        "Baseline membership mismatch",
    )
    for sha, b in baseline.items():
        require(
            b["split"] == originals[sha]["cohort"] and not b["training_approved"],
            "Historical split or status changed",
        )
    protected = {p["pixel_sha256"] for key, p in reference.items() if key[0] in excluded}
    kept = set()
    for sha, entry in sources.items():
        require(not entry["training_approved"], "Source admitted to training")
        n = originals[sha]["pages"]
        records = [pages[sha, i] for i in range(n)]
        require(
            entry["source"] == originals[sha]["path"]
            and entry["pages"] == n
            and entry["roles"] == [p["role"] for p in records],
            "Incorrect source or order",
        )
        if entry["disposition"] != "retain_for_refinement":
            continue
        require(
            entry["cohort"] == "maritime"
            and entry["face_pages"] == [0]
            and records[0]["screen"]["face_check"] == "Q"
            and records[0]["role"] == "F"
            and set(entry["roles"]) <= {"F", "L", "R"}
            and not entry["hold_reason"],
            "Unsafe retention",
        )
        for p in records:
            if p["role"] == "L":
                continue
            pixel = p["ocr_pixels"]
            require(
                not p["risks"] and p["ocr_nonblank"] and pixel not in protected | kept,
                "Repeated or unresolved face or rider",
            )
            kept.add(pixel)
    return len(kept)


def main():
    summary = json.loads((RELEASE / "summary.json").read_bytes())
    verify_files(summary)
    originals = unique_sources(
        [r for pool in ("local", "upstream") for r in rows(ROOT / pool / "manifest.jsonl")]
    )
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(verify_original, originals.values()))
    pages = key_index(rows(RELEASE / "pages.jsonl"))
    sources = unique_sources(rows(RELEASE / "sources.jsonl"))
    baseline = unique_sources(rows(RELEASE / "baseline_review.jsonl"))
    reference = key_index(rows(RELEASE / "reference_and_candidate_pages.jsonl"))
    expected = {(s, i) for s, r in originals.items() for i in range(r["pages"])}
    require(set(reference) == expected, "Incomplete physical inventory")
    index = key_index(rows(ROOT / "observations/manifest.jsonl"))
    require(set(index) == set(pages), "Unexpected OCR membership")
    for k, p in pages.items():
        require(
            p["ocr_pixels"] == reference[k]["pixel_sha256"]
            and p["ocr_page_sha256"] == index[k]["page_sha256"]
            and p["ocr_page_path"] == index[k]["path"]
            and reference[k]["raster_sha256"] == index[k]["raster_sha256"],
            "Stale page observation",
        )
    queue_rows = []
    for path in (RELEASE / "queues").glob("*.jsonl"):
        group = rows(path)
        require(
            len(group) == summary["dispositions"][path.stem]
            and all(x["disposition"] == path.stem for x in group),
            "Wrong queue assignment",
        )
        queue_rows.extend(group)
    kept = verify_queues(originals, pages, sources, unique_sources(queue_rows), baseline, reference)
    require(
        Counter(r["disposition"] for r in sources.values()) == summary["dispositions"],
        "Queue counts disagree",
    )
    # Check that every stored edge has a matching reverse with the same basis.
    graph = defaultdict(set)
    for row in rows(RELEASE / "page_links.jsonl"):
        key = address(row)
        for link in row["edges"]:
            for target in link["matches"]:
                other = tuple(target)
                require(key in expected and other in expected and other != key, "Invalid edge")
                graph[key, link["basis"]].add(other)
    require(
        all(a in graph[b, kind] for (a, kind), values in list(graph.items()) for b in values),
        "Asymmetric evidence graph",
    )
    print(
        len(originals),
        "sources",
        len(reference),
        "pages",
        len(pages),
        "reviewed",
        len(sources),
        "routed",
        kept,
        "distinct refinement faces/riders",
    )


if __name__ == "__main__":
    main()
