"""Recompute the recovery decisions and check every physical expansion observation."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.r37_rebuild.local import lines, verified
from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.triage import address, digest, key_index
from scripts.r37_rebuild.verify import require
from scripts.r37_recovery.release import (
    FORM,
    OUT,
    PDF_QUEUES,
    build,
    pins,
    validate,
)
from scripts.r37_recovery.retrieval import INTAKE_SHA, intake


def verify_observation(page):
    obs = json.loads(verified(page["ocr_path"], page["ocr_sha256"]))
    require(
        address(obs) == address(page)
        and obs["raster_sha256"] == page["raster_sha256"]
        and digest(Path(obs["raster_path"])) == page["raster_sha256"],
        "Mismatched OCR image",
    )
    return address(page)


def published():
    meta = json.loads((OUT / "summary.json").read_bytes())
    require(
        meta["intake_sha256"] == INTAKE_SHA
        and pins() == meta["inputs"]
        and meta["training_approved"] == 0,
        "Release input changed",
    )
    for path, h in meta["files"].items():
        require(digest(OUT / path) == h, "Recovery file changed")
    return meta


def verify():
    receipt = published()
    src, pages, physical, signals = intake()
    replay = build(src, pages, physical, signals)
    require(
        set(receipt["files"])
        == {f"{n}.jsonl" for n in replay}
        | {f"queues/{n}.jsonl" for n in receipt["sources"]}
        | {"refinement_blocks.jsonl", "blank_pages.jsonl"},
        "Missing published table",
    )
    for name, expected in replay.items():
        require(
            (OUT / (name + ".jsonl")).read_bytes() == lines(expected), "Recomputed table differs"
        )
    require(
        validate(replay, src, pages, physical) == receipt["distinct_face_and_rider_pixels"],
        "Rendition count mismatch",
    )
    destinations = {}
    for q, n in receipt["sources"].items():
        group = rows(OUT / "queues" / (q + ".jsonl"))
        require(len(group) == n, "Source count mismatch")
        for r in group:
            s = r["sha256"]
            require(s not in destinations and q == r["queue"], "Queue overlap")
            destinations[s] = r
    require(
        destinations == {r["sha256"]: r for r in replay["sources"]}, "Missing or altered source"
    )
    by_page = key_index(replay["pages"])
    candidates = rows(OUT / "refinement_blocks.jsonl")
    require(
        candidates == [r for r in replay["blocks"] if r["queue"] in PDF_QUEUES],
        "Candidate scope mismatch",
    )
    for b in candidates:
        s, i = address(b)
        r = destinations[s]
        require(
            r["codes"][i] == "F"
            and src[s]["format"] == "pdf"
            and not r["scaled"]
            and all(item["codes"][i] == "F" for item in r["readings"]),
            "Unconfirmed face",
        )
        for j in b["indices"][1:]:
            require(
                by_page[s, j]["role"] in {"L", "R"}
                and all(x["codes"][j] == by_page[s, j]["role"] for x in r["readings"]),
                "Unconfirmed continuation",
            )
    require(
        rows(OUT / "blank_pages.jsonl")
        == [v for v in by_page.values() if v["role"] == "T" and v["queue"] == FORM],
        "Blank page selection changed",
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        require(
            set(pool.map(verify_observation, by_page.values())) == pages.keys(),
            "OCR scope mismatch",
        )
    print(
        len(src), "sources", len(pages), "OCR pages", len(candidates), "provisional PDF bill starts"
    )


if __name__ == "__main__":
    verify()
