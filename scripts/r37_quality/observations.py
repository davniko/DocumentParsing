"""One observation for each original ordinal, referenced by all derived bill views."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from scripts.r37_quality.evidence import collect_turns
from scripts.r37_quality.scope import load
from scripts.r37_rebuild.local import ROOT, verified
from scripts.r37_rebuild.triage import address, digest, key_index
from scripts.r37_rebuild.verify import require

OCR = ROOT / "quality_ocr"
OCR_HASH = "4833c64432d7a442104dbdce40edf804e2d30e1907ba66c7c9756d5904ab72be"
UPRIGHT_HASH = "489560091c1a275f6a8d89a537c07556199ac1d9ddcbc997e1b132ead2051f48"


def expansion_page(row):
    """The first pass stores its raster path inside the verified OCR envelope."""
    payload = json.loads(verified(row["path"], row["page_sha256"]))
    require(
        address(row) == address(payload)
        and row["raster_sha256"] == payload["raster_sha256"]
        and len(payload["result"]["lines"]) == row["lines"],
        "Mismatched expansion observation",
    )
    return dict(
        row,
        archive=None,
        clockwise_degrees=0,
        raster_path=payload["raster_path"],
        training_approved=False,
    )


def verify_frame(row):
    require(digest(Path(row["raster_path"])) == row["raster_sha256"], "Raster mismatch")
    if row["archive"] is None:
        require(digest(Path(row["path"])) == row["page_sha256"], "OCR receipt mismatch")


def verify_source(item):
    path, sha = item
    require(digest(Path(path)) == sha, "Original identity mismatch")


def verify_files(pages, sources, pins):
    """Check all used files, including archive ownership, on every replay."""
    paths = {(r["source_path"], r["sha256"]) for r in pages.values()}
    require(all((r["source"], s) in paths for s, r in sources.items()), "Missing original")
    for split in ("train", "val"):
        path = ROOT / "baseline" / f"pages-{split}.zip"
        sha = pins[f"baseline/{path.name}"]
        require(digest(path) == sha, "Changed observation archive")
        with ZipFile(path) as archive:
            members = set(archive.namelist())
        for (s, _), r in pages.items():
            if s in sources and sources[s]["split"] == split and r["archive"] is not None:
                require(
                    r["archive"] == str(path)
                    and r["archive_sha256"] == sha
                    and r["path"] in members
                    and r["native_member"] in members,
                    "Archive member mismatch",
                )
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(verify_source, paths))
        list(pool.map(verify_frame, pages.values()))


def observations(tables, sources, reviews, expansion):
    summary = json.loads(verified(OCR / "summary.json", OCR_HASH))
    updated = key_index(load(OCR / "manifest.jsonl", summary["manifest_sha256"]))
    prior = key_index(
        load(ROOT / "observations/manifest.jsonl", summary["inputs"]["observations/manifest.jsonl"])
    )
    upright = key_index(load(ROOT / "resolution_upright/manifest.jsonl", UPRIGHT_HASH))
    historical = {(s, i) for s, src in sources.items() for i in range(src["pages"])}
    proposed = {address(m) for r in expansion.values() for m in r["members"]}
    proposed.update(tuple(r["page"]) for r in tables["riders"] if r["parent"])
    require(
        not historical & proposed
        and proposed <= prior.keys()
        and upright.keys() <= proposed
        and not upright.keys() & updated.keys(),
        "Ambiguous or missing page",
    )
    lengths = {s: r["pages"] for s, r in sources.items()}
    for k in proposed:
        lengths[k[0]] = prior[k]["pages"]
    turns = collect_turns([*reviews["history"].values(), *reviews["expansion"].values()], lengths)
    require(
        updated.keys() == historical | turns.keys() and set(turns) - historical <= proposed,
        "Unmatched page or additional rotation",
    )
    pages = {}
    for k, r in updated.items():
        s, i = k
        require(
            r["clockwise_degrees"] == turns.get(k, 0) and r["training_approved"] is False,
            "Unreviewed orientation or approval",
        )
        if k in historical:
            src = sources[s]
            require(
                src["source"] == r["source_path"] and src["split"] == r["cohort"],
                "Source binding mismatch",
            )
            r["role"] = reviews["history"][s]["roles"][i]
        else:
            require(
                r["parent_page_sha256"] == prior[k]["page_sha256"]
                and r["input_raster_sha256"] == prior[k]["raster_sha256"],
                "Unverified expansion rotation",
            )
        pages[k] = r
    for k, r in upright.items():
        require(
            r["parent_page_sha256"] == prior[k]["page_sha256"]
            and r["input_raster_sha256"] == prior[k]["raster_sha256"],
            "Unverified prior correction",
        )
        pages[k] = dict(r, archive=None, training_approved=False)
    missing = sorted(proposed - pages.keys())
    with ThreadPoolExecutor(max_workers=8) as pool:
        for r in pool.map(expansion_page, [prior[k] for k in missing]):
            pages[address(r)] = r
    for k, r in expansion.items():
        roles = reviews["overrides"].get(k, r)["roles"]
        for code, m in zip(roles, r["members"], strict=True):
            obs = pages[address(m)]
            require(
                "role" not in obs
                and obs["source_path"] == r["source"]
                and prior[address(m)]["page_sha256"] == m["ocr_sha256"],
                "Unmatched or reused expansion member",
            )
            obs["role"] = code
    for row in tables["riders"]:
        if row["parent"]:
            child = pages[tuple(row["page"])]
            require("role" not in child, "Rider already assigned")
            child["role"] = "R"
    require(
        pages.keys() == historical | proposed and all(r["role"] for r in pages.values()),
        "Incomplete observations",
    )
    verify_files(pages, sources, summary["inputs"])
    return pages
