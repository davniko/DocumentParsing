"""Private, reproducible form *retrieval*. No edge here establishes shipment identity.

Replay the old V4 all-pairs face and heading screen, including the reverse direction
because SequenceMatcher need not be symmetric. Also flag headings falling at the
same normalized coordinates where the ink differs (filled values or scans).
No headings, body text or learned statistics leave the comparison.
"""

from __future__ import annotations

import io
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from PIL import Image

from document_ocr.atomic import read_regular_file_bytes
from scripts import post_ocr_filter_and_firewall_v4 as v4
from scripts.r38_supervision import store
from scripts.r38_supervision.store import address, check, read_checked, sha

# An extra check for the 17 excluded new297 fronts. Their native capture only
# saved thumbnails, not full rasters. Never use a thumbnail for a selected face.
THUMBS = "133bd51f5fba20486b67c24c98e73051d92d6e448e1c9a0be3b0a75a8d160780"
BASE_INDEX = "025b9f2163a0f176b8e8539e2fd8001ce34a2daf9ed7c4640b1a5febfa7f8c58"
CONTROLS = frozenset({"held", "hard", "protected"})
GRID = 32  # same cells as V4's low resolution ink signature
MIN_HEADING_RATIO = 0.72  # retain V4 heading agreement bar in both directions
MIN_LANDMARKS = 4  # at least a quadrilateral's worth of separate correspondences


@dataclass(frozen=True)
class View:
    page: Path
    page_sha: str
    raster: Path
    raster_sha: str
    origin: str


def source_views(sources, baseline, ledger, aliases, pages, inputs):
    """Cover every rasterized original and all selected starts in their reviewed frame."""
    inventory = {
        address(r): r
        for r in store.table(store.SOURCE, "intake/reference_and_candidate_pages.jsonl", inputs)
    }
    views = {}
    for bank in ("filtered-bl-swb-max5-1918", "untapped-bl-swb-v4-clipped5"):
        directory = Path("artifacts/paddle-ocr") / f"{bank}-ppocr6-v1"
        path = directory / "manifest.json"
        m = json.loads(read_checked(path, ledger["inputs"][str(path)]))
        for item in m["artifacts"]:
            name = Path(item["path"])
            if name.parts[0] != "pages" or name.name != "000001.json":
                continue
            sid = name.parent.name
            s = aliases.get(sid)
            if s is None or sources[s]["cohort"] not in CONTROLS:
                continue
            key = s, 0
            check(key not in views, "Ambiguous control receipt")
            views[key] = View(
                directory / name,
                item["sha256"],
                directory / "rasters" / sid / "000001.png",
                inventory[key]["raster_sha256"],
                "control",
            )
    check(
        {s for s, _ in views} == {s for s, r in sources.items() if r["cohort"] in CONTROLS},
        "Incomplete controls",
    )

    # Primary selection supersedes legacy captures, including reviewed rotations.
    primary = {address(r): r for r in pages if r["role"] in ("F", "reference")}
    index = {
        x["source"]: x["sha256"]
        for x in store.table(store.SOURCE / "baseline", "index.jsonl", {"index.jsonl": BASE_INDEX})
    }
    thumbs = {}
    for s, r in baseline.items():
        key = s, 0
        if key in primary:
            continue
        obs = r["observations_by_page"][0]
        page = Path(obs["receipt"])
        check(obs["original_index"] == 0 and aliases[page.parent.name] == s, "Legacy page mismatch")
        if r["cohort"] == "new297":
            raster = page.parents[2] / "p0_thumbs" / f"pdf_{s}_p0.png"
            digest = thumbs[s] = sha(read_regular_file_bytes(raster))
            origin = "excluded_thumbnail"
        else:
            raster = page.parents[2] / "rasters" / page.parent.name / "000001.png"
            digest = obs["raster_sha256"]
            origin = "legacy"
        views[key] = View(page, index[str(page)], raster, digest, origin)
    check(
        sha("".join(k + v for k, v in sorted(thumbs.items())).encode()) == THUMBS,
        "Changed thumbnails",
    )

    for r in store.table(store.SOURCE, "observations/manifest.jsonl", inputs):
        key = address(r)
        if key[1] == 0:
            check(key not in views, "Conflicting first-page evidence")
            page = Path(r["path"])
            raster = page.parents[2] / "rasters" / key[0] / "000001.png"
            views[key] = View(page, r["page_sha256"], raster, r["raster_sha256"], "intake")
    for key, r in primary.items():
        views[key] = View(
            Path(r["path"]), r["page_sha256"], Path(r["raster_path"]), r["raster_sha256"], r["role"]
        )
    check(
        set(views) == {(s, 0) for s, r in sources.items() if r["pages"]} | set(primary),
        "Missing comparison view",
    )
    return views


def signature(result):
    positions = defaultdict(set)
    lines = result["lines"]
    for row in lines:
        x, y = row["bbox"][:2]
        point = round(GRID * x / result["width"]), round(GRID * y / result["height"])
        for anchor in v4._anchor_sequence(row["text"]):
            positions[anchor].add(point)
    # An ambiguous repeated heading must not vote more than once.
    landmarks = frozenset(
        (a, *next(iter(points))) for a, points in positions.items() if len(points) == 1
    )
    headings = v4._anchor_sequence("\n".join(row["text"].strip() for row in lines))
    return headings, landmarks


def capture(view):
    page = json.loads(read_checked(view.page, view.page_sha))
    result = page["result"]
    with Image.open(io.BytesIO(read_checked(view.raster, view.raster_sha))) as image:
        if view.origin != "excluded_thumbnail":
            check(
                image.size == (result["width"], result["height"]),
                "Comparison raster / OCR mismatch",
            )
        gray = image.convert("L").resize((GRID, GRID), Image.Resampling.BILINEAR)
        ink = 255 - np.asarray(gray, dtype=np.float64).ravel()
    return ink / max(np.linalg.norm(ink), 1.0), *signature(result)


def spatial_pairs(landmarks):
    """A conservative extra review signal, never an assignment of family."""
    locations = defaultdict(list)
    for i, current in enumerate(landmarks):
        # Sparse intersection on exact triples avoids storing millions of pairs.
        votes = Counter(j for point in current for j in locations[point])
        for j, n in votes.items():
            maximum = max(len(current), len(landmarks[j]))
            if n < MIN_LANDMARKS or n < MIN_HEADING_RATIO * maximum:
                continue
            common = current & landmarks[j]
            if len({x for _, x, y in common}) > 1 and len({y for _, x, y in common}) > 1:
                yield (j, i), n
        for point in current:
            locations[point].append(i)


def match(ink, headings, landmarks):
    # Coarse matrix search followed by deterministic scalar comparisons.
    # Rounding at 12 dp prevents machine-dependent BLAS noise on threshold ties.
    similarities = np.round(np.asarray(ink) @ np.asarray(ink).T, 12)
    pairs = {}
    for i, row in enumerate(similarities):
        for j0 in np.flatnonzero(row[i + 1 :] >= 0.90):
            j = i + 1 + int(j0)
            visual = float(row[j])
            if visual >= 0.965:
                pairs[i, j] = "face_ink"
            elif headings[i] and headings[j]:
                score = max(
                    SequenceMatcher(a=a, b=b, autojunk=False).ratio()
                    for a, b in ((headings[i], headings[j]), (headings[j], headings[i]))
                )
                if score >= MIN_HEADING_RATIO and 0.65 * visual + 0.35 * score >= 0.84:
                    pairs[i, j] = "face_and_headings"
    spatial = dict(spatial_pairs(landmarks))
    for a, b in sorted(pairs.keys() | spatial.keys()):
        yield a, b, pairs.get((a, b)), spatial.get((a, b), 0)


def compare(views):
    keys = sorted(views)
    # Bound simultaneous full-page PNG decodes, release pixels before matching.
    with ThreadPoolExecutor(max_workers=8) as pool:
        ink, heads, marks = zip(*pool.map(capture, (views[k] for k in keys)), strict=True)
    evidence = []
    for a, b, signal, count in match(ink, heads, marks):
        evidence.append(dict(left=keys[a], right=keys[b], v4=signal, aligned_headings=count))
    records = []
    for key, points in zip(keys, marks, strict=True):
        view = views[key]
        records.append(
            dict(
                sha256=key[0],
                page_index=key[1],
                origin=view.origin,
                page_sha256=view.page_sha,
                raster_sha256=view.raster_sha,
                unique_heading_locations=len(points),
            )
        )
    return records, evidence
