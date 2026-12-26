"""Build the offline review index and expose common-token matches after R37 intake."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from document_ocr.atomic import atomic_publish_bytes, atomic_publish_json
from scripts.r37_rebuild.local import ROOT, lines
from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.triage import RELEASE, digest, key_index
from scripts.r37_rebuild.verify import verify_files

NAMES = {"F": "Face", "R": "Possible rider", "L": "Terms"}
BUCKETS = {
    "no_shared_span": "No shared span",
    "compare_common_spans": "Compare shared spans",
    "no_observable_span": "No qualifying span",
}


def common_spans(items, evidence):
    """Make all frequencies visible even when the original isolated-pair test does not fire."""
    inverted = defaultdict(set)
    by_page = defaultdict(set)
    for k, item in evidence.items():
        for h, (n, digits, _) in item["fragments"].items():
            if n >= 8 and digits >= 4:
                inverted[h].add(k)
                by_page[k].add(h)
    for row in items:
        sha = row["sha256"]
        fragments = set()
        conflicts = []
        for i in [*row["face_pages"], *row["rider_pages"]]:
            for h in sorted(by_page[sha, i]):
                fragments.add(h)
                peers = sorted((s, j) for s, j in inverted[h] if s != sha)
                if peers:
                    conflicts.append(
                        dict(
                            page_index=i,
                            span=h,
                            line_indices=evidence[sha, i]["fragments"][h][2],
                            peers=peers,
                        )
                    )
        if not fragments:
            lane = "no_observable_span"
        elif conflicts:
            lane = "compare_common_spans"
        else:
            lane = "no_shared_span"
        yield {**row, "review_lane": lane, "tested_spans": len(fragments), "collisions": conflicts}


def relative(filename):
    path = Path(filename)
    rel = path.resolve(strict=True).relative_to(ROOT.resolve(strict=True))
    return quote(rel.as_posix())


def link(filename, title):
    return f'<a href="{relative(filename)}">{escape(title)}</a>'


def article(row, page_index, views):
    sha = row["sha256"]
    origin = row["pool"].title()
    panels = []
    for i, role in enumerate(row["roles"]):
        view = views[sha, i]
        obs = page_index[sha, i]
        raster = ROOT / "observations/rasters" / sha / f"{i + 1:06}.png"
        picture = relative(view["preview"])
        name = NAMES[role]
        panels.append(f"""<figure><a href="{relative(raster)}"><img loading="lazy"
          src="{picture}" alt="{name} page {i + 1}"></a><figcaption>
          {i + 1} · {name} · {link(obs["ocr_page_path"], "OCR")}
          <br>{obs["ocr_nonblank"]} nonblank lines</figcaption></figure>""")
    peers = len({s for hit in row["collisions"] for s, _ in hit["peers"]})
    return f"""<details><summary><code>{sha[:16]}</code> · {origin} ·
        {len(panels)} pages · {peers} other sources with shared spans</summary>
        <p>{link(row["source"], "Open original PDF")} · {escape(row["historical_queue"])}
        · {row["tested_spans"]} spans checked</p><code>{sha}</code>
        <div class="pages">{"".join(panels)}</div></details>"""


def render(records, pages, views, summary):
    parts = [
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'">
    <title>R37 · Source review</title>
    <style>
    body{{font:16px/1.5 system-ui;background:#f1f5f6;color:#102c38;margin:0 auto;
    max-width:1100px;padding:4vw}}h1{{line-height:1.15}}a{{color:#075b74}}
    details,nav{{background:white;padding:12px 18px;margin:6px 0;border-radius:6px}}
    summary{{cursor:pointer}}img{{display:block;max-width:100%;height:auto}}
    figure{{margin:0}}.pages{{display:grid;grid-template-columns:repeat(auto-fit,
    minmax(min(290px,100%),1fr));gap:20px;margin-top:18px}}
    code{{overflow-wrap:anywhere}}figcaption{{margin-top:5px}}
    </style><body><header id="top">PRIVATE · R37 / V6.2 · 22 December 2026</header>
    <h1>Source review</h1>
    <p>{len(records)} retained for label review out of {summary["expansion_sources"]:,}
    source files. No training approval. The page labels are provisional.
    Choose a document to see its pages. Select an image for the actual OCR input.</p>
    <nav>{link(ROOT / "README.md", "Dataset guide")} ·
    {link(ROOT / "baseline/manifest.jsonl", "Processed archive")} ·
    {link(RELEASE / "baseline_review.jsonl", "Archive flags")} ·
    {link(RELEASE / "sources.jsonl", "All dispositions")} ·
    {link(RELEASE / "pages.jsonl", "Page readings")}</nav>
    <p>Shared spans are digit-bearing OCR strings found on another source.
    A repeated phone number can trigger a match. Missing matches do not establish
    independent shipments. The review files store the corresponding line indices.</p>"""
    ]
    for lane, title in BUCKETS.items():
        selected = [r for r in records if r["review_lane"] == lane]
        if selected:
            parts.append(f'<a href="#{lane}">{title} ({len(selected)})</a> &nbsp; ')
    for lane, title in BUCKETS.items():
        selected = [r for r in records if r["review_lane"] == lane]
        if not selected:
            continue
        parts.append(f'<h2 id="{lane}">{title} · {len(selected)}</h2>')
        parts.append(link(ROOT / "review" / (lane + ".jsonl"), "Review file"))
        parts.extend(article(row, pages, views) for row in selected)
        parts.append('<a href="#top">Back to top</a>')
    parts.append("<h2>All queues</h2><ul>")
    for name, n in summary["dispositions"].items():
        parts.append(f"<li>{link(RELEASE / 'queues' / (name + '.jsonl'), name)} · {n}</li>")
    parts.append("</ul></body></html>")
    return "\n".join(parts).encode()


def main():
    os.umask(0o077)
    metadata = json.loads((RELEASE / "summary.json").read_bytes())
    verify_files(metadata)
    evidence = key_index(
        [
            v
            for kind in ("reference", "candidates")
            for v in rows(ROOT / "signals" / (kind + ".jsonl"))
        ]
    )
    selected = rows(RELEASE / "queues/retain_for_refinement.jsonl")
    records = list(common_spans(selected, evidence))
    counts = Counter(r["review_lane"] for r in records)
    pages = key_index(rows(RELEASE / "pages.jsonl"))
    views = key_index(
        [p for pool in ("local", "upstream") for p in rows(ROOT / pool / "pages.jsonl")]
    )
    folder = ROOT / "review"
    hashes = {}
    for lane in sorted(counts):
        path = folder / (lane + ".jsonl")
        atomic_publish_bytes(path, lines(r for r in records if r["review_lane"] == lane))
        hashes[path.name] = digest(path)
    html = render(records, pages, views, metadata)
    atomic_publish_bytes(ROOT / "index.html", html)
    atomic_publish_json(
        folder / "summary.json",
        dict(
            counts=counts,
            files=hashes,
            intake_sha256=digest(RELEASE / "summary.json"),
            index_sha256=hashlib.sha256(html).hexdigest(),
            code_sha256=digest(Path(__file__)),
        ),
    )
    print(counts)


if __name__ == "__main__":
    main()
