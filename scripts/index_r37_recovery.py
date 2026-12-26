"""Generate the private offline index for paired R37 reviews and bill boundaries."""

from __future__ import annotations

import os
from html import escape
from pathlib import Path

from document_ocr.atomic import atomic_publish_bytes, atomic_publish_json
from scripts.index_r37_intake import link, relative
from scripts.r37_rebuild.local import ROOT
from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.triage import digest, key_index, unique_sources
from scripts.r37_recovery.release import MAIN, ORDERS, OUT, PDF_QUEUES, PHOTO, PRIOR
from scripts.r37_recovery.verify import published

NAMES = {"F": "Face", "R": "Continuation", "L": "Terms", "T": "Blank form", "J": "Linked rider"}
TITLES = {
    MAIN: "New PDF faces",
    ORDERS: "New PDF faces with repeated order references",
    PRIOR: "Previously retained PDF faces",
    PHOTO: "Standalone images",
    "forms": "Blank forms",
    "joins": "Linked files",
    "recheck": "First-pass candidates on hold",
}


def card(item, source, views, pages):
    s = item["sha256"]
    markers = sorted(
        set(source["risks"]) | {r["reason"] for r in source["readings"] + source["context"]}
    )
    badges = " · ".join(escape(w.replace("_", " ")) for w in markers)
    links = [
        link(source["source"], "Original"),
        link(OUT / "queues" / (source["queue"] + ".jsonl"), "Source queue"),
    ]
    photos = []
    for (sha, i), role in zip(item["addresses"], item["roles"], strict=True):
        page = pages[sha, i]
        raster = ROOT / "observations/rasters" / sha / f"{i + 1:06}.png"
        label = f"{NAMES[role]} · p. {i + 1}"
        if sha != s:
            label += " · separate file"
        if "different_display_raster" in page["risks"]:
            label += " · OCR rendering differs"
        photos.append(f"""<figure><a href="{relative(raster)}"><img loading="lazy"
        src="{relative(views[sha, i]["preview"])}" alt="{label}"></a>
        <figcaption>{label} · {link(page["ocr_path"], "OCR")}</figcaption></figure>""")
    return f"""<details><summary><code>{s[:14]}</code> · p. {item["page_index"] + 1} ·
    {escape(source["first_queue"].replace("_", " "))} · {item["roles"]}</summary>
    <p>{" · ".join(links)} · {source["pool"]}</p><p><code>{s}</code></p>
    <p>{badges}</p><div class="grid">{"".join(photos)}</div></details>"""


def render(meta):
    sources = unique_sources(rows(OUT / "sources.jsonl"))
    pages = key_index(rows(OUT / "pages.jsonl"))
    views = key_index(
        [p for pool in ("local", "upstream") for p in rows(ROOT / pool / "pages.jsonl")]
    )
    groups = {key: [] for key in TITLES}
    for b in rows(OUT / "blocks.jsonl"):
        dest = b["queue"]
        if dest not in PDF_QUEUES and dest != PHOTO:
            if b["first_queue"] != "retain_for_refinement":
                continue
            dest = "recheck"
        groups[dest].append({**b, "addresses": [(b["sha256"], i) for i in b["indices"]]})
    for b in rows(OUT / "blank_pages.jsonl"):
        groups["forms"].append({**b, "addresses": [(b["sha256"], b["page_index"])], "roles": "T"})
    for b in rows(OUT / "orphan_links.jsonl"):
        if b["parent"]:
            s, i = b["parent"]
            groups["joins"].append(
                dict(sha256=s, page_index=i, addresses=[b["parent"], b["page"]], roles="FJ")
            )
    counts = {q: len(v) for q, v in groups.items()}
    new = counts[MAIN] + counts[ORDERS]
    total = new + counts[PRIOR]
    output = [
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'">
    <title>R37 · Second source review</title>
    <style>
    body{{font:16px/1.5 system-ui,sans-serif;background:#f3f5f7;color:#152e3b;
    max-width:1100px;margin:auto;padding:3vw}}h1,h2{{line-height:1.2}}
    summary{{cursor:pointer}}a{{color:#005d75}}a:hover{{color:#a44920}}
    nav,details,.stat{{background:white;border-radius:8px;padding:12px 18px;margin:6px 0}}
    details[open]{{border-left:4px solid #08786d}}code{{overflow-wrap:anywhere}}
    .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr));gap:16px}}
    .stat strong{{display:block;font-size:32px;color:#08786d}}
    img{{max-height:520px;max-width:100%;display:block}}figure{{margin:0}}
    </style><body><header id="top">PRIVATE · R37 / SOURCE REVIEW · 22 DECEMBER 2026</header>
    <h1>Bill faces for label refinement</h1>
    <div class="grid">
    <div class="stat"><strong>{new}</strong>new PDF faces</div>
    <div class="stat"><strong>{counts[PRIOR]}</strong>rechecked prior faces</div>
    <div class="stat"><strong>{total}</strong>current PDF candidates</div></div>
    <p>These are provisional bill starts. No training approval or completeness claim.
    One PDF may contain multiple bills. A repeated order may cover several shipments.
    Keep the order group together during split review.</p>
    <p>F is the face, R a continuation, L a terms sheet, T a blank and J a proposed
    cross-file link. Page numbers here start at one. Click a preview for the exact
    image used by OCR. An omitted or disputed page remains on the original.</p>"""
    ]
    output.append(
        "<nav>"
        + " · ".join(
            link(OUT / (t + ".jsonl"), label)
            for t, label in [
                ("refinement_blocks", "All PDF candidates"),
                ("sources", "Source decisions"),
                ("pages", "All pages"),
                ("baseline_flags", "Historical warnings"),
                ("context", "Span evidence"),
                ("pairs", "Page comparisons"),
                ("orphan_links", "Rider evidence"),
            ]
        )
        + " · "
        + link(ROOT / "index.html", "First review")
        + "</nav>"
    )
    output.append(
        " · ".join(f'<a href="#{q}">{title} ({counts[q]})</a>' for q, title in TITLES.items())
    )
    for q, title in TITLES.items():
        output.append(f'<h2 id="{q}">{title} · {counts[q]}</h2>')
        if q == PHOTO:
            output.append("<p>Separate image-quality and lineage checks remain open.</p>")
        if q == "joins":
            output.append(
                "<p>Both readers linked these images. "
                "Neither pair contributes to the PDF total.</p>"
            )
        for b in groups[q]:
            output.append(card(b, sources[b["sha256"]], views, pages))
        output.append('<a href="#top">Back to top</a>')
    output.append("<h2>All source queues</h2><ul>")
    for name, n in meta["sources"].items():
        output.append(
            f"<li>{link(OUT / 'queues' / (name + '.jsonl'), name.replace('_', ' '))} · {n}</li>"
        )
    output.append("</ul></body></html>")
    return "\n".join(output).encode(), counts


def main():
    os.umask(0o077)
    payload, counts = render(published())
    path = ROOT / "recovery.html"
    atomic_publish_bytes(path, payload)
    atomic_publish_json(
        OUT / "index.json",
        dict(
            counts=counts,
            index_sha256=digest(path),
            release_sha256=digest(OUT / "summary.json"),
            builder_sha256=digest(Path(__file__)),
        ),
    )
    print(counts)


if __name__ == "__main__":
    main()
