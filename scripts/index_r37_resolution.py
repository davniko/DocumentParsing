"""Private, offline reader for the frozen generator refinement list and holds."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from html import escape

from document_ocr.atomic import atomic_publish_bytes
from scripts.index_r37_intake import link, relative
from scripts.r37_rebuild.local import ROOT
from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.triage import address, digest, key_index
from scripts.r37_rebuild.verify import require
from scripts.r37_resolution.release import OUT, pins

NAMES = {
    "pdf": "Additional PDFs",
    "image": "Additional image faces",
    "historical_challenge": "Prior exclusions requiring provenance review",
    "linked_forms": "Linked house and master forms",
    "edition": "One representative per set of versions",
    "partial_face": "Partial proforma waybill",
    "previous": "Retained from the second review",
    "forms": "Unfilled forms for layout checks only",
    "overlap_hold": "Held for historical or protected overlap",
    "identity_unresolved": "Unresolved load identity",
    "quality_hold": "Insufficient image or OCR evidence",
    "origin_unresolved": "Insufficient provenance or missing sheets",
    "archived_booking": "Linked to existing training bookings",
    "alternate_edition": "Other copies and revisions",
    "test_hold": "Test network",
    "history": "Flagged historical originals",
}


def describe(code):
    return escape(code.replace("_", " "))


def picture(page, previews, role):
    key = address(page)
    raster = ROOT / "observations/rasters" / key[0] / f"{key[1] + 1:06}.png"
    label = f"{role} · p. {key[1] + 1}"
    return f"""<figure><a href="{relative(raster)}"><img loading="lazy"
        src="{relative(previews[key]["preview"])}" alt="{label}"></a>
        <figcaption>{label} · {link(page["ocr_path"], "OCR")}</figcaption></figure>"""


def card(r, previews, riders):
    reasons = set(r["risks"])
    for item in (r["special"], r["adjudication"], r["legal_review"]):
        if item:
            reasons.add(item["reason"])
    if r["review"]:
        reasons.update(a["reason"] for a in r["review"]["readings"])
    if r["scaled"]:
        reasons.add("scaled_source")
    labels = " · ".join(describe(q) for q in sorted(reasons))
    links = [link(r["source"], "Original")]
    if r["upright"]:
        links.extend(
            [
                link(r["upright"]["raster_path"], "Upright raster"),
                link(r["upright"]["path"], "Upright OCR"),
            ]
        )
    if r["comparison_group"]:
        links.append(link(OUT / "groups.jsonl", "Group " + r["comparison_group"][:12]))
    pages = [picture(p, previews, role) for p, role in zip(r["members"], r["roles"], strict=True)]
    for p in riders.get(address(r), []):
        pages.append(picture(p, previews, "Separate rider"))
    warning = "<b>Check evaluation link</b>" if r["restricted_group_alert"] else ""
    return f"""<details><summary><code>{r["sha256"][:14]}</code> · p. {r["page_index"] + 1}
        · {r["roles"]} · {r["pool"]} {warning}</summary>
        <p>{" · ".join(links)}</p><p>{labels}</p><code>{r["sha256"]}</code>
        <div class="pages">{"".join(pages)}</div></details>"""


def render():
    meta = json.loads((OUT / "summary.json").read_bytes())
    require(
        meta["inputs"] == pins()
        and all(digest(OUT / name) == h for name, h in meta["files"].items()),
        "Resolution changed",
    )
    previews = key_index([v for p in ("local", "upstream") for v in rows(ROOT / p / "pages.jsonl")])
    pages = key_index(rows(ROOT / "recovery/pages.jsonl"))
    riders = defaultdict(list)
    for r in rows(OUT / "riders.jsonl"):
        if r["parent"]:
            riders[tuple(r["parent"])].append(pages[tuple(r["page"])])
    sections = {n: [] for n in NAMES}
    faces = rows(OUT / "faces.jsonl")
    # Resolve local paths concurrently, preserving the original face order.
    render_card = partial(card, previews=previews, riders=riders)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for r, html in zip(faces, pool.map(render_card, faces), strict=True):
            sections[r["scope"]].append(html)
    for f in rows(OUT / "forms.jsonl"):
        p = f["page"]
        sections["forms"].append(f"""<details><summary>
            {p["sha256"][:14]} · {describe(f["review"]["reason"])}</summary>
            {picture(p, previews, "Blank")}</details>""")
    for h in rows(OUT / "history.jsonl"):
        if h["tasks"]:
            sections[
                "history"
            ].append(f"""<p>{link(h["original"], h["sha256"][:14])} · {h["split"]} ·
                {" · ".join(describe(t) for t in h["tasks"])}</p>""")
    menu = "".join(
        f'<a href="#{key}">{title} ({len(sections[key])})</a>' for key, title in NAMES.items()
    )
    body = "".join(
        f'<h2 id="{key}">{title} ({len(sections[key])})</h2><a href="#top">Back to index</a>'
        + "".join(sections[key])
        for key, title in NAMES.items()
    )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta http-equiv="Content-Security-Policy"
    content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'">
    <title>R37 · Generator corpus review</title>
    <style>body{{font:16px/1.5 system-ui,sans-serif;background:#f3f6f7;color:#132b38;
    margin:auto;padding:3vw;
    max-width:1100px}}h1,h2{{line-height:1.2}}h2{{margin:2em 0 .4em}}code{{overflow-wrap:anywhere}}
    b{{color:#8e3b18}}a{{color:#085978}}details,nav{{background:white;padding:.75em 1em;
    margin:.5em 0;border-radius:6px}}summary{{cursor:pointer}}
    .pages,nav{{display:flex;flex-wrap:wrap;gap:1em}}
    nav a{{width:31%;min-width:215px}}figure{{margin:0}}
    img{{max-width:225px;max-height:300px}}</style>
    <main id="top"><b>Private · original commercial records</b><h1>R37 generator corpus review</h1>
    <p>{meta["selected_starts"]} provisional starts in {meta["selected_sources"]} expansion files.
    Zero new training approvals.
    {meta["protected_group_alerts"]} selected starts have evaluation or protected group alerts.</p>
    <p>{link(OUT / "refinement.jsonl", "Candidate blocks")} ·
    {link(OUT / "history.jsonl", "Historical checks")} ·
    {link(OUT / "sources.jsonl", "All source decisions")} ·
    {link(OUT / "summary.json", "Receipt")} ·
    {link(ROOT / "recovery.html", "Second review")}</p>
    <p>F is a populated face, R a continuation and L a legal sheet. Page numbers here start at one.
    Thumbnails show the source preview. Open one for the original OCR raster.
    Upright views have separate coordinates.</p>
    <nav>{menu}</nav>{body}</main></html>""".encode()


if __name__ == "__main__":
    os.umask(0o077)
    atomic_publish_bytes(ROOT / "resolution.html", render())
