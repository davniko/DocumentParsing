"""Private structural receipts from ordinary Chromium print jobs.

Call capture(browser) immediately after render_html_to_pdf, before the next
navigation. Replay via run() additionally compares the *actual* OCR raster hash,
page frame, fit and native observation against the original batch. A replay PDF
can differ in metadata. Only verified pages are paired with the original OCR.

Line boxes are Chromium's inline text runs, in page-local CSS pixels (xyxy).
Offsets are Unicode code points in the node's layout text, before OCR. Different
text nodes on the same baseline stay separate. Clipping is a geometric warning,
not proof of visible glyphs, contrast, unobstructed ink or semantic ownership.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import re
import tempfile
from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any

from document_ocr.atomic import atomic_publish_json
from document_ocr.hashing import canonical_json_sha256, sha256_bytes, sha256_file
from document_ocr.synthesis.direct_layout.boxed_bounds import BOXED_MARKER
from document_ocr.synthesis.evidence import lineage
from scripts import run_pillar1_validation_batch as batch

type Data = dict[str, Any]
type Box = list[float]

_STYLES = [
    "display",
    "visibility",
    "opacity",
    "overflow-x",
    "overflow-y",
    "transform",
    "zoom",
    "color",
    "font-size",
    "font-weight",
    "writing-mode",
    "clip-path",
    "border-left-width",
    "border-top-width",
    "border-right-width",
    "border-bottom-width",
]
# Same text-rectangle tolerance as jinja_bounds.JINJA_FIT_JS. Retain the
# unrounded rectangle and its actual intersection even for smaller overruns.
_EPS = 0.5
_MARK = re.compile(r"(?:^|-)(cap(?:-inl)?|val)$")


def _role(tag: str, classes: list[str]) -> str | None:
    for name in classes:
        m = _MARK.search(name)
        if m:
            return "value" if m[1] == "val" else "caption"
    if tag == "th" or "ccol-h" in classes:
        return "table_header"
    if tag == "td" or "ccol-b" in classes:
        return "table_data"
    return None


def _offsets(text: str, start: int, length: int) -> tuple[int, int]:
    """CDP textBoxes use UTF-16 code units, unlike Python slicing."""
    if start < 0 or length <= 0:
        raise ValueError("Invalid text run")
    end = start + length
    if not text.isascii():
        data = text.encode("utf-16-le")
        if 2 * end > len(data):
            raise ValueError("Invalid UTF-16 text range")
        return len(data[: 2 * start].decode("utf-16-le")), len(data[: 2 * end].decode("utf-16-le"))
    if end > len(text):
        raise ValueError("Invalid text range")
    return start, end


def _box(bounds: Box, page: Data) -> Box:
    x, y, w, h = bounds
    left, top = page["origin"]
    return [x - left, y - top, x + w - left, y + h - top]


def _ink(box: Box, chain: list[Data], page: Data) -> tuple[Box | None, list[str]]:
    """Intersect the padding boxes of overflow ancestors, with zoom applied."""
    flags: set[str] = set()
    width, height = page["width"], page["height"]
    clip = [0.0, 0.0, width, height]
    if box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height:
        flags.add("outside_page")
    if box[1] < 0 or box[3] > height:
        flags.add("cross_page")
    zoom = 1.0
    for el in reversed(chain):
        style = el["style"]
        zoom *= float(style["zoom"])
        if style["opacity"] == "0":
            flags.add("hidden")
        if style["transform"] != "none" or style["clip-path"] != "none":
            flags.add("transformed_or_masked")
        for axis, key in enumerate(("overflow-x", "overflow-y")):
            if style[key] == "visible" or style["display"] == "inline":
                continue
            if len(el["fragments"]) > 1:
                flags.add("fragmented_clip")
            left, right = (("left", "right"), ("top", "bottom"))[axis]
            lo, hi = (
                float(style[f"border-{side}-width"].removesuffix("px")) * zoom
                for side in (left, right)
            )
            clip[axis] = max(clip[axis], el["box"][axis] + lo)
            clip[axis + 2] = min(clip[axis + 2], el["box"][axis + 2] - hi)
    own = chain[0]["style"]
    if own["visibility"] != "visible" or (
        own["color"].startswith("rgba(") and own["color"].endswith(", 0)")
    ):
        flags.add("hidden")
    for axis, name in enumerate(("x", "y")):
        if box[axis] < clip[axis] - _EPS or box[axis + 2] > clip[axis + 2] + _EPS:
            flags.add("clipped_" + name)
    intersection = [
        max(box[0], clip[0]),
        max(box[1], clip[1]),
        min(box[2], clip[2]),
        min(box[3], clip[3]),
    ]
    if intersection[0] >= intersection[2] or intersection[1] >= intersection[3]:
        flags.add("no_area")
    return (None if flags & {"no_area", "hidden"} else intersection), sorted(flags)


def _pages(snapshot: Data) -> list[Data]:
    (doc,) = snapshot["documents"]
    nodes, layout, texts = doc["nodes"], doc["layout"], doc["textBoxes"]
    strings = snapshot["strings"]

    def string(index: int) -> str:
        return "" if index == -1 else str(strings[index])

    # The layout can contain non-text fragments for BR/WBR and generated
    # pseudo elements. Never infer a source for ink without an actual text node.
    runs: defaultdict[int, list[Data]] = defaultdict(list)
    for j, k in enumerate(texts["layoutIndex"]):
        i = layout["nodeIndex"][k]
        # A WBR is a zero-width line-break opportunity. Chrome reports one
        # virtual code unit with an empty string, outside any text node.
        if string(nodes["nodeName"][i]) == "WBR":
            continue
        text = string(layout["text"][k])
        start, end = _offsets(text, texts["start"][j], texts["length"][j])
        if not text[start:end].strip():
            continue
        if nodes["nodeType"][i] != 3:
            raise ValueError("Generated ink without an authored text node")
        runs[i].append(dict(start=start, end=end, text=text[start:end], bounds=texts["bounds"][j]))
    displayed = {i: k for k, i in enumerate(layout["nodeIndex"])}
    pages: list[Data] = []
    owner: dict[int, Data] = {}
    elements: dict[int, Data] = {}
    ignored: set[int] = set()
    for i, typ in enumerate(nodes["nodeType"]):
        parent = nodes["parentIndex"][i]
        tag = string(nodes["nodeName"][i]).lower()
        if tag in {"style", "script", "head"} or parent in ignored:
            ignored.add(i)
            continue
        k = displayed.get(i)
        if typ == 1:
            raw = nodes["attributes"][i]
            attrs = {string(a): string(b) for a, b in zip(raw[::2], raw[1::2], strict=True)}
            classes = attrs.pop("class", "").split()
            attrs.pop("style", None)
            if "page" in classes:
                if k is None or parent in owner:
                    raise ValueError("Hidden or nested page")
                x, y, w, h = layout["bounds"][k]
                if w <= 0 or h <= 0:
                    raise ValueError("Empty page")
                page: Data = dict(
                    index=len(pages),
                    origin=[x, y],
                    width=w,
                    height=h,
                    containers=[],
                    nodes=[],
                    lines=[],
                )
                pages.append(page)
            elif parent in owner:
                page = owner[parent]
            else:
                continue
            owner[i] = page
            el: Data = dict(
                id=i,
                parent=parent if parent in owner else None,
                tag=tag,
                classes=classes,
                attrs=attrs,
                role=_role(tag, classes),
                fragments=[_box(b, page) for b in layout["fragments"][i]],
                box=None if k is None else _box(layout["bounds"][k], page),
                style=None
                if k is None
                else dict(zip(_STYLES, map(string, layout["styles"][k]), strict=True)),
            )
            page["containers"].append(el)
            elements[i] = el
        elif typ == 3:
            raw_text = string(nodes["nodeValue"][i])
            if not raw_text.strip() and i not in runs:
                continue
            if parent not in owner:
                raise ValueError("Text outside declared page")
            page = owner[parent]
            rendered = string(layout["text"][k]) if k is not None else None
            page["nodes"].append(
                dict(id=i, parent=parent, raw=raw_text, text=rendered, unboxed=i not in runs)
            )
            if i not in runs:
                continue
            chain = []
            p = parent
            while p is not None:
                chain.append(elements[p])
                p = elements[p]["parent"]
            if any(el["style"] is None for el in chain):
                raise ValueError("Unmeasured ancestor of text")
            role = next((e["role"] for e in chain if e["role"]), None)
            row = next((e["id"] for e in chain if e["tag"] == "tr"), None)
            cell = next((e["id"] for e in chain if e["tag"] in {"th", "td"}), None)
            for run in runs.pop(i):
                box = _box(run.pop("bounds"), page)
                visible, flags = _ink(box, chain, page)
                if raw_text != rendered:
                    flags.append("changed_surface")
                page["lines"].append(
                    dict(
                        **run,
                        key=f"{page['index']}.{len(page['lines'])}",
                        node=i,
                        parent=parent,
                        box=box,
                        visible_box=visible,
                        flags=flags,
                        row=row,
                        cell=cell,
                        role=role,
                    )
                )
    if runs or not pages:
        raise ValueError("Unaccounted Chromium text boxes or missing pages")
    return pages


_GEOMETRY = """(spans => {
    const all=[document], walk=document.createTreeWalker(document,NodeFilter.SHOW_ALL);
    while(walk.nextNode()) all.push(walk.currentNode);
    const rect=b=>[b.left,b.top,b.width,b.height], range=document.createRange();
    const ranges=spans.map(([i,start,end])=>{
        const node=all[i];
        if (!node || node.nodeType!==Node.TEXT_NODE || end>node.length)
            throw Error("Text snapshot differs from live DOM");
        range.setStart(node,start);
        range.setEnd(node,end);
        return rect(range.getBoundingClientRect());
    });
    return {ranges,names:all.map(n=>n.nodeName),
        text:all.map(n=>n.nodeType===3?n.nodeValue:null),
        boxes:all.map(n=>n.nodeType===1?rect(n.getBoundingClientRect()):null),
        fragments:all.map(n=>n.nodeType===1?[...n.getClientRects()].map(rect):[])};
})"""


def capture(browser: batch._PersistentChromiumCDP) -> list[Data]:
    """Observe the fitted DOM read-only on the same persistent CDP target."""
    snapshot = browser._cdp_call("DOMSnapshot.captureSnapshot", {"computedStyles": _STYLES})
    (doc,) = snapshot["documents"]
    nodes, layout, texts = doc["nodes"], doc["layout"], doc["textBoxes"]
    if nodes["pseudoType"]["index"]:
        raise ValueError("CSS-generated nodes have no raw DOM source")
    expected = [snapshot["strings"][k] for k in nodes["nodeName"]]
    spans = []
    for j, k in enumerate(texts["layoutIndex"]):
        i = layout["nodeIndex"][k]
        if nodes["nodeType"][i] == 3:
            raw = snapshot["strings"][nodes["nodeValue"][i]]
            shown = snapshot["strings"][layout["text"][k]]
            if raw != shown and len(raw.encode("utf-16-le")) != len(shown.encode("utf-16-le")):
                raise ValueError("Text transform changed source offset mapping")
            start = texts["start"][j]
            spans.append((i, start, start + texts["length"][j], j))
    # Snapshot bounds can point at the previous CSS column or use unscaled
    # SVG extents. Request each exact source interval on the live fitted DOM.
    live = browser.evaluate_print_layout(_GEOMETRY + "(" + json.dumps(spans) + ")")
    if live["names"] != expected or any(
        live["text"][i] != snapshot["strings"][nodes["nodeValue"][i]]
        for i, t in enumerate(nodes["nodeType"])
        if t == 3
    ):
        raise ValueError("Unmappable generated content or changed DOM")
    layout["fragments"] = live["fragments"]
    for k, i in enumerate(layout["nodeIndex"]):
        if nodes["nodeType"][i] == 1:
            layout["bounds"][k] = live["boxes"][i]
    for (_, _, _, j), box in zip(spans, live["ranges"], strict=True):
        texts["bounds"][j] = box
    return _pages(snapshot)


def _source(source: Path, docs: list[Data]) -> Iterator[tuple[Data, Data, Data, str]]:
    with (source / "batch_records.jsonl").open("rb") as stream:
        for i, (doc, gen, obs, record) in enumerate(
            zip(
                docs,
                lineage.read_lineage(source, lineage.GENERATION_FILE),
                lineage.read_lineage(source, lineage.CAPTURE_FILE),
                map(json.loads, stream),
                strict=True,
            )
        ):
            lineage.verify_document(doc, record, gen, obs)
            html = (source / doc["html_rel"]).read_bytes()
            if (
                gen["batch"]["index"] != i
                or gen["batch"]["count"] != len(docs)
                or sha256_bytes(html) != gen["html_sha256"]
            ):
                raise ValueError("Changed source or batch order")
            if any(p["transform"]["source"] != "chromium_pdf" for p in obs["pages"]):
                raise ValueError("Requires original Chromium captures")
            yield doc, gen, obs, html.decode()


def _raster(doc: Data, pdf: Path, image_format: str) -> list[tuple[str, Data]]:
    frames: list[Data] = []
    images = batch._rasterize_doc_pdf(
        doc, pdf, pdf.parent, image_format=image_format, unlink_pdf=True, receipts=frames
    )
    out = []
    for (fn, _, _), frame in zip(images, frames, strict=True):
        image = Path(fn)
        out.append((sha256_file(image), frame))
        image.unlink()
    return out


def _cover_fit(browser: batch._PersistentChromiumCDP, html: str, meta: Data, obs: Data) -> Data:
    """A marked cover must have exactly one corresponding first-page fit."""
    declared = "boxed_fit_protocol" in meta
    measured = browser.last_boxed_fit
    expected = [i for i, p in enumerate(obs["pages"]) if "boxed_fit" in p["transform"]]
    if (
        declared != (BOXED_MARKER in html)
        or declared != (measured is not None)
        or expected != ([0] if declared else [])
    ):
        raise ValueError("Inconsistent boxed cover fit provenance")
    if measured is not None:
        if (
            type(meta["boxed_fit_protocol"]) is not int
            or meta["boxed_fit_protocol"] != 1
            or meta["structural_engine"] != "flow_boxed_liner"
            or browser.last_jinja_fit is not None
            or measured["index"] != 0
        ):
            raise ValueError("Invalid boxed cover print protocol")
        return {"boxed_fit": measured}
    return {} if browser.last_jinja_fit is None else {"jinja_fit": browser.last_jinja_fit}


def _bind(
    row: Data, obs: Data, replay: list[tuple[str, Data]], counts: dict[str, Counter[str]]
) -> Data:
    totals = counts["totals"]
    totals["bills"] += 1
    for page, original, (raster, frame) in zip(row["pages"], obs["pages"], replay, strict=True):
        actual = original["transform"]
        fit = {k: actual[k] for k in ("jinja_fit", "boxed_fit", "continuation_fit") if k in actual}
        expected = {k: v for k, v in actual.items() if k not in fit and k != "pdf_sha256"}
        same_pdf = frame["pdf_sha256"] == actual["pdf_sha256"]
        matched = {k: v for k, v in frame.items() if k != "pdf_sha256"} == expected
        fit_match = fit == page.pop("fit")
        raster_match = raster == original["raster_sha256"]
        verified = matched and fit_match and raster_match
        page.update(
            frame=expected,
            frame_match=matched,
            fit_match=fit_match,
            raster_sha256=original["raster_sha256"],
            raster_match=raster_match,
            replay_raster_sha256=raster,
            verified=verified,
            native_sha256=original["native_sha256"],
            page_sha256=original["page_sha256"],
        )
        totals.update(
            pages=1,
            verified_pages=verified,
            frame_mismatch=not matched,
            fit_mismatch=not fit_match,
            raster_mismatch=not raster_match,
            identical_pdf_pages=same_pdf,
            containers=len(page["containers"]),
            text_nodes=len(page["nodes"]),
            unboxed=sum(n["unboxed"] for n in page["nodes"]),
            lines=len(page["lines"]),
            ocr_lines=len(original["native"]["lines"]),
        )
        for line in page["lines"]:
            counts["flags"].update(line["flags"])
            counts["roles"][line["role"] or "unmarked"] += 1
            totals["flagged_lines"] += bool(line["flags"])
            totals["verified_unflagged_lines"] += verified and not line["flags"]
            totals["in_row_and_cell"] += line["row"] is not None and line["cell"] is not None
    totals["verified_bills"] += all(p["verified"] for p in row["pages"])
    return row


def run(source: Path, output: Path, *, workers: int = 1, image_format: str = "BMP") -> Data:
    """Replay trusted local ordinary batches. Workers parallelize CPU rasterization."""
    if output.exists():
        raise FileExistsError(output)
    if workers < 1 or image_format not in {"BMP", "PNG"}:
        raise ValueError("Invalid rasterization options")
    manifest = json.loads((source / "batch_manifest.json").read_bytes())
    docs = manifest["documents"]
    if (
        not docs
        or manifest["n_docs"] != len(docs)
        or len({d["documentId"] for d in docs}) != len(docs)
    ):
        raise ValueError("Missing or repeated source bills")
    output.parent.mkdir(exist_ok=True, parents=True)
    counts: dict[str, Counter[str]] = {name: Counter() for name in ("totals", "flags", "roles")}
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "stage"
        stage.mkdir(mode=0o700)
        with (
            tempfile.TemporaryDirectory(dir=Path.home()) as scratch,
            ExitStack() as stack,
            ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool,
            lineage.write_rows(stage / "receipts.jsonl") as emit,
        ):
            # Match the production renderer's four persistent browser lanes.
            # Their preceding print jobs affect raster reproduction.
            browsers = [
                stack.enter_context(closing(batch._PersistentChromiumCDP(i, Path(scratch))))
                for i in range(min(4, len(docs)))
            ]
            pending: deque[tuple[Data, Data, Future[list[tuple[str, Data]]]]] = deque()

            def flush() -> None:
                receipt, observation, future = pending.popleft()
                emit(_bind(receipt, observation, future.result(), counts))

            for i, (doc, gen, obs, html) in enumerate(_source(source, docs)):
                browser = browsers[i % len(browsers)]
                pdf = browser.render_html_to_pdf(html, Path(scratch) / f"{i}.pdf")
                future = pool.submit(
                    _raster,
                    dict(documentId=str(i), seed=doc["seed"], render_meta=doc["render_meta"]),
                    pdf,
                    image_format,
                )
                pages = capture(browser)
                meta = doc["html_meta"]
                for page, archetype in zip(
                    pages, ["cover", *meta["continuation_archetypes"]], strict=True
                ):
                    page["fit"] = {}
                    page["archetype"] = archetype
                pages[0]["fit"] = _cover_fit(browser, html, meta, obs)
                for p, fit in enumerate(browser.last_continuation_fits, 1):
                    pages[p]["fit"] = {"continuation_fit": fit}
                row = dict(
                    schema_version=1,
                    documentId=doc["documentId"],
                    layout_id=gen["layout_id"],
                    structural_engine=meta["structural_engine"],
                    jinja_template_id=meta["jinja_template_id"],
                    capture_id=gen["capture_id"],
                    html_sha256=gen["html_sha256"],
                    generation_sha256=obs["generation_sha256"],
                    record_sha256=obs["record_sha256"],
                    capture_sha256=canonical_json_sha256(obs),
                    pages=pages,
                )
                pending.append((row, obs, future))
                # At most one extra queued job per worker.
                if len(pending) >= workers * 2:
                    flush()
            while pending:
                flush()
        report: Data = dict(
            schema_version=1,
            image_format=image_format,
            receipt_sha256=sha256_file(stage / "receipts.jsonl"),
            code_sha256=sha256_file(Path(__file__)),
            **counts,
        )
        atomic_publish_json(stage / "summary.json", report)
        stage.rename(output)
    return report


def main() -> None:
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--source", type=Path, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    cmd.add_argument("--workers", type=int, default=1)
    cmd.add_argument("--image-format", choices=("BMP", "PNG"), default="BMP")
    args = cmd.parse_args()
    print(
        json.dumps(run(args.source, args.out, workers=args.workers, image_format=args.image_format))
    )


if __name__ == "__main__":
    main()
