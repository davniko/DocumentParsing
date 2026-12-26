"""Look for overlooked links on original PDF pages absent from the OCR index."""

from __future__ import annotations

import hashlib
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby

import pypdfium2 as pdfium

from document_ocr.atomic import atomic_publish_bytes
from scripts.r37_rebuild.local import ROOT, lines, verified
from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.triage import key_index, unique_sources
from scripts.r37_rebuild.verify import require
from scripts.r37_recovery.release import OUT
from scripts.r37_recovery.retrieval import intake
from scripts.r37_recovery.verify import published

FILE = ROOT / "resolution_comparisons/reference.jsonl"
RECOVERY_SHA = "0982cf412c395207557178273981cb20951baa278d98e005c164db794ba3cbc2"


def inventory():
    verified(OUT / "summary.json", RECOVERY_SHA)
    published()
    _, pages, physical, signals = intake()
    originals = unique_sources(
        [r for name in ("local", "upstream") for r in rows(ROOT / name / "manifest.jsonl")]
    )
    require(
        physical.keys() - signals.keys()
        == {k for k, v in physical.items() if not v["ocr_indexed"]},
        "Unaccounted page",
    )
    return originals, pages, physical, signals


def spans(text):
    # Identical criterion to the intake overlap screen. These are comparison
    # tokens only. Avoid writing the actual identifiers into the link table.
    for isword, chunk in groupby(text.casefold(), str.isalnum):
        if isword:
            word = "".join(chunk)
            if len(word) >= 8 and sum(x.isdigit() for x in word) >= 4:
                yield hashlib.sha256(word.encode()).hexdigest()


def extract(job):
    s, path, targets = job
    buf = verified(path, s)
    doc = pdfium.PdfDocument(buf)
    results = []
    try:
        for i, digest in targets:
            page = doc[i]
            try:
                view = page.get_textpage()
                try:
                    value = view.get_text_bounded()
                finally:
                    view.close()
            finally:
                page.close()
            compact = "".join(x for x in value.casefold() if x.isalnum())
            require(
                (hashlib.sha256(compact.encode()).hexdigest() if compact else None) == digest,
                "Embedded text changed",
            )
            results.append((s, i, digest, sorted(set(spans(value)))))
    finally:
        doc.close()
    return results


def compare(originals, physical, signals, pages):
    refs = key_index(rows(ROOT / "local/pages.jsonl"))
    jobs = defaultdict(list)
    for s, i in sorted(physical.keys() - signals.keys()):
        require(
            (s, i) not in pages and originals[s]["format"] == "pdf",
            "Expected original reference PDF",
        )
        jobs[s].append((i, refs[s, i]["normalized_text_sha256"]))
    seen = defaultdict(set)
    pool = defaultdict(list)
    for k, r in sorted(signals.items()):
        for token, (length, digits, _) in r["fragments"].items():
            if length >= 8 and digits >= 4:
                if k in pages:
                    pool[token].append(k)
                else:
                    seen[k[0]].add(token)
    # PDFium is process-isolated. Read each source once, even when it has many omitted pages.
    with ProcessPoolExecutor(max_workers=4) as workers:
        for result in workers.map(extract, [(s, originals[s]["path"], v) for s, v in jobs.items()]):
            for s, i, h, tokens in result:
                yield dict(
                    sha256=s,
                    page_index=i,
                    normalized_text_sha256=h,
                    matches=[
                        dict(token=t, addresses=pool[t])
                        for t in tokens
                        if t not in seen[s] and t in pool
                    ],
                )


if __name__ == "__main__":
    os.umask(0o077)
    o, p, ph, sig = inventory()
    data = list(compare(o, ph, sig, p))
    atomic_publish_bytes(FILE, lines(data))
    print(
        len(data),
        "reference pages scanned,",
        sum(bool(r["normalized_text_sha256"]) for r in data),
        "with alphanumeric text",
    )
