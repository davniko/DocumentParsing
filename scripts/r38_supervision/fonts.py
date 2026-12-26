"""Private, reproducible declared PDF font evidence. No rendered or training labels.

Run python -m scripts.r38_supervision.fonts build|verify. Raw font names stay in
the private page rows. The PDFium family field can describe a substitute.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

from . import projection, store, vectors
from .store import address, check

OUT = store.ROOT / "fonts"
PINS = {
    "vectors": "997d7ed224e1eb1dd28716dcfee0fe4a3ee39570b3ad7320b50e86744969e941",
    "splits": "5e315026157f3c83c6cf18afe3a590ed1c29964d2efda3149320072e35189a88",
    "development": "95b45eb57575f14d378dd01321116eb7a4ebf729e8f20ac2ebaf02920a28b2d3",
}


def _font(font):
    base = font["base"] if font else None
    family = font["family"] if font else None
    name = re.sub(r"^[A-Z]{6}\+", "", base) if isinstance(base, str) else None
    # Positive signal only. Missing or differing family strings do not prove substitution.
    substitute = bool(
        isinstance(family, str)
        and family
        in {
            "Chrome Sans MM",
            "Chrome Serif MM",
            "Chrom Sans OTF",
            "Chrom Serif OTF",
            "Chrom Fixed OTF",
        }
    )
    return dict(
        native=font,
        declared_base=name,
        compatible_family=projection._PDF_FONTS.get(name),
        substitute_family_signal=substitute,
        nonspace_chars=0,
        supported_chars=0,
        clipped_chars=0,
    )


def evidence(data):
    fonts = list(map(_font, data["fonts"]))
    groups = defaultdict(list)
    for obj in data["objects"]:
        if obj["kind"] == "text":
            i = obj["font_index"]
            check(type(i) is int and 0 <= i < len(fonts), "Invalid font reference")
            groups[i, obj["clipped"]].append(obj)
    check(
        sum(map(len, groups.values())) == data["counts"].get("text", 0)
        and len(fonts) == data["counts"].get("fonts", 0),
        "Detached native counts",
    )
    winner, audit = projection._native_font(data)
    decoded = audit.get("status") != "undecodable_text"
    bases, counts = Counter(), Counter()
    if decoded:
        # Reuse the exact page filtering and denominator for each attribution.
        for (i, clipped), runs in groups.items():
            f = fonts[i]
            _, part = projection._native_font({**data, "objects": runs})
            chars = part["nonspace_chars"]
            counts.update(chars)
            n = sum(chars.values())
            f["nonspace_chars"] += n
            f["supported_chars"] += n - chars.get("unsupported", 0)
            if clipped:
                f["clipped_chars"] += n
            if f["declared_base"] and n:
                bases[f["declared_base"]] += n
        check(dict(counts) == audit["nonspace_chars"], "Inconsistent typeface attribution")
    else:
        for f in fonts:
            f.update(nonspace_chars=None, supported_chars=None, clipped_chars=None)
    total = sum(counts.values())
    observed = next((name for name, n in bases.items() if 2 * n > total), None)
    if winner:
        reason = "compatible_majority"
    elif data["source_kind"] != "pdf":
        reason = data["source_kind"]
    elif not groups:
        reason = "pdf_no_text_objects"
    elif not decoded:
        reason = "undecodable_text"
    elif not total:
        reason = (
            "nonpainting_only"
            if data["counts"].get("invisible_text") == data["counts"]["text"]
            else "all_excluded"
        )
    elif counts["unsupported"] == total:
        reason = "no_supported_runs"
    elif 2 * counts["unsupported"] >= total:
        reason = "insufficient_support"
    else:
        reason = "mixed_without_majority"
    supporting = [
        f for f in fonts if winner and f["compatible_family"] == winner and f["supported_chars"]
    ]
    return dict(
        fonts=fonts,
        observed_base_majority=observed,
        declared_family=winner,
        family_mask=bool(winner),
        reason=reason,
        projection=audit,
        unembedded_winner_chars=sum(
            f["supported_chars"] for f in supporting if f["native"]["embedded"] == 0
        ),
        substitute_signal_winner_chars=sum(
            f["supported_chars"] for f in supporting if f["substitute_family_signal"]
        ),
    )


def _inputs():
    receipts = {}
    for stage, digest in PINS.items():
        meta = json.loads(store.read_checked(store.ROOT / stage / "summary.json", digest))
        check(
            meta["selection_sha256"] == store.PARENT and meta["training_approved"] is False,
            "Wrong evidence parent",
        )
        receipts[stage] = meta
    # Check all shards, including artwork-only pages. Their pinned zero text
    # counts avoid inflating millions of irrelevant path segments into RAM.
    for name, digest in receipts["vectors"]["shards"].items():
        store.read_checked(vectors.OUT / name, digest)

    def table(stage, name):
        return store.table(store.ROOT / stage, name + ".jsonl", receipts[stage]["files"])

    sources = {r["sha256"]: r for r in table("splits", "sources")}
    draw = {address(r) for r in table("development", "pages")}
    return vectors.VectorIndex(), table("splits", "pages"), sources, draw


def run(mode):
    modules = [sys.modules[__name__], projection, vectors]
    code = store.code(*modules)
    index, pages, sources, draw = _inputs()
    check(
        draw <= index.pages.keys()
        and len(pages) == len(index.pages) == len(set(map(address, pages))),
        "Incomplete exposure index",
    )
    exposed = {s["isolation_group_id"] for s in sources.values() if s["benchmark24"]}
    rows = []
    strata = defaultdict(Counter)
    for page in sorted(pages, key=address):
        key = address(page)
        meta = index.pages[key]
        source = sources[key[0]]
        check(
            all(page[k] == meta[k] for k in ("owner", "role", "use", "split"))
            and source["isolation_group_id"] == page["isolation_group_id"]
            and all(r["training_approved"] is False for r in (page, meta, source)),
            "Detached page permission",
        )
        detail = evidence(
            index.get(key) if meta["counts"].get("text") else dict(meta, objects=[], fonts=[])
        )
        rows.append(
            dict(
                **page,
                **detail,
                source_kind=meta["source_kind"],
                primitive_sha256=meta["primitive_sha256"],
                raster_sha256=meta["raster_sha256"],
                review_reasons=meta["review_reasons"],
                native_counts=meta["counts"],
                development_draw=key in draw,
                benchmark24_group=page["isolation_group_id"] in exposed,
                source_exposure={
                    k: source[k]
                    for k in ("benchmark24", "prior_study_pages", "r34_source_exposure")
                },
            )
        )
        labels = ["all", *(k + ":" + page[k] for k in ("split", "use", "role", "disposition"))]
        if key in draw:
            labels.append("development_draw")
        for label in labels:
            c = strata[label]
            c["pages"] += 1
            c[detail["reason"]] += 1
            c[detail["declared_family"] or "masked"] += 1
            c["observed_base_majority"] += bool(detail["observed_base_majority"])
            for name in ("unembedded_winner_chars", "substitute_signal_winner_chars"):
                c["pages_with_" + name] += detail[name] > 0
    check(code == store.code(*modules), "Font implementation changed")
    return store.publish(
        mode,
        OUT,
        dict(pages=rows),
        code=code,
        parents=PINS,
        strata=strata,
        scope="Private PDF metadata only. Rendering and visibility unverified.",
        family_mask="True for a compatible declared majority before reader checks.",
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    print(run(parser.parse_args().mode))
