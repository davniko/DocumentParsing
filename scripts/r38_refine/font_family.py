"""A1 rendering family from declared PDF bases and independently located print.

The caller supplies the original, sealed proposal and its hash-checked audit
measurement. The font snapshot counts in-frame, painting PDF text. Only an
exact spatial match to the native OCR can add a vote to the visible subtotal.
An unmatched or clipped character therefore counts once against every family.
This module provides one field mask and grants no page or text permission.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from copy import deepcopy
from functools import cache
from pathlib import Path

from scripts.r38_supervision import store
from scripts.r38_supervision.store import address, check, encode, read_checked, sha

ADDENDUM = Path("docs/r38-flow-v7-supervision-contract-addendum-2026-12-23.md")
ADDENDUM_PIN = "f64debe8d27e99b05772486f4967e896182ff2f0208f5a1ca8c859c74ce3064b"
FONTS = "4efe6f8d4c539faf27fc180d31aa3293d251ffae5def4e714055d63db32cc9fd"
VECTORS = "997d7ed224e1eb1dd28716dcfee0fe4a3ee39570b3ad7320b50e86744969e941"
FAMILIES = {
    "Helvetica": (
        "Helvetica",
        "Arial",
        "Verdana",
        "Tahoma",
        "DejaVuSans",
        "LiberationSans",
        "FreeSans",
        "Calibri",
        "Ubuntu",
        "Microsoft Sans Serif",
        "MicrosoftSansSerif",
        "AvantGarde",
        "AvantGardeITCbyBT",
        "CenturyGothic",
    ),
    "Courier": (
        "Courier",
        "Courier New",
        "CourierNew",
        "Courier,New",
        "LucidaConsole",
        "Consolas",
        "LiberationMono",
        "NimbusMono",
    ),
    "Times-Roman": (
        "Times-Roman",
        "Times",
        "Times New Roman",
        "TimesNewRoman",
        "Times,New Roman",
        "Bookman",
        "MinionPro",
        "Georgia",
        "Garamond",
        "LiberationSerif",
        "DejaVuSerif",
    ),
}
_LOOKUP = {name: family for family, names in FAMILIES.items() for name in names}
_CJK = {"NSimSun", "SimSun", "MicrosoftYaHei", "MingLiU", "FZHTJW--GB1-0", "DotumChe"}
_OPAQUE = re.compile(r"(?:CIDFont\+F.*|fon[0-9]+|ABC|F[0-9]+|T1_.*)")
_SUBSET = re.compile(r"^[A-Z]{6}\+")
_PREFIX = re.compile(r"^(?:[A-Z]{6}[^A-Za-z0-9]|\*|[0-9A-Fa-f]{8}|MAP)")
_INSTANCE = re.compile(r"(?:_[0-9]+(?:_[0-9]+)*|\+[0-9]+|-[0-9]{4,})\Z")
_STYLE = re.compile(
    r"(?:-Bold|,Bold|-Italic|,Italic|-Oblique|-BoldOblique|-BoldItalic|-BoldMT|-Regular"
    r"|-Light|-Book|-Reg|PSMT|PS-BoldMT|MT|Std|Condensed|[ -]?Narrow|,?Unicode ?MS)\Z"
)
_LANES = {
    "development": "development",
    "boundary_review": "known_form",
    "sparse_review": "sparse_review",
}


def modules():
    return [sys.modules[__name__]]


def classify(raw):
    """Return normalized base, rendering family and audit category. No substitute lookup."""
    if not isinstance(raw, str) or not raw:
        return None, None, "unavailable"
    return _classify(raw)


@cache
def _classify(raw):
    base = _SUBSET.sub("", raw).replace("#20", " ")
    # FZHTJW--GB1-0 is itself a CJK base with six leading uppercase letters.
    if base not in _CJK:
        base = _PREFIX.sub("", base)
    base = _INSTANCE.sub("", base)
    while True:
        if base in _LOOKUP:
            return base, _LOOKUP[base], "mapped"
        if base in _CJK:
            return base, None, "cjk"
        if _OPAQUE.fullmatch(base):
            return base, None, "opaque"
        stem = _STYLE.sub("", base)
        if stem == base:
            return base, None, "unrecognized"
        base = stem


def _majority(counts, denominator):
    return next((name for name, n in counts.items() if 2 * n > denominator), None)


def _matched(typography, fonts):
    """Count complete attributed pieces, including mixed spans on a shared PDF run."""
    check(
        typography["training_approved"] is False
        and len(typography["fonts"]) == len(fonts)
        and all(
            font["native"] == f["native"] and font["declared_base"] == f["declared_base"]
            for f, font in zip(fonts, typography["fonts"], strict=True)
        ),
        "Detached typography font order",
    )
    matched, seen, objects = Counter(), set(), set()
    for line in typography["lines"]:
        i = line["native_idx"]
        exact = line["pdf_status"] == "exact_sequence"
        check(
            type(i) is int and i not in seen and bool(line["runs"]) == exact,
            "Repeated line or unproven PDF run",
        )
        seen.add(i)
        for run in line["runs"]:
            j = run["object_index"]
            check(type(j) is int and j >= 0 and j not in objects, "Repeated PDF object")
            objects.add(j)
        for piece in line["pieces"]:
            chars = piece["font_chars"]
            check(
                (sum(chars.values()) == piece["nonspace_chars"] > 0) if exact else not chars,
                "Unmatched character attribution",
            )
            for index, n in chars.items():
                check(
                    type(n) is int
                    and n > 0
                    and index.isascii()
                    and index.isdecimal()
                    and str(int(index)) == index
                    and int(index) < len(fonts),
                    "Bad font attribution",
                )
                matched[int(index)] += n
    return matched


def votes(page, typography):
    """Two distinct tallies, at one fixed PDF denominator. Neither is approval."""
    fonts = page["fonts"]
    matched = _matched(typography, fonts) if typography is not None else Counter()
    total = sum(page["projection"]["nonspace_chars"].values())
    bases, mapped, visible = Counter(), Counter(), Counter()
    clipped = 0
    details = []
    for i, f in enumerate(fonts):
        raw = f["native"]["base"] if f["native"] else None
        name, family, category = classify(raw)
        base = f["declared_base"]
        n, excluded = f["nonspace_chars"], f["clipped_chars"]
        check(
            base == (_SUBSET.sub("", raw) if isinstance(raw, str) else None)
            and type(n) is type(excluded) is int
            and 0 <= excluded <= n
            and matched[i] <= n - excluded,
            "Detached declared base or inconsistent run counts",
        )
        if base and n:
            bases[base] += n
        clipped += excluded
        if family and n > excluded:
            mapped[family] += n - excluded
            if matched[i]:
                visible[family] += matched[i]
        details.append(
            dict(
                font_index=i,
                normalized_base=name,
                category=category,
                rendering_family=family,
                matched_chars=matched[i] if typography is not None else None,
            )
        )
    check(
        total == sum(f["nonspace_chars"] for f in fonts)
        and page["observed_base_majority"] == _majority(bases, total),
        "Changed font denominator or majority",
    )
    return dict(
        observed_base_majority=page["observed_base_majority"],
        declared_family=page["declared_family"],
        mapped_majority=_majority(mapped, total),
        visible_majority=_majority(visible, total),
        fonts=deepcopy(fonts),
        attributions=details,
        counts=dict(
            in_frame_chars=total,
            clipped_chars=clipped,
            mapped_chars=dict(mapped),
            unmapped_unclipped_chars=total - clipped - mapped.total(),
            matched_chars=matched.total() if typography is not None else None,
            unmatched_unclipped_chars=total - clipped - matched.total()
            if typography is not None
            else None,
            matched_unmapped_chars=matched.total() - visible.total()
            if typography is not None
            else None,
            visible_chars=dict(visible) if typography is not None else None,
        ),
    )


def _bind(page, proposal, measurement):
    key = address(page)
    p = proposal
    group = p["split_binding"]
    bill = p["use"] == "bill"
    failed = bool(p["reader_errors"])
    check(
        (p["source_sha256"], p["source_page_index"])
        == address(group)
        == address(p["native_ref"])
        == key
        and p["raster_sha256"] == p["native_ref"]["raster_sha256"] == page["raster_sha256"]
        and p["primitive_sha256"] == page["primitive_sha256"]
        and p["training_approved"]
        is group["training_approved"]
        is page["training_approved"]
        is False
        and all(p[k] == group[k] == page[k] for k in ("split", "use", "role"))
        and all(
            group[k] == page[k]
            for k in ("split_group_id", "isolation_group_id", "owner", "disposition")
        )
        and p["proposal_sha256"]
        == sha(encode({k: v for k, v in p.items() if k != "proposal_sha256"}))
        and p["font_audit"] == page["projection"]
        and failed == (p["regions"] is None) == (p["stage_status"] == "reader_failed")
        and (measurement is not None) == bill,
        "Detached proposal or font evidence",
    )
    reader = p["reader_font_family"]
    check(reader is None or reader in FAMILIES, "Unknown reader font family")
    if not bill:
        check(
            p["use"] in ("fixed", "local")
            and reader is p["base_font_family"] is None
            and p["masks"]["controls"]["base_font_family"] == "unresolved",
            "Restricted font control",
        )
        return None
    check(
        p["split"] in ("train", "expansion")
        and group["disposition"] in _LANES
        and _LANES[group["disposition"]] == measurement["annotation_lane"]
        and address(measurement) == key
        and measurement["pdf_id"] == p["pdf_id"]
        and measurement["logical_index"] == p["page_index"]
        and measurement["proposal_sha256"] == p["proposal_sha256"]
        and measurement["stage_status"] == p["stage_status"]
        and measurement["training_approved"] is False
        and failed == (measurement["typography"] is None),
        "Wrong or restricted measurement",
    )
    return measurement["typography"]


class Index:
    """Read the frozen PDFium inventory once. The caller authenticates each audit shard."""

    def __init__(self):
        read_checked(ADDENDUM, ADDENDUM_PIN)
        root = store.ROOT / "fonts"
        meta = json.loads(read_checked(root / "summary.json", FONTS))
        check(
            meta["selection_sha256"] == store.PARENT
            and meta["training_approved"] is False
            and meta["parents"]["vectors"] == VECTORS,
            "Unbound PDF font snapshot",
        )
        rows = store.table(root, "pages.jsonl", meta["files"])
        self.pages = {address(p): p for p in rows}
        check(
            len(self.pages) == len(rows) == meta["strata"]["all"]["pages"]
            and all(p["training_approved"] is False for p in rows),
            "Bad font inventory",
        )

    def analyze(self, proposal, measurement):
        key = proposal["source_sha256"], proposal["source_page_index"]
        page = self.pages[key]
        typography = _bind(page, proposal, measurement)
        result = votes(page, typography)
        raw = result["mapped_majority"]
        visible = result["visible_majority"]
        reader = proposal["reader_font_family"]
        conflict = raw is not None and reader not in (None, raw)
        capture = proposal["capture_profile"]
        if proposal["use"] != "bill":
            reason = "restricted_scope"
        elif proposal["reader_errors"]:
            reason = "reader_failed"
        elif not result["counts"]["in_frame_chars"]:
            reason = page["reason"]
        elif raw is None:
            base = page["observed_base_majority"]
            category = classify(base)[2]
            reason = (
                category + "_majority" if base and category != "mapped" else "no_mapped_majority"
            )
        elif conflict:
            reason = "reader_conflict"
        elif not visible:
            reason = "insufficient_visible_majority"
        else:
            check(visible == raw, "Visible vote contradicts parent")
            reason = "verified_visible_majority"
        value = visible if reason == "verified_visible_majority" else None
        return dict(
            **result,
            sha256=key[0],
            page_index=key[1],
            proposal_sha256=proposal["proposal_sha256"],
            raster_sha256=page["raster_sha256"],
            primitive_sha256=page["primitive_sha256"],
            fonts_receipt=FONTS,
            addendum_sha256=ADDENDUM_PIN,
            prior_base_font_family=proposal["base_font_family"],
            reader_font_family=reader,
            reader_conflict=conflict,
            capture_profile=capture,
            capture_tension=raw is not None
            and capture in ("clean_scan", "tilted_scan", "photocopy"),
            base_font_family=value,
            family_mask=value is not None,
            reason=reason,
            training_approved=False,
        )
