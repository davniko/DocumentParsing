"""Post-OCR verbatim target alignment and strict contradiction gates for donor-free R35 synthesis.

Real Bills of Lading are labeled by copying free-text fields (party names, addresses, carrier
names, cargo descriptions, marks, handling instructions) *verbatim* from PP-OCRv6 text — including
authentic OCR spacing/punctuation artifacts (e.g. ``NO.201``, ``2ND FLO0``, dropped trailing
commas at line wraps).

When synthetic documents are rendered to HTML -> PDF -> rasterized scan/fax -> PP-OCRv6, freezing
targets *pre-OCR* teaches the extraction model to denoise OCR and hallucinate line-break commas.
This module aligns free-text verbatim leaves to the exact post-OCR PP-OCRv6 span when similarity
and boundary invariants pass, while strictly rejecting clipped/dropped spans, corrupted atomic
identifiers, or ``carrierName=None`` carrier-leak contradictions.
"""

from __future__ import annotations

import copy
import difflib
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion

_WS_RE = re.compile(r"\s+")
_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_TOKEN_SPAN_RE = re.compile(r"\S+")
_COMM_TAX_BLEED_RE = re.compile(
    r"\b(?:ph|tel|telephone|fax|mob|mobile|email|e-mail|web|website|www\.|"
    r"vat|tin|tax\s*id|trn|crn|eori|gstin|acid)\s*[:.]",
    re.I,
)
# PP-OCRv6's multilingual recognition head occasionally emits full-width ASCII-equivalent
# punctuation (e.g. `4451， AUSTRALIA` U+FF0C) on crisp Latin text; real Val-60 / Val-Ext-89
# human labels normalize full-width punctuation to ASCII while keeping CJK ideographs rejected.
_FULLWIDTH_PUNCT_TRANSLATION = str.maketrans(
    {
        chr(cp): chr(cp - 0xFEE0)
        for cp in range(0xFF01, 0xFF5F)
        if not chr(cp - 0xFEE0).isalnum()
    }
    | {"\u3000": " "}
)


def _norm_fullwidth_punct(text: str) -> str:
    return text.translate(_FULLWIDTH_PUNCT_TRANSLATION)

# Explicit carrier-identity patterns that MUST NEVER appear on Page 0 when carrierName is None.
_CARRIER_CONTRADICTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![-\w])CARRIER\s*:\s*(?!X{4,}\b)[A-Z][A-Z0-9&.,'/\-\s]{4,}", re.I),
    re.compile(r"\bSIGNED\s+FOR\s+(?:THE\s+CARRIER\s+)?[A-Z][A-Z0-9&.,'\-\s]{4,}\b(?:LTD|LIMITED|S\.?A\.?|LLC|INC|GMBH|PTE|A/S|B\.V\.|LINES?|SHIPPING|MARITIME)\b", re.I),
    re.compile(r"\b(?:LINES?|SHIPPING|MARITIME|CONTAINER\s+LINE)\b.{0,45}\bAS\s+AGENT\s+FOR\s+THE\s+CAR(?:R|N)IER\b", re.I),
)


@dataclass(frozen=True)
class FieldAlignmentEvent:
    """Single post-OCR alignment decision for a verbatim free-text target leaf."""

    path: str
    status: str  # "exact" | "aligned" | "unaligned"
    before: str
    after: str
    alnum_ratio: float
    char_ratio: float


@dataclass
class PostOcrAlignmentReport:
    """Aggregate report for aligning one synthetic R35 target to post-OCR PP-OCRv6 pages."""

    exact_count: int = 0
    aligned_count: int = 0
    unaligned_paths: list[str] = field(default_factory=list)
    events: list[FieldAlignmentEvent] = field(default_factory=list)
    aligned_disjoint_segments: dict[str, list[str]] = field(default_factory=dict)


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _norm_alnum(text: str) -> str:
    return _ALNUM_RE.sub("", text.lower())


def _join_regions_dehyphen(texts: Sequence[str]) -> str:
    """Join consecutive OCR lines while collapsing line-break hyphenation (`foo-` + `bar` -> `foo-bar`)."""
    parts: list[str] = []
    for raw in texts:
        seg = raw.strip()
        if not seg:
            continue
        if parts and parts[-1].endswith("-") and seg[0].isalnum():
            parts[-1] = parts[-1] + seg
        else:
            parts.append(seg)
    return _norm_ws(" ".join(parts))


def _build_spatial_streams(pages: Sequence[PaddlePage]) -> list[str]:
    """Construct column-coherent text streams per page plus full reading-order page streams.

    Multi-column B/L layouts interleave left/middle/right columns in top-to-bottom reading order
    (e.g. Marks column interleaved with Cargo Description column). Grouping vertically adjacent
    regions with overlapping horizontal extent yields clean, contiguous column-local streams
    without losing single-line or cross-column spans.
    """
    streams: list[str] = []
    for page in pages:
        regs = [r for r in page.regions if r.text and r.text.strip()]
        if not regs:
            continue
        pw = max(float(page.width), 1.0)
        ph = max(float(page.height), 1.0)

        # 1. Full reading-order stream for the page (plus line-wrap hyphen-joined variant).
        raw_texts = [r.text for r in regs]
        streams.append(_norm_ws(" ".join(raw_texts)))
        streams.append(_join_regions_dehyphen(raw_texts))

        # 2. Left-half and right-half streams (cleanly separates 2-column party/footer zones).
        left_regs = [r for r in regs if ((r.box[0] + r.box[2]) * 0.5) / pw < 0.52]
        right_regs = [r for r in regs if ((r.box[0] + r.box[2]) * 0.5) / pw >= 0.48]
        if left_regs:
            l_texts = [r.text for r in left_regs]
            streams.append(_norm_ws(" ".join(l_texts)))
            streams.append(_join_regions_dehyphen(l_texts))
        if right_regs:
            r_texts = [r.text for r in right_regs]
            streams.append(_norm_ws(" ".join(r_texts)))
            streams.append(_join_regions_dehyphen(r_texts))

        # 3. Column-local vertical clusters using normalized bbox overlap + vertical proximity.
        norm_regs: list[tuple[float, float, float, float, PaddleRegion]] = [
            (r.box[0] / pw, r.box[1] / ph, r.box[2] / pw, r.box[3] / ph, r) for r in regs
        ]
        norm_regs.sort(key=lambda item: (item[1], item[0]))

        # Maintain active vertical columns: each holds list of (x1, y1, x2, y2, region).
        clusters: list[list[tuple[float, float, float, float, PaddleRegion]]] = []
        for item in norm_regs:
            x1, y1, x2, y2, _ = item
            w = max(x2 - x1, 1e-4)
            h = max(y2 - y1, 1e-4)
            best_idx = -1
            best_score = -1.0
            for c_idx, cl in enumerate(clusters):
                lx1, ly1, lx2, ly2, _ = cl[-1]
                lh = max(ly2 - ly1, 1e-4)
                lw = max(lx2 - lx1, 1e-4)
                y_gap = y1 - ly2
                if y_gap < -0.5 * min(h, lh) or y_gap > 3.8 * max(h, lh, 0.012):
                    continue
                overlap_x = min(x2, lx2) - max(x1, lx1)
                overlap_ratio = overlap_x / min(w, lw)
                left_aligned = abs(x1 - lx1) <= 0.035
                if overlap_ratio >= 0.25 or (left_aligned and overlap_x >= -0.01):
                    score = overlap_ratio + (0.25 if left_aligned else 0.0) - 2.0 * max(0.0, y_gap)
                    if score > best_score:
                        best_score = score
                        best_idx = c_idx
            if best_idx >= 0:
                clusters[best_idx].append(item)
            else:
                clusters.append([item])

        for cl in clusters:
            cl_texts = [it[4].text for it in cl]
            cl_txt = _norm_ws(" ".join(cl_texts))
            if cl_txt:
                streams.append(cl_txt)
            cl_dehyph = _join_regions_dehyphen(cl_texts)
            if cl_dehyph:
                streams.append(cl_dehyph)

    # Deduplicate preserving order.
    deduped: list[str] = []
    seen: set[str] = set()
    for s in streams:
        if s and s not in seen:
            seen.add(s)
            deduped.append(s)
    return deduped


_OCR_CONFUSABLE_FOLD = str.maketrans({"1": "l", "i": "l", "0": "o"})


def _token_sim(a: str, b: str) -> float:
    na, nb = _norm_alnum(a), _norm_alnum(b)
    if not na or not nb:
        return 1.0 if a.lower() == b.lower() else 0.0
    if na == nb:
        return 1.0
    # Preserve short leading/trailing OCR confusables (`Al` <-> `AI`, `El` <-> `E1`) so short
    # initial words on party names/addresses are never silently dropped during alignment.
    if len(na) == len(nb) <= 4 and na.translate(_OCR_CONFUSABLE_FOLD) == nb.translate(
        _OCR_CONFUSABLE_FOLD
    ):
        return 0.95
    if na in nb or nb in na:
        return min(len(na), len(nb)) / max(len(na), len(nb))
    return difflib.SequenceMatcher(None, na, nb).ratio()


def _is_valid_latin_application_text(text: str) -> bool:
    """Match BillOfLadingR35DirectTarget Latin-script rule so OCR noise (e.g. `-` -> CJK `一`
    or full-width CJK punctuation `，` `U+FF00..FFEF` / `U+3000..303F`) is NEVER injected."""
    preceding_base_is_latin = False
    for ch in text:
        if not ch.isprintable():
            return False
        cp = ord(ch)
        if 0x3000 <= cp <= 0x303F or 0xFF00 <= cp <= 0xFFEF:
            return False
        cat = unicodedata.category(ch)
        if cat.startswith("L"):
            if "LATIN" not in unicodedata.name(ch, ""):
                return False
            preceding_base_is_latin = True
        elif cat.startswith("M"):
            if not preceding_base_is_latin:
                return False
        else:
            preceding_base_is_latin = False
    return True


def _strip_optional_prefix_or_suffix(target_val: str, cand: str) -> str:
    """Trim attached OCR label prefixes (e.g. ``ADD:``) or trailing separators not in target."""
    out = cand.strip()
    t_low = target_val.lower()
    # If OCR glued `ADD:` or contact labels onto the first token (`ADD:JEBEL` vs `JEBEL`)
    for pref in (
        "add:",
        "addr:",
        "address:",
        "contact person:",
        "contact person -",
        "contact:",
        "attn:",
        "ctc:",
        "pic:",
        "c/o:",
    ):
        if out.lower().startswith(pref) and not t_low.startswith(pref):
            out = out[len(pref) :].strip()
    # Strip trailing unmatched delimiter if OCR glued a trailing `|` or `;` not in target
    while out and out[-1] in "|;" and not target_val.endswith(out[-1]):
        out = out[:-1].rstrip()
    return out


def _find_best_ocr_span(
    target_val: str,
    streams: Sequence[str],
    tokenized_streams: Sequence[list[tuple[str, int, int]]],
) -> tuple[str, str, float, float]:
    """Locate exact or minor-OCR-diff verbatim span for ``target_val`` across OCR streams.

    Returns ``(status, matched_text, alnum_ratio, char_ratio)``.
    """
    t_clean = _norm_ws(target_val)
    if not t_clean:
        return "exact", t_clean, 1.0, 1.0

    # 1. Exact verbatim substring hit (preserving case & punctuation) -> keep untouched.
    for stream in streams:
        if t_clean in stream or t_clean in _norm_fullwidth_punct(stream):
            return "exact", t_clean, 1.0, 1.0

    # 2. Exact case-insensitive substring hit -> align casing to exact OCR surface.
    t_low = t_clean.lower()
    for stream in streams:
        s_norm = _norm_fullwidth_punct(stream)
        idx = s_norm.lower().find(t_low)
        if idx >= 0:
            exact_ci = s_norm[idx : idx + len(t_clean)]
            return "aligned", exact_ci, 1.0, 1.0

    # 3. Token-window span search for minor PP-OCRv6 punctuation/spacing/character diffs.
    t_toks = t_clean.split()
    n_tok = len(t_toks)
    t_alnum = _norm_alnum(t_clean)
    if not t_alnum:
        return "unaligned", t_clean, 0.0, 0.0

    first_tok, last_tok = t_toks[0], t_toks[-1]
    first_sub = re.split(r"[,;/]", first_tok)[0] or first_tok
    last_sub = re.split(r"[,;/]", last_tok)[-1] or last_tok
    first_pair = f"{t_toks[0]}{t_toks[1]}" if n_tok >= 2 else first_tok
    last_pair = f"{t_toks[-2]}{t_toks[-1]}" if n_tok >= 2 else last_tok
    # Allow OCR to glue slash/punct tokens (`ST. / BLDG. 6 / 3RD` -> `ST./BLDG.6/3RD`) into
    # fewer whitespace tokens; alphanumeric `len_ratio` [0.88, 1.12] below guards truncation.
    min_w = max(1, n_tok // 2)
    max_w = n_tok + max(2, n_tok // 5) + (1 if (first_sub != first_tok or last_sub != last_tok) else 0)
    t_has_comm_tax = bool(_COMM_TAX_BLEED_RE.search(t_clean))

    best_cand: str | None = None
    best_alnum_r = 0.0
    best_char_r = 0.0
    best_score = -1.0

    for stream, s_toks in zip(streams, tokenized_streams, strict=True):
        m = len(s_toks)
        if m == 0:
            continue
        for i in range(m):
            tok_i = s_toks[i][0]
            # Fast anchor gate on first token (allowing attached `ADD:` prefix, comma-glued split,
            # or OCR space-merged leading pair like `NO. 397,` -> `NO.397,` / `P.O. BOX` -> `P.O.BOX`).
            tok_i_stripped = _strip_optional_prefix_or_suffix(t_clean, tok_i)
            f_sim = max(
                _token_sim(first_tok, tok_i),
                _token_sim(first_tok, tok_i_stripped),
                _token_sim(first_sub, tok_i),
                _token_sim(first_pair, tok_i),
                _token_sim(first_pair, tok_i_stripped),
            )
            if f_sim < 0.55:
                continue
            hi_end = min(m, i + max_w)
            lo_end = min(m, i + min_w)
            for j in range(lo_end, hi_end + 1):
                tok_last = s_toks[j - 1][0]
                l_sim = max(
                    _token_sim(last_tok, tok_last),
                    _token_sim(last_sub, tok_last),
                    _token_sim(last_pair, tok_last),
                )
                if l_sim < 0.55:
                    continue
                raw_span = stream[s_toks[i][1] : s_toks[j - 1][2]]
                cand = _norm_fullwidth_punct(_strip_optional_prefix_or_suffix(t_clean, raw_span))
                if not cand or not _is_valid_latin_application_text(cand):
                    continue
                if not t_has_comm_tax and _COMM_TAX_BLEED_RE.search(cand):
                    continue
                c_alnum = _norm_alnum(cand)
                if not c_alnum:
                    continue
                len_ratio = len(c_alnum) / max(len(t_alnum), 1)
                if len_ratio < 0.88 or len_ratio > 1.12:
                    continue
                alnum_r = (
                    1.0
                    if c_alnum == t_alnum
                    else difflib.SequenceMatcher(None, t_alnum, c_alnum).ratio()
                )
                if alnum_r < 0.90:
                    continue
                char_r = difflib.SequenceMatcher(None, t_low, cand.lower()).ratio()
                score = 0.65 * alnum_r + 0.35 * char_r + 0.05 * min(f_sim, l_sim)
                if score > best_score:
                    best_score = score
                    best_cand = cand
                    best_alnum_r = alnum_r
                    best_char_r = char_r

    if best_cand is not None:
        min_alnum = 0.90 if len(t_alnum) < 16 else 0.93
        min_char = 0.86 if len(t_clean) < 16 else 0.89
        if best_alnum_r >= min_alnum and best_char_r >= min_char:
            status = "exact" if best_cand == t_clean else "aligned"
            return status, best_cand, best_alnum_r, best_char_r

    return "unaligned", t_clean, best_alnum_r, best_char_r


def _find_best_piecewise_ocr_span(
    target_val: str,
    expected_segments: Sequence[str],
    pages: Sequence[PaddlePage],
    streams: Sequence[str],
    tokenized_streams: Sequence[list[tuple[str, int, int]]],
) -> tuple[str, str, float, float, list[str]]:
    """Align a deliberately disjoint multi-segment verbatim field piece-by-piece in monotonic reading order.

    Invariant checks (zero silent fallbacks, zero Gate-0 weakening):
      1. ``expected_segments`` must have >= 2 non-empty segments whose normalized join equals ``target_val``.
      2. Every individual segment must pass ``_find_best_ocr_span`` (``exact`` or ``aligned``, with strict
         alnum/char similarity thresholds and Latin-script guard).
      3. Matched segments must appear in strictly non-overlapping left-to-right reading order across
         the document's OCR regions (prevents accidental out-of-order matching).
      4. If any single segment fails alignment or violates reading order, returns ``"unaligned"`` so
         Gate-0 rejects the record loudly.
    """
    t_clean = _norm_ws(target_val)
    clean_segs = [_norm_ws(s) for s in expected_segments if _norm_ws(s)]
    if len(clean_segs) < 2 or _norm_ws(" ".join(clean_segs)).lower() != t_clean.lower():
        return "unaligned", t_clean, 0.0, 0.0, []

    doc_stream_low = _norm_ws(
        " ".join(
            _norm_ws(reg.text)
            for pg in pages
            for reg in pg.regions
            if reg.text and reg.text.strip()
        )
    ).lower()
    streams_low = [_norm_ws(s).lower() for s in streams]

    aligned_segs: list[str] = []
    alnum_ratios: list[float] = []
    char_ratios: list[float] = []
    any_changed = False

    for seg in clean_segs:
        st, matched, ar, cr = _find_best_ocr_span(seg, streams, tokenized_streams)
        if st == "unaligned" or not _is_valid_latin_application_text(matched):
            return "unaligned", t_clean, ar, cr, []
        if st == "aligned":
            any_changed = True
        aligned_segs.append(matched)
        alnum_ratios.append(ar)
        char_ratios.append(cr)

    # Strict monotonic reading-order check:
    # First check if all matched segments appear monotonically inside any single spatial column stream
    # (handles narrow multi-column tables where wrapped lines stay contiguous within their column!).
    segs_low = [_norm_ws(s).lower() for s in aligned_segs]
    monotonic_ok = False
    for s_low in streams_low:
        cur_pos = 0
        all_in_stream = True
        for m_low in segs_low:
            idx = s_low.find(m_low, cur_pos)
            if idx < 0:
                all_in_stream = False
                break
            cur_pos = idx + len(m_low)
        if all_in_stream:
            monotonic_ok = True
            break

    # Cross-page / cross-column fallback: enforce strict monotonic order in document reading stream.
    if not monotonic_ok:
        cursor_char = 0
        monotonic_ok = True
        for m_low in segs_low:
            found_at = doc_stream_low.find(m_low, cursor_char)
            if found_at >= 0:
                cursor_char = found_at + len(m_low)
                continue
            m_toks = m_low.split()
            pos_t = cursor_char
            first_t_pos = -1
            ok_toks = bool(m_toks)
            for tk in m_toks:
                nxt = doc_stream_low.find(tk, pos_t)
                if nxt < 0 or (first_t_pos >= 0 and nxt - first_t_pos > 550):
                    ok_toks = False
                    break
                if first_t_pos < 0:
                    first_t_pos = nxt
                pos_t = nxt + len(tk)
            if not ok_toks:
                monotonic_ok = False
                break
            cursor_char = pos_t

    if not monotonic_ok:
        return "unaligned", t_clean, 0.0, 0.0, []

    joined = _norm_ws(" ".join(aligned_segs))
    if not _is_valid_latin_application_text(joined):
        return "unaligned", t_clean, 0.0, 0.0, []
    status = "aligned" if (any_changed or joined != t_clean) else "exact"
    return status, joined, min(alnum_ratios), min(char_ratios), aligned_segs


def align_r35_target_to_ocr(
    target: Mapping[str, Any],
    pages: Sequence[PaddlePage],
    *,
    disjoint_segments: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, Any], PostOcrAlignmentReport]:
    """Align free-text verbatim leaves of an R35 target to exact PP-OCRv6 text.

    Pure functional: returns a new target dict and an audit report without mutating ``target``.
    Structured atomic fields (IDs, codes, dates, numbers, enums) are never mutated.
    When ``disjoint_segments`` provides explicit renderer-known segments for deliberately interrupted
    fields (e.g. HS-interleaved multi-item descriptions or VAT/TEL-interrupted addresses), aligns
    piecewise in strict monotonic reading order without relaxing contiguous Gate-0 checks.
    """
    aligned = copy.deepcopy(dict(target))
    report = PostOcrAlignmentReport()
    streams = _build_spatial_streams(pages)
    tokenized_streams = [
        [(m.group(0), m.start(), m.end()) for m in _TOKEN_SPAN_RE.finditer(s)] for s in streams
    ]
    seg_map = disjoint_segments or {}

    def _align_slot(container: dict[str, Any], key: str, path: str) -> None:
        val = container.get(key)
        if not isinstance(val, str) or not val.strip():
            return
        if path in seg_map:
            status, new_val, ar, cr, aligned_segs = _find_best_piecewise_ocr_span(
                val, seg_map[path], pages, streams, tokenized_streams
            )
            if status != "unaligned" and aligned_segs:
                report.aligned_disjoint_segments[path] = aligned_segs
        else:
            status, new_val, ar, cr = _find_best_ocr_span(val, streams, tokenized_streams)
        if status == "exact":
            report.exact_count += 1
        elif status == "aligned":
            container[key] = new_val
            report.aligned_count += 1
        else:
            report.unaligned_paths.append(path)
        report.events.append(
            FieldAlignmentEvent(
                path=path,
                status=status,
                before=val,
                after=new_val if status != "unaligned" else val,
                alnum_ratio=round(ar, 4),
                char_ratio=round(cr, 4),
            )
        )

    parties = aligned.get("parties")
    if isinstance(parties, dict):
        for role in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
            p_obj = parties.get(role)
            if isinstance(p_obj, dict):
                _align_slot(p_obj, "name", f"parties.{role}.name")
                _align_slot(p_obj, "addressLine", f"parties.{role}.addressLine")
                cd = p_obj.get("contactDetails")
                if isinstance(cd, dict):
                    _align_slot(cd, "contactName", f"parties.{role}.contactDetails.contactName")
        for np_idx, np_obj in enumerate(parties.get("notifyParties") or []):
            if isinstance(np_obj, dict):
                _align_slot(np_obj, "name", f"parties.notifyParties[{np_idx}].name")
                _align_slot(np_obj, "addressLine", f"parties.notifyParties[{np_idx}].addressLine")
                cd = np_obj.get("contactDetails")
                if isinstance(cd, dict):
                    _align_slot(
                        cd,
                        "contactName",
                        f"parties.notifyParties[{np_idx}].contactDetails.contactName",
                    )

    transport = aligned.get("transport")
    if isinstance(transport, dict):
        _align_slot(transport, "carrierName", "transport.carrierName")

    for g_idx, g_obj in enumerate(aligned.get("goodsItemDetails") or []):
        if not isinstance(g_obj, dict):
            continue
        _align_slot(g_obj, "description", f"goodsItemDetails[{g_idx}].description")
        for list_key in ("marksAndNumbers", "handlingInstructions"):
            items = g_obj.get(list_key)
            if not isinstance(items, list):
                continue
            new_items: list[str] = []
            for m_idx, item in enumerate(items):
                if not isinstance(item, str) or not item.strip():
                    continue
                path = f"goodsItemDetails[{g_idx}].{list_key}[{m_idx}]"
                if list_key == "marksAndNumbers" and item.strip().upper() == "N/M":
                    # This short mark cannot safely use fuzzy token alignment. A
                    # special value still needs a real observation and a receipt.
                    found = any(re.search(r"(?<!\w)N/M(?!\w)", s) for s in streams)
                    status = "exact" if found else "unaligned"
                    new_val = item
                    ar = cr = float(found)
                else:
                    status, new_val, ar, cr = _find_best_ocr_span(item, streams, tokenized_streams)
                if status == "exact":
                    report.exact_count += 1
                    new_items.append(item)
                elif status == "aligned":
                    report.aligned_count += 1
                    new_items.append(new_val)
                else:
                    report.unaligned_paths.append(path)
                    new_items.append(item)
                report.events.append(
                    FieldAlignmentEvent(
                        path=path,
                        status=status,
                        before=item,
                        after=new_val if status != "unaligned" else item,
                        alnum_ratio=round(ar, 4),
                        char_ratio=round(cr, 4),
                    )
                )
            g_obj[list_key] = new_items

    return aligned, report


def audit_r35_verbatim_and_contradictions(
    target: Mapping[str, Any],
    pages: Sequence[PaddlePage],
) -> list[str]:
    """Return a list of hard Gate-0 failure reasons for verbatim fidelity or label contradictions.

    Returns an empty list ``[]`` iff the post-OCR record is 100% verbatim-clean and contradiction-free.
    """
    failures: list[str] = []
    streams = [_norm_fullwidth_punct(s) for s in _build_spatial_streams(pages)]
    ocr_joined_low = _norm_fullwidth_punct(
        _norm_ws(" ".join(r.text for p in pages for r in p.regions if r.text))
    ).lower()

    def _check_verbatim(path: str, val: Any) -> None:
        if not isinstance(val, str) or not val.strip():
            return
        v_clean = _norm_ws(val)
        if not _is_valid_latin_application_text(v_clean):
            failures.append(f"non_latin_artifact:{path}")
            return
        if "\u2014" in v_clean or "\u2022" in v_clean:
            failures.append(f"synthetic_punct_artifact:{path}")
            return
        v_low = v_clean.lower()
        if any(v_low in s.lower() for s in streams):
            return
        # Fallback: every whitespace-delimited token (with exact punctuation) must appear in OCR.
        missing_toks = [tk for tk in v_low.split() if tk not in ocr_joined_low]
        if missing_toks:
            failures.append(f"verbatim_mismatch:{path}")

    parties = target.get("parties") or {}
    if isinstance(parties, Mapping):
        for role in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
            p_obj = parties.get(role)
            if isinstance(p_obj, Mapping):
                _check_verbatim(f"parties.{role}.name", p_obj.get("name"))
                _check_verbatim(f"parties.{role}.addressLine", p_obj.get("addressLine"))
                cd = p_obj.get("contactDetails")
                if isinstance(cd, Mapping):
                    _check_verbatim(
                        f"parties.{role}.contactDetails.contactName", cd.get("contactName")
                    )
        for np_idx, np_obj in enumerate(parties.get("notifyParties") or []):
            if isinstance(np_obj, Mapping):
                _check_verbatim(f"parties.notifyParties[{np_idx}].name", np_obj.get("name"))
                _check_verbatim(
                    f"parties.notifyParties[{np_idx}].addressLine", np_obj.get("addressLine")
                )
                cd = np_obj.get("contactDetails")
                if isinstance(cd, Mapping):
                    _check_verbatim(
                        f"parties.notifyParties[{np_idx}].contactDetails.contactName",
                        cd.get("contactName"),
                    )

    transport = target.get("transport") or {}
    carrier_name = transport.get("carrierName") if isinstance(transport, Mapping) else None
    if carrier_name:
        _check_verbatim("transport.carrierName", carrier_name)
    else:
        # Strict contradiction guard: when carrierName is null, Page 0 MUST NOT print an explicit carrier!
        p0_lines = [r.text for r in (pages[0].regions if pages else ()) if r.text]
        for ln in p0_lines:
            if any(pat.search(ln) for pat in _CARRIER_CONTRADICTION_PATTERNS):
                failures.append("carrier_null_contradiction:transport.carrierName")
                break
    if isinstance(transport, Mapping):
        if transport.get("vesselName"):
            _check_verbatim("transport.vesselName", transport.get("vesselName"))
        if transport.get("voyageNumber"):
            _check_verbatim("transport.voyageNumber", transport.get("voyageNumber"))

    # Close Gate-0 blind spots (Pass 2/3): verify placeOfIssue, freight.paymentPlace, route ports,
    # goods.origin, emailAddresses, websiteUrls, and hard semantic invariants!
    poi = target.get("placeOfIssue")
    if isinstance(poi, Mapping) and poi.get("name"):
        _check_verbatim("placeOfIssue.name", poi.get("name"))
    frt = target.get("freight")
    if isinstance(frt, Mapping):
        pp = frt.get("paymentPlace")
        if isinstance(pp, Mapping) and pp.get("name"):
            _check_verbatim("freight.paymentPlace.name", pp.get("name"))
    rt = target.get("route")
    if isinstance(rt, Mapping):
        for rk in ("portOfLoading", "portOfDischarge", "placeOfReceipt", "placeOfDelivery", "finalDestination"):
            loc = rt.get(rk)
            if isinstance(loc, Mapping) and loc.get("name"):
                _check_verbatim(f"route.{rk}.name", loc.get("name"))

    if isinstance(parties, Mapping):
        all_p_entries: list[tuple[str, Mapping[str, Any]]] = []
        for role in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
            if isinstance(parties.get(role), Mapping):
                all_p_entries.append((f"parties.{role}", parties[role]))
        for np_idx, np_obj in enumerate(parties.get("notifyParties") or []):
            if isinstance(np_obj, Mapping):
                all_p_entries.append((f"parties.notifyParties[{np_idx}]", np_obj))
        for p_path, p_obj in all_p_entries:
            cd = p_obj.get("contactDetails")
            if isinstance(cd, Mapping):
                for e_idx, em in enumerate(cd.get("emailAddresses") or []):
                    if isinstance(em, str) and em.strip():
                        if em.strip().lower() not in ocr_joined_low:
                            failures.append(f"verbatim_mismatch:{p_path}.contactDetails.emailAddresses[{e_idx}]")
                for w_idx, wu in enumerate(cd.get("websiteUrls") or []):
                    if isinstance(wu, str) and wu.strip():
                        if wu.strip().lower() not in ocr_joined_low:
                            failures.append(f"verbatim_mismatch:{p_path}.contactDetails.websiteUrls[{w_idx}]")
            # Hard semantic check: UNIFIED_SOCIAL_CREDIT_CODE must only appear on CHINA parties
            cty_up = str(p_obj.get("country") or "").upper()
            addr_up = str(p_obj.get("addressLine") or "").upper()
            for pid in p_obj.get("partyIdentifiers") or []:
                if (
                    isinstance(pid, Mapping)
                    and pid.get("identifierType") == "UNIFIED_SOCIAL_CREDIT_CODE"
                    and cty_up
                    and cty_up != "CHINA"
                    and "CHINA" not in addr_up
                ):
                    failures.append(f"semantic_non_cn_uscc:{p_path}")

    # Hard semantic check: INSULATED containers must NEVER carry temperatureSetpoint
    has_reefer_ctr = False
    for c_idx, ctr in enumerate(target.get("containerInformation") or []):
        if not isinstance(ctr, Mapping):
            continue
        if ctr.get("typeCategory") == "REFRIGERATED":
            has_reefer_ctr = True
        if ctr.get("typeCategory") == "INSULATED" and ctr.get("temperatureSetpoint") is not None:
            failures.append(f"semantic_insulated_temp:containerInformation[{c_idx}]")

    for g_idx, g_obj in enumerate(target.get("goodsItemDetails") or []):
        if not isinstance(g_obj, Mapping):
            continue
        desc_v = g_obj.get("description")
        _check_verbatim(f"goodsItemDetails[{g_idx}].description", desc_v)
        # Hard semantic check: frozen/chilled perishable cargo never inside non-reefer dry containers
        if (
            isinstance(desc_v, str)
            and (target.get("containerInformation") or [])
            and (not has_reefer_ctr)
            and re.search(r"\b(?:FROZEN|DEEP[\s-]?FROZEN|CHILLED\s+(?:BEEF|MEAT|FISH|PORK|POULTRY|SEAFOOD))\b", desc_v, re.I)
        ):
            failures.append(f"semantic_frozen_in_dry:goodsItemDetails[{g_idx}].description")
        g_orig = g_obj.get("origin")
        if isinstance(g_orig, Mapping):
            if g_orig.get("name"):
                _check_verbatim(f"goodsItemDetails[{g_idx}].origin.name", g_orig.get("name"))
            if g_orig.get("identifier"):
                _check_verbatim(f"goodsItemDetails[{g_idx}].origin.identifier", g_orig.get("identifier"))
        for m_idx, mk in enumerate(g_obj.get("marksAndNumbers") or []):
            if isinstance(mk, str) and mk.strip().upper() != "N/M":
                _check_verbatim(f"goodsItemDetails[{g_idx}].marksAndNumbers[{m_idx}]", mk)
        for h_idx, hi in enumerate(g_obj.get("handlingInstructions") or []):
            _check_verbatim(f"goodsItemDetails[{g_idx}].handlingInstructions[{h_idx}]", hi)

    return failures
