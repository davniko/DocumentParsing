"""Whole-region tail clipping of already serialized native Paddle centroid pages."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain, islice
from typing import Any

from tokenizers import Tokenizer

from document_ocr.hashing import sha256_bytes
from document_ocr.spatial_inputs.paddle import (
    PaddlePage,
    serialize_pages,
)
from document_ocr.spatial_inputs.paddle import (
    validate as validate_paddle_pages,
)

DEFAULT_SPATIAL_PAGE_TOKEN_LIMIT: int = 6140


@dataclass(frozen=True)
class PageCut:
    page: int  # Printed (one-based) page number.
    tokens: int
    kept_tokens: int
    first_removed_region: int  # Zero-based native region index.
    removed_regions: int
    removed_positioned_text_sha256: str


@dataclass(frozen=True)
class SpatialPageCut:
    """Audit record for whole-region tail clipping of one native Paddle page."""

    page: int  # Printed (one-based) page number.
    tokens: int
    kept_tokens: int
    first_removed_region: int  # Zero-based native region index.
    removed_regions: int
    removed_raw_text_sha256: str


@dataclass(frozen=True)
class BoundedPaddlePages:
    """Native Paddle pages clipped per page to a token cap while preserving exact 2D boxes."""

    pages: tuple[PaddlePage, ...]
    cuts: tuple[SpatialPageCut, ...]


@dataclass(frozen=True)
class BoundedInput:
    text: str
    original_tokens: int
    tokens: int
    cuts: tuple[PageCut, ...]


def _resolve_fast_backend(tokenizer: Any) -> Tokenizer | None:
    """Extract an unpadded, untruncated Rust `Tokenizer` when available."""
    if isinstance(tokenizer, Tokenizer):
        if tokenizer.truncation is not None or tokenizer.padding is not None:
            raise ValueError("page budgeting requires untruncated, unpadded encodings")
        return tokenizer
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if isinstance(backend, Tokenizer) and backend.truncation is None and backend.padding is None:
        return backend
    return None


def _batch_token_lengths(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    add_special_tokens: bool,
) -> list[int]:
    """Measure exact untruncated token lengths for either Rust or HuggingFace tokenizers."""
    if not texts:
        return []
    backend = _resolve_fast_backend(tokenizer)
    if backend is not None:
        return [
            len(enc)
            for enc in backend.encode_batch_fast(
                list(texts), add_special_tokens=add_special_tokens
            )
        ]
    encoded = tokenizer(
        list(texts),
        add_special_tokens=add_special_tokens,
        padding=False,
        truncation=False,
    )
    return [len(ids) for ids in encoded["input_ids"]]


def _single_token_length(
    tokenizer: Any,
    text: str,
    *,
    add_special_tokens: bool,
) -> int:
    backend = _resolve_fast_backend(tokenizer)
    if backend is not None:
        return len(backend.encode(text, add_special_tokens=add_special_tokens).ids)
    encoded = tokenizer(
        text,
        add_special_tokens=add_special_tokens,
        padding=False,
        truncation=False,
    )
    return len(encoded["input_ids"])


def clip_paddle_pages_to_token_budget(
    pages: tuple[PaddlePage, ...],
    *,
    tokenizer: Any,
    max_page_tokens: int = DEFAULT_SPATIAL_PAGE_TOKEN_LIMIT,
    add_special_tokens: bool = True,
) -> BoundedPaddlePages:
    """Clip each native Paddle page to <= `max_page_tokens` keeping whole lines and exact boxes.

    Matches live serving and R34/R35 spatial-2D tokenization: any page whose serialized raw
    text (`--- PAGE k ---\\n` + native lines) exceeds `max_page_tokens` drops trailing whole
    `PaddleRegion` rows while preserving exact contiguous indices, text, and `(x1, y1, x2, y2)`
    coordinates of every retained region.
    """
    if isinstance(max_page_tokens, bool) or type(max_page_tokens) is not int or max_page_tokens < 1:
        raise ValueError(f"max_page_tokens must be a positive int, got {max_page_tokens!r}")
    validate_paddle_pages(pages)

    serialized = serialize_pages(pages, geometry="none")
    page_lengths = _batch_token_lengths(
        tokenizer, serialized, add_special_tokens=add_special_tokens
    )
    if all(length <= max_page_tokens for length in page_lengths):
        return BoundedPaddlePages(pages=pages, cuts=())

    clipped_pages: list[PaddlePage] = []
    cuts: list[SpatialPageCut] = []
    for page, page_tok_len in zip(pages, page_lengths, strict=True):
        if page_tok_len <= max_page_tokens:
            clipped_pages.append(page)
            continue

        header = f"--- PAGE {page.index + 1} ---\n"
        regions = page.regions
        header_len = _single_token_length(
            tokenizer, header, add_special_tokens=add_special_tokens
        )
        if header_len > max_page_tokens:
            raise ValueError(
                f"page {page.index + 1} header ({header_len} tokens) exceeds "
                f"max_page_tokens={max_page_tokens}"
            )

        def _prefix_len(
            count: int,
            _hdr: str = header,
            _hdr_len: int = header_len,
            _regs: tuple[Any, ...] = regions,
        ) -> int:
            if count == 0:
                return _hdr_len
            text = _hdr + "\n".join(region.text for region in _regs[:count])
            return _single_token_length(
                tokenizer, text, add_special_tokens=add_special_tokens
            )

        lo, hi = 0, len(regions)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _prefix_len(mid) <= max_page_tokens:
                lo = mid
            else:
                hi = mid - 1

        # Guard against any non-monotonic BPE merge at empty-line boundaries.
        while lo < len(regions) and _prefix_len(lo + 1) <= max_page_tokens:
            lo += 1

        if lo >= len(regions):
            raise ValueError(
                f"page {page.index + 1} overflow ({page_tok_len} > {max_page_tokens}) "
                "without any removable Paddle region"
            )
        kept_tokens = _prefix_len(lo)
        if kept_tokens > max_page_tokens:
            raise ValueError(
                f"page {page.index + 1} clipped prefix ({kept_tokens}) exceeds "
                f"max_page_tokens={max_page_tokens}"
            )
        next_tokens = _prefix_len(lo + 1)
        if next_tokens <= max_page_tokens:
            raise ValueError(
                f"page {page.index + 1} clip boundary is not maximal "
                f"(keep={lo}, next={next_tokens} <= {max_page_tokens})"
            )

        kept_regions = regions[:lo]
        removed_text = "\n".join(region.text for region in regions[lo:]).encode("utf-8")
        clipped_pages.append(
            PaddlePage(
                index=page.index,
                width=page.width,
                height=page.height,
                regions=kept_regions,
            )
        )
        cuts.append(
            SpatialPageCut(
                page=page.index + 1,
                tokens=page_tok_len,
                kept_tokens=kept_tokens,
                first_removed_region=lo,
                removed_regions=len(regions) - lo,
                removed_raw_text_sha256=sha256_bytes(removed_text),
            )
        )

    result_pages = tuple(clipped_pages)
    validate_paddle_pages(result_pages)
    return BoundedPaddlePages(pages=result_pages, cuts=tuple(cuts))


class PageBudget:
    """Use the trainer's unpadded fast tokenizer; do not tokenize OCR and geometry separately."""

    def __init__(self, tokenizer: Tokenizer, limit: int = 6144):
        if type(limit) is not int or limit < 1:
            raise ValueError("page budget must be a positive integer")
        if tokenizer.truncation is not None or tokenizer.padding is not None:
            raise ValueError("page budgeting requires untruncated, unpadded encodings")
        bos = tokenizer.token_to_id("<bos>")
        if bos is None or tokenizer.encode("").ids != [bos]:
            raise ValueError("expected one standalone BOS, no terminal EOS")
        lf = tokenizer.token_to_id("\n")
        added = tokenizer.get_added_tokens_decoder()
        # The exact LF delimiter is isolated by this tokenizer *before* BPE.
        # No text-dependent token may consume it. A positioned row always ends
        # in a coordinate digit; there are no adjacent LFs within a nonempty page.
        if (
            lf not in added
            or added[lf].single_word
            or added[lf].normalized
            or any(
                a.lstrip or a.rstrip or ("\n" in a.content and a.content.strip("\n"))
                for a in added.values()
            )
        ):
            raise ValueError("tokenizer does not isolate literal Paddle line boundaries")
        self.tokenizer = tokenizer
        self.limit = limit
        self._lf = lf

    def _cut(self, page: str, number: int, size: int) -> tuple[str, PageCut]:
        header, body = page.split("\n", 1)
        rows = body.split("\n") if body else []
        ids = self.tokenizer.encode(page).ids
        if ids.count(self._lf) != max(1, len(rows)):
            raise ValueError("serialized Paddle page does not have isolated region boundaries")
        # A delimiter AT token index limit is already outside the retained
        # prefix: the row before it still fits exactly. The first LF is the header's.
        keep = max(0, ids[: self.limit + 1].count(self._lf) - 1)
        bounded = header + "\n" + "\n".join(rows[:keep])
        n = len(self.tokenizer.encode(bounded))
        if n > self.limit:
            raise ValueError(f"page {number} header including BOS does not fit page budget")
        if keep >= len(rows):
            raise ValueError("overflow reported without any removable Paddle region")
        next_page = bounded + ("\n" if keep else "") + rows[keep]
        if len(self.tokenizer.encode(next_page)) <= self.limit:
            raise ValueError("tokenizer and native cut boundary disagree")
        removed = "\n".join(rows[keep:]).encode()
        return bounded, PageCut(number, size, n, keep, len(rows) - keep, sha256_bytes(removed))

    def apply(self, documents: Sequence[Sequence[str]]) -> list[BoundedInput]:
        """Input: batches of page strings from paddle.serialize_pages (centroids)."""
        if any(not pages for pages in documents):
            raise ValueError("a document requires at least one page frame")
        lengths = self._lengths(list(chain.from_iterable(documents)))
        sizes = iter(lengths)
        assembled = []
        # Multi-page lengths are NOT sums: BOS and joined LF tokenization differ.
        to_measure = []
        for pages in documents:
            page_sizes = list(islice(sizes, len(pages)))
            kept, cuts = list(pages), []
            for i, (page, size) in enumerate(zip(pages, page_sizes, strict=True)):
                if size > self.limit:
                    kept[i], cut = self._cut(page, i + 1, size)
                    cuts.append(cut)
            full = "\n\n".join(pages)
            text = "\n\n".join(kept) if cuts else full
            if len(pages) > 1:
                to_measure.append(full)
                if cuts:
                    to_measure.append(text)
            assembled.append((text, page_sizes, tuple(cuts)))
        measured = iter(self._lengths(to_measure))
        result = []
        for text, page_sizes, cuts in assembled:
            original = page_sizes[0] if len(page_sizes) == 1 else next(measured)
            bounded = original
            if cuts:
                bounded = cuts[0].kept_tokens if len(page_sizes) == 1 else next(measured)
            result.append(BoundedInput(text, original, bounded, cuts))
        return result

    def _lengths(self, texts: list[str]) -> list[int]:
        # This API skips character-offset bookkeeping; no numeric padding or truncation.
        return [len(e) for e in self.tokenizer.encode_batch_fast(texts, add_special_tokens=True)]
