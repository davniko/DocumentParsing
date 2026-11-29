"""Whole-region tail clipping of already serialized native Paddle centroid pages."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain, islice

from tokenizers import Tokenizer

from document_ocr.hashing import sha256_bytes


@dataclass(frozen=True)
class PageCut:
    page: int  # Printed (one-based) page number.
    tokens: int
    kept_tokens: int
    first_removed_region: int  # Zero-based native region index.
    removed_regions: int
    removed_positioned_text_sha256: str


@dataclass(frozen=True)
class BoundedInput:
    text: str
    original_tokens: int
    tokens: int
    cuts: tuple[PageCut, ...]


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
