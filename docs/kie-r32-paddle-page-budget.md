# R32: preparing the 6,144-token Paddle input view

The full native OCR and centroid text remain evidence. Training can select a
second field, `positionedText6144`, produced **once during dataset preparation**.
No trainer hook, per-epoch transformation, five-page filter, or R31 config change
is involved. Targets are not rewritten by this tool.

### Using the R32 release

Use the `fields` and `splits` objects from
[the R32 dataset view](../data/curated/mpci-bl-r32-paddle-centroids-v1/dataset-view.json),
including the per-record hash field. The model reads `positionedText6144`; full
`positionedText`, native page regions and boxes remain available for audit.
Use task `bill_of_lading_extraction_r32_reduced_direct` and the `taskConstraints`
path **and digest** from the [release manifest](../data/curated/mpci-bl-r32-paddle-centroids-v1/manifest.json).
The [versioned schema](../data/curated/mpci-bl-r32-paddle-centroids-v1/schema.json)
requires each decoder `hsCodes[]` element to match `^[0-9]{6,18}$`. Keep leading
zeros and first-occurrence order. The normalizer works on separately owned
code entries, not lists embedded in free text. Neither the OCR nor a literal
description is normalized. The R31 adapter and its schema keep their old contract.

## Exact formatting and clipping

1. Use the [native centroid serializer](../src/document_ocr/spatial_inputs/paddle.py)
   on the full-precision page frames, in native order. The result must reproduce
   the stored full `positionedText` exactly. Each nonempty page is
   `--- PAGE N ---\n` followed by LF-separated `<exact OCR text> || <x>,<y>`
   rows. An empty page is its header **including the final LF**.
2. Tokenize **that complete string**, with the training config's fast tokenizer
   and its single standalone BOS. The header, punctuation, spaces, line breaks,
   AND centroid suffixes all count. Do not count raw OCR, sum estimates of
   token lengths of fields, decode a truncated token array, or add a textual BOS.
3. If over budget, retain the longest contiguous prefix of whole native regions
   that fits. A row that lands exactly at the limit stays. With no fitting rows,
   retain the header. A header that cannot fit is an error. The pinned tokenizer
   isolates literal LF before BPE, so we can locate a native boundary directly
   and check the actual encodings of the chosen prefix **and the next row**.
4. Preserve **every** page, including later cargo pages. Join with exactly two
   LF characters; tokenize the complete document normally, with **one** document
   BOS. It must fit `max_source_length` after clipping (19,200 for the current
   setup). An overflow stops preparation; it is neither truncated nor filtered.

## Prepare a release

Start with a training config that points to **pinned full-input** JSONL shards,
uses the input-only prompt, and selects `positionedText`. Use the same tokenizer
for preparation and training. From the repository root, this runnable example
uses the frozen R31 config as the input; substitute the new full-input config
when the R32 corpus is ready:

```bash
BASE=configs/training/deployment/r31_runpod_offline.yaml
uv run --no-sync python -m document_ocr.spatial_inputs.prepare_page_view plan \
  --config "$BASE" --output artifacts/page-views/r32-review.json
```

The report pins the source shards, tokenizer, budgets and targets. For each
cut it gives the document ID, **one-based** page, **zero-based** first removed
region, count, and removed positioned-text hash. Use these indices to inspect
the tails **and their retained context** in the original shard. For example,
from a report entry, given `SHARD`, `ID`, `PAGE` and `FIRST`:

```bash
jq -c --arg id "$ID" --argjson p "$PAGE" --argjson k "$FIRST" '
  select(.documentId==$id) |
  {target, removed: [.pages[$p-1].regions[$k:][] | .text], positionedText}
' "$SHARD"
```

Verify that every retained label still has sufficient evidence, not merely a
matching substring. For cargo lists, DG details and allocations, check identities,
relations and counts. If a necessary witness is cut, **do not approve this
plan**; adjudicate the affected record or change the input policy, repin and
replan. Review-set membership is not inherited from an earlier dataset.

After review, supply the approved plan's SHA-256 (printed by `plan`, or use
`sha256sum` on that file). The build independently replays the plan and refuses
to publish if the digest differs or the destination already exists.

```bash
uv run --no-sync python -m document_ocr.spatial_inputs.prepare_page_view build \
  --config "$BASE" --approved-plan-sha256 "$APPROVED_PLAN_SHA256" \
  --output data/curated/mpci-bl-r32-page6144
```

Set `APPROVED_PLAN_SHA256` to the digest you reviewed first. Copy **both** `fields`
and `splits` from the resulting `dataset-view.json` into the new training
config's `dataset` section. These select `positionedText6144` and
`positionedText6144Sha256` and pin each **new** shard. A copy of the exact
`review-plan.json` accompanies those shards. All original record fields are
retained; targets and geometry are unchanged. There is no change to inference
software in this repository change.

## Serving parity vector

With the pinned T5Gemma2 tokenizer, create three pages: 900 repeats of
`CONDITIONS OF CARRIAGE || 62,75`, an empty page, and one row
`Container ABCU1234567: 17 packages || 62,75`. Use the exact headers and
separators above. Before clipping, standalone page lengths are **12,606 / 7 /
29**. At 6,144, **438** rows fit on page 1 (6,138 tokens); the other two pages
are untouched. The complete document goes from **12,641 to 6,173 tokens**.
The bounded UTF-8 text's SHA-256 is
`e26d7e27dcefc1ee6bbfbdf557c410ebba952800316016e129e4b6c40096ff2c`.
This is a portable comparison for the separate serving system, not a claim
that that system has already passed it.
