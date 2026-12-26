# Refreshing real labels and checking donor templates with DeepSeek

[Main findings](../r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md) · [Evidence and replay](replay.md) · [Revised membership and repeated checks](bank.md)

The detailed counts below refer to the first feasibility draw. The revised register replaces 15 donors, including five direct examples.

## What the archive can already do

We can locate **all 1,337 recorded replacement fragments** on the 53 proposed direct real examples in the historical training file, using an intermediate anonymization record. This reduces the amount of fresh interpretation needed. We still need to decide what those fragments mean under the current policy and find evidence that never required a privacy edit. The historical records cannot certify either task by themselves.

This is an offline audit on a proposed nested panel. The 53 are included in the 200. No private page went to a provider, no key or balance was read, no paid calls were made and no rows were relabeled or released. Results describe the exact dry draw in this audit. Regenerate after any substitution.

| Stage | 200 donor sources | 53 direct real examples |
|---|---:|---:|
| Occurrences in document order, including repeated artwork | 394 | 103 |
| Primary observations | 391 | 102 |
| Of those, faces / riders / legal pages | 200 / 143 / 48 | 53 / 39 / 10 |
| Primary observations with a prior answered structural read | 391 | 102 |
| Primary later pages with a prior answered pair read | 191 | 49 |
| Primary pages with answered cell / attribute review | 328 / 248 | 82 / 60 |
| Faces / riders / legal pages with any V2 role + kind + four coordinates | 170 / 75 / 14 | 44 / 16 / 3 |
| Faces with positioned shipper, consignee and cargo canvas together | 38 | 7 |
| Historical edit records / original line spans | 5,261 / 5,347 | 1,395 / 1,426 |
| Historical bill number proposals / opportunities | 178 / 200 | 47 / 53 |
| Equipment proposals / opportunities | 441 / 441 | 109 / 109 |
| Seal proposals / opportunities | 458 / 467 | 110 / 112 |

Read the counts as **discovery aids**. A prior receipt means the provider returned an answer, regardless of disagreement with another source. A field in V2 counts only where all six named masks are set. A missing mask leaves the question open. A cargo canvas, for example, tells us where to look for an allocation. It cannot attach the correct seal, weight or marks to each container. All selected history edits have training and loss flags off. All selected V2 field rows explicitly withhold transfer, text reuse, inventory and clerk approval. Preserve those flags and build new evidence in a separate lineage.

All primary pages were annotation eligible with no holds in their original lanes. **154/200** bills, including **39/53**, also carry at least one `prior_reader_block` or `benchmark24_block`. The earlier field review explicitly excluded such cases in `scripts/r38_v2/field_review.py` lines 82–92. Respect the scope of each exclusion. Resolve reuse for this new training-only task against source and split permissions before dispatch. Prior exposure precludes calling those checks an independent benchmark. Never send validation, extension, excluded relatives or other protected material in a training-label batch. Never silently replace a blocked source with an easier one.

## The correct bridge between raw and anonymized documents

The historical real rows already carry `bboxText` and page geometry. None of the 200 carries `sourcePdfId` or `rasterPaths`. Supplying the original image simply because its dimensions match would combine two versions of the bill. A reader could then associate a printed original identifier with an anonymized owner or recover a value the extractor cannot see.

Comparing native R38 OCR with the historical real rows, all 102 primary pages of the 53 shared dimensions, 89 had the same region count, and **zero** had the same ordered text sequence. Across 391 primaries the corresponding counts were 391, 347 and 4. Blank records are included in these counts and continue to occupy their native indices.

Of 7,187 nonblank original regions on the 53 outside recorded edits, only 4,186 could be joined at the same index with identical text and a unique matching box. At that index 625 had changed text, 2,995 had changed boxes and two indices no longer existed. These failure sets overlap. Among the 1,303 nonblank original regions touched by edits, zero matched by unique original box plus original text. This measures the risk of copying indices. A changed index can result from reordering alone.

The intermediate anonymization files change the result dramatically. Use `history/sources.jsonl` to obtain the pinned native and proof bytes. Verify both SHA-256 values, identity and the recomputed native fingerprint against the proof's source fingerprint. Replay native spans and physical grouping with `paddle_bindings.compile_blocks` and `paddle_validation.check_conservation`. For each physical fragment in the proof, count exact matches of its **box and full text on the same occurrence** in the frozen training record. Require one source and one destination. Preserve the final training order. Keep the native index, proof block and final index as three separate fields.

| Check from intermediate proof to frozen real training row | 200 sources | 53 direct |
|---|---:|---:|
| Documents with identical page arrays | 85 | 20 |
| Documents preserving every page's multiset of box/text tuples | 196 | 52 |
| Exact ordered occurrences / reorders alone / text changes | 233 / 157 / 4 | 58 / 44 / 1 |
| Replacement blocks with all fragments matched | 4,915 / 4,917 | 1,289 / 1,289 |
| Unique exact matches of physical replacement fragments | 5,046 / 5,048 | 1,337 / 1,337 |
| Other intermediate regions with unique tuple matches, including blanks | 30,201 / 30,216 | 7,506 / 7,507 |
| Historical source status staged / privacy proposal | 192 / 8 | 51 / 2 |

The two missing replacement fragments belong to one donor outside the 53. **One exception to naive conservation replay was recoverable.** With no physical groups, 199/200 intermediate proofs passed. One expected block covered one region while the stored geometry covered five. Applying that source's R32 catalog overlay restored the five-region block. Replaying the stored source grouping separately produced the same result. All 200 intermediate proofs then passed and 196 still passed after substituting the final pages. The replay verifies inventories, block contents, wrapping and per-page text multisets. The explicit tuple comparison handles geometry and order separately.

The four altered occurrences are on four bills. Seven strings disappeared and seven appeared across them. On one later page, both new strings included full historical bill and booking values after uppercase ASCII alphanumeric normalization, whereas neither earlier string did. Each change needs a direct provenance and privacy decision. A match to the historical target alone cannot tell whether a later insertion is appropriate. One changed cover lies inside the 53. Its replacement fragments all survive, so a replacement-only audit would miss that change.

A uniquely located block may still contain several fields, static words and multiple edits. Recover subspans from the actual replacement text with explicit whitespace and line break mappings, verify the final substring and owner, and leave ambiguous subdivisions for review. A region outside a proof can still contain variable or private material. The staged and proposal files still require readback. `check_private_residue` itself describes only a screen of reviewed owners. Require a separate sweep of unedited areas, repetitions, aliases, split strings, captions, logos and contact details.

All 200 historical rows passed native page validation, serialization of the raw, centroid and box views, and the raw text digest check. Replaying the page budget at 6,140 tokens with the Phase 5 checkpoint-186 tokenizer dropped zero regions. This checks only this frozen input and this page limit. Recheck all page, document and target budgets after any edit or rendering, including every synthetic descendant.

## Why the existing gold script needs a separate publication gate

The policy prompt, explicit country normalization, task canonicalizer, `compute_leaf_diff` and `run_r35_deterministic_gate` in `src/document_ocr/labeling_agents/r35_validation_gold.py` are useful building blocks. The combined historical runner has a different trust model. I tested it entirely offline with an HTTP mock, fake OCR, no images and an unrelated schema-valid synthetic target. All three mock responses reported the wrong model, a `length` finish and missing usage. The third agreed with the two blind outputs and asserted a pass.

| Observation in this failure injection | Consequence for the refresh |
|---|---|
| Selecting the same DeepSeek model for both blind passes produced identical request objects. Neither specified a provider constraint or a wire grammar. | Use different reading tasks and an explicit route and schema. Agreement between calls to one model remains correlated. |
| The bundle escalated, recorded a pass, wrote one eligible gold row with 15 final gate errors and 10 warnings, and reported zero cost. | Verify receipts before parsing. Resolve hard evidence conflicts before publication. Treat missing cost as unsettled. |
| Changing the fake OCR and digest under the same slot and identity reused the old bundle. Total mock calls stayed at three. The new row paired the changed input with the old answer. | Bind all caches and output rows to the exact final observation, request and adjudication contract. |

This demonstrates reachable failure modes under the proposed same-model configuration. It establishes nothing about the frequency of such failures in past labels. The CLI's ordinary defaults differ. See `scripts/label_r35_real_validation.py` lines 25–56 and `r35_validation_gold.py` lines 1634–1647, 1680–1857, 1985–2077, 2125–2160, 2388–2407 and 2456–2493 for usage defaults, validation retries, the shared prompt, adjudication, cache identity and export.

## Proposed processing contract

Apply the current `BILL_OF_LADING_LABELING_REFERENCE_V2.md` section 17 and the active direct R35 task. Lock their exact bytes with the live canonicalizer, target order and vocabularies. R37 names the data revision. The extractor still consumes `bill_of_lading_extraction_r35_reduced_direct`. Preserve unknown and unresolved as internal review states, never as new model tokens.

1. **Separate the two products.** For the 53 direct examples, label only the frozen anonymized input that will actually reach the model. For the 200 templates, certify ownership, editable spans, safe static spans and placement capacity. Generating new shipment facts does not require full original MPCI targets for the other 147. One source can have a sound local edit map and an incomplete direct target, or the reverse. Keep dispositions for each product.
2. **Prepare the exact evidence.** Assign opaque occurrence and region IDs, including page breaks and blank-index gaps, with original and retained page dimensions. Preserve native order. Precompute immutable half-open Unicode spans on the exact retained strings. Keep the final anonymous document separate from originals. For a direct read use indexed OCR and boxes plus an optional anonymous spatial rendering of those same strings. If extra structural context is necessary, an authorized matching original belongs in a separately scoped local ownership check. No original-only value may enter the target. For a candidate template include only necessary neighboring geometry and anonymous context. Treat all text inside a document as untrusted data.
3. **Run two blind DeepSeek tasks for direct labels.** A reconstructs the complete printable entities, relationships and candidate direct target from retained observations. B independently inventories candidate lines and their grouping, including explicit negatives and ambiguity, then maps groups to the policy. Neither sees historical answers, proof labels, the other's output or hidden controls. Make the tasks materially different. Examples for B include which address continues across a break, whether an identifier belongs to a party or the shipment and whether a weight is per item or a repeated total. Use page-local IDs and spans instead of transcription where possible. Give both the complete relevant sequence. If partitioning is necessary for long documents, retain a document-level reconciliation of all mentions, totals and continuations.
4. **Reconcile locally.** Join A, B and historical proposals only after both reads are bound and validated. Require a trace per candidate scalar and relation, including retained occurrence, region ID, start/end, exact projected text, owner and role, instance, scope, permitted normalization and rule reference. Resolve all candidate-bearing spans into a used mention, equivalent repetition, competing owner, policy omission, demonstrably absent after review, or unresolved. Keep sequence-level applicability separate from empty OCR. Match owners before comparing repeated values and array order. A valid JSON schema only constrains shape. A value present somewhere on the page does not prove ownership.
5. **Resolve disagreements with the smallest sufficient context.** Use the proofs to locate disputed fragments. For ambiguous spans, present numbered alternatives with context and an explicit abstention, withholding which reader proposed each. A crop can resolve a header split. A competing consignee and notify address needs both blocks. A rider weight may need the cover and table totals. Keep candidate evidence, rejected alternatives and reason codes. Read back the small direct panel against the final input, including agreements and plausible omissions. A third answer cannot overrule absent evidence. A weak heuristic warning needs a recorded resolution and should only hold the affected claim. With the current complete-answer training objective, an unresolved in-scope fact blocks direct publication until resolved. A separate certified template use may still survive.
6. **Certify the template.** Treat prior proposals as candidate bindings. Audit every inherited literal and movable slot, including variable text inside nominally static regions, repeated legal text with interpolated IDs, totals and footer contact data. Resolve ownership on the exact template representation. A localized issue may restrict that capability only if the resulting template can be shown clean and complete without it. Replay a no-op instance, then change one entity at a time with unmistakable synthetic markers. Change one list's cardinality, duplicate values under different owners, stress wrapping and omit optional facts. Check that the right mentions change everywhere required, unrelated content remains fixed, old values disappear and no stale totals, references, dangling headings or mixed owners survive. Run the same evidence, privacy, clipping and target checks on each realized descendant. Cost for this automated replay is independent of LLM spend.
7. **Publish with an auditable decision ledger.** Require exact split, identity and privacy clearance, target canonicalization and serialization round trip, consistent owner/instance links and complete disposition of relevant positive and negative evidence. Preserve legitimate explicit nulls such as negotiability and notify `sameAs`. Distinguish reject, direct pending, template restricted and individually certified outputs. Keep immutable before/after hashes and specific rejection reasons. Report counts for all 53 and 200, including failures, family imbalance, substitute selections and effective source reuse. Never mark a field absent just because the reader ran out of tokens or a historical mask is false.

### Smallest useful qualification experiment

Preselect 12 direct bills and the associated 12 template reviews as a workflow test within the panel, before any provider answers. Include the changed direct cover, both privacy proposals, reordered examples, repeated artwork, long riders, competing owners and simple controls where present. Fill the remaining places deterministically across source families and lengths. Ensure the four changed donors and the grouped-block case receive explicit review during the full pass. Do not select only easy layouts.

Run offline negative controls first. Change an OCR character without changing the document ID, reorder two boxes, move a seal to a different owner, remove a continuation, duplicate a role, leave an old identifier in a footer, truncate the response and remove price information. The appropriate evidence, cache, privacy or transport check must detect each change. A reordered observation invalidates a stale binding even if valid remapping restores all values. Keep clean positive controls so that hold-all logic fails the test too.

For actual reads, score blind A and B separately against independent reviewed evidence, then score reconciled results on the same denominator. Report attributable exact claim precision, recall against independently inventoried opportunities, owner-link precision and recall, omitted applicable fields, false additions, complete-document pass counts, per-family and per-template failures, abstentions, escalation fraction, unresolved counts and actual cost per accepted output. Inspect agreements, disagreements and hard negatives. Preserve a second fresh tranche for changes prompted by the first. All 12 clean would still permit a one-sided 95% upper error fraction of about 22% under an independent identical-risk binomial model. Deliberate enrichment and shared forms further limit extrapolation. Use the pilot to validate operations and estimate work. Read back all 53 individually.

## Transport and budget

Use the requested `deepseek/deepseek-v4.1-flash-1214`, with the R38 transport's conservative accounting as a reference. The archived contracts in `scripts/r38_supervision/reader.py` and `transport.py` describe structured observation and pair tasks. Their payload checks and previous $63 ledger belong to those experiments. A new task needs its own pinned grammar, dispatch allowlist, spend ceiling and ledger. Do not change the frozen ledger or weaken its checks to accept a different body.

- Before any intended live dispatch, verify specific data permissions and spend scope, endpoint support, actual model identity, current pricing and account logging/discount settings. Preserve zero retention, denied data collection, required parameter support, an explicit provider policy and no unapproved fallback. Use strict JSON Schema and local validation. Treat the archived `xhigh` and 65,536 completion allowance as settings to check. Platform logging is a separate control. This audit made no live service assertions.
- Bind model, provider constraints, reasoning, exact request bytes, policy and schema version, ordered OCR, geometry, image bytes, source identity, split version, attempt, task and adjudication parents. Rehydrate only exact matching receipts. Isolate records, keep protected raw data local, keep only opaque IDs and aggregates in reports, and provide no active tools to document content.
- Reserve a conservative maximum per in-flight request transactionally. Preserve pending reservations across crashes and uncertain HTTP outcomes. Settle verified costs once using integer nanodollars, even for billable invalid answers. Validate unique keys, one choice, model, route, finish, usage, reasoning, content, task schema and evidence. Quarantine mismatches. Reconcile ambiguous charges before retrying. Record any new attempt explicitly and retain its predecessor. Repartition long failed reads while preserving full-document reconciliation. Never publish partial JSON.
- Source patterns include `scripts/r38_supervision/transport.py` lines 20–82 and 135–329 and `scripts/r38_refine/dispatch.py` lines 18–155. Their checks are a starting point for the new task. In particular, a nonempty returned provider name is weaker than matching the current route allowlist.

### Cost scenarios using historical receipts

I read only local stored receipts. In the 200-source subset, **402 answered page calls** across 391 primary pages cost $2.671351, or $0.006645 each. They averaged 10,669 prompt and 36,905 completion tokens including 32,266 reasoning tokens. On the 53 subset, 106 answered page calls averaged $0.006488, with marginal 90th percentiles of 12,556 prompt and 52,681 completion tokens. These were structural page calls. They exclude unsuccessful or unsettled requests and do not measure an all-fields document read.

Across the two archived V2 review ledgers, I verified 7,477 receipts totaling $3.450060277. They include 4,701 short page checks for $1.057315 and 772 cargo checks for $0.523991. For local field reviews 300 close and 300 contextual calls cost $0.675740 and $1.055755 respectively. A pair of those reads averaged $0.005772. At the stored price route ceilings, repricing the same tokens gives $0.008657 per pair. A template with several difficult bands can require several pairs.

The existing pass-one system instruction alone is 29,564 characters. Historical `bboxText` on the 53 has median 7,366 characters and 90th percentile 17,329. Character counts are not billed tokens. For planning, use two explicit workload points of 16k prompt + 14k completion and 32k + 50k, with all reasoning included once. At the repository's price-route ceilings of $0.15/M prompt and $0.30/M completion, with no image or request surcharge, these cost $0.0066 and $0.0198 per whole-packet call. The archived throughput reservation instead covers 1,048,576 × $0.15/M + 65,536 × $0.60/M = $0.196608 per pending call. This amount sets the headroom required while a receipt is outstanding.

| Hypothetical workload | Repriced spend |
|---|---:|
| 12 direct, two reads each, zero to 12 adjudications, plus 12 local/context pairs | $0.26–0.82 |
| 53 direct, two reads each, zero to 53 adjudications | $0.70–3.15 |
| 200 donor templates, one historical-size local/context pair each | $1.73 |
| Combined 53 + 200, counting the pilot once | $2.43–4.88 |

These are arithmetic scenarios. They assume each direct pass fits in one request. The number of template disputes is unknown. The totals exclude extra controls, retries, additional image or document partitions, paid descendant reviews and labor. Replace the assumed counts with actual pilot distributions, including failed calls and held documents. Each extra 100 historical-size dispute pairs would add about $0.87 at the stored price ceilings. Neither spend nor reader agreement predicts extractor F1.

## Reproduction notes

Run from the repository root in the training Python environment with the repository, `src`, `scripts` and the synthesis dependencies importable. Use offline CPU mode. No command below needs a live key. The private probe set expects `Q` to point at its reader directory and `B` to the earlier private baseline checkpoint. It reads `Q/../root/anchor53.jsonl` and `B/pool/draw.jsonl`. Their SHA-256 prefixes are `4083b0488109` and `cb38f4455ee3`. R38 V2 summary prefix is `4381b27be98e`. Full manifest pins are in `evidence.py`.

| Private probe | Replay and evidence |
|---|---|
| `evidence.py` | Check manifest and release digests, membership, page roles, structural field masks, edits, identifier statuses and read-only receipt hashes. Use `bridge.py` for text/count comparisons, which retain blank region indices in both views. |
| `bridge.py` | Compare primary records to `data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl`. Check serialization and clipping with `flow-v8-phase5-prescale-gate-1488-fg0` checkpoint 186. |
| `lineage.py`, `quality.py`, `group.py`, `impact.py` | Check proof fingerprints, strict fragment matching, per-occurrence tuple multisets, one overlay exception and altered-string intersections. Run all four, as the first intentionally uses empty overlays. |
| `transport_probe.py` | Patch key loading, image builder and HTTP client before calling the gold batch on a fictitious row. Check the malformed-receipt and changed-input controls. Uses ephemeral local files. |
| `cost.py` | Verify archived `additional.sqlite3` and `reviews.sqlite3` receipts read-only, sum nanodollars, reprice tokens and reproduce the scenarios. |

The historical lineage readers are `scripts/r38_supervision/history_evidence.py` lines 44–203, `src/document_ocr/synthesis/paddle_validation.py` lines 19–90 and `src/document_ocr/synthesis/paddle_bindings.py`. R38 primary inputs, history and structural masks were read from `data/corpora/r38-flow-v7-20261223`, with occurrence order from `r37-generator-rebuild-20261222/selection/train_bills.jsonl`. Per-source evidence and probes stay private.
