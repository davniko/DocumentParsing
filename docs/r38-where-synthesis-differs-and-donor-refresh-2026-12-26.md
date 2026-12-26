# R38 pre-scale audit | Where synthetic bills differ and how to refresh the R34v2 benchmark

26 December 2026 · Independent follow-up to the [realism and recipe audit](r38-realism-and-r34v2-baseline-2026-12-26.md) and [Phase 5 and Stage 3 review](r38-flow-v8-phase5-independent-review-2026-12-26.md)

**Prepare the updated donor benchmark now. Hold the next synthetic KIE training run until the repairs work on final OCR.** The most actionable finding is a mismatch between the table that a form represents and the fields the writer places into it. We can reproduce it with real geometry, then make most of the affected rows work by changing only the field assignment. I also found real target contradictions, substantial gaps in what counts as proof of a correct label, and several common ways of writing a shipment that are virtually absent in both synthetic populations.

This is evidence for what to change and how to test the change. It cannot certify a future F1 or a win over R34v2. The next KIE training run should establish the updated donor benchmark. The earlier intervention ladder remains available if a particular result needs explaining.

[Explore where tokens and text landed](r38-donor-refresh-checks-20261226/map.html) · [Earlier local real/synthetic gallery](../artifacts/r38-private-visual-review-20261226/index.html) · [Benchmark build plan](r38-donor-refresh-checks-20261226/comparison.md) · [Donor and pilot register](r38-donor-refresh-checks-20261226/bank.md)

## 1. What changed in the diagnosis

I used real Val-60 and Ext-89 as the primary comparison. Historical real training bills provide a second, geographically and historically imperfect source. C is the accepted Phase 5 V8.0 population, D is the accepted V8.1 Stage 3 population. Each has 1,488 training bills. P is the earlier Phase 4 set. The older B comparator is used only to localize particular failures. The new V8.2 Stage 1 results, existing Stage 2 models, newer Clerk snapshot and saved C/D training examples belong to different points in time. I tested them separately.

### A form can have the right columns and still teach the wrong task

In the compiled V8.1 corpus, 345 of 375 same-count three-column covers with the tested grouping exhibit a combined marks/package/description area followed by weight and volume. The width-based column assignment turns them into description, packages, then combined weight and volume. On six-column covers it often inserts an equipment type where real forms put gross weight and loses the separate tare column. The difference survives into actual training input.

| Spatial OCR signature on cover | Real 149 | Historical real 600 | R34 templates 11,052 | C | D |
|---|---:|---:|---:|---:|---:|
| Tare between gross and volume after description | 11 | 69 | 1,077 | 0 | 0 |
| Standalone type between description and gross | 0 | 0 | 0 | 122 | 146 |

I held geometry and incoming content fixed on 330 three-column training forms with agreed groups. Changing the body routing alone raised the number of first descriptions fitting their columns from **154 to 330**. Of 968 equipment rows, aligned rows rose from **0 to 601** and full-width substitutions fell from 637 to zero. Rows requiring later placement increased from 331 to 367. Most of these forms belong to one family. This establishes a mechanism on those forms and a reason to test overflow, without claiming proportional impact across the corpus.

On seven narrow six-column forms, quantity is explicitly in column two. The existing assignment puts it in a very narrow third column. With ten shipments each, moving just one cut to clear the minimum width raises aligned first narratives from 33 to 52 of 70. Keeping the cuts fixed and changing role assignment gives **70/70**, with less equipment rollover than widening the column to the compiled reference. The test leaves the narrow slot unused. An implementation must recover its actual role and support populated cases. See the [placement experiments](r38-donor-refresh-checks-20261226/placement.md).

**What should change.** Carry ordered column functions, parent headers, spans, optional groups, row bindings and content requirements through layout generation and rendering. Let placement honor those functions. Derive fit from actual text, measure overflow and preserve cross-page ownership. Avoid forcing every form to one preferred column order. Validate the semantics and feasibility on observed forms first. Train Flow to predict any missing responsibilities only once the representation and handoff work.

### The writer omits realistic associations even when it could render them

On ordinary one-container bills with a visible equipment ID, compatible package/placement amounts and visible gross kilograms, **26/41 real** and **200/267 historical real** examples put all three together. So do 2,791/3,894 old template and 1,041/1,501 old layout-derived examples. C has 0/339 and D 0/341. The scenario sampler only offers the row-measure map for two or more units. The present constructor can produce the combined row in all 647 C and 649 D tested singletons when supplied that information.

A singleton line can support a shipment fact and its relationship to a container. Allow explicitly supported shared mentions. Preserve separate totals, outer vs inner packaging, incomplete allocations and repeated summaries as distinct possibilities. Test the final printed and tokenized result. This gap is demonstrated, but it does not explain every single-unit loss. C already recovered the gross value and unit in 29 of 38 aligned real cases. See [the relationship, denominator and intervention checks](r38-donor-refresh-checks-20261226/semantics.md).

### Some failures are specific combinations of value, owner and position

Eight of 27 real bookings unrelated to the bill number by equality or suffix appear standalone in the left half, one-quarter to halfway down the cover. All eight C answers parse and get the bill number right, yet omit the booking. D gets zero of five readable cases. The analogous placement occurs for 4/523 C and 2/516 D distinct bookings. The common four-letter/eight-digit shape occurs in 6/27 real cases and zero distinct C/D bookings. Both generators do use it when the two numbers are related. These cases are clustered by form. Test location and relationship independently before attributing the result to one.

For party addresses of 36–64 normalized characters, a whole address fits one OCR region in 20/223 real and 95/904 historical instances, versus 1/2,239 C and 1/2,236 D. Replaying all available address width settings forced 18 of the 20 real examples to wrap at every setting. Among 244 reconstructed interleaved addresses, 234 have intervening regions wholly outside the horizontal address span. Generate natural column coexistence and measure glyph fit. Random line shuffling would damage precisely the geometric clue the extractor needs. See [party and reference experiments](r38-donor-refresh-checks-20261226/parties.md).

### The volume deficit is concentrated outside long answer matches

After standardizing page and equipment mix, real covers average about 2,899 letters and digits, C 2,360 and D 2,350. Characters in six-character-or-longer matches to selected answer strings average 569, 570 and 565 respectively. The difference lies mostly in the rest of the text. Short facts, unmatched strings, non-target prompts, competing references and clauses all contribute. The result does not justify adding arbitrary filler.

* The upper right is short by about eight OCR regions, 190 alphanumerics and 31 digits. Both C and D are lower on all three measures in every supported complexity group. Inspect offices, contact details, references, attachment notices and their competing owners.
* At 50–75% of page height there are only 1.5–1.9 fewer regions but about 190 fewer characters. Inspect what is combined, wrapped, abbreviated and moved to another page. The leftmost quarter of this band carries about 9% of all synthetic cover tokens vs 5.2% real.
* Historical template fills are much closer spatially yet overshoot text volume. Do not copy their density blindly. Keep real-vs-real variability visible.

The [spatial decomposition](r38-donor-refresh-checks-20261226/spatial.md) includes controls for country, split and match length. I also tested whether a real bill moving closer to its training neighbors predicts its score gain. Rank correlations were .12 for C vs P and −.03 for D vs C. Use coverage to locate defects. It is too weak here to certify a competitive model.

## 2. What must be fixed in supervision and measurement

**Actual contradictions.** The zero-equipment distractor can be printed under `BOOKING REF` with no booking target or with a different booking target elsewhere. I found seven such same-region cases per arm, eight distinct scenarios across both. The same heading also introduces genuine bookings. A decoy for one field needs a valid disposition for every field. Carrier codes without explicit headings and two D bookings recoverable only inside a longer B/L also warrant direct review.

**Validation vulnerabilities.** In controlled copies of previously passing examples, the current evidence checks accepted an entirely unprinted allocation in 188/188 nested-package cases. They also accepted booking/B/L exchanges on 48/48 tests in each arm, although an invented absent reference failed all controls. The real-label gate missed all 45 seal-list exchanges and 23 total-preserving allocation exchanges in separate tests. These are adversarial tests of the checks. They do not measure error prevalence in the archived datasets. Require exact typed occurrences, owner and relationship evidence, plus a reverse check of omissions. A second reader agreeing on the same JSON cannot carry that responsibility alone.

**Measurement errors.** On the inspected 168-screen script every one of the first 168 accepted C/D “rider-only marks” successes comes from testing an empty list. Across all D the two nonempty apparent successes are split cover marks and later consignee substrings. The word proxy finds zero over-budget pages while the real tokenizer clips 24 D legal pages. The first 168 accepted C and D records share 153 seeds and only 21 in the same position. See [the screen audit and replacements](r38-donor-refresh-checks-20261226/screen.md). Verify repaired screen behavior and new generated files independently.

## 3. Is V8.1 worse, and what does V8.2 tell us?

The separate constrained benchmark completed during this audit. I rescored its 298 saved generations and reproduced all 64 reported non-timing metrics. The protocol also changes batching, model handling and stopping, so these are comparisons under the saved decoding procedures.

| Step 186, all bills | C greedy | D greedy | C constrained | D constrained | Constrained D minus C, points |
|---|---:|---:|---:|---:|---:|
| Val 60 | .7822 | .6890 | .8141 | .7629 | −5.12 (−11.60 to +.54) |
| Ext 89 | .7167 | .6984 | .7342 | .7604 | +2.62 (−2.93 to +7.85) |

The ranking reverses on Ext when decoding changes. Among 22 multi-unit Ext bills both parse, C scores .8379 and D .9045, with cargo relation .8935 and .9582. Val's multi-unit deficit mainly involves different parse success. Both full comparison intervals include zero. Syntax recovery explains much of the gain within each model. It leaves meaningful errors in marks, identifiers and goods. See [the four-way scoring audit](r38-donor-refresh-checks-20261226/decode.md).

A CPU replay across two observed form encodings and three layout seeds shows V8.1 placing **more aligned equipment in all six comparisons** to V8.0, with more full-width rows too. Narrative outcomes depend on the encoding and draw. I would keep C as the historical control and retain V8.1 in the offline comparisons. Neither a bad cover nor a validation headline justifies discarding the checkpoint.

The V8.2 topology checkpoint changes the trees learned from real forms. The cover count tokens are unchanged. Only 145 of 1,379 supervised training cargo-count tokens use exact terminal counts. Lower bounds and proposals can become point labels. V8.2's most likely count is five on 70/72 scored validation covers, yielding the same accuracy as always choosing five. Its stochastic samples still vary. See [the crossed Stage 1 and Stage 2 tests](r38-donor-refresh-checks-20261226/topology.md). These checks cannot rank the whole repaired V8.2 pipeline.

## 4. Minimal path to a credible comparison

1. **Qualify the revised bank.** [The private dry selection](r38-donor-refresh-checks-20261226/bank.md) contains 200 distinct shipment groups with 53 direct examples nested inside. I replaced 15 candidates to exclude published V8 layout validation groups, preserving the joint page and equipment quotas. All 392 primary OCR observations match the historical native sources, plus two sequence-only occurrences. Four changed-text cases and a grouped-owner mismatch need individual review. Prior exposure, upstream checkpoint lineage, source reuse and privacy clearance remain separate decisions.
2. **Qualify the reader offline, then on 12 preselected bills.** Use DeepSeek V4.1 Flash 1214 for intelligent reads. [The policy audit](r38-donor-refresh-checks-20261226/policy.md) covers the active R35 direct contract used for R37/R38, including section 17 of the [labeling reference](../BILL_OF_LADING_LABELING_REFERENCE_V2.md). Inspect identifiers on all six supported roles per the active prompt and schema, resolving the narrower four-role wording in the policy explicitly before production. Run independent fact and opportunity inventories, then focused conflict adjudication. [The reader design](r38-donor-refresh-checks-20261226/reader.md) documents a reproduced stale-cache and false-pass defect, transport checks, receipts and costs. Archived-rate workload scenarios give $0.26–0.82 for qualification and $2.43–4.88 for two reads of 53 plus one local/context pair per donor and varying adjudication. Extra groups and retries can increase this. No live call was made.
3. **Recompile all 200.** Keep native Paddle structure and approved owner maps for 143, recover 57 from audited source observations and privacy work. Use optional Jinja for bounded wording only. The [native replay](r38-donor-refresh-checks-20261226/donors.md) on the first draw reproduced both intermediate arrays and targets exactly for only 15/141 representatives. Both draws admit only 64/1,488 fixed C facts under all tested historical shape conditions. Build verified capacities and generate compatible current shipments. Retain the unmatched requests and report selection effects.
4. **Build one modernized historical arm.** Use 641 native template, 53 direct real, 361 fresh layout, 318 inpaint and 115 edit examples. Rebuild or qualify clean upstream models and priors before calling this independent. Run the preflight against the repaired synthetic candidate before committing to its training. The [comparison plan](r38-donor-refresh-checks-20261226/comparison.md) specifies budgets, initializer, matching, decision points and the cases where another run adds information.

**What is complete.** The audit, conditional experiments, proposed registers and comparison specification are complete. No new KIE, Flow or topology training, annotation dispatch, corpus release or production change was made by this audit. The [replay guide](r38-donor-refresh-checks-20261226/replay.md) separates verified results, private receipts, current work in progress and remaining limitations.
