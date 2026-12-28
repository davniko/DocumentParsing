# Layer 1 qualification · Riders and reverse sheets

**The current pipeline can print a useful narrow class of continuation sheets. Broader secondary generation remains unqualified.** The most consequential mismatch is upstream of geometry. Every planned rider is asked for a short, grid-negative layout with a cargo canvas. This selects a small and atypical part of the supervision. A “hybrid” request within this subset usually describes a short continuation, even on the real training side. Legal backs already receive a plausible amount of paper. They use too little of it and sometimes repeat or skip articles.

[Measurements](secondary.json) · [Stage C source ledger](../r38-stage-c/data.md) · [Archived placement protocol](../r38-stage-c/placement.md) · [Owner-state experiment](../r38-stage-c/placement-owners.md)

## Populations and comparison limits

* I loaded all 1,624 training and 79 validation secondaries from the corrected C release. I checked output row and effective role against the C ledger and joined the source proposals by page key. I read all 1,703 indexed Paddle records and checked their byte-range SHA-256 digests before counting text, heading groups and boxes. The two source splits contain 1,080 and 60 shipment groups and 150 and 31 isolation groups. One connected component contains 1,282 training secondaries. A component can span many genuine shipments. Treating every page as independent evidence is unsafe.
* I used the [hashed packet loader](../../scripts/flow_v8_stage_c_placement.py) for all 255 archived Mode A packets across both campaigns, the same source of secondary sheets as the recent cover experiments. I joined their final ordered blueprints, blank and filled vector pages and actual Paddle outputs. I checked OCR image digests against the manifests in `scorecombined` and `shipped2`, as well as page counts and agreement between vector and blueprint roles. All 334 final secondary pages are included before selection on KIE evidence. Of these, 109 were planned continuation riders, 72 were extra continuations, 49 were planned hybrids and 104 were legal sheets. One packet had two riders planned and one used. The recent owner and geometry experiments held these generators fixed. Their new cover results cannot qualify a new secondary model.
* All real comparisons use the compiled effective role. A grant, a proposal and a pair reading are different evidence. I report agreements separately. All medians below are unweighted and use the recorded boxes or the actual generated layout. For generated static activation I counted blank vector lines by region. For entries I took the multiset difference of final and blank lines by region. For real static or entered activation the proposal's native line assignments are weaker evidence, so the cross-domain text comparisons use measured OCR.
* The *matched* training subset asks for a sparse page of the appropriate function, negative grid and at least one named canvas for a rider. Legal sheets are sparse, negative grid and borderless. The match does not require the column count to be known, or match the generated style proportions. Unknown counts and missing body identities are preserved.

## Why the rider prompt matters

The [packet builder](../../src/document_ocr/synthesis/flow_v8/packets.py) chooses continuation versus hybrid with probability .68 versus .32 and uses one rider subtype for the packet. Its secondary sampler fixes sparse density and no freight grid, and tries up to 24 outer draws to require a named cargo canvas. The role validator can also accept a schedule band, but that does not satisfy this additional check. [Generation grammar](../../src/document_ocr/synthesis/flow_v8/grammar.py) permits two to seven cargo columns for every non-legal secondary and forces zero freight columns on **every** secondary. Training can retain unknown, single-column and independently observed positive freight counts. The cover's style and aspect are propagated to riders. The hard physical competition between candidates in the packet builder applies to covers.

| Training function | All | Granted page role | Freight-positive | Canvas / schedule only / neither | Matched pages | Matched share of sampling weight within role | Matched with ≥2 active cargo columns |
|---|---:|---:|---:|---|---:|---:|---:|
| Continuation | 661 | 97 | 378 | 426 / 35 / 200 | 97 | 21.68% | 43 |
| Hybrid | 815 | 128 | 152 | 680 / 12 / 123 | 57 | 9.56% | 49 |
| Legal | 148 | 76 | 14 | 0 / 0 / 148 | 121 | 86.91% | 0 |

An active table means the [training packer](../../src/document_ocr/synthesis/flow_v8/trainer.py) switches on its column mask. A proposed count can activate the geometry context without supplying exact-cut targets. These counts quantify exposure. Complete-table verification requires additional evidence. The policy need not emit a negative where training has an unknown.

**Hybrid is the clearest failure.** I tested whether a body retains all of shipper, consignee and notify, or both named ports plus vessel or voyage. This is a conservative structural indicator of retained cover relationships. It does not certify the printed values or define every legitimate hybrid.

| Population | Pages | Retained party or route pattern | Median fields | Median OCR lines | Median OCR characters |
|---|---:|---:|---:|---:|---:|
| C training hybrid | 815 | 428 | 16 | 60 | 2,030 |
| C training hybrid also called hybrid by paired reader | 402 | 364 | 21 | 71 | 2,887 |
| C training hybrid matched to current request | 57 | 2 | 8 | 37 | 899 |
| C validation hybrid | 27 | 12 | 10 | 54 | 1,001 |
| C validation hybrid matched to current request | 7 | 0 | 8 | 38 | 956 |
| Generated hybrid | 49 | 0 | 8 | 37 | 939 |

Only seven of the 57 matched training hybrids were also called hybrid by the pair reader. It called 48 continuations and two lacked a reading. Among the 49 with active column controls there are still only seven agreements. One isolation group supplies 49 of the 57 pages. All seven matched validation pages come from one group. For the 402 pair-consistent training hybrids there are 22 groups, with 347 in the largest. Generated hybrids reflect the selected narrow population quite closely, but never provide the retained structure in this test. Increasing network capacity while preserving the same conditioning policy would leave that selection pressure in place.

**Continuation exposes a style problem too.** Of the 97 matched training pages, only eight across four groups are full-ruled. Seven of those eight activate the cargo columns. The archive uses full-ruled layouts on 136 of 181 generated continuations. Validation has zero matching full-ruled examples. Of the 57 matched training hybrids one is borderless, with no active count. Three of the 49 generated hybrids are borderless.

| Continuation population | Pages | Median K | Canvas width / height / area | Median OCR lines / characters |
|---|---:|---:|---|---|
| C train, matched | 97 | 7 | .899 / .343 / .283 | 33 / 610 |
| C train, matched full-ruled | 8 | 7 | .920 / .504 / .469 | 32 / 681 |
| C validation, matched | 13 | 6 | .773 / .237 / .138 | 34 / 830 |
| Generated, planned | 109 | 7 | .908 / .587 / .531 | 29 / 900 |
| Generated, extra | 72 | 7 | .904 / .613 / .552 | 25 / 877 |

Canvas measurements are per named leaf in fractions of the page, with separately computed median area. Extra riders use relatively large canvases while supplying fewer observed lines. Domain mix, shipment demand and inherited cover style can all contribute. The full-ruled comparison reduces the apparent difference and has little independent support. This evidence does not justify shrinking every rider canvas or blaming the geometry checkpoint.

## Is the secondary freight mismatch genuine?

Yes, with a large concentration caveat. I took the native line indices in the proposal's freight column groups, joined each group with spaces and compared trimmed uppercase strings. A positive witness requires at least two of RATE, UNIT and CURRENCY plus PREPAID or COLLECT. No typo correction, fuzzy comparison or amount inference was used. This screen was designed after inspecting common grouped headings. Use this as a cross-check. It lacks independent calibration. A negative is inconclusive.

| Training population | Pages | Shipment groups | Isolation groups | Largest group | Heading witness | Named charges slot | Without named canvas or schedule |
|---|---:|---:|---:|---:|---:|---:|---:|
| Positive freight control | 544 | 333 | 12 | 523 | 519 | 541 | 263 |
| Resolved count ≥2 | 448 | 266 | 9 | 430 | 426 | 445 | 214 |
| Count ≥2 with terminal or corroborated evidence | 252 | 169 | 7 | 246 | 243 | 250 | 99 |

Of the 544 positives, 156 have a granted control. Of the 448 numeric cases 203 have a canvas and 31 have only a schedule band. Of the 252 with stronger counts, 153 have a granted control. The validation split has only two numeric pages in one shipment group, neither matching the English witness. The exact witness also occurs on all 14 nominal legal positives in training. All 14 have proposed counts only. This combination warrants source review of their page function before feeding a legal generator.

A printed tariff grid can be empty, repeated or part of standing stationery. This evidence establishes that monetary headings occur. It does not imply a new freight amount or justify changing every secondary into an entered table. Enabling one Boolean cannot solve it. The grammar still fixes the count to zero, the outer rider gate requires a cargo body, and [the actual printing path](../../src/document_ocr/synthesis/flow_v8/clerk.py) resolves the grid owner only on covers. The archive contains no active secondary freight plan. Three continuation pages and one legal page contain the broad charges role nonetheless.

## Physical support, captions and activation

The following counts use the same own-page grants, vocabulary membership and per-side checks as the C packer. Structural allocation still supplies geometry when exact V2 box certification is missing. In the first table columns after leaves count leaves, except border sides.

| Function | Leaves | V2 role | Paired role without grant | Complete box | Border sides / possible | Kind | Static chrome | Caption placement | Caption height | Confirmed / inferred anchor |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| Continuation | 5,641 | 1,227 | 2,846 | 1,354 | 3,598 / 22,564 | 1,171 | 535 | 390 | 572 | 307 / 3 |
| Hybrid | 12,822 | 4,095 | 3,014 | 4,143 | 10,363 / 51,288 | 3,996 | 2,613 | 1,253 | 3,545 | 699 / 514 |
| Legal | 858 | 299 | 125 | 318 | 350 / 3,432 | 291 | 165 | 147 | 256 | 0 / 0 |

| Training function and track | Active pages | Strong count | Any exact cut | Complete width target | Any measured gap | Any divider |
|---|---:|---:|---:|---:|---:|---:|
| Continuation cargo | 132 | 52 | 7 | 4 | 48 | 13 |
| Hybrid cargo | 569 | 241 | 101 | 23 | 218 | 99 |
| Continuation freight | 308 | 209 | 64 | 57 | 152 | 64 |
| Hybrid freight | 126 | 43 | 11 | 9 | 34 | 11 |
| Legal freight | 14 | 0 | 0 | 0 | 0 | 0 |

Only 3 matched continuation pages and 2 matched hybrids have complete cargo width targets. Measured gaps retain useful partial evidence. The continuation placement grants skew beside (272/390), hybrid above (906/1,253). Legal placement grants are all full panel, which is sensible for the legal text itself. A blanket demand for ordinary field anchors on every legal paragraph would be counterproductive.

In the archived 230 printed riders all 230 have an activated cargo plan and a canvas carrying entries. A separate cargo header is present on 159/181 continuations and 47/49 hybrids. All 206 named headers have static lines and cover the planned tracks according to the renderer's width predicate. The 24 pages without a separate header are a different case. This test establishes activation on surviving pages. Individual titles and ownership still require verification after OCR. The matched real training subsets have headers on 73/97 and 54/57 pages respectively. Forcing a header on every single rider is unsupported.

## Legal sheets need a text-flow correction

I reapplied the [spatial input page budget](../../src/document_ocr/spatial_inputs/page_budget.py) with the pinned [T5Gemma tokenizer and configuration](../../configs/training/experiments/flow_v8_phase5_prescale_gate_1488_fg0_local.yaml). It retains whole native regions under 6,140 tokens, including the single-page marker. I preserved native page indices, using empty preceding frames solely for contiguous indexing. The real source index need not be the final logical packet index. The test isolates page clipping, without a document-wide cap. All 1,703 source and 334 synthetic pages passed the page validators. Only real legal sheets hit the cap.

| Legal pages | N | Legal box area | Full OCR lines / chars | Full tokens | Clipped | Retained lines / chars | Retained OCR box mass |
|---|---:|---:|---|---:|---:|---|---:|
| C train, matched | 121 | .773 | 420 / 34,463 | 8,229 | 86 | 288 / 24,969 | .473 |
| C validation, matched | 18 | .680 | 445.5 / 29,103 | 6,675.5 | 11 | 356.5 / 26,203.5 | .476 |
| Generated | 104 | .731 | 125 / 11,446.5 | 2,456 | 0 | 125 / 11,446.5 | .278 |

Legal area sums labelled compartment area by page. Box mass sums normalized detected rectangle areas and can double-count overlap. All figures except N and clipped count are medians. A dense reverse page can be cut before the model sees the bottom, yet the retained real page still has over twice the synthetic character volume. The synthetic **vector** page already has a median 11,447.5 characters. OCR cannot restore content that was never printed.

The [article builder](../../src/document_ocr/synthesis/flow_v8/clerk.py) caps dense pages at 12–14 articles and medium at 9–11. Its comment refers to Qwen3. I called it directly for each choice with Python `random.Random(i)`, i from 0 through 999. Dense output had 8,625–15,286 characters and median 12,132.5 before fitting. Medium gave 5,309–8,394 with median 6,850.5. This is a binding content-length limitation even when geometry is good. Do not copy the full real length blindly. Calibrate against the clipped input, whole-packet token budget and survival of later evidence.

There is also a correctness defect. The printer counts distinct numbered legal roles, splits the article list by that number, then indexes the slice by the absolute role suffix. Empty slices draw from an older fixed paragraph bank. Independent prose boxes can start over at article one. I inspected each nonstandard legal inventory in the vectors. Examples below use zero-based packet order returned by the hashed Mode A loader and zero-based final page index.

* Packet 18 page 2 has columns 1 and 3. Their opening article numbers are 1 and 21. Packet 199 page 1 has columns 2 and 3 starting at 7 and 21. Its page 3 has only column 2 starting at 11. All three expose the empty-slice substitution.
* Packet 15 page 2 repeats the beginning in a separate prose box and has 17 exact duplicate lines. Packet 33 page 3 starts both prose regions on the same article. Packet 194 page 1 repeats column 3 with both blocks starting at the same article 11.
* Packet 252 page 1 has a full first column and a separate prose block containing only “1.”. A page-level presence check misses this failure.

The 54 ordinary two-column and 39 ordinary three-column sheets have no ordinal gap by construction. The other 11 include legitimate single prose runs. The findings do not justify rejecting all 11. In the 121 matched training sheets, 59 have just three numbered columns and 26 just two. Observed mixed prose and column layouts are real possibilities. They need a single ordered article allocation with explicit section boundaries, complete-unit fitting, and verification of omissions, repeated passages and tiny fragments. Do not infer paragraph order solely from an ordinal label.

## What to retain and what to change

1. **Keep the working continuation path as a limited control.** Preserve header-fit checks and compare sparse simple riders within style, demand and planned versus overflow use. The large full-ruled exposure mismatch deserves a packet-style experiment before any global geometry correction.
2. **Redesign the meaning of a rider request.** Condition on the purpose of the page, required retained entities or route, body type, whether freight furniture repeats, and the space demanded. Let the page geometry and available content determine density. Separate grid presence, field entry and the decision to print a transaction amount. Compare the 402 pair-consistent hybrids to the narrow current subset, with isolation groups held out. Ambiguous pages can contribute geometry without supplying a subtype negative.
3. **Repair legal text assignment before retraining legal geometry.** Allocate a verified article stream across the ordered regions, handle repeats and discontinuous numbering explicitly, then measure length and occupancy after clipping and check the full-document budget. Use real legal controls and the seven concrete cases above as separate regression tests.
4. **Recover supervision where exposure can actually help.** Prioritize cargo heading and cut evidence for the intended rider functions and separate grants for retained references. Preserve gap constraints and unknowns. A table target that is never allowed in sampling cannot resolve the policy error. Evaluate positive secondary freight outside the dominant connected component before learning its prevalence.

These are audit findings. No source labels, runtime code, weights or live generation settings changed. CPU probes and per-page private records are under `~/.local/share/documentparsing/checkpoints/r38-layer1-qualification/secondary`. The scripts there are `natives.py`, `real.py`, `gen.py`, `ocr.py`, `pagebudget.py`, `legal.py`, `agg.py` and `extra.py`. The native-to-budget pass took 45.60 seconds and 1,041,064 KiB peak RSS. No training, GPU inference or external requests were used.
