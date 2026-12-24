# R37 transfer diagnosis from controlled input changes

18 December 2026 · Follow-up to the [first audit](r37-independent-audit-2026-12-18.md) and [v3+ implementation and results audit](r37-v3plus-fix-audit-2026-12-18.md)

## 1. What is holding us up

**The most consequential mismatch I can localize is how a printed bill tells the reader which text belongs to which answer, and when that answer ends.** The generator often makes those decisions predictable from its own writing order, wrapping rules, and combinations of nearby fields. The real bills require the reader to resolve them from the evidence in each particular block. In several branches even a perfect reader would have reason to disagree with the synthetic answer key.

One example explains the distinction. An exporter number and an importer number may be adjacent in the cargo text. The model can copy a correct number under the correct party and still take the next number too. More genuine two-ID parties give the model practice continuing a list. It also needs examples where *the next printed number belongs to somebody else*. Conversely, a company name can span two OCR regions and the correct action is to keep copying. More uniform copying or more conservative stopping hurts one of these tasks.

There are three different questions here.

| Question | Strongest evidence | Decision |
|---|---|---|
| Why did the latest pilot lose ground to R37-v2? | Overfilling singleton parties, delivery agent mistakes and which bills fail JSON account for much of the measured difference. The two runs also saw dramatically different numbers of unique bills. | Recover the missing contrasts and compare at equal diversity and exposure. Keep the seal and omission improvements. |
| Why does a gap to R34 remain even on shared fields? | Both R37 runs struggle at real name and address boundaries, interrupted descriptions and equipment rows. The synthetic and historical training pools teach different ways of reading these blocks. | Change the way the same underlying facts become lines, boxes, repeated text and competing candidates. Recheck the shared task separately. |
| Can the generator be scaled safely? | Some accepted training examples say something different from the target. Other failures are reproducible by changing just one piece of input while holding the trained model fixed. | Resolve the contradictory cases first. Measure how often the finished OCR provides each kind of decision. Then test a small matched build. |

**Confidence.** The code paths, measured frequencies and changes in these checkpoints' answers are directly testable. The effect of a specific change to future training remains open. A manipulated input that makes a model better today does not establish how many points training on different examples will earn. No result here warrants a promise of 0.94 on the expanded task, indefinite gains from increasing sample count, or performance on an unseen UAE production distribution.

### What changed when I edited the input and kept the checkpoint fixed

| Diagnostic change | Observed result | Implication |
|---|---|---|
| [Supply the owner on two nearby ID lines](#free-generation-with-owner-and-neutral-prefixes) | Exact singleton lists 44/83 → 73/83. Generic prefixes give 52/83. No complete multiples in any arm. | Teach which person or company each number describes separately from how many IDs are present. |
| [Join two regions known to be one company](#make-and-remove-the-boundary-on-the-same-name) | Exact names 12/20 → 18/20. Both name and address 7/20 → 9/20. | The line break can cause the error. The next field still needs its own evidence. |
| [Move the contract page in V23](#move-a-page-without-shortening-the-input) | Same token count, seven correct rows become thirteen. V27 stays at six of nine. | Include resuming interrupted tables, with a separate test for invalid evidence. |
| [Change a decimal comma in the volume column](#one-concrete-formatting-conflict) | Three mistaken row quantities recover. One shipment count is still missing. | Separate column meaning, units and numeric conventions. |
| [Exchange stock clauses for equal-length paraphrases](#what-changes-the-actual-model) | Zero real agent decisions cross the strict error threshold at step 130. | Distinctive writing alone is a weak reason to prioritize a rewrite. |

The first two rows use step 130 and score through the freely generated party object. The next two use full free generation at step 195. The last row compares the model’s preferred next token with the correct prefix supplied. The edits are controlled tests using known answers. [Section 8](#8-which-part-to-change-and-how-to-measure-the-next-build) describes how to translate the results into training contrasts.

### Where I would spend effort

1. **Make every accepted answer defensible from the actual model input.** Start with row versus total, unprinted temperature, freight and invalid equipment. These are correctness issues even if they explain few points individually.
2. **Teach IDs and table rows in context.** Vary owner, order, whether a second candidate is a repeat, and whether a link is legal. These have high weight in the measured score. Include ordinary equal-total bills as controls.
3. **Vary text boundaries independently of meaning.** Include short first lines, interleaved columns, merged and split names, header/value combinations, package descriptions joined to counts, and competing marks. Preserve exact semantic ownership through OCR.
4. **Cross agent occupancy with form design and irrelevant text.** A title is evidence about the purpose of a box. A populated box with clear ownership is evidence for an answer. Keep them separate.
5. **Keep a generation reliability test.** A single broken long answer can wipe out the gain from many locally corrected decisions.

There is no need to relabel the 600 historical bills to run these tests. Use their existing OCR and shared fields to audit structural coverage. Keep the UAE import objective. Egypt-heavy evaluation is useful for detecting failures on real bills. There is no defensible way to turn its observed frequencies into UAE deployment priors from these data alone.

## 2. Evidence base and how to interpret it

I used the exact file roles, configurations and external scratch directory in [the previous audit's provenance table](r37-v3plus-fix-audit-2026-12-18.md#1-evidence-and-test-status). The checkout has local edits and untracked files at `127ce0958b18764c49717fb1993d7d326fa57ae8`. The running code includes local files absent at HEAD. This report is the only project change from this investigation.

- **Real** means current R35 Val-60 followed by Ext-89. Val indices start at zero. V numbers are Ext slot names with V40 skipped. Use the same current reference for every R37 run. These panels have influenced development.
- **v2, 130, 195** in that order mean R37-v2 step 186, R37-v3+ step 130 (selected), and R37-v3+ step 195 (last). Training counts are 1,488 and 624. **Held** means the 89 unused v3+ synthetic records. They test new samples from substantially the same machinery.
- **Common 120** means the same 52 Val and 68 Ext documents with parseable saved constrained JSON at all three checkpoints. This is a diagnostic subset. It hides some severe failures. JSON parsing does not imply schema validity. Where only the completed `parties` object is needed I also report prefix-based results.
- **R34 real, reflow and Flow** denote the historical pools of 600, 11,052 and 6,493. These describe what was available before sampling. The actual optimizer mix was weighted. Historical production predictions have their own schema and decoder. They are used for matched shared strings where specified.
- Fresh score probes use the local training environment, cached T5Gemma-2 270M-270M, merged checkpoint, its spatial sidecar, BF16 SDPA, RTX 4090, no training or gradients, correct empty prompt suffix and native page order. Use `eval_r37_v2_gate.py` and `benchmark_v25_500_gpu.py` in the external scratch folder as in [the checkpoint protocol](r37-v3plus-fix-audit-2026-12-18.md#3-checkpoint-experiments). All 149 real inputs fit the 6,140 per-page and 19,200 overall limits, from 498 to 16,203 encoded tokens. I checked the actual serialized inputs for presence of the localized wrapped names. Clipping is a poor explanation for those omissions.
- A **forced decision** means comparing the raw logits of two tokens at their first divergence given the true preceding target. A negative margin means the competing token wins. A tie is excluded from wrong counts. Each full forward pass also gives per-token loss and top choice. I used the complete reference length here unless otherwise noted. Small numerical differences near zero from the earlier truncated-prefix runs are possible. A free prediction can make earlier mistakes, apply a grammar or choose a third token.
- Input edits here are in memory on OCR regions. They preserve the reference and rebuild model inputs. They measure responses to changes in the representation the extractor sees. They do not test how often an image renderer and Paddle would produce the edit. The distinction matters especially for blank regions, boxes and ownership hints.
- Unless specified, normalize for text location by uppercasing and retaining ASCII letters and digits. I use exact comparisons where the task requires them. Intervals below resample the contributing **bills** with replacement, keeping paired conditions and all eligible decisions of each sampled bill together, 10,000 draws with NumPy `default_rng(20261218)`, 2.5th and 97.5th percentiles. They are descriptive. They cannot account for shared form families, selection of probes after inspection or training-seed variation.

### How large a problem is each family?

The previous [matched scoring experiment](r37-v3plus-fix-audit-2026-12-18.md#2-matched-real-data-results) is the scale to keep in mind. Pooled native R35 composite was 0.8398 → 0.7933 → 0.7926. On the common 120 it was 0.8706 → 0.8398 → 0.8482. At 195, using the earlier model's response whenever either model failed parsing raised the all-bill result to 0.8202. Substituting its party IDs and delivery agent as well reached 0.8316. This is a localization exercise using another model's predictions. It shows where the new regression sits. It does not explain the earlier model's own ceiling.

For that ceiling the [v2 error budget](r37-independent-audit-2026-12-18.md#42-what-would-have-to-improve-to-reach-094) put perfect IDs alone at about +2.8 pooled points, perfect placements alone at about +2.8 and perfect container information alone at about +2.5 in separate replacements. These are counterfactual scores from that audit, nonadditive and reference-version dependent. The score heavily weights categories and links. A long description can lose many tokens at a modest score cost. Keep both field fidelity and the composite in view.

## 3. IDs — the first number is often right

### What changed and where it fails

In the common 120, among 214 singleton roles, the model supplied too many IDs 6 → 41 → 44 times. In 1 → 31 → 33 overfilled roles the first typed value was already correct. Classify each overfilled list once in the following order.

| First applicable observation | v2 | 130 | 195 |
|---|---:|---:|---:|
| Contains a different party's distinct reference value | 3 | 18 | 19 |
| Otherwise all normalized values equal the owner's true value | 2 | 8 | 15 |
| Otherwise all normalized values occur in OCR | 1 | 14 | 10 |
| Remaining | 0 | 1 | 0 |

An OCR hit can be inside another identifier. This separates output failure modes. Which occurrence the model attended to remains unknown. Across all parseable outputs there are 0 → 9 → 10 bills with an exact duplicate ID schema violation. Among 9 and 11 repeated typed pairs at 130 and 195, only 3 and 6 have two standalone occurrences. Seven and eight values respectively also occur at the start of a 19-digit run. Counting normalized substrings as independent corroboration is dangerous.

I repeated the [stop-after-one probe](r37-v3plus-fix-audit-2026-12-18.md#can-it-stop-after-the-correct-first-identifier). Duplicate the first object or truncate after the first in an alternative compact serialization, find the first token that differs and compare that token to the correct one. The alternative is never fed to the model. In this run the error counts on real singletons are 6 → 63 → 61 of 261 (two ties at 195). Real multiple-ID errors go 31 → 19 → 18 of 39. Held-out synthetic errors are respectively 0 → 2 → 3 of 117 and 21 → 5 → 5 of 46. **The model recovered more multiple-ID cases at a high cost in singleton precision.** A one-ID cap would fail the other side of the test. The complete-reference pass changes the step 130 Held multiple error count from six in the earlier shortened-prefix probe to five here. Both comparisons tell the same story.

This aligns with two different issues in training.

- **Label generation.** The [sampler](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L818) raised multiple IDs among ID-bearing roles from 265/2,966 to 283/1,229, with 77 triples. Real here has 39/300 including five triples. Of 19 real roles with overlapping values, 18 still lack a matching role, type multiset and overlap state in v3+. A repeated value under a different legitimate type, a derived number, a repeated mention and a new independent number are four different situations. [Earlier support test and examples](r37-v3plus-fix-audit-2026-12-18.md#4-parties-and-attribution).
- **Rendering.** [The cargo role dictionary and loop](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L5887) enumerate shipper, consignee, notify, then forwarding agent. [The per-ID loop](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L5923) emits one role's group at a time into the description or rider [here](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L6007). Individual captions and placements vary. The order of those groups is highly predictable in the accepted OCR.

### How I isolated order

Take bills with just one shipper ID and one consignee ID, no other IDs. Look for each literal with case-insensitive alphanumeric boundaries in different regions on the same page at most four native indices apart. Count whether one or both orders occur. This scan does not require specific captions.

| Nearby order observed at least once | Shipper first only | Consignee first only | Both | Neither |
|---|---:|---:|---:|---:|
| v2 | 355 | 0 | 0 | 81 |
| v3+ | 99 | 0 | 0 | 19 |
| v3+ Egypt-bound subset | 24 | 0 | 0 | 5 |
| Real | 8 | 28 | 3 | 12 |

Of the 28 real consignee-first-only bills, 21 yield valid JSON at all checkpoints. On their 42 parties, exact singleton lists fall 40 → 24 → 25. Overfilled lists rise 0 → 11 → 14. In Val[22] page zero regions 89–90 present importer then exporter. At 195 both parties get both IDs. v2 can succeed on this order despite the same training gap. **Fixed order alone cannot explain the regression.**

For the next test allow multiple IDs and the first notify party as the importer. Require distinct normalized values. Prefer a region containing `EXPORTER` with a literal shipper ID and a region containing `IMPORTER` with the consignee or notify ID. Break ties by closest region indices and then scan order. Of 78 real bills with some nearby pair, 50 meet this stricter caption rule. Forty-one selected pairs have the importer first. On training data the exporter is first in 267/267 v2 and 119/119 v3+ selected pairs, also 17/17 held. A bill can have more than one candidate pair. Take just one per bill.

Of the resulting 100 real owner decisions, 83 are singletons across 48 bills. Keep the same target, first ID and prefix in each comparison. Test the following interventions only on the two selected regions. Each cell counts wrong singleton continuation preferences out of 83.

| Input variant | v2 | 130 | 195 |
|---|---:|---:|---:|
| Unchanged | 2 | 28 | 30 |
| Exchange coordinates alone, keep text sequence | 1 | 29 | 28 |
| Exchange texts at fixed boxes | 13 | 26 | 28 |
| Exchange whole regions including boxes in encoder sequence | 12 | 25 | 27 |
| Prefix both captions with `REFERENCE - ` | 7 | 18 | 34 |
| Add the correct party role before each caption | 0 | 7 | 12 |
| Substitute the correct role for EXPORTER / IMPORTER | 1 | 6 | 12 |

Reordering both regions together preserves each line's association with its original box while perturbing native order. For each owner, compare the version where that owner's evidence appears first against the version where it appears last. Errors are **13 vs 1**, **37 vs 16**, **42 vs 15** respectively. At 130 that difference is 25.3 points [12.5, 37.9] and at 195 it is 32.5 [18.8, 45.9]. At 130 exchanging just texts moves consignee errors 11 → 4 of 39 but shipper errors 15 → 21 of 37. Moving only boxes changes very little. Reversing the file order globally would just move errors around. On held synthetic singletons in strict pairs the whole-region exchange changes 0 → 5 errors of 21 at 130 and 1 → 7 at 195. This effect can be tested synthetically before training on more bills.

**Owner cues help beyond an arbitrary prefix.** The exact owner prefixes were `SHIPPER - ` and either `CONSIGNEE - ` or `NOTIFY PARTY - `. At 130 this corrects 21 decisions, breaks none and reduces errors by 25.3 points [15.9, 35.6]. Val goes 16 → 5 of 46, Ext 12 → 2 of 37. At 195 it corrects 18, breaks none and reduces errors by 21.7 points [13.1, 31.1]. Requiring margins to cross from below −0.25 to above +0.25 still leaves 19 and 16 recoveries. Relative to the generic prefix the improvement is 13.3 points [7.1, 20.2] and 26.5 [17.4, 35.7]. One generic-prefix decision at 130 ties.

At 130 repeating EXPORTER and IMPORTER already reduces the error count to 10. Conflicting CONSIGNEE and SHIPPER prefixes give 22, with 18 recoveries but 12 newly wrong. Salience and formatting matter too. Adding the correct roles moves premature stops on the **17 true multiples** from 13 to 12 at 130 and 12 to 13 at 195. The edit is diagnostic and supplies information from gold. It cannot be used to assign an unknown owner in service. The learning target is robustness to naturally differing captions *and* opposite orders, with the original correct ownership.

### Free generation with owner and neutral prefixes

I reran step 130 on all 50 selected real bills, each unchanged, with explicit correct prefixes and with generic prefixes, in the same batch for each triple. This time the model generated its own sequence from the start with **no answer prefix**. R35 constrained greedy decode, repetition guard, 544 new tokens, groups of six bills followed by two for the longest inputs, sorted by approximate joined OCR length. Decode the first complete `parties` value with `JSONDecoder.raw_decode`. Compare the multiset of (uppercased type, uppercased literal value) in each selected role and index, respecting duplicates. Missing or incomplete counts as wrong. This is a prefix test, with no assertion about the rest of the answer.

| Real, same selected role | Original | Generic prefix | Explicit owner |
|---|---:|---:|---:|
| Exact singleton typed list | **44/83** | 52/83 | **73/83** |
| Val / Ext components | 26/46 · 18/37 | 28/46 · 24/37 | 39/46 · 34/37 |
| Singleton values exact ignoring type | 45/83 | 56/83 | 75/83 |
| Too many IDs on singleton | 23 | 15 | 7 |
| No ID on singleton | 13 | 11 | 1 |
| First singleton item right, extras allowed | 62 | 62 | 79 |
| Exact multiple typed list | 0/17 | 0/17 | 0/17 |
| Exact multiple values ignoring type | 2/17 | 2/17 | 4/17 |

Explicit hints recover 29 singleton lists with zero losses, **+34.9 points [23.0, 47.6]** relative to the unchanged input and **+25.3 [15.1, 36.5]** relative to generic. These results include a change in finding the first item, beyond just learning to stop. One unmodified prefix at Ext[53] is incomplete. Both affected roles are multiples. The conclusion on singletons is identical restricting to 49 fully comparable bills. In the 17 multiples, nine have overlapping values. Even with the hint, the model supplies too few items on six of those nine and six of the other eight. One caption per owner does not resolve every type and mention in the block. The test only marked the selected two regions.

On 45/50 bills the original rerun exactly matches the saved `parties` object. One more bill fails prefix parsing in both. Batch composition and decoding conditions can affect individual generations. All treatment comparisons above use the fresh paired baseline. Across the 100 owners, exact name goes 80 → 82 and exact address 60/99 → 63/99 with the explicit hint. The effect is concentrated on IDs. This **oracle intervention on a selected group** borrows the correct owner from the reference. Its gain is specific to these lists. Production OCR would have to resolve ownership from the document itself.

### Can a repeated number explain it instead?

A quick normalized substring scan finds 170/261 real singleton values twice or more versus 427/946 v3+ and 1,292/2,701 v2. At 130 the real error rates are 42/170 vs 21/91 where the value occurs once. Even among captioned pairs the split is 19/57 vs 9/26. The effect survives having just one occurrence. Repetition can explain some exact duplicates, but treating every substring as another mention is misleading.

The [ACID generation branch](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L2784) embeds an Egyptian importer's nine digits in a shipment declaration, while [the reference instructions](../src/document_ocr/labeling_agents/r35_validation_gold.py#L1281) explicitly exclude the 19-digit shipment ID. As a sensitivity check, a singleton consignee ID occurring as the first nine digits of a 19-digit run appears in 161/957 v2, 58/349 v3+ and 101/110 real consignee singletons. Much of that difference can reasonably reflect geography.

I tested whether the shared digits by themselves drive overfilling. Require a nine-digit singleton on consignee or notify[0], the same nine digits printed as a separate bounded literal somewhere, and a 19-digit run starting with them in one region. There are 128 role decisions on 108 bills. Perturb all matching 19-digit runs in place. Change the first nine digits, change the last four as a control, or replace all 19 with Xs. For digit changes map digit d to ((d+4) mod 9)+1 for nonzero digits and 0 to 3. This deliberately breaks consistency in the prefix variant, so it tests sensitivity to the overlap and is unsuitable for training. At 130 wrong continuations are 24 originally, 23 after breaking the shared prefix, 27 under the suffix control and 23 with masking. At 195 they are 28, 33, 29 and 35. No ties. Destroying the overlap fails to recover the decision reliably. The prefix is not a sufficient explanation for overfilling.

**Desired behavior.** Use the owner indicated by the document including bank and order cases. Treat repeated mentions of one typed fact under one party as one answer. A different legitimate type can be required even with overlapping digits. A shipment declaration cannot justify adding another party ID. Use the same values and typography in matched examples where the second item is (i) another party's, (ii) an independent second type of the same party, (iii) a repeat, or (iv) a non-target shipment reference. Change the answer only when the evidence changes. Vary order in both directions inside each supported form. Use the normal labeling policy for the output order, with a specific test for identical facts under reordered mentions.

## 4. Where copying stops

### Localization at the token level

I examined the decoder's token choices with each reference prefix supplied. For every token in the reference compact answer I recorded its negative log probability and whether the model's unrestricted first choice was that token. The true prefix prevents a previous bad prediction from contaminating this measurement. Mean total loss at 130 is 93.42 nats per real document vs 23.96 on Held, with per-token means 0.116 vs 0.030. Even v2 gives 83.34 vs 27.38 per document on those same panels. The difference is spread across fields. It is not well described as a model forgetting the closing brace.

| Selected values at 130 | Real nats / bill | Held nats / bill |
|---|---:|---:|
| Goods description | 9.42 | 1.24 |
| Party addresses excluding delivery agent | 9.36 | 2.27 |
| Other party values grouped as contact and related details | 7.64 | 1.51 |
| Delivery agent values excluding IDs | 6.54 | 1.05 |
| Marks | 6.37 | 0.82 |
| Party ID values excluding type | 5.16 | 0.65 |
| Party ID types | 2.61 | 0.76 |
| End of sequence | 0.01 | 0.01 |

To reproduce, use the checkpoint tokenizer offsets and `label_json_char_spans` in the external benchmark script. Assign each token the majority non-syntax span label it touches, otherwise syntax. Split keys from values, take ID paths first, then delivery agent, then other parties by name, address or remaining value. Tokens can cross a value boundary, including the punctuation that starts a new object. These losses depend on lengths and optional-field frequencies. They are neither independent nor composite F1 weights. Low forced EOS loss says little about what happens after an earlier wrong free token.

For a narrower copy test, locate the quoted JSON values for party names and addresses, goods descriptions, marks and carrier name. At each token start inside such a string, take the last five normalized characters on the left and the next four starting **at** the token. Look for those nine characters in OCR. Use the first applicable class below. This tests where answer continuations are available. No assumption about attention weights is needed.

| Location of nine-character window | Real v2 wrong top token | Real 130 | Real 195 | Held 130 |
|---|---:|---:|---:|---:|
| In one region somewhere | 77/13,230 | 94/13,230 (0.71%) | 90/13,230 | 6/7,436 |
| Only after concatenating consecutive regions | 104/2,367 | 136/2,367 (5.75%) | 119/2,367 | 9/921 |
| Both pieces individually found, never together | 141/787 | 159/787 (20.2%) | 149/787 | 27/454 |

Keep short starts and ends, closing tokens, and windows with a missing half in separate bins. The final row is a proxy for interruptions. Common substrings can match unrelated occurrences. Normalization removes punctuation, OCR can alter characters, and the target may omit intervening material by policy. No unique alignment is implied. Across all these strings including the other bins, 130 has 777/24,937 wrong tokens on real and 82/13,803 on Held. Only 15 of the 777 differ solely by token case.

The nature of the mistakes differs by field. Party names give 7/2,370 local errors and **28/134** across the other two rows. On **27 of those 28 errors** the model prefers a token containing a quotation mark, consistent with closing the name. Description gives 21/2,085 local, 50/663 across adjacent regions and 69/195 across separated pieces. For marks, 68 of 139 errors occur near the start and 41 on the close. This argues for testing both choosing the right block and knowing its extent.

### The generator leaves a recognizable line break

The [name helper](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L1898) greedily fills at most two lines. [The call site](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L2039) chooses 38–52 characters. The [address helper](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L1855) uses a related rule including punctuation and a 28–42 character width. I tested whether *any* of the 15 choices for each field can explain the actual region boundaries.

Use shipper and consignee with a name and address of at least six normalized characters each. On the first page find the first six in one region. From the earliest successful start consume the remaining text and append subsequent whole regions when they continue the normalized answer, skipping unrelated regions up to 24 indices after the start. Exclude cases with surplus alphanumerics before or after the located value. Compare the sequence of normalized matched regions against each possible helper output. This selects clean recoverable examples and underrepresents complex failures.

| Source | Wrapped names reproducible | Wrapped addresses reproducible | Wrapped address first region ends in comma |
|---|---:|---:|---:|
| Real | 7/28 | 46/187 | 18.2% |
| R34 real | 63/178 | 233/757 | 16.2% |
| R34 reflow | 427/2,876 | 1,785/16,771 | 19.8% |
| R34 Flow/inpaint | 212/836 | 1,001/10,441 | 19.9% |
| v2 | 417/440 | 2,099/2,151 | 45.8% |
| v3+ | 175/179 | 830/850 | 48.8% |
| v3+ Egypt-bound | 47/47 | 161/168 | 47.0% |

This is more specific than having too few commas or different string lengths. Any comma anywhere in the corresponding address occurs in 68.4% real, 68.5% v2 and 68.8% v3+. For wrapped names of length 38–53, the first region ends at 32 characters or earlier on 8/11 real, 68/93 R34 real, 731/899 reflow and 213/300 Flow vs 38/330 v2 and 15/141 v3+. Searching widths 8–79 after inspection reproduces 24/28 real name wraps. It shows the current rule is restrictive. A useful distribution would depend on the block and typography.

Natural predictions show a corresponding issue. On 19 common parseable name cases outside the helper's support, exact name recovery is 8 → 8 → 9 and both name and address are correct 5 → 5 → 6. On 194 localized single-region names, 181 → 184 → 183 are correct. Across 30 jointly parseable multiline cases all three runs stop at the first region in the same nine cases. On the 92 Val roles with comparable references in the historical comparison, the saved R34 production output gets both fields on 8/11 multiline roles and 67/81 singles. R37 gets 2/11 at each checkpoint and 63 → 58 → 61 of 81 singles. The historical comparison has different training exposure and decoding. The controlled test below holds much more fixed.

### Make and remove the boundary on the same name

I tested whether the model would close the name at a particular space. Take a shipper or consignee with an address, name length at least 18, no double space. Require literal case-sensitive matching on page zero. Serialize the true target and a diagnostic version with that name ending at the chosen space. At their first differing token require a quote in the stop token and compare the true continuation against closure. Use the same target prefix for all input variants, cropped just beyond this comparison. All references are checked against the collator's sequence.

**Introducing a split.** Start with one region exactly equal to the full name and no other such region there. Cut at the space closest to 55% of the name length, leaving at least ten characters on the left and at least five and two words on the right. All 99 eligible real cuts are at or before character 32. Split into two consecutive regions. Either put them side by side in proportional sub-boxes of the original, or place the pieces left-aligned in the upper and lower halves of that box with widths proportional to length. Both change region tokenization and geometry. No words are changed.

| Checkpoint and panel | Original prefers premature close | Side by side | Two lines |
|---|---:|---:|---:|
| v2 real | 0/99 | 32/99 | 21/99 |
| 130 real | 0/99 | 34/99 | 31/99 |
| 195 real | 0/99 | 36/99 | 29/99 |
| 130 Held | 0/71 | 10/71 | 10/71 |
| R34 final adapter, matched Val | 0/31 | 4/31 | 3/31 |
| v2 matched Val | 0/31 | 9/31 | 6/31 |
| 130 matched Val | 0/31 | 10/31 | 10/31 |
| 195 matched Val | 0/31 | 10/31 | 8/31 |

For 130 the real two-line increase is 31.3 points [23.0, 40.4] across 81 bills. The median correct-minus-stop logit margin falls by 12.88. The matched Val increase above R34 is 22.6 points [6.2, 40.0] at 130. At v2 and 195 the corresponding differences are 9.7 [−3.2, 24.1] and 16.1 [0, 32.3]. R34 uses its own task, earlier canonical references, verified identical page records, the same name, and its own spatial configuration from `artifacts/kie-training/r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2/final-adapter`. Decoder histories differ between schemas. The difference measures robustness to a particular stress test. The donor-training effect alone is unidentified.

**Removing a naturally occurring split.** Require no exact full-name region and a unique pair of regions up to six indices apart whose literal concatenation with one space equals the gold name. Put the complete name in the first region. Remove the second region, or separately keep its box and blank its text. Among the 20 eligible real roles the original preference is wrong 6 → 7 → 6 times. It drops to **zero in all three models under either edit**. At 130 the median margin improves by 8.81 logits on removal. The reduction is 35 points [15, 55]. The seven changed comparisons are Val[5], [26], [40] and Ext[11], [39], [76], [84]. On Held, 130 is wrong only once in 26 before the join, zero after it. Thirteen of the 20 real first lines are at most 32 characters vs two of 26 Held. The edits shorten the region sequence or empty a region, remove a separation and relocate some text. They do not isolate one spatial feature from all other changes.

I also ran fresh **free generation** on the same 20 real names at step 130. The baseline and join were in the same constrained greedy batch (eight bills at a time, then three and one, sorted by joined text token count, 560 new tokens). No reference prefix. Every `parties` value parsed. Exact case-insensitive name recovery rose **12/20 → 18/20**, with six wins and no losses. Exact address went 8 → 9 and both fields 7 → 9. The name recoveries were Val[3], [5], [26], [40], Ext[11] and [84]. Val[55] lost a correct address. Ext[39] already had the right name under free decoding although its forced comparison favored early stopping. This is tangible evidence of sensitivity to the boundary, and also a warning against treating a forced token flip as a whole-party correction. A serving heuristic would have to find these boundaries without access to the gold-selected matches used here.

**What should change.** A title plus a long name should sometimes break early because of column width, alignment, a neighboring block, typography or a natural corporate suffix. A short name can also wrap. Sometimes Paddle will split a single line or join the start of the address. Make the simulator capable of that variety and let real OCR establish the observed boundaries. Pair cases where the next line completes the company with cases where it starts an address or another party, keeping similar indentation and line lengths in both. Measure exact name, address, both together, early close and spill into address. Indiscriminate concatenation would help on this selected positive test while merging unrelated fields elsewhere. [The earlier same-region results](r37-v3plus-fix-audit-2026-12-18.md#copy-boundaries-repetition-and-omission) show why the opposite examples are essential.

## 5. Headers, fill text and delivery agents

### What is genuinely distinctive

The [earlier audit](r37-v3plus-fix-audit-2026-12-18.md#a-second-look-at-realism) found perfect real/synthetic text separation under the existing screen. A discriminator can do that without learning anything about extraction. I traced one particularly strong correlation, then asked whether the extractor actually reacts.

- [Jinja lines 233–241](../src/document_ocr/synthesis/direct_layout/engines/jinja_template_engine.py#L233) count delivery-agent lines. The count enters the layout budget. [Lines 440–455](../src/document_ocr/synthesis/direct_layout/engines/jinja_template_engine.py#L440) suppress the lower clause when this count reaches four. [Lines 538–557](../src/document_ocr/synthesis/direct_layout/engines/jinja_template_engine.py#L538) allow fewer extra disclaimers for four to five lines, none from six. The particular local-office distractor there is mutually exclusive with delivery text. A separate [large-carrier HQ](../src/document_ocr/synthesis/direct_layout/engines/large_carrier_profiles.py#L784) can coexist with it. These are different blocks.
- Let K count distinct hits of the first 42 normalized characters of each string in the four lower clauses and six extra clauses at lines 445–448 and 547–552. Search the normalized, joined page-zero regions. Score having a delivery agent by **smaller K**. AUC is the fraction of positive-negative pairs correctly ranked with ties counting half.
- For heading counts I used a broader standalone-region match than the earlier renderer inventory. The exact expression is in §9. A match means there is a caption, with no assertion that a party occupies a slot.

| Sample | Two or more clause hits when agent present | Same when absent | AUC for presence using −K |
|---|---:|---:|---:|
| v2 | 171/706 | 592/782 | 0.784 |
| v3+ | 84/297 | 260/327 | 0.787 |
| Held | 14/38 | 33/51 | 0.673 |
| R34 real | 0/286 | 0/314 | 0.620 |
| Real | 0/91 | 0/58 | 0.561 |

For first matched captions at upper right on page zero (left edge ≥45% width, top <44% height), the v3+ subset has two or more clause hits on 9/70 positives and 39/47 negatives. AUC is 0.884 there, 0.878 in v2. Even comparing positives against negatives only within the same Jinja ID and page count gives concordance 0.8875 on 40 pairs in 12 strata for v3+ and 0.911 on 197 pairs in 33 strata for v2. These pairs reuse bills. This is a strong synthetic shortcut available to a learner and present before the regression.

### What changes the actual model

The forced agent probe removes a true delivery agent or appends a minimal object with a name in a diagnostic alternative. It compares only the first differing token under the gold prefix, sometimes punctuation. It is not a calibrated probability of presence. With full target lengths at v2, 130, 195 the real positive errors are 5, 36, 24 of 91 with 0, 1, 4 ties, and negative errors are 5, 23, 15 of 58 with 0, 1, 0 ties.

**Filler test.** At 130 I appended two new page-zero regions with the exact generator clauses on lines 547 and 550. For the control I appended the same boxes containing two paraphrases. They take 25 and 23 tokens individually in both versions. All 149 real and all 89 Held inputs grew by exactly 50 tokens in each arm. The two variants have identical layout and preserve all previous regions. The clauses include a B/L reference, so I also restricted to the 117 real B/L targets.

| Forced decision at 130 | Original wrong | Paraphrases | Stock clauses |
|---|---:|---:|---:|
| Real agent present / 91 | 36 | 35 | 35 |
| Real agent absent / 58 | 23 | 23 | 23 |
| Real B/L only, present / 72 | 30 | 30 | 30 |
| Real B/L only, absent / 45 | 18 | 18 | 18 |
| Held agent present / 38 | 10 | 10 | 10 |
| Held agent absent / 51 | 27 | 27 | 28 |
| Real singleton ID / 261 | 63 | 61 | 63 |
| Real multiple IDs / 39 | 19 | 19 | 19 |

Between the two filler versions **zero real agent decisions cross the strict wrong threshold**. One tie on each side under paraphrases resolves under the original clauses. Median change in signed agent margin is zero. This weakens the case for rewriting stock legal wording as the first intervention. It does not test the original placement of every clause, office distractors, long interposed pages, layout displacement during rendering, or all effects on free generation.

**Heading test.** The broad pattern matches 86/91 real positives and 3/58 negatives, 290/297 v3+ positives and 99/327 negatives, 38/38 and 20/51 Held. Change all such heading regions while preserving their boxes. For comparison at 130, erase the first other available standalone shipper, consignee, notify party, port of loading or port of discharge title on that page instead. In 11 of the 86 real positives that comparison leaves input IDs unchanged.

| Wrong agent preference among 86 real positives with recognized heading | v2 | 130 | 195 |
|---|---:|---:|---:|
| Original | 5 | 33 | 23 |
| Blank heading, preserve region | 53 | 41 | 46 |
| Replace with `FOR DELIVERY PLEASE CONTACT` | 4 | 33 | 28 |
| Replace with `DELIVERY AGENT` | — | 32 | — |
| Erase another title | — | 33 | — |

At v2, blanking the heading lowers median margin by 3.71 logits. At 130 it lowers it by only 0.03 and at 195 by 0.69. At 130 on Held the wrong count rises 10 → 19 of 38 when blanked. A meaningful heading helps. There is little evidence that giving all real bills familiar wording would solve the current error. The model also needs to decide whether there is an answer in the indicated area and where it ends.

### The more plausible agent difficulties

**A blank box and an occupied box have different support.** In the upper-right subset just defined, the positive / negative counts are 200/107 v2, 70/47 v3+, 9/12 Held, 118/3 historical real and 55/1 Real. [The sampler](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L3273) requests empty agent boxes on 30% of negatives. [Jinja](../src/document_ocr/synthesis/direct_layout/engines/jinja_template_engine.py#L698) also receives the caption independently. Among 307 negative v3+ Jinja records, 29 are flagged empty and exhibit a heading, 70 show a matching heading without that flag and 208 show neither. The other 20 negatives have no match. The [pre-template metadata](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L7783) describes requests. For example, 33 of 71 Jinja positives flagged `da_footer_mode` actually have their first matching heading above 44% of page-zero height. Measure the final text and location.

On 147/149 complete `parties` prefixes at 195 the model misses 17 of 90 agents and invents 13 of 57. All 17 misses have a recognizable heading. On nine false positives the first up to 12 normalized agent-name characters occur in a reference party or carrier name. In an exploratory upper-right band at 30–45% page height it misses 8/18 vs 9/72 outside. v2 misses 3/18 vs 0/72 on its full positive sample. Only two v3+ training positives and three negatives have a first caption in that band. Reused forms and a band chosen after inspection limit this comparison.

**Names are also too diagnostic.** A standalone word AGENCY, PORT or SERVICES appears in 575/706 v2 and 238/297 v3+ agent names (47/56 Egypt and 145/178 UAE), 26/38 Held, 97/286 historical real, 28/91 Real. Compare [linguistic instructions](../src/document_ocr/synthesis/direct_layout/r35_llm_linguistics.py#L633) and [subsidiary templates](../src/document_ocr/synthesis/direct_layout/engines/large_carrier_profiles.py#L807). This is a label-content mismatch worth testing. There is no direct causal estimate here for those three words.

**The smaller run also lost comparisons within a form.** Among rows with a Jinja ID and matched caption, the fraction whose training template has both positive and negative examples falls from 658/864 to 208/361. For boutique it is 212/389 → 45/162. Just 2/22 Held boutique caption rows have both states in training under their Jinja ID, vs 27/31 large-carrier. I used 500 v2 draws without replacement of 312 boutique and 312 large-carrier records, Python `random.Random(736)`, boutique first in file order within each pool. Median coverage on the resulting smaller samples is 58.6% with 2.5–97.5 percentiles of 51.7–65.2%. Actual v3+ is 57.6%. Boutique gives 31.2% [22.2, 40.2] against 27.8% observed, large-carrier 81.6% [70.2, 89.8] against 81.9%. Size alone can produce this decline in contrast availability. The simulation measures coverage only. A template ID need not imply identical slot location.

**Desired behavior.** Within the same form, slot and caption family, vary occupied, genuinely empty and unrelated local office. Retain the same legal text and nearby carrier or forwarder in some examples, change only that text in others, and ensure the visible evidence resolves the role. Include local companies without agency terms and plausible non-agents with them. Use a range of slot positions supported by the form. Make sure space management can change density without encoding the answer automatically. A blanket increase in agent prevalence or a forced uniform heading cannot solve both false positives and misses.

## 6. Cargo — which number, which column, which row

### One concrete formatting conflict

The [measure formatter](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L2511) returns a unit on the European decimal-comma path even when joined without a space. The bare-under-header branch at line 2549 is reached on a different path. The [style selection](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L3185) and [table rendering](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L4724) therefore give poor coverage of bare decimal-comma measurements under a column heading. A [package count](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L1634) can be a bare comma-grouped integer.

I looked for an isolated OCR region that could also be read as a grouped integer. Require digits, a comma and three digits. After removing the comma, the string must exactly equal the ordinary integer representation of the rounded gold cubic metres times 1,000. The signature occurs on 5/94 volume-bearing real bills, 4/364 historical real, 3/950 v2 and 1/365 v3+. In that one v3+ case (`P1_0523`) the HTML contains two `14,800CBM` occurrences. OCR separates the unit. Distinguish the renderer's intended text from what Paddle actually emits.

At 195 three of the five real bills parse and **all three treat the volume digits as a package quantity**. The mistaken quantity also goes into the placement. V12, V31 and V43 have right-hand volume entries `3,741`, `5,590` and `1,569`. The true quantities are 3 pallets, 10 cases and 1 pallet. V31 also extracts 5.59 cubic metres, using the same evidence twice for different meanings. V13 and V34 fail full decoding. This exact confusion was absent in the earlier two sets of saved predictions. The sample is small and the examples share layout traits. A separate numeric check allowing leading zeroes also finds V80, `0,020`. It fails the integer-string test (`0020` differs from `20`). All three saved generations get its single package and placement correct but omit the volume. Including that different form makes six observed bills, four parseable at 195 and three with this confusion.

**Free generation at 195.** I reran all five bills satisfying the integer-string test unchanged and with three variants each. For every region whose stripped text equals the gold volume formatted with three decimal places and a comma, change only that region to use a decimal point, or append ` CBM`, or append ` NO` as a deliberately ambiguous perturbation. Preserve boxes, other numbers and column labels. Group V12, V13, V31 together, then V34, V43, all variants together per group. Use constrained greedy generation from the start with a 1,600-new-token cap. The three original confusions reproduce and the two other originals fail parsing.

| Bill | Original shipment count / link | Dot instead of comma | Comma with CBM | Comma with NO |
|---|---|---|---|---|
| V12 | 3,741 / 3,741 | 3 / 3, correct volume | 3 / 3, volume becomes 3,741 m³ | 3 / 3, volume missing |
| V31 | 5,590 / 5,590 | absent / 10, family PIECE | absent / 10, family CASE | malformed |
| V43 | 1,569 / 1,569 | 1 / 1, correct volume | 1 / 1, correct volume | 1,569 / 1,569 |

Both the point and CBM variants restore **three of three row quantities**. The point gives all three correct volumes. V31 still omits the shipment quantity. V13 parses only under the point variant and then gives a spurious 1,564,000 package count. V34 remains malformed throughout. `NO` has its own meaning and is not a neutral control. These diagnostic rewrites hold the intended numeric value fixed. The locale of an unknown number would need to be inferred from its context. Blanket comma replacement would corrupt legitimate thousands. V12 illustrates how moving evidence out of the wrong slot can still leave the amount wrong by a factor of a thousand.

Generate both numeric conventions, with a value under a heading, with the unit in the same or a separate region, and with an actual count sharing the same digit pattern elsewhere. Use consistent conventions within a printed block. Allow different conventions across independently authored blocks when unambiguous. Check the value, unit, shipment scope, package family and row association jointly.

### Package units, marks and the start of the description

- In 120 common bills, exact ordered package-family lists including missing entries give 102 → 94 → 88, while exact ordered quantities give 90 → 96 → 89. Supplying quantity without family occurs on 0 → 7 → 13 bills. The one corresponding reference case, V69, is missed by all three. Teaching absence without a reliable distinction from a visible noun has costs.
- Search within one OCR region case-insensitively for a count, whitespace and PACKAGE, PALLET, BUNDLE, DRUM, BAG, CARTON or CASE followed by optional whitespace and literal `(S)`. Hits occur on 21/149 Real, 68/600 historical real, 1,656/11,052 reflow and 1,008/6,493 Flow. **No hits in either R37 training pool.** See [noun selection](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L1649) and [composition](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L5560). On eight real bills the suffix also contains the first ten normalized characters of the answer description. Seven have common valid outputs. Exact family lists there go 6 → 3 → 3, descriptions 2 → 0 → 0. In V06 `1 Pallet(s) MINING EQUIPMENT` shares a row with a mark. Both new checkpoints choose the mark for description. The proper behavior extracts a pallet and starts the description after the package expression.
- Exact descriptions across the common 120 go 78 → 73 → 70. Compare marks as an uppercased, trimmed multiset. TP/FP/FN are 69/42/87 → 64/59/92 → 64/53/92. False marks of at least six normalized characters contained in the true description rise 2 → 14 → 13. Real marks and descriptions can legitimately overlap (6/149 here, also 11/624 training). A rule deleting every overlap would damage correct answers.
- The [linguistic prompt](../src/document_ocr/synthesis/direct_layout/r35_llm_linguistics.py#L626) keeps shipment totals out of the generated commodity lines. That is sensible for the semantic value. The renderer must still sometimes **print** the count, unit and description together in one OCR region. Test punctuation, abbreviations, indentation and an adjacent competing marks column using the same goods. A separate goods description in the target should not force a separate visual region.

**Reference-writing issue.** Nine Ext descriptions (V02, V25, V26, V33, V51, V81, V83, V85, V86) contain 50 semicolons. None has a corresponding OCR separator with the same six normalized characters on both sides, compared with 32/39 v3+ and 86/109 v2. See [R35 description guidance](../src/document_ocr/label_schemas/bill_of_lading_r35.py#L487), `r35_llm_linguistics.py` lines 1548 and 2021 and [rendering](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L5411). Check these against the physical line-join policy. A punctuation probe can miss OCR damage. Treat the cases as adjudication candidates. Replacing just the unsupported separators with spaces recovers exact description on V33, V83 and V85 for v2, V83 for both newer checkpoints. This is real scoring friction and small compared with the overall gap. No reference was edited.

**Historical familiarity check.** Full normalized gold descriptions already occur as historical real training descriptions for 13/60 Val and 6/89 Ext. Only three evaluation rows have a matching v2 description, all FRESH APPLES, and none matches v3+. On 52 common Val bills compare historical R34 `predictions/validation.jsonl` by document ID with today's reference and R37 results. Exact uppercased description on the 12 familiar examples is 11 → 10 → 10 → 10 from R34 through the three R37 runs. On the other 40 it is 25 → 19 → 20 → 20. Simple memorization of the entire answer does not account for the difference. Form familiarity, related text, decoding and the amount of training still differ.

## 7. Equipment, long interruptions and incomplete answers

### Missing rows often disappear from both lists

On 19 step-195 parseable bills with at least six gold containers, 27 of 211 reference placement IDs are absent from predicted placements. **Twenty-five of those 27 are also absent from the predicted parent equipment list.** Only two have a parent and no corresponding link. Tuning just the relation scorer or repairing pointers to existing parents would leave almost all of these misses in place.

| Ext case | Observed structure | Step 195 | Reference relation FP + FN after alignment |
|---|---|---|---:|
| V23 | Two equipment runs of seven and six separated by carriage terms | Last six placements missing | 12 |
| V27 | Six and three retained reference IDs across a terms page, also an invalid candidate | Last three missing | 8 |
| V15 | One dense table with 20 IDs and regular seven-region spacing | Consecutive rows 12–15 skipped | 8 |
| V19 | Ten IDs, then a second pass in a different order | Placements 1, 2, 8, 10 only, first two quantities exchanged | 16 |

Together they account for **19 of 27 missing IDs and 44 of 78 relation errors** on these 19 bills. In V19 the second order is 7, 6, 1, 2, 8, 3, 4, 9, 5, 10, numbering by first occurrence. Step 130 recovers all placements with the right quantities in that second order even while omitting three equipment parents. The [matcher](../src/document_ocr/training/metrics.py#L487) aligns before constructing the scored facts. A different sequence alone is not the measured failure.

On the same **16 bills parseable at all three steps** there are 184 reference placements. Missing IDs go 15 → 11 → 18, missing from both lists 15 → 7 → 16, quantity disagreements on retained IDs 8 → 26 → 9 and aligned relation FP+FN 44 → 72 → 54. Six incorrect quantity additions on Val[40] recur throughout. Sixteen quantity errors from V32 drive much of the 130 increase. This is a more appropriate trend comparison than taking each model's parseable group in isolation.

### The training tables differ in ways a document count misses

1. **Many IDs on one page.** All five real bills with at least 15 containers have 16–20 distinct gold IDs together on one page. Zero of six similarly large v3+ bills and zero of eight v2 bills do. The [sampler](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L1872) couples the count range to the preferred page count. See [the partition code](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L2875) and [page-zero handling](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L3364). The observed maximum is a property of these files. I did not establish a hard cap. V11, V15 and V21 have varying quantities, V32 and V59 have constant quantities. Both groups can fail.
2. **Repeated tables.** Find normalized ID occurrences in OCR order. Select exactly 2N occurrences for N containers where each consecutive half covers each ID once. This gives three cases in v3+ with maximum N=5, 17 in v2 with maximum N=4, 12 historical real with maximum N=14, and five on the real evaluation with maximum N=10. V19 is one of two permuted real examples. A second list can describe the same shipment in a different order.
3. **Large interruptions.** Require multiple containers and exactly one region hit per normalized gold ID. Of 48 real cases, the two largest intervening gaps are 365 regions (V23) and 278 (V27), then 99. Only those two have a whole ID-free page between groups. The [renderer does interpose terms](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L7890). In training 10/259 v3+ and 26/530 v2 have such an intervening page. The [19 December recount](r37-synthesis-root-causes-and-flow-2026-12-19.md#an-observable-cross-check-that-avoids-trusting-the-assigned-role) corrects the earlier v2 count of five, which covered only the dense pages. Two v3+ gaps exceed 150 regions. But the texts between the real ID groups amount to about 6,064 and 7,045 tokenizer tokens joined with spaces vs maxima around 4,903 v3+ and 4,828 v2 among 100-plus-region gaps. Counting pages hides both the distance and whether an interrupted group must resume.

V23 and V27 have 15,185 and 15,872 actual input tokens. Decoding the encoder sequence verifies the presence of all 13 and 9 gold IDs. At 195 all 13 preceding placements survive across the two documents and none of the nine subsequent ones. V23 loses the second group at all three checkpoints. The earlier V27 full generations are malformed.

### Move a page without shortening the input

Both bills have five pages. Number them from zero. On V23 the two equipment groups are on 2 and 4, with contract pages at 1 and 3. On V27 the first two equipment groups are on 0 and 2, also with contract pages at 1 and 3. I changed the order of whole pages, reindexed them sequentially and kept all remaining text and boxes. I also compared removing just the intervening contract page with removing just the other contract page. This is a control for input length. Neither discarded page contains a gold equipment ID.

At step 195 I ran full constrained greedy generation, 2,000 new tokens. Compare the number of exact (equipment ID, package quantity or absent) reference placements recovered as a multiset intersection. Inspect the parent list and canonical schema separately. At the point in the true sequence just after the first group, also compare continuing with ending the array by truncating the diagnostic alternative after seven or six items. The sign below is correct next token minus stop token, separately for the parent array and the placement array.

| Bill and order of original pages | Input tokens | Parent / link continuation margin | Exact reference placements in free output | Full schema |
|---|---:|---|---:|---|
| V23 original 01234 | 15,185 | −6.53 / −4.25 | 7/13 | pass |
| V23 move 01243 | 15,185 | +7.69 / +7.31 | **13/13** | pass |
| V23 remove between groups 0124 | 9,065 | +7.75 / +7.38 | **13/13** | pass |
| V23 remove other 0234 | 9,054 | −4.94 / −4.06 | 7/13 | pass |
| V23 remove both 024 | 2,934 | +8.00 / +7.50 | malformed at cap | fail |
| V27 original 01234 | 15,872 | −2.63 / +0.69 | 6/9 | fail |
| V27 move 02134 | 15,872 | −3.56 / +0.06 | 6/9 | fail |
| V27 remove between groups 0234 | 9,747 | −1.06 / +1.81 | 6/9 | fail |
| V27 remove other 0124 | 9,748 | −0.88 / +1.94 | 6/9 | fail |
| V27 remove both 024 | 3,623 | +3.56 / +4.63 | 0/9 | fail |

For V23, keeping exactly the same number of input tokens and moving the interruption restores **all six missing parents and all six placements with their right quantities**, without extras. Removing the intervening page recovers them too. Removing the other page leaves a slightly shorter document and still loses the same six. The original truncated manifest passes schema validation. At 130 the V23 forced margins move from −4.27 / −1.09 to +6.53 / +6.97 with the same page move. At v2 they move from +1.25 / +2.06 to +5.94 / +5.31. v2 can still fail free decoding despite a positive forced margin.

**Limits of this result.** The V23 intervention changes the relative gap and the absolute page of the second group. These tests demonstrate sensitivity to where the equipment is encountered. They cannot isolate the page embedding, distance or semantics of the intervening page. On V27 the first four arrangements retain the same six correct links, an additional invalid one, and only five correct parents. It has another difficulty involving a malformed ID. Moving the page is insufficient. Removing both contract pages produces a malformed V23 answer and a parseable V27 answer with no goods list, despite favorable forced preferences on the reference path. I first grouped original, moved and both-removed variants of both documents in one batch. I ran the four single-deletion controls in another batch and repeated the two shortest variants together without long neighbors. Their output strings were identical across batches. **There is no general page-deletion rule here.** Train and test the ability to resume a table across realistic interruptions, with dense uninterrupted and repeated-table controls.

### What is going wrong when a whole response fails

Among the 10 → 15 → 12 malformed saved R35 constrained generations, every one has recurring list content. These are 37 generations across model snapshots, with shared source bills. I compared the re-tokenized outputs (no special tokens) with [the repetition detector](../src/document_ocr/training/t5gemma2_inference.py#L135) and inspected the repeating enclosing arrays. The detector matches 7 → 6 → 7. The remaining 3 → 9 → 5 have 2,340–2,400 re-encoded tokens approaching the 2,400 budget with cyclic or repeated list members.

| Repeating structure | v2 | 130 | 195 |
|---|---:|---:|---:|
| Containers including nested seals | 3 | 7 | 2 |
| Placements | 2 | 1 | 0 |
| Whole goods objects | 1 | 1 | 3 |
| Party IDs | 1 | 4 | 1 |
| Marks | 3 | 2 | 5 |
| Phone numbers | 0 | 0 | 1 |

At 130 Ext[4] emits 107 placements with seven distinct IDs on a zero-container document. Ext[87] emits 42 container entries with three distinct IDs against two gold. Ext[79] emits 99 complete registration values with five distinct values. At 195 Ext[0] emits 63 container IDs against six, Ext[4] gives 26 descriptions against one, Ext[79] repeats one mark 21 times with no gold marks. Simply extending the length allowance would leave the repeated content in place. The saved text cannot establish the exact generation-time stopping reason. Capture the original token IDs and stop condition next time.

The seven 130 container-array failures lose 57 Ext relations and 526 field facts. Giving only these seven an impossibly perfect answer moves Ext from 0.7639 to 0.8218. At 195 five exact-suffix Ext failures alone lose 58 relation facts. The corresponding substitution moves 0.7661 to 0.8191. The affected structures change between training stages. The measurements localize a major score cost without establishing that one generator branch caused repetition.

Separate full parses with schema failures total 21 → 32 → 34. Equipment check failures on 12 → 16 → 16, absent equipment references on 4 → 4 → 1 and duplicate party ID violations on 0 → 9 → 10 jointly cover 16 → 26 → 27 of these parseable failures. A grammar is useful but cannot certify evidence or complete manifests. Duplicates should be assessed under the identity rule of each list. Repeated quantities in different rows can be entirely correct.

### Label correctness must precede expansion

The [v3+ renderer audit](r37-v3plus-fix-audit-2026-12-18.md#where-the-rendered-evidence-still-disagrees-with-supervision) has specific accepted case IDs and exact source paths. Among other examples, six of seven aggregate-only bills print shipment counts on rows, ten of 34 temperature-bearing bills lose the setpoint evidence and seven of 72 omitted freight arrangements acquire PREPAID entries. These are defects even if a small pilot cannot assign each a reliable F1 cost. Avoid making this supervision more frequent.

Keep a latent physical manifest separate from the observed OCR and the valid extracted subset. In all five [non-nested total discrepancies](r37-v3plus-fix-audit-2026-12-18.md#a-specific-missing-branch-explains-all-five-non-nested-differences) a malformed or checksum-failing equipment row explains the entire difference. Do not repair its ID or silently reduce a directly printed total. A valid independent occurrence may change the result. Test complete, partly legible and invalid sets, a mixture of quantified and unquantified valid rows, an explicit shipment total with no row quantities, and the reverse. Include different package levels with clear evidence of which level the placement uses. In all cases require the right complete parent set, exact row quantities or justified absence, and no fabricated relationship.

## 8. Which part to change and how to measure the next build

### My ranking by layer

| Layer | What I would change | What would persuade me it worked |
|---|---|---|
| Facts and answer generation | Derive related IDs, legal party ownership, manifest and units from one consistent transaction. Decide separately what is printed, what survives OCR and what the extraction policy permits. | Every field has local attributable evidence or an explicit allowed derivation. Both present and absent versions of each disputed fact pass targeted checks. |
| Writing and layout | Change order of whole role blocks, wrap and align by real space and line structure, vary interruptions and repeat order, and allow several labels or no label in one region. | Singletons remain single under order changes, true multiples stay complete, end-of-name errors fall without spilling into the address, and dense or repeated rows remain complete. |
| Header and filler choices | Keep meaningful titles and realistic negative blocks. Cross occupancy with caption, title location, office name, nearby contacts and legal density. Vary full-page interruptions. | A populated box controls the answer. Random legal wording changes seldom flip extraction. A table survives relocation of unrelated pages. |
| Target serialization | Reconcile unsupported separators, ordering and repeat policy. Keep one deterministic canonical answer per observed document wherever the policy is determinate. | Same observable evidence with the same meaning receives the same answer across renderers. No contradictory supervision after alignment. |
| Sampling and training | Preserve diversity of forms, text and difficult decisions. Track how many independent scenarios occur and what is repeated each epoch. | An equal-size, equal-exposure comparison improves the intended slices on real bills and held-out form families, with no material loss on common cases. |
| Decoding | Expose first divergent list member, exact stop cause, full schema findings and lost facts. Treat this as a separate testable issue. | Fewer loops and more complete valid bills without suppressing valid repeats or long arrays. |

I would **defer a broad JSON schema redesign, a general boilerplate rewrite and further RL for this diagnosis**. Earlier rescoring removed a supposed universal [schema penalty](r37-independent-audit-2026-12-18.md#24-two-different-projections-were-called-r34-core). This review found localized input changes sufficient to alter the same checkpoint's answers, and concrete contradictions in the supervision. It cannot exclude a capacity, representation, optimization or decoding contribution. The earlier R34 exposure and page encoder differ too.

### A scalable way to generate the missing decisions

The useful unit of variation is the set of candidates a reader must choose between. For example, take one shipment with two parties and a short table. Keep the company names, cargo, layout family and number formats frozen unless a specific contrast requires a change.

| Controlled change | What should stay the same | What should change |
|---|---|---|
| Move the importer's declaration above the exporter's or to a separate rider | Both typed ID lists and owners | Nothing in the answer, subject to the canonical ordering rule |
| Repeat an existing TIN as the same party's reference | ID cardinality | Nothing unless a separate field is independently required |
| Replace that reference with a different supported registration under the same owner | Other party and unrelated facts | Add just that typed ID |
| Give the identical candidate to a different party under clear evidence | The number, form, density and unrelated facts | Only the entitled owner gets it |
| Break the business name one line earlier or move another column between its parts | Full name and address | Nothing, except OCR text changes authorized by policy |
| Replace the continuation with the actual address start | Other roles | The name stops and the address starts at that evidence |
| Put an actual decimal under a volume heading and a similarly formatted count elsewhere | Correct measurement and manifest | A locale change alone preserves the quantities |
| Repeat a table in a different order with extra seal detail | Equipment identity, quantity and ownership | Add only independently supported new details |
| Insert a reverse side between two schedules | All valid rows, same total | No loss or duplication of rows |
| Corrupt the only printed occurrence of a parent identifier beyond policy | Independent total and valid siblings | Remove the unsupported parent and dependent extraction only |
| Show an unrelated origin office beside the local delivery section | Carrier, shipper and other parties | Delivery agent follows actual occupied destination evidence |

Make some matched examples deliberately similar. Keep **all siblings on one side of each split**. Scenarios that look different but resolve the same decision are useful invariance tests. Nearly identical scenarios where the right answer changes test whether the extractor follows evidence. Include difficult negative examples without teaching blanket abstention. Reserve part of the challenge design for evaluation only.

Maintain four linked records during synthesis.

1. The underlying transaction with entity and row identity, quantities, units, shared values and references.
2. The author's choices about which facts and labels to print where, which are repeated, which statements are totals, which are merely contract text, and how the form actually allocates space.
3. The OCR observations and the final tokenizer-visible spans. A region can contain several facts and a fact can use several separated regions. Track the owner and table scope through both relationships. If an observation cannot be resolved from the visible evidence, quarantine or adjudicate it under an explicit policy. A global substring search alone is insufficient.
4. The canonical answer and justification for each inclusion, omission and link. The renderer should not create a new freight assertion or fall back from a missing row count to a total. A target that was correct before rendering can become wrong after OCR.

This separation generalizes to other document types. The transaction, allowed derivations and critical ownership rules change with the target form. The evidence checks, localized interventions and evaluation design can be reused. Synthetic-only SFT still benefits from unrelated real observations for calibration and validation. Today's learned layouts and historical OCR measurements already draw on real forms. A claim of zero dependence on any real example would go beyond the evidence.

### A decision sequence before scaling

**First, test the generator without fitting a new network.** Create the matched examples above and send them through the true HTML, image, OCR, alignment, acceptance, sampling and serialization paths. Save immutable lineage for each accepted and rejected member. Report counts at every stage, including the number of opposing states under the same form. Check actual region order, ID occurrence type, first-line length conditional on name length, visible units, occupancy, maximum consecutive table size, repetition order and token gaps. Require specifically constructed wrong answers and contradictory renderings to fail. Measure changed fields and preserved fields separately. A favorable overall realism classifier or more schema fields present cannot clear this gate.

**Then run the smallest informative comparisons.** Build on the [previously proposed matched experiment](r37-v3plus-fix-audit-2026-12-18.md#3-run-a-small-controlled-comparison-once-the-data-checks-pass). These are recommendations. No new training run has been launched.

1. Control the diversity difference with 624 v2 versus 624 v3+ under common initialization. Changing 1,488 × 6 into 624 × 15 simultaneously changes distinct examples, repetition and token exposure. The template coverage simulation already demonstrated one consequence. If only one matched size is affordable and the question is whether the revised data beat the earlier donor-free system, prefer 1,488 distinct bills per arm at the v2 schedule.
2. Establish the corrected evidence baseline with the same permitted latent scenarios as far as possible. Log every required replacement. Then vary *presentation at fixed facts* first, particularly owner order, wrapping and table interruption. Match the count and type mix of parties, forms and equipment. This isolates what a better rendering buys without changing the prior probability of another ID.
3. Compare a separate intervention on ID overlap, true multiples, ambiguous mention counts, repeated roles and competing candidates. Retain the same rendering distributions. If budget permits, cross old/new presentation with old/new entity relationships to measure interaction. Test occupancy and manifest changes separately where a combined arm loses on common cases.
4. Freeze per-seed initial states including a common, permitted synthetic EVA calibration and spatial modules. Use identical prompt bytes, task, optimizer, effective batch, smoothing, sampling policy, checkpoint schedule, token budgets and decoding. Report examples, distinct transactions, input and target tokens, compute and seed spread. Independent random streams for scenario, text, template and corruption avoid a local change silently resampling everything downstream.
5. Freeze evaluation before fitting. At roughly 3,000 presentations compare both signs of the ID decision, the name split decision, agent presence, manifest continuation across gaps and a small free decode. Do not select solely on these probes. At fixed intermediate and final checkpoints measure natural unedited Val and Ext, synthetic families excluded from training, full JSON and schema validity, exact typed lists, full name plus address, package family plus quantity, complete manifests and native and shared F1. Analyze the full population alongside the same comparable valid bills. Compare paired changes by bill, then family and training seed where the data support it.

The first useful win would be **better natural answers plus less sensitivity to arbitrary order and wrapping**, while retaining multiple-ID recovery, valid omission and seal gains. An unchanged correct label across two variants matters only if both outputs are correct. A model always emitting one ID would look invariant. A more varied corpus that remains easy only for its own extractor has not cleared the transfer test. If localization improves but natural scores stay flat, inspect the first free error and lost lists. If the forced failures survive genuine new coverage at matched exposure, a controlled comparison of spatial representation or sequence modeling becomes a higher priority.

A small matched gain is grounds for a larger learning curve with more *independent* transactions and held-out design families. It does not justify extrapolation to unlimited examples. For a superiority claim, use one symmetric shared-field comparison against R34, a separate native R35 target, agreed operational error tolerances, repeated runs and a sealed evaluation. UAE-bound evidence matters for a UAE claim. It need not come from relabeling all 600 historical bills.

## 9. Reproduction details and limits

### Sources

- Input hashes, run locations, comparable score definitions and earlier tests are in [the v3+ audit](r37-v3plus-fix-audit-2026-12-18.md#1-evidence-and-test-status). In this pass the panels were `data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl` and `validation-ext-r35.jsonl` within that folder, `artifacts/r37-v2-prescale-gate-1500/train-1500.jsonl`, `artifacts/r37-v3plus-tier3-624/train-624.jsonl` and its sibling `heldout-synth.jsonl`. R34 pools are `real-train.jsonl`, `synthetic-train.jsonl` and `flow-inpaint-train.jsonl` under `data/curated/mpci-bl-r34-paddle-spatial-v1`. The matched R34 probe uses `validation.jsonl` there. Historical output is `artifacts/kie-training/r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2/predictions/validation.jsonl`.
- Existing R37 predictions and evaluation modules are under `C:\Users\David\.gemini\antigravity\brain\57a01362-72e2-4a5c-9010-f553fe9b17a0\scratch`. Read `generated_text` in `preds_r37_v2_fg0_st186_{val60,ext89}_llg.jsonl` and `preds_r37_v3plus_t3_624_st{130,195}_{val60,ext89}_llg.jsonl`. Use the same source document index across variants. The R35 policy source is [§17 of the repository labeling reference](../BILL_OF_LADING_LABELING_REFERENCE_V2.md#17-r35-schema--policy-addendum-locked-2026-12-10) and the [R35 task schema](../src/document_ocr/label_schemas/bill_of_lading_r35.py). I used the project's extraction contract, without extending these conclusions to legal compliance or downstream form conversion.
- New results are from source review, dataset and prediction scans, controlled inference and localized rescoring. This follow-up adds no new literature-based causal claims. The prior [research and exposure discussion](r37-independent-audit-2026-12-18.md#9-training-exposure-and-alternative-models) gives the broader background.

### Probe protocol

1. Use the local training virtual environment, offline model cache and `PYTHONPATH` containing `src` and the scratch folder. Base revision `7c38f16641f455ef0685b18431faf1b17722d5a1`. Load `spatial-encoder/spatial_encoder_config.json` from each checkpoint and validate the `config` with `SpatialEmbeddingConfig`. Use `eval_r37_v2_gate.load_ckpt`. Set the task to `bill_of_lading_extraction_r35_reduced_direct`, or its R34 counterpart for that adapter. Use the fast base tokenizer. For offsets and alternative tokenization use `tokenizer.json` from checkpoint 186. Confirm alternative-free reference IDs agree with the example labels before EOS.
2. Work on a deep copy. Edit only the specified regions or page order, renumber indices, preserve original dimensions and untouched boxes, then use `benchmark_v25_500_gpu.build_examples` on the pages with empty prefix/suffix. The encoder reads the page regions. Changed joined-text caches are not the test intervention. Collate with the benchmark metadata-stripping wrapper around `DataCollatorForSeq2Seq`, padding to multiples of eight and label pad −100.
3. For each forced test, canonicalize the current target with the training task. Serialize compact UTF-8 JSON with non-ASCII characters preserved. Alter a deep copy only to obtain the alternative first differing token. At its zero-based position j under the true prefix, score `logit[j,reference[j]] − logit[j,alternative[j]]`. Use batch one, inference mode, CUDA BF16 autocast and FP32 subtraction. Record strict sign, ties and changes by role. For token losses compute cross-entropy against each reference token after FP32 conversion. Compare to the unmasked vocabulary argmax. No training examples or alternate object tokens are fed as prompts.
4. For free decode use the benchmark's `greedy_decode` with the task's constrained factory, one beam, no sampling or label tensors, generation cache and repetition guard. Use the section-specific caps and batches. The party probes inspect only the parsed party object and cannot measure full response validity. Longer cargo probes inspect the full retrieved JSON, with schema acceptance separately where reported. Use literal identifier and value equality for exact comparisons unless the section describes a normalization. Tests that reveal ownership, select the correct split, or locate a known volume with the answer key are diagnostics only.
5. For the agent experiment the pattern below is applied with `re.fullmatch` to each normalized region. The pattern includes OCR variants observed during inspection. Match rates are descriptive. A different lexicon, including the narrower renderer-only list from the earlier audit, answers a different question.

```text
(?:\d{1,2})?(?:(?:CARRIERS)?AGENTAT(?:PORTOFDISCHARGE|DESTINATION)(?:ANDTELEPHONENO8)?|(?:PORTOFDISCHARGE|DISCHARGEPORT|DESTINATION|DELIVERY)AGENT(?:ADDRESS|NAMEADDRESS|DESTINATIONOFFICE|ATPLACEOFDELIVERY|FORTHERELEASEOFTHEGOODSPLEASEAPPLYTO)?|DETAILSOFTHEAGENTATPOD|DESTINATIONOFFICE(?:ADDRESS|DELIVERYAGENTNAMEANDFULLADDRESS)?|FOR(?:ARRIVALINFO)?(?:THE)?(?:DELIVERY|RELEASE)(?:OF(?:THE)?(?:GOODS|CARGO)|ORDER)?(?:PLEASE|PIEAS)?(?:APPLYTO|CONTACT)|APPLYFORDELIVERYTO|PARTYTOCONTACTFORCARGORELEASE|APPLICATIONFORDELIVERYMUSTBEMADETO|FORPARTICULARSOFDELIVERYAPPLYWITHTHISBLTO)
```

The two stock filler strings are the first and fourth entries of `extra_clauses`. The two control strings were `THE FULL PARTICULARS OF THE GOODS ARE PROVIDED BY THE SHIPPER AND HAVE NOT BEEN VERIFIED BY THE CARRIER.` and `THE TERMS OF THE CONTRACT OF CARRIAGE ARE AVAILABLE FROM THE CARRIER UPON REQUEST AT ANY LOCAL OFFICE.` Added normalized boxes span x = 0.03–0.97 and y = 0.957–0.970 then 0.975–0.988. I did not redraw the page. These coordinates can overlap existing footer content and are held identical across arms.

### Limits

This investigation used the supplied development documents, existing trained models and temporary diagnostic calculations. It did not modify training or generator code, regenerate a corpus, alter a label or checkpoint, publish anything, or start SFT or RL. There is no before/after implementation speed or memory claim. The earlier implementation test results, including the two recorded failures, still stand. This pass did not rerun that suite. Temporary model outputs are excluded from the repository. The tables and definitions are the audit record.

The rarest examples illustrate failure mechanisms, not population rates. The controlled changes establish what particular checkpoints do on particular inputs. Even the strongest comparisons leave open which combination of supervision, repeated examples, model representation, initialization and optimization caused the behavior to be learned. The proposed matched training comparison is the test of that remaining question.
