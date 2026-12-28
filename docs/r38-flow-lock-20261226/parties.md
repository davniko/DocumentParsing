# Topology support, band assembly and the contract with the clerk

## Decision

Keep the V8.3 weights as a comparison point. **The current evidence does not justify sealing the form interface, imposing all five proposed role caps, or doubling the share of recombined forms based on their signature count.** The engines do consistently supply seven essential compartments on the fresh panels. Some of the remaining failures arise before the geometry model runs. Others follow from discarding the identity of a particular cell or ignoring which values its caption supports.

One example isolates a cause. On 25 of 256 recombined covers the vessel slot disappeared. Every constituent source cover of every one of those 25 forms had a vessel slot. A source may put the vessel outside the extracted route band. The assembler can then combine that band with a header that assumes the route band supplies the vessel. All but one of the resulting 25 covers passed geometric coherence.

This audit covers blank covers, a controlled CPU replay of composition, and a targeted check of existing accepted OCR. It uses no extractor validation labels, new training, external reads or changes to production code. Counts below are page counts unless otherwise labelled. The 94 validation covers are generator validation data.

## 1. Which training layouts can actually be emitted?

The [Stage 1 precheck](../../scripts/train_flow_v8_stage1.py#L158) tests a lossless syntax round trip. The production sampler also applies [a generation policy](../../src/document_ocr/synthesis/flow_v8/grammar.py#L524), [whole-tree semantics](../../src/document_ocr/synthesis/flow_v8/grammar.py#L613) and [packet requirements](../../src/document_ocr/synthesis/flow_v8/packets.py#L475). I applied those together to the encoded real trees, before geometry or coherence. The draft caps here mean one signature, one freight payable, one carrier receipt, one shipped-on-board stamp and up to two legal prose cells.

| Check | V8.3 train | V8.3 validation | V8.0 train |
|---|---:|---:|---:|
| Staged covers, all syntax-reachable | 1,564 | 94 | 1,504 |
| Contain at least one masked occupied role | 1,308 | 82 | 1,258 |
| Exact encoded sequence passes current production rules | 161 | 8 | 158 |
| Same exact test with draft caps | 108 | 4 | 108 |
| Compatible under optimistic masked-token completion | 1,246 | 78 | 1,222 |
| Same compatibility test with draft caps | 869 | 64 | 853 |

The exact test counts an unknown training symbol as a mismatch, as the generator cannot emit it. This **does not mean that only 161 covers are useful**. The second test keeps every split, order, known role and known count unchanged. It permits replacing unknown symbols only. I set unknown counts to an admissible count under the supplied grid flag, allocated missing required roles to free leaves, tried all candidate cargo positions for header attachment, and filled remaining free leaves with permitted roles below cap. I then replayed the actual FSM and both semantic checks. This is a feasibility probe. No substituted role is a proposed training label. Known-role multiplicity or mutually exclusive vessel representations exclude 309 train covers. Seven further covers have a detached cargo header, one lacks a compatible attachment slot and one has insufficient free slots. V8.1 and V8.2 give the same feasibility totals as V8.3.

The draft restrictions lose a further **377 structurally compatible training covers and 14 validation covers**. The 377 are already incompatible with the proposed caps on known roles alone. Supported repeated regions warrant attention before any veto.

| Would violate draft cap | Covers | Every occurrence granted or agreed by readers | Every occurrence V2 granted |
|---|---:|---:|---:|
| Signature | 270 | 248 | 94 |
| Freight payable | 132 | 119 | 31 |
| Legal prose | 133 | 113 | 30 |
| Shipped-on-board stamp | 20 | 18 | 4 |
| Carrier receipt | 14 | 11 | 3 |

Rows overlap. These are counts of supported role assignments. They cannot establish whether the same signed text should appear twice. Verify the function of each occurrence, including empty prompts, alternate signers and repeated instructions. Reject impossible duplicate uses at the cell and content level. Treat a whole-role cap as a sampling experiment with a measured loss of support.

### How uncertainty enters the learner

* Of 46,085 training cover leaves, 24,616 carry V2 roles, 15,662 carry agreed roles and 2,350 use unverified proposals. The remaining 3,457 are masked occupied leaves, including 3,301 explicit conflicts or adverse instances. [Role resolution](../../src/document_ocr/synthesis/flow_v8/schema.py#L177) and the [masked loss](../../src/document_ocr/synthesis/flow_v8/topo_lm.py#L146) preserve these leaves in the input. Counting known role tokens downstream of the first unknown on each page gives 17,568 of 42,628. These targets see a partial prefix during teacher forcing that cannot be sampled at inference. This establishes exposure to different contexts. Its contribution to errors needs a separate intervention.
* Staging and topology conditioning can disagree. Another 55 staged rider and 17 staged legal sheets receive the cover prompt via [page-role proposals](../../src/document_ocr/synthesis/flow_v8/schema.py#L552). None of these 72 has a granted cover role. Of them 42 lack at least one of the seven required named compartments. Staging is also fallible, so review their page function before exclusion. [Stage 1 uses all training records](../../scripts/train_flow_v8_stage1.py#L206) and nonuniform weights. Counts here are unweighted.
* Among the 1,564 staged covers, 81 lack a named B/L-number role, but only 16 of those lack even a proposal for it. This distinction matters when separating an incomplete annotation from a missing physical cell.

## 2. What the generator actually supplies

Fresh requests used NumPy RNG 745313 and seed 11957301 plus 17 per request, matching the companion generation panel. Each form used its own version's Stage 2, with V8.3 geometry for Mode B. The V8.0 comparison uses the same requests. The fresh rows describe initial packet-valid topologies before any geometry retries. The last two rows use the separate 200-request V8.3 Mode A replay with RNG 20261226, seed 960001 plus 17 per request, and compare the initial sample with the final selections after up to six rounds. Three of the 200 still failed coherence. To reconstruct the requests, draw style (full, horizontal, borderless) with probabilities 0.74, 0.22, 0.04, then a grid flag with probability 0.48, then density (sparse, medium, dense) with probabilities 0.24, 0.52, 0.24. Repeat this draw order per cover. The replay uses 24 Heun steps in batches of 64, geometry seed equal to base plus batch start, and successive retry offsets of 104729 for topology and 31337 for geometry.

| Panel | Geometrically coherent | Missing any required role | Missing vessel slot | Requested density missed | Exceed draft caps | Repeat a single-consumption role |
|---|---:|---:|---:|---:|---:|---:|
| V8.0 A, 256 | 160 | 0 | 4 | 79 | 79 | 130 |
| V8.3 A, 256 | 147 | 0 | 2 | 75 | 91 | 140 |
| V8.3 B, 256 | 232 | 0 | 25 | 8 | 67 | 131 |
| V8.3 A, separate 200 before retries | 113 | 0 | 3 | 72 | 73 | 102 |
| V8.3 A, separate 200 after retries | 197 | 0 | 2 | 75 | 61 | 98 |

The seven roles are shipper, consignee, notify, B/L number, cargo canvas and both ports. Positive freight grid requests also require a freight charges owner. A vessel slot means either combined vessel/voyage or vessel-only. In the actual training data 32 of 1,564 covers lack that named slot, all with at least one unknown role. The [clerk can explicitly spill the vessel into notes](../../src/document_ocr/synthesis/flow_v8/clerk.py#L3438), so a missing slot puts placement at risk. OCR survival must be checked separately.

A's fresh dense requests yielded 27 dense, 42 medium and one sparse cover. Sparse requests yielded 25 sparse and 27 medium. I recomputed density from non-spacer leaf count using [the training thresholds](../../src/document_ocr/synthesis/flow_v8/grammar.py#L128). Among the separate 197 survivors, 75 still miss requested density and 95 repeat a single-consumption role. Do not equate geometry acceptance or a requested condition with realized structure.

## 3. What changes if we increase Mode B?

I traced the exact source records and band choices in an in-memory copy of [the bank builder](../../src/document_ocr/synthesis/flow_v8/compositional.py#L145) and [sampler](../../src/document_ocr/synthesis/flow_v8/compositional.py#L371). All 256 resulting decoded trees matched the independently generated Mode B panel exactly. The trace preserves the original rejection sequence and reports sources of the returned tree only.

* All 63 route band source covers have a vessel slot. **Twelve extracted route bands do not contain it.** The assembly checks ports and mutual exclusion of incompatible vessel types, leaving the vessel itself optional. In 25/256 returned covers, all four sources have a vessel but the recombined page does not. Of those, 24 pass coherence. This explains a specific failure without relying on an aggregate realism score.
* Mode B [already caps signatures at one](../../src/document_ocr/synthesis/flow_v8/compositional.py#L415). Its zero repeated signatures follow from this deterministic check. It repeats carrier receipt on 41 covers versus 13 for A, and B/L number on 23 versus 30. A role-by-role comparison is more informative than signatures alone.
* Cross-group means at least two groups. Exactly 56 outputs combine two isolation groups, 109 combine three and 91 combine four. Of 256 assembled pages, 15 reuse one source page in more than one position. This is legitimate under the implemented rule. It matters when estimating independent diversity.

### A large recovery opportunity, with a measured adverse effect if done naively

Mode B skips a complete source page if it has even one unknown role. It separately rejects unknowns inside a selected band. I disabled only the outer veto in an isolated CPU comparator, retaining the local veto, boundary calculations, required roles, canonicalization, deduplication and split checks. No change was made to any source record.

| Band | Existing entries / groups / signatures | Candidate entries / groups / signatures |
|---|---:|---:|
| Header and parties | 118 / 37 / 117 | 364 / 98 / 360 |
| Route | 63 / 40 / 53 | 274 / 169 / 198 |
| Cargo | 45 / 39 / 7 | 220 / 185 / 16 |
| Footer with grid | 127 / 22 / 124 | 182 / 44 / 179 |
| Footer without grid | 34 / 18 / 34 | 77 / 30 / 75 |

Distinct contributing train pages increase from 172 to 664. Local eligibility remains provisional because an unresolved neighboring role can move the inferred boundary. The [count initializer](../../src/document_ocr/synthesis/flow_v8/compositional.py#L192) uses a literal five when a count cannot be obtained. In the current banks this happens on 5/45 cargo and 23/127 grid footer entries. Both six-column cargo entries rely on proposals. The sampler explicitly stratifies by column count, so source proportions alone understate the impact.

| Returned Mode B count source | Exact | Lower bound | Proposal | Literal default |
|---|---:|---:|---:|---:|
| Current cargo, 256 | 10 | 29 | 212 | 5 |
| Current grid footer, 116 | 20 | 17 | 63 | 16 |
| Candidate cargo, 256 | 5 | 30 | 174 | 47 |
| Candidate grid footer, 116 | 12 | 12 | 72 | 20 |

Validate counts and band boundaries before increasing the sampling share of B. The comparison above makes no claim that an unverified proposal is wrong.

A second CPU sensitivity test kept the original banks and the same random draws until a candidate lacked a vessel slot or used either literal default. It rejected that combination and continued the sampler's existing attempts. All 256 requests returned, with 210 original topologies unchanged. Missing vessel slots and literal defaults dropped to zero by construction. Density relaxations increased from eight to ten. Cargo counts still used 218 proposals, 26 lower bounds and 12 exact observations. This tests feasibility only. The altered trees were not rendered, scored or trained. For a real form specification, require the vessel capability only when needed or provide an explicit alternate location. A blanket rule would remove valid forms that intentionally place the vessel elsewhere.

## 4. Where table supervision changes meaning

The [compiler](../../src/document_ocr/synthesis/flow_v8/compiler.py#L646) records a verified contiguous prefix without a known end as a lower bound. [Stage 1](../../src/document_ocr/synthesis/flow_v8/grammar.py#L163) emits that minimum as an ordinary count token. If neither an exact count nor a sufficient lower bound exists, the branch accepts a proposal between two and seven with no additional corroboration check there. Only genuinely unknown tokens are masked from the count loss.

| Training covers | Exact positive | Lower bound | Proposal | Unknown count | Zero |
|---|---:|---:|---:|---:|---:|
| Cargo | 145 | 383 | 851 | 185 | 0 |
| Freight | 90 | 106 | 508 | 216 | 644 |

Of the 644 freight zero tokens, 78 have a verified zero count. Of the rest, 332 have a verified negative grid flag and 234 have only the proposed negative grid condition. [Stage 2](../../src/document_ocr/synthesis/flow_v8/trainer.py#L400) uses a null grid condition when the V2 flag is missing. In the other direction, 526 covers receive a positive grid prompt from proposal alone. Count, control and physical evidence are separate.

[Stage 2's count loss](../../src/document_ocr/synthesis/flow_v8/flow_model.py#L724) respects censoring. Its [geometry target packer](../../src/document_ocr/synthesis/flow_v8/trainer.py#L191) uses the active lower-bound length. If the first K−1 cuts are observed, it constructs full column widths to the right wall and activates the [complete-table loss](../../src/document_ocr/synthesis/flow_v8/flow_model.py#L674). This happened on 273 of 348 cargo tracks with that loss active and 93 of 164 freight tracks. A further cell beyond the confirmed prefix would change the terminal width.

I checked all 383 cargo and 106 freight lower bounds. **No compiled record provided a contradictory higher proposal count, positive later slot, later cut, agreed later gap or affirmative later divider.** These figures identify different semantics. The number of erroneous tables remains unknown. Compare a source-reviewed sample of apparent ends against exact counts before removing their supervision. Preserve valid interior cuts. Separate decisions about exact lengths, admissible minima and probabilistic proposals from the compositor's unconditional default.

## 5. Why a valid blank still produces an unsafe training example

### Cell identity is lost between location choice and writing

The [clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py#L3342) selects a left-hand reference cell for some distinct bookings using both coordinates and role. It stores only the role. The [writing loop](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5396) consumes the payload at the first matching usable cell. In the V8.3 A fresh panel 20 covers have such a left reference cell. On nine, a different occurrence of the same role comes first. The separate post-retry panel has this problem on eight of 11 eligible covers. This measures a deterministic disagreement **conditional on selecting that branch**. Booking availability, the branch probability and text fitting determine which OCRs actually exhibit it.

For the repeated-role table I counted B/L number, booking reference, export references, other reference, other route, freight payable, carrier receipt, movement/service type, also notify, signature, shipped-on-board stamp and freight totals. For each of these roles the ordinary payload map supplies at most one body. In the fresh A panel 260 of 1,743 such cells are occurrences beyond the first. In B it is 197 of 1,958. A later prompt may intentionally be empty or may carry static text. Only one of the 260 extra A cells and none of the 197 B cells had a predicted suppression of the standard caption by placement or chrome. Do not infer hundreds of empty white rectangles. Key payloads by physical instance and record which repetitions are required, optional, deliberately blank or static.

### A positive route label can have the wrong printed meaning

The [R35 route policy](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L1342) requires explicit transshipment evidence. The [route binding](../../src/document_ocr/synthesis/flow_v8/clerk.py#L3490) puts a bare location into a free `other_route_box`. If unavailable, it instead adds a labelled note. The [caption mapping](../../src/document_ocr/synthesis/flow_v8/clerk.py#L107) draws from [eight generic reference captions](../../src/document_ocr/synthesis/direct_layout/html_realizer.py#L1303). None identifies a transshipment port.

I inspected all ten positives among 160 [accepted V8.3 bills](../../artifacts/flow_v8/v8_3_clerk_v5_screen184/flow_v8_r35_train.jsonl), checking the actual OCR regions around every target location and the remaining pages for alternate evidence.

* Three have an explicit transshipment-port line, suffixes 00049, 00067 and 00142.
* Five place the location under generic routing, haulage or export instructions, suffixes 00054, 00081, 00128, 00163 and 00168. The port string survives, but its precise purpose is underspecified.
* The remaining two have incompatible captions. In 00160 the cover's OCR regions 40–41 identify a point and country of origin. In 00162 regions 28–29 and 33 place it under contract and service terms. Other references to transshipment in these documents belong to legal conditions.
* A naive search for a word resembling transshipment would flag just four misses. Three additional bills mention the concept only in boilerplate.

As a wider screen, uppercase and remove non-alphanumerics from joined OCR, then look for the contiguous heading TRANSSHIPMENTPORT or TRANSHIPMENTPORT. It is absent from 5/8 V8.2 screen positives, 7/10 V8.3, 38/85 V8.1 Stage 3 and 43/91 Phase 5. Only the V8.3 ten received the complete contextual check here. The other rates measure heading absence. Those cases have yet to be adjudicated.

### Practical acceptance test

Preserve the distinction between an occupied field, the specific location selected for content, and the semantics of its printed caption. Validate the interface on matched shipments that require a vessel, a distinct booking, a transshipment leg and a second party. Check that the selected occurrence receives the intended payload, that an alternate note labels its function when needed, and that final OCR supports the same owner and purpose without relying on boilerplate. Track density and optional-role coverage after selection, plus the number of cells intentionally left blank. This can be done without another extractor training run. It measures usable layout and disclosure capability alongside geometry. It cannot predict the downstream F1 gain.
