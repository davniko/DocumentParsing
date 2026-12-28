# Selector replay and physical capacity

## Verdict

Keep the V8.3 weights available for controlled comparisons. **The proposed hard limits would remove many forms that the current clerk can use.** Even before adding new minimum heights, the proposed exception for adjacent freight and originals alone cannot achieve a 15% real-validation rejection target. Short fields are worth checking. Whether they are usable depends on the caption, available space, font settings and actual payload. The same applies to the cargo area. A one-page result changes when only the lower edge of the cargo canvas moves.

I reviewed the December 26 blank-form certification proposal and replayed the selection logic on the existing compiled covers. I tested the production packet assembler on CPU and filled fixed covers using the current clerk. For comparisons between weights I used the main audit's paired output files, with no training or production edits. I use zero-based ordinals within the specified population. All dry fits below stop before recognition.

## Why the two earlier rejection estimates differ

The [earlier audit](../r38-v83-review-20261226/ancestry.md) used the structural roles in [schema.py](../../src/document_ocr/synthesis/flow_v8/schema.py#L187). Conflicting or adverse labels without an overriding grant become `[OCCUPIED_UNKNOWN]`. The later certification audit called [blueprint_from_compiled_record](../../src/document_ocr/synthesis/flow_v8/renderer.py#L919). That function uses the proposal when the role is ungranted, even for these disputed cells, and substitutes a static box where the proposal is missing. I held the resolved boxes and their order fixed. On each projection, an independent set of per-rule checks had to agree with the [actual predicate](../../src/document_ocr/synthesis/flow_v8/packets.py#L497) on every record.

| Role source, V8.3 | Train rejected / 1,564 | Validation rejected / 94 |
|---|---:|---:|
| Structural roles | 683 | 49 |
| Rendering projection | 701 | 50 |
| Granted roles alone, diagnostic lower-information view | 371 | 19 |

Rendering differs from structural conditioning on 3,457 leaves across 1,308 training covers and 277 leaves across 82 validation covers. It introduces 18 new training rejections and one validation rejection. The latter trips the upper-right clutter rule. Nothing changes in the opposite direction. Restricting every role to granted evidence is a poor shortcut. It also leaves 77 of 94 validation covers failing the packet prerequisites even with the freight-owner requirement off. These rejections measure the selector's effect on real-derived records. They do not measure independently adjudicated false-positive rates.

### Comparison with V8.0

Using the same current rendering projection and selector on the V8.0 compiled records rejects 677/1,504 training covers and 47/91 validation covers. **Every common record retains its decision** in V8.3. The 60 additional training covers contribute 24 rejections. All three added validation covers are rejected. This is a fixed-policy comparison. The local Git history brings in the Flow V8 family together in `7b8293b`. The earlier Phase 5 report records a move to explicit topology exhaustion errors, and the V8.3 validation report records the new required B/L role, legal-prose ceiling, Mode B band exclusions and post-Flow selector. I cannot infer the exact rate at which an old deployment discarded layouts from today's source.

The [Stage 3 CLI](../../scripts/build_flow_v8_stage3_dataset.py#L194) takes three independent optional overrides. Omitting all three still resolves to the unsuffixed V8.0 topology checkpoint, Flow checkpoint and compiled band bank. Overriding one does not update the others. Pin all three paths and digests for every run. This default is a reproducibility hazard. It does not show which versions the earlier production job actually used.

## Replaying the proposed thresholds

The current rule rejects a `freight_payable` or `num_originals` region ending at `y2 < cargo_y + 0.01`, where `cargo_y` is the top of the first cargo header or canvas and y increases downwards. It rejects exact contact at `y2 = cargo_y`. I treated a gap within ±0.015 page height as adjacent following the companion audit helper, removing this reason only if all such triggers were adjacent. This is deliberately generous because the proposed verification of adjacency could only narrow eligibility.

For the proposal I kept existing non-footer tests. I added minimum heights of 0.022 for B/L number, combined vessel/voyage and the two ports, 0.058 for the three party roles, and 0.016 for declared value and document title. I separately counted the effect of at most one signature, freight-payable box, carrier receipt and board stamp and at most two legal-prose cells. The table shows how many **unchanged** covers each policy would block. A constrained sampler may generate a different structure instead. The last column measures support lost to such constraints, without predicting its retry rate.

| Population | Current | Allow adjacent | Remove both footer checks | Proposed heights alone | Allow adjacent + heights | Also apply caps |
|---|---:|---:|---:|---:|---:|---:|
| Rendered train, 1,564 | 701 | 613 | 305 | 733 | 1,177 | 1,348 |
| Rendered validation, 94 | 50 | 24 | 23 | 47 | 53 | 69 |
| Structural validation, 94 | 49 | 23 | 22 | 46 | 51 | 60 |
| Fresh Mode A V8.3, 256 | 109 | 94 | 75 | 113 | 169 | 193 |

The 94 rendered validation cases would gain 12 previously rejected layouts and lose 31 previously accepted layouts. The remaining 25 cases represent 17 of the original 54 isolation groups, down from 28 groups under current selection. Just seven of 47 full-ruled validation covers survive, versus 18 of 45 semi-ruled covers. The 256 fresh Mode A covers gain nine and lose 93. Dense covers fall from 15 of 27 surviving to two. Per-role caps in [grammar.py](../../src/document_ocr/synthesis/flow_v8/grammar.py#L39) affect generation. [Mode B](../../src/document_ocr/synthesis/flow_v8/compositional.py#L416) also uses those caps and already enforces a single signature.

On validation, 33 covers have a B/L box below 0.022. On ten of them the small box is a second occurrence and the clerk actually uses a larger first occurrence. Validation cover 15, used in the proposal as a positive example of adjacent freight, survives the adjacency exception but is then rejected for a B/L height of 0.021 and multiple freight-payable roles. Its B/L width is 0.117. All three payloads fit with an explicit document-number heading at entry sizes 8.13–8.45 pt. All 21 of the tested field placements on this form fit in their assigned slots.

Two reported risk rates mix height and width. The companion scoring script tests route height under 0.022 **or** width under 0.10, including vessel-only slots. It tests party height under 0.062 **or** width under 0.28. On the 256 fresh Mode A covers these flags mark 37 route and 61 party cases. Testing height by itself marks 36 and 48 respectively. The proposed party threshold of 0.058 is different again.

## Measured capacity with the actual clerk

I selected three existing generated shipment payloads from `v8_3_clerk_v5_screen184/generated_manifest.jsonl`. Of 184 requests, 112 have a B/L number, route and vessel facts, all three first party records and a named notify. Ranking these by combined party name and address length gives manifest ordinals 78, 167 and 77 at the nearest 10th, 50th and 90th percentiles. The corresponding combined lengths are 211, 262 and 341 characters. These three workload sizes serve as stress tests. I reused the original seeds, target values, rendering options and reconstructed metadata.

Each fixed form received each payload under [clerk_fill_r35_packet](../../src/document_ocr/synthesis/flow_v8/clerk.py#L2862) with geometry validation enabled and no additional pages. The observer records the actual [entry attempt](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5484), after captions and insets, including successful size, region, text-line bounds and direct fact placement. A failed compartment fit can move a value to cargo or a continuation. A successful fit does not certify legibility, correctness of the caption or OCR survival. I also rechecked the identical entry rectangle and text at a 5.8 pt minimum as a sensitivity check. This higher minimum is illustrative. The proposal discusses it for small print.

| Population and assigned entry | Attempts below proposed height | Fit at current minimum | Fit at 5.8 pt minimum |
|---|---:|---:|---:|
| Validation B/L | 69 | 67 | 65 |
| Validation party | 51 | 33 | 26 |
| Validation route | 36 | 28 | 28 |
| Fresh Mode A B/L | 138 | 129 | 122 |
| Fresh Mode A party | 135 | 115 | 99 |
| Fresh Mode A route | 177 | 164 | 157 |

Each form is tested repeatedly. I count only assigned values in B/L, shipper, consignee, first notify, combined vessel/voyage, loading and discharge slots. On V8.3 fresh Mode A, 408 of 450 short attempts fit and 395 of these have a printed line in the corresponding blank-form region. At the higher minimum, 378 of the 450 still fit, 368 with a printed line. All 4,623 taller attempts fit at current minima. The risk flag finds every observed failure in that panel but would penalize almost ten successful placements per failure. At the cover level, 310 of the 327 rejected payload/form pairs had no spill in these fields. The selector also passed 18 pairs with a spill.

On fresh Mode A form 5, the first two consignee payloads of 80 and 94 characters fit. The third, 175 characters, spills despite slightly more available vertical space. Sixteen assigned fields in that panel switch between fitting and spilling depending on the payload. On real-derived validation form 18 the 85-character notify fits, while the 115- and 147-character variants spill. Check capacity once both the form and the content are available.

## Holding the topology and payload constant

The independent fresh draws use the same controls across variants. Each panel contains 256 requested covers with synthetic shipment sizes crossed in after sampling. Both topology models run under the current sampler. Mode A uses a topology language model. Mode B composes sections from a bank. Each receives a Flow geometry model. This distinguishes the effect of replacing the geometry weights on the same ordered roles from the effect of changing the topology.

| Topology | Flow | Rejected by current selector | Rejected with adjacency, heights and caps | Failed placements / assigned |
|---|---|---:|---:|---:|
| A 8.0 | 8.0 | 96 | 177 | 31 / 5,100 |
| A 8.0 | 8.3 | 87 | 171 | 46 / 5,100 |
| A 8.3 | 8.0 | 110 | 188 | 70 / 5,073 |
| A 8.3 | 8.3 | 109 | 193 | 42 / 5,073 |
| B 8.3 | 8.3 | 24 | 155 | 41 / 5,058 |

With the newer topology, changing geometry weights from 8.0 to 8.3 reduces failures by 28 while the selector changes by one rejection. With the older topology the same substitution adds 15 failures despite nine fewer rejections. Mode B clears the selector much more easily, yet the observed number of entry failures is similar to A 8.3. These counts are conditional on role availability, three payloads and this particular draw. They do not rank total generator quality.

The [density categories](../../src/document_ocr/synthesis/flow_v8/grammar.py#L128) also require care. Count non-spacer leaves on the finished cover. At most 22 is sparse, 23–32 medium and more than 32 dense. The requested category differs from the realized category on 79/256 A 8.0 draws and 75/256 A 8.3 draws. Of 70 requests for dense forms, A 8.3 produces 27 dense, 42 medium and one sparse. Mode B realizes 70/70 dense, but changes eight sparse requests into medium. Its topology density token matches the realized count on every draw. In Mode A that token still carries the original request in the 75 mismatches. Report demand, actual complexity and conditioning separately. Greater compliance with a requested bucket alone cannot establish that its contents fit.

## Testing whether cover geometry causes one-page overflow

I took all 58 originally single-page requests in the 184-request manifest. For each, I randomly selected eight distinct A 8.3 topologies with a matching freight-grid flag. This produced 464 combinations using 221 distinct covers. Each pair uses the same topology, payload, render options and seed. The two sets of Flow weights give each pair two realizations. No rider is permitted. I left form style, carrier and other preferences unmatched to test sensitivity. These rates cannot be substituted for production rates.

The measured outcome is the clerk's [conservation result](../../src/document_ocr/synthesis/flow_v8/clerk.py#L6454), requiring no missing required facts or outstanding cargo items. This test precedes OCR. It says nothing about whether a reader can identify those facts reliably. The 8.3 geometry conserved 217/464, compared with 208/464 for 8.0. Both conserved 190 and both failed 229. Only 8.3 conserved 27 and only 8.0 conserved 18. For **43/58 fixed requests** the answer changed between success and failure across the eight 8.3 forms.

To isolate a single physical cause, I shortened just the taller cargo rectangle in each pair to the height of its counterpart. I moved its bottom edge up, leaving the freed area blank. The page size, top, width, furniture, payload, seed, assigned entries and all other rectangles were held fixed. This artificial gap serves only to isolate the effect of height. I ran both originals and both matched-height variants, including the unchanged side. All 1,856 calls completed with validation on. The tracked entry traces had to be identical before and after each intervention.

* The height reduction alone converts 27 successes to failures across 17 requests. The losses split into 15 on the 224 taller 8.3 cases and 12 on the 240 taller 8.0 cases.
* Sixteen losses include at least one missing required path. Eleven have outstanding items only. On fresh 8.3 form 174 and manifest request 1, shortening the normalized cargo height from 0.34948 to 0.34242 loses `numberOfOriginals`. The original, unchanged form carries the fact.
* At equalized height the two realizations still disagree in 26 pairs. Other properties matter as well.

This directly establishes a contribution from geometry to current one-page failures. The same clerk and same target can succeed or fail solely because of the space supplied. It does not allocate all historical failures between the clerk, geometry, payload assumptions and page budget. More space did not by itself ensure success.

## Which failures are actually enforced

There are separate checks before geometry, after geometry, and after filling.

1. [Required compartments](../../src/document_ocr/synthesis/flow_v8/packets.py#L475) include the three primary parties, bill number, cargo, loading and discharge and, when requested, freight charges. They also impose a ceiling of three legal-prose boxes. The [cover sampler](../../src/document_ocr/synthesis/flow_v8/packets.py#L567) allows up to 32 outer trials for Mode A or 24 for B. Inner [LM decoding](../../src/document_ocr/synthesis/flow_v8/topo_lm.py#L333) has its own attempt limit of eight. An inner exhaustion error can escape earlier. This is distinct from 32 parsed topologies failing the compartment test. [Compositional sampling](../../src/document_ocr/synthesis/flow_v8/compositional.py#L307) can relax the density request after its first 150 of 300 attempts. In a separate forced test, repeatedly returning a decoded cover missing required compartments to the real outer Mode A loop raised on trial 32. The [builder](../../scripts/build_flow_v8_stage3_dataset.py#L235) assembles the batch before the per-document error handling.
2. [Post-Flow assembly](../../src/document_ocr/synthesis/flow_v8/packets.py#L719) redraws failing covers up to six times after the first attempt. Only the failing covers are redrawn. The topology seed changes by 104729 per round. Geometry uses an offset of 31337 per round plus the chunk start. The initial batch also includes secondary sheets. Order, batch size and the identities of the other failures therefore matter to faithful replay. After six rounds the assembler counts `cover_coherence_exhausted` and **returns the last failing cover**. The builder receives no per-packet rejection trace and does not reapply this predicate before filling.
3. [Clerking and validation](../../scripts/build_flow_v8_stage3_dataset.py#L258) can still reject a result, or add riders under normal settings. These are different tests. I checked this by replaying the actual assembler with the first failed covers returned on every retry. The static downstream test suppressed dynamic riders and explicitly required a conserved fill and successful PDF encoding. It did not run OCR.

### What happens on two independent panels

**CPU exercise of the builder's packet path.** I reconstructed the requests from the archived manifest and checked the requested styles, modes and planned page counts for all 184. I ran the first 48 on CPU with the 8.3 models, 41 A and seven B. The initial 104 sheets produced 15 failed covers, all Mode A. The subsequent waves left three, one and zero failures, for 19 redraws. The proposed combined rules would block 37 of the initial 48 and 33 after current retries. During the forced replay described above, all 15 failing originals were returned after 90 redraws. Ten of these 15 passed the static clerk and PDF test, compared with 12/15 on the normal redraws. There were three gains and one loss. This proves that downstream conservation and PDF generation do not enforce the selector. It does not estimate natural exhaustion frequency.

**Companion audit's 200 A covers.** I independently replayed the predicate on the stored original and all six redraw batches, requiring exact equality with the final selected list. The failure counts were 87 → 43 → 25 → 14 → 6 → 3 → 3, giving 178 redraws. Original positions 33, 51 and 191 still failed and were retained. Respectively, the remaining reasons were side placement, footer position, and both footer and party checks. Under the proposed combined test, 167 of 200 fail before selection and 141 after it.

Across the 87 redrawn covers and three test payloads, nine pairs went from an assigned field spilling to no spill, six developed a spill and 246 had no spill in either version. All nine combinations involving the three exhausted covers fit the tracked fields. Conversely, 25 of the 591 combinations on the 197 accepted covers had a spill. For the middle workload, manifest ordinal 167, 24 redraws gained one-page conservation and 23 lost it, with 12 successful both times and 28 failing both times. This provides a concrete explanation for why excellent post-selection pass rates can coexist with persistent capacity problems. This audit sample is separate from the 184-request pilot.

## Implications for a lock decision

1. Preserve the current model pair as a reference. Record the role projection, actual checkpoint hashes, requested and realized complexity, initial candidates, every rejection reason and final disposition per packet. Treat genuine violations of hard constraints as explicit unresolved outcomes. If a preference is soft, admit it under a named preference policy. A mixed Boolean test that silently returns its final failed draw obscures both outcomes.
2. Keep the candidate funnel visible. A form that permits ordinary documents to fit can still be wrong for a particular long shipment. Test the actual assigned compartment after captions and insets, count wrapped lines at the minimum readable size, and measure how much cargo remains once legitimate overflow is placed. Compare geometry proposals on the same form before spending a new topology draw. Record reassignment, extra page demand and target conservation separately. Verify surviving roles and ownership after OCR.
3. Before enforcing a universal cap, inspect the purpose of repeated regions on independent real forms. A secondary B/L reference should not condemn an adequate primary slot. Conversely, a field being tall cannot establish that its contents sit under the right caption. Measure retention by isolation group, complexity, style and role. Assess whether the accepted result still covers the observed forms.
4. For a low-cost comparison, reuse the paired payload controls, rerun with the production page policy and verify survivors after OCR. Include every failed request in the denominator. This isolates useful improvements to capacity and preservation before any new extractor training. The present evidence does not establish a downstream F1 gain.

## Reproduction and limits

The private audit directory `r38-flow-lock-audit-20261226/reader` holds the scripts and diagnostics, separate from the production code. With the paired panel files in its parent directory, set `Q` to the reader directory and `DATA` to `artifacts/flow_v8/v8_3_clerk_v5_screen184`. Run from the project root using the training Python environment with the synthesis dependencies and project, `src` and `scripts` on the import path. Disable CUDA for these replay scripts. Use only locally produced trusted pickle files. The fresh panels use NumPy generator seed 745313 and the audit mixture of 74/22/4 percent styles, independent 48 percent grid demand, and 24/52/24 percent density requests. Initial cover seeds start at 11957301 with step 17. The separate 200-cover replay uses seed 20261226 and cover seeds starting at 960001, also stepping by 17. Flow uses 24 Heun steps, batch size 64. The cargo pairing uses Python random seed 27451. To reproduce the CPU work after generating these inputs, run the following scripts in order.

```text
pkts.py
retry.py
coherence.py
fit.py real fresh33 fresh30 fresh00 fresh03 freshB3
causal.py
compare.py real fresh33 fresh00 fresh03 fresh30 freshB3
stats.py real fresh33 fresh00 fresh03 fresh30 freshB3
post.py
```

Source SHA-256 prefixes at replay were `19bc7829d0db7ad9` for the clerk, `f73eb26960811e32` for packets and `3405a024112ff5fb` for the manifest. The entry observer is specific to this source revision. The compiled training and validation decisions and the 1,856-call cargo result had identical hashes on repeat. The two post-selection replay summaries were byte-identical. Ruff checks passed for the private probes. For scale, the 48-packet CPU generation took 104.55 s, the five fresh panels plus validation fits 17.21 s, the cargo intervention 8.40 s and the selection replay with paired fills 5.71 s. Peak RSS reported for those processes was approximately 1.0, 0.69, 0.69 and 0.69 GiB respectively. The fit probes use three workers. Process RSS is not a sum across concurrent children. These are diagnostic costs, excluding upstream generation of the paired panels. No production code, model, input dataset or stored sample was changed.
