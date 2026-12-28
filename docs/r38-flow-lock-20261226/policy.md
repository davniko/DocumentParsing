# Table contracts and control fidelity before freezing Flow

The additional test that changes the proposed decision most is whether a generated cargo header can actually label its body. In the 256 fresh requests, 42 of the 232 compositional forms passing the current check would lose **every cargo heading** because of incompatible horizontal spans. That issue matters before increasing the proportion of compositional layouts. A small intervention on the same proposed geometry recovered all 42 in a controlled heading test.

## A spanning header has to agree with its owner

The [compiler](../../src/document_ocr/synthesis/flow_v8/compiler.py#L604) uses the **header** span if available to normalize real cargo cuts. The [generated plan](../../src/document_ocr/synthesis/flow_v8/trainer.py#L1124) uses the **body** span first. At [the actual printing decision](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4999), if either header endpoint differs from the plan by more than 0.03 of page width, the clerk exits that branch without emitting any headings. This can happen on a non-overlapping form with a large cargo area. [The cover test](../../src/document_ocr/synthesis/flow_v8/packets.py#L497) never examines that relationship. A blank wireframe alone cannot detect its effect.

I replayed saved raw and snapped blueprint pairs. For each of 256 requests with the same style, freight and density controls I compared the topology source and geometry checkpoint. A indicates the topology language model. B is the V8.3 compositional generator. All figures below are pre-retry. Skips are independent of text, fonts or any downstream random draw. The last column also counts absent header regions and total fit failures under a fixed heading test using the production [title emitter](../../src/document_ocr/synthesis/flow_v8/renderer.py#L1810), original plan titles, 595.28 pt page width, predicted aspect ratio, Helvetica-Bold at nominal 6.4 pt, with clipping to the header. This pressure test measures title placement. OCR on admitted shipments requires a separate check.

| Topology | Geometry | Spans skipped after snapping | Skips that still pass coherence | No cargo headings in fixed test |
|---|---|---:|---:|---:|
| A 8.0 | 8.0 | 14 | 8 | 16 |
| A 8.0 | 8.3 | 18 | 11 | 20 |
| A 8.3 | 8.0 | 3 | 1 | 4 |
| A 8.3 | 8.1 | 4 | 1 | 5 |
| A 8.3 | 8.2 | 6 | 2 | 7 |
| A 8.3 | 8.3 | 8 | 5 | 9 |
| B | 8.3 | 46 | 42 | 46 |

For A 8.3 with its own geometry, snapping increased the number of skipped spans from 3 to 8. For B it reduced 57 to 46. The median largest edge disagreement on the 46 post-snap B failures was 0.0696 page widths. Seventeen exceeded 0.09. An across-the-board change in snap tolerance does not reliably address this problem. Holding topology fixed gives a cleaner geometry comparison than changing both checkpoints. These counts describe one panel. Overall quality after switching weights remains uncertain.

**Paired intervention.** For a single header immediately adjoining a single body, I changed only the two horizontal header endpoints in a private copy to match the body. A candidate had to avoid any new positive-area intersection with another occupied region or overlay, using a normalized numerical tolerance of one millionth. I kept all other boxes, cuts, header height and text fixed. The same title emitter recovered every column title for 8/8 A and 46/46 B mismatches, with both Helvetica-Bold and Times-Bold. The V8.0 pair had 13/14 feasible, with a genuine collision on the remaining proposal. This supports a shared boundary constraint on eligible tables. It does not validate arbitrary resizing. A production solution should allocate the space inside the partition, update affected rules and spacers, preserve intentionally partial or spanning headers, and verify physical and semantic alignment again. A separate path is needed for deliberately unheaded tables.

## What was really supervised

I verified the split manifests with [the production loader](../../src/document_ocr/synthesis/flow_v8/compiler.py#L1567), re-encoded each training page, ran the actual table packing code and compared the compiled records by physical page key. The 1,504 staged training fronts shared between V8.0 and V8.3 have identical cargo and freight evidence objects on every page, unchanged frames and unchanged region-kind sequences. The serialized topology tokens differ on 39 of them. Cluster sampling weights differ, so identical labels do not imply identical training exposure. The table evidence objects also match on all 1,564 V8.3 fronts shared with V8.1 and V8.2.

| Staged training fronts | V8.0 | V8.3 |
|---|---:|---:|
| Total | 1,504 | 1,564 |
| Direct style control | 780 | 795 |
| Direct freight presence or absence control | 789 | 804 |
| Positive exact terminal cargo counts | 144 | 145 |
| Positive exact terminal freight counts | 88 | 90 |
| Cargo width vectors enabled for full velocity supervision | 346 | 348 |
| Freight width vectors enabled for full velocity supervision | 163 | 164 |

There are two further distinctions behind those totals.

* **Which records count as covers.** The published comparison and compositional bank use staged fronts. [Stage 1](../../scripts/train_flow_v8_stage1.py#L220) and [full Stage 2](../../scripts/train_flow_v8_stage2.py#L287) train on all pages with the [effective page role](../../src/document_ocr/synthesis/flow_v8/schema.py#L552). V8.3 supplies 1,636 cover prompts including 55 staged riders and 17 staged legal sheets, all 72 additional assignments based on proposals. Forty of the 72 lack a shipper role in the encoded sequence. Only 26 meet the generator's cover compartment test. Validate the assignments separately, especially when training for covers. A repeated cover or incorrect staging can also explain disagreement, so these 72 are not established annotation errors.
* **What counts as a target.** [The topology encoder](../../src/document_ocr/synthesis/flow_v8/grammar.py#L162) assigns an ordinary count token to exact counts, then known lower bounds of at least two, then proposals of two through seven. [Stage 1 training](../../src/document_ocr/synthesis/flow_v8/topo_lm.py#L146) masks unknown counts but trains all these ordinary tokens. Among 1,379 positive cargo tokens on V8.3 staged fronts, 145 are terminal, 383 lower bounds and 851 proposal-derived. Freight has 704 positive tokens, comprising 90 terminal, 106 lower bounds and 508 proposals. Of these proposal-derived counts, 194 cargo and 108 freight lack the separate attribute-group agreement signal. A lower bound can be right, and many agree with a proposal. It still has a different evidentiary status from a verified endpoint.

[Stage 2](../../src/document_ocr/synthesis/flow_v8/trainer.py#L187) uses certified style and freight controls or unknown, whereas Stage 1 substitutes proposals. The [count loss](../../src/document_ocr/synthesis/flow_v8/flow_model.py#L725) respects censoring, but packing takes a lower bound as the active width count when no exact count exists. If all internal cuts through that count are known, it supervises a complete width vector including the inferred last span. This applies to 273/348 cargo and 93/164 freight width targets. No lower bound in the staged V8.3 front comparison was smaller than its recorded proposal count. There is no demonstrated crop of an extra column here. Keep this distinction visible for future corpora, particularly beyond seven columns.

## The compiled comparison includes invented table geometry

The [compiled-record renderer](../../src/document_ocr/synthesis/flow_v8/renderer.py#L1004) creates cuts when none can be resolved. I traced the count token and output cuts together. All 185 unknown cargo counts on staged training fronts became the same five-column fractions. All 216 grid-positive but count-unknown freight cases became four columns. Of the 216, only 21 had a direct positive grid control, with the remaining 195 based on proposals. This means 185/592 five-column cargo plans and **216/244 four-column freight plans** in the compiled reference carry these defaults. In staged validation the corresponding figures are 22/64 and 7/14. These are useful rendering conveniences for inspection. Report observed geometry and imputed geometry separately. The defaults do not prove training received those exact coordinates, nor does their existence invalidate metrics that only inspect the outer rectangle.

## Heading order contains structure absent from the model

The [column planner](../../src/document_ocr/synthesis/flow_v8/renderer.py#L658) assigns cargo functions by count and width, and freight functions by count alone. I recovered the ordered heading evidence for the 1,658 staged front pages. For each compiled page I joined the proposal by physical address, verified the native JSONL record hash, source and logical indices and raster binding, and required the attribute review to match the proposal digest, region ID and ordered heading groups. I required the observed group count to equal the reconstructed plan count. Agreement between these machine readings is useful evidence, without constituting human-certified labels.

I uppercased and stripped punctuation and whitespace within each group. I used a single group equal to RATE for the rate test and equal to HM for the flag test. A dedicated rate slot and the combined rate/basis slot both count as compatible. For cargo description I accepted one group containing DESCRIPTION or PARTICULARSOFGOODS, with either a dedicated or combined description slot.

| OCR heading test | Training compatible | Validation compatible |
|---|---:|---:|
| Cargo description | 1,082/1,098 | 50/52 |
| HM in a dedicated HM slot | 2/30 | 0/7 |
| RATE in a rate-capable slot | 112/471 | 12/30 |

On six-column freight forms the observed RATE appeared second, third or fourth. The current plan fixes it third. Of 67 training cases also having a terminal count and all internal cuts, 65 put RATE in the position the new plan calls BASIS. Sixty-two of those 65 come from one isolation group. In the broader test the 359 incompatible training matches span 22 groups and 18 validation matches span seven. The HM result is concentrated in three training groups and one validation group. The counts establish that some conventions are missing. Their population frequencies remain uncertain. A different schema that moves titles and data together can produce a valid synthetic form. The missing capability is keeping a real convention together when varying the form.

Before generating stationery text, assign each table an explicit ordered set of semantic functions, including fused or optional columns. Keep one owner and column identity through planning, titles, units, data placement and continuation. A vocabulary bank can then vary the wording safely. The existing ordered heading groups provide evidence for generating such conventions. They are not supervision for every entered row.

## Controls should be checked after compilation and selection

I reconstructed the independent audit's 200 requests from the same random generator and seeds, then compared the 200 retained slots after six retry rounds, including the three exhausted slots. A separate fresh test used the generator saved by this audit with 256 controls sampled using NumPy seed 745313 and document seed base 11957301 with stride 17. Mode A and mode B below use V8.3 geometry.

| Test | Fresh A | Fresh B | Earlier 200 before retries | Earlier 200 after retries |
|---|---:|---:|---:|---:|
| Density bucket from realized leaf count matches request | 181/256 | 248/256 | 128/200 | 125/200 |
| Grid flag matches request | 256/256 | 256/256 | 200/200 | 200/200 |
| Grid assigned to owner of kind freight_table | 90/116 | 113/116 | 77/92 | 76/92 |
| At least one fixed freight heading fails to fit | 6/116 | 0/116 | 4/92 | 2/92 |
| Five-row freight test loses a row or cell at 8 pt | 33/116 | 30/116 | 20/92 | 19/92 |
| Same test at 7 pt | 25/116 | 20/116 | 14/92 | 14/92 |

On the earlier post-retry panel, **all eight skipped cargo headers passed coherence**. Six recovered all headings under the private intervention above. One was nonadjacent and another would collide with occupied material. These are concrete exceptions to a blanket correction. The post-retry density result included 17 of 54 sparse and 15 of 43 dense requests. The [bucket definition](../../src/document_ocr/synthesis/flow_v8/grammar.py#L128) counts physical leaves. Available space requires a separate measurement. Document whether this is a preference or a requirement and report conditional outcomes. The compositional sampler [records density relaxation](../../src/document_ocr/synthesis/flow_v8/compositional.py#L469) and sets its returned bucket to the realized one. Compare against the original request.

On fresh A, 23 of the 26 non-table owners were freight_unspecified and three were freight_panel. [Blueprint conversion](../../src/document_ocr/synthesis/flow_v8/trainer.py#L1095) corrects a grid-negative charge box labeled as a table. The [positive branch](../../src/document_ocr/synthesis/flow_v8/trainer.py#L1149) and the [clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4608) will select any freight_charges region when no freight_table owner exists. An unspecified owner is an unresolved classification. A panel is a concrete discrepancy. Conversely, an ordinary freight payment panel is legitimate even with a negative grid control. Preserve this distinction and resolve the final owner explicitly before selecting a table.

**Freight pressure test.** I used the [row placement rules](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5045) and production cell fitter at fixed nominal sizes in Helvetica, with the original 4.6 pt floor. The payload is a single prepaid unit in USD, four service rows from the existing generator and their total. The applicable amounts are 1250, 125, 160 and 60, totaling 1595. I checked every nonempty field applicable to the schema, including the first-column inset, exactly one line per cell, and every row down to the total. The production loop stops on insufficient height and excludes any cell that fails its one-line test. On fresh A at 8 pt, 19 grids ran out of vertical space and 17 had a charge-description cell fail. Causes overlap. These are capacity probes on identical content. Some forms can legitimately be filled with fewer charges. Decide how much of a ledger can fit, route remaining rows explicitly and check the emitted labels and totals before accepting a bill.

## Decision

Keep the current weights available for these tests. Require the selected partition to own a usable table, a declared ordered schema, compatible header and body, sufficient space for a declared amount of content and a traceable source for each reference metric. Recheck those outcomes on the actual retry and mixed-mode path. The most direct repairs are shared header coordinates, an explicit table schema, and measured row capacity. A targeted training change becomes justified if fresh forms still systematically miss those capabilities after correction or if the cost of resampling removes entire supported families. None of these probes estimates KIE improvement.
