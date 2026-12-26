# From the 53 original observations to current answers

## Decision and scope

The direct component contains **53 distinct historical training bills**. It preserves 103 ordered page occurrences and 8,646 regions. All 53 are in the 200-source register. These are the current answers to the retained anonymized OCR. Neither the old target nor a fresh reading of a more legible PDF can establish what survived into that observation. The [labeling reference](../../BILL_OF_LADING_LABELING_REFERENCE_V2.md), especially section 17, the [R35 instructions and deterministic checks](../../src/document_ocr/labeling_agents/r35_validation_gold.py), and the actual reduced direct task determine the answers. R35 is the name of the active schema in the modern comparison. R37 denotes a data iteration.

Three scopes had distinct reviewed ledgers. The [common review](policy.md) covers the bill, dates, party attributes, routes, service, amounts and other common fields. The [identity review](reader.md) covers exposure, title, principal, code and scoped typed identifiers. The [physical and cargo review](semantics.md) covers equipment, seals, temperature, placements, packages, marks and handling. These are AI-assisted development decisions. The quantitative comparisons below measure consistency with this adjudication. There is no independent human-certified truth set for this refresh.

## How we read the additional 41 bills

The [pilot](../r38-baseline-qualification-20261226/experiments.md) had established complementary failure modes. We kept three distinct tasks for each bill. B lists scalar claims, quotes, exclusions and uncertainties. F gives the proposed full modern answer. E challenges specific distinctions in service, handling, principal and registration. The full answer alone is insufficient. Neither a model majority nor the presence of a number anywhere on a page determined inclusion.

The 12 prior reads per task were reused by document key. I submitted only the other 41 training observations under the same protocol, using `deepseek/deepseek-v4.1-flash-1214`, OpenRouter zero data retention, data collection denied, a provider allowlist, and the same high reasoning and output allowance. The request input was the retained anonymized OCR with spatial context. No source PDFs or evaluation records were sent. The private ledgers retain the exact bindings, route, usage and responses. The extension had one incomplete B attempt, logged separately with zero returned cost. A replacement supplied the missing read. All 159 required answers were available.

| Read | Reused pilot USD | New USD | Additional completed |
|---|---:|---:|---:|
| B | 0.136368390 | 0.428707258 | 41 |
| F | 0.062779073 | 0.200720980 | 41 |
| E | 0.019921428 | 0.064793773 | 41 |
| All | 0.219068891 | **0.694222011** | 123 |

Together these three tasks consumed $0.913290902 including the reused portion. Other exploratory pilot prompts are outside this figure. This gives a cost for machine suggestions only. Local review, evidence work and computation were substantial. No separate paid relabeling of 1,435 synthetic descendants took place.

## Why the join matters

The [assembler](../../scripts/r38_baseline/direct.py) binds every reviewed input before accepting its answers. For common positive paths it checks that a quoted string occurs exactly once within its named region. For schedule fragments it checks the exact offsets. Repeated occurrences need explicit locations. Common omissions have reasons. Shared equipment keys are checked across the two schedules. An identification receipt cannot introduce a second incompatible assignment to the same field. All allocated paths must account for the final projected scalar inventory. The assembler then checks relationships, canonicalization, deterministic findings and post-OCR challenges. Reordering or changing even one reviewed input invalidates the signed-off decision for the associated receipt.

The private directory `root/direct` contains nine bound JSONL files. `observed` is the observation. `resolved` and `proofs` are common decisions and evidence. `adjudicated` is the identity review. `reference` and `physical` are the two cargo and equipment registers. `proof` is the merged evidence and findings register, `decisions` records individual resolutions and `direct` holds the exported rows. The digest of `inputs.sha256` is pinned in [build.py](../../scripts/r38_baseline/build.py).

* The direct pass accounted for 3,124 field facts, 469 category facts and 213 cargo facts under the trainer's scorer. These are overlapping scoring views. Required nulls do not represent printed values.
* There were **78 diagnostic challenges on 36 bills**. A general gate can miss an original count written before its heading, an interrupted bill number, a numeric occurrence with the same digits as a different role, or a size code fused with the load pair. Each disposition names the exact finding and cites retained locations. Reusing an old acceptance on a new packet fails even if the new packet has no warnings.
* Three direct bills have multiple package levels with placements. Their allocations refer to the first level, explicitly recorded as such. One has 1,800 cartons on 20 pallets. Teaching 1,820 packages would be wrong. Separate additive lines can instead support a sum. Unsupported row quantities stay absent. See the [paired clerk experiment](pair.md) for the consequences of losing this information.
* One pilot demonstration was unchanged on all 39 leaves. Another matched 45 of 46. The final address ended at the printed street block without appending a redundant locality. These demonstrations are regression controls drawn from the 53, so they cannot estimate accuracy on a new population.

## Validation and runtime

Three warm reconstructions averaged 0.686 seconds per full panel, with 205,980 KiB peak host RSS in this process. Six mutation families were rejected on all 53 examples, covering identity, source binding, removing a proof path, fragments, label changes and resolution. A further 36 missing or changed challenge dispositions were rejected, for 354 total. The preflight gave 53/53 eligible, no truncation and no duplicate. These are integrity and policy checks. A reviewer can still misread a document.

Two shared validators warranted corrections. The [relationship checker](../../src/document_ocr/synthesis/paddle_validation.py) now distinguishes an absent package count from zero, refuses inconsistent allocations and can check an explicitly named nested level. The [OCR witness code](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py) recognizes counted compact equipment surfaces, explicit height and class combinations, constrained adjacent load tokens, and additional original-count headings. It distinguishes a high-cube reefer from a standard-height reefer or general-purpose box. See [regression tests](../../tests/test_r38_baseline_validation.py). Other work in the same OCR module proceeded concurrently. The comparison below keeps that other work constant.

| Isolated check | Before | After |
|---|---:|---:|
| Supported compact count immediately followed by X and a renderer pair | 0 of 86 | 86 of 86 |
| Three matched print probes | Two flagged, one clear | No remaining flags |
| Package checker, 1,488 C rows, missing-key exceptions | 80 | 0 |
| Common 1,279-row relationship check, two five-repeat median timings per version | 3.11 and 3.48 ms | 2.34 and 2.51 ms |
| Whole C evidence scan, two interleaved calls per version | 10.80 and 8.97 s | 10.01 and 9.89 s |

Against C, 50 of the former missing-key cases passed. The other 30 now produce explicit relationship errors. Another 129 remained rejected in the absence of allocation-level metadata. This benchmark intentionally called the generic checker without the generation-side level choices. It does not show that those 159 C rows have bad labels. The isolated evidence changes left all 1,488 lists of flags on C unchanged. The mean runtime difference was about 0.7%, below the run-to-run variation here, with 424,644 KiB combined peak RSS. No trainer hot path was added. The new offline checks have no earlier production equivalent.
