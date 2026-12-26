# Phase 4 output audit

[Back to the independent review](../r38-flow-v8-phase4-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

I replayed saved generations against the current R35 direct Val and Ext references using the repository scorer, the checkpoint-124 tokenizer, and the same case-insensitive comparison. I matched document IDs and checked stored JSON and schema flags. No new generations, training, or inference interventions took place. Retokenized lengths omit special tokens. They approximate the historical decoder count because decoded text can be tokenized more than one way.

## What the outputs show

| Real split and checkpoint | Parseable | Schema valid | Repeat to near limit | Other invalid | Composite | Single edit | Complete prefix |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original V8 Val 124 | 37/60 | 20 | 9 | 14 | .59738 | .60378 | — |
| Phase 4 Val 124 | 43/60 | 25 | 4 | 13 | .69597 | .69754 | .72979 |
| Phase 4 Val 186 | 46/60 | 25 | 3 | 11 | .69189 | .70594 | .71117 |
| Option B Val 186 | 53/60 | 38 | 3 | 4 | .79260 | .79071 | .80613 |
| Phase 4 Ext 124 | 64/89 | 31 | 11 | 14 | .61599 | .61824 | .66237 |
| Option B Ext 186 | 77/89 | 41 | 3 | 9 | .80559 | .81859 | .82799 |
| R37 v2 Ext 186 | 68/89 | 37 | 9 | 12 | .76882 | .78678 | .80409 |

The report's scratch scripts classify invalid outputs by a 6,000-character cutoff. This misses one Phase 4 Ext loop and two v2 Ext loops. I split on 3,550 retokenized output tokens, then independently checked actual repetition. All 11 Phase 4 Ext long failures are 3,598–3,599 tokens under the 3,600-token greedy configuration. Their most repeated exact 16-token span occurs 41–2,956 times. On these same bills reference lengths are 540–1,683 tokens and no span repeats more than 11 times. All 14 remaining malformed Ext outputs are 445–1,447 tokens, maximum repetition 18, against a reference maximum 20. Val 186 additionally has one clear repetition failure short of the limit at 2,319 tokens and 54 occurrences. This is a distinction between sustained repetition and length. Gold Ext lengths reach 2,143 tokens. A larger output budget has no obvious mechanism for restoring ordinary sequence transitions here.

| Ext reference equipment count | Bills | Phase 4 near-limit repeats | Other Phase 4 malformed | Option B near-limit repeats | Other Option B malformed |
|---|---:|---:|---:|---:|---:|
| 0 | 14 | 0 | 6 | 2 | 3 |
| 1 | 46 | 4 | 6 | 1 | 4 |
| 2–4 | 10 | 2 | 0 | 0 | 0 |
| 5–9 | 9 | 2 | 0 | 0 | 1 |
| 10+ | 10 | 3 | 2 | 0 | 1 |

The reported five malformed high-count outputs include three repetitions. Eight of the eleven near-limit failures occur below ten containers. Three occur on single pages. There is no overlap between the three Option B and eleven Phase 4 near-limit sets. Five Ext bills fail JSON in both runs. The 20 that fail only in Phase 4 split evenly between near-limit and other failures. This establishes susceptibility to model-specific collapse even on short bills.

## Is this mainly punctuation?

The scorer at src/document_ocr/training/metrics.py, lines 452–505, gives malformed predictions an empty set of predicted facts. Parseable predictions can score despite failing strict canonicalization in training/tasks.py, lines 496–505. Two diagnostic rescoring variants use no reference information to change outputs.

* **Single edit** tries one insertion, deletion or substitution from the six structural JSON punctuation characters excluding quotes, outside strings and within three characters of the first decoder error. Keep a repair only when exactly one unique object results without repeated object keys. On Phase 4 Ext this converts 1/25 failures to a parse and zero to schema-valid. Val 124 converts 2/17, again zero to schema-valid. This specific probe does not cover multiple breaks or damaged string quoting.
* **Complete prefix** keeps only complete top-level members from the beginning of each failed output up to a malformed, repeated or terminal member boundary. Python raw_decode parses each whole value with duplicate-key rejection. The synthetic closing brace can convert a radically incomplete record into a schema-valid one because most fields are optional. Both models gain. The residual Ext gap is 16.56 points, versus 18.96 raw. This measures some evidence already emitted before failure. It is neither an upper bound on successful decoding nor a safe serving patch.

Every Phase 4 Ext near-limit failure lacks the literal goodsItemDetails and splitGoodsPlacement keys. The first unfinished top-level member is containerInformation on eight and parties on three. Seven repeat 47–66 complete quoted equipment identifiers each. All eleven combined contain 412 quoted identifier occurrences, versus 106 expected. Counting case-insensitive string matches as a multiset within each bill, clipping repeats to reference multiplicity and ignoring row ownership, only 48 occurrences match. The fourteen shorter failures reach goodsItemDetails but match 27/84 expected identifier mentions with 52 emitted. These are diagnostics of the raw string, independent of JSON parsing. A repair of punctuation alone cannot supply absent evidence.

### Two ten-container examples on Val

Zero-based Val row 43 has 1,539 gold tokens. Phase 4 step 124 emits 1,456 tokens and gets 20/20 cargo relations and 108/122 field values. It still has a repeated key and fails schema. Step 186 emits 586 tokens and entirely omits containerInformation, goodsItemDetails, equipmentIdentifier, sealNumber, packageQuantity and splitGoodsPlacement. After the unique one-character repair it recovers 30/122 fields and 0/20 cargo relations. The missing structure is a substantive regression, even though a syntax error triggers the all-zero score. Row 19 instead reaches the token limit in both checkpoints with 70 then 147 equipmentIdentifier keys versus 20 expected. The latter generation reaches splitGoodsPlacement and repeats packageQuantity 135 times.

## Separate failure modes on parseable generations

* Among 57 shared-parseable Ext bills, 52 require equipment and allocations. Phase 4 drops at least one of those two sections on 11/52. Five miss both, two miss only the equipment array and four miss only allocations. Ten of the eleven are single-container bills, affecting 10/32 singletons versus 1/20 multi-container in this comparison. Option B drops neither section on these 52. Four of the eleven Phase 4 omissions still pass schema. The root model in label_schemas/bill_of_lading_r35.py, lines 829–851, permits missing sections and checks that present allocations refer to an equipment entry.
* Every one of the seven package-array too_short errors on Phase 4 Val 186 occurs on a **nonempty** array with an item-level validation error. Same for 12/12 goodsItemDetails at that step and 18/18 on Ext. Count nested errors before treating the aggregate list diagnostic as a failure to print any packages. On Ext, invalid equipmentIdentifier values affect 10/64 Phase 4 parseable outputs vs 13/77 Option B. This is shared technical debt.
* Standard json.loads keeps the last value on a repeated key. On Ext each model has three parseable documents with conflicting repeated keys, two still schema-valid. Phase 4 examples involve country, addressLine or placeOfDelivery. Treat conflict-free parsing as a separate diagnostic.

## Implications for the next experiment

Training labels do contain both absence and long-list patterns. Of 1,488 targets each, Phase 4 has 211 with zero containers and 143 with ten or more, Option B 243 and 129, v2 212 and 134. Across these runs and all 149 references, an equipment array always co-occurs with at least one allocation and absence co-occurs with zero allocations. Exact nested field shapes have similar coverage across these corpora. Replacing scalars by a placeholder and lists by the set of distinct child shapes, Phase 4 and Option B match 128/129 real equipment shapes each and 127/149 vs 126/149 real goods shapes. This ignores multiplicities, values, evidence locations and copying difficulty. Simple absence of long-list labels cannot explain the difference.

Compare unchanged greedy decoding with independent constrained redecoding on fixed checkpoints first. Test JSON structure and duplicate-key prevention separately from reference integrity, unique equipment identifiers and list ending. Measure missing sections, spurious sections on zero-equipment bills, exact links, coverage of singleton cases, loops and runtime alongside the full original scorer. A global no-repeat limit of 16 tokens makes 66/89 Ext and 48/60 Val reference strings impossible, since they legitimately repeat a 16-token span. Eight-token blocking affects 88/89 and 60/60. Keep any count prior soft unless established from input. For training diagnosis, compare teacher-forced continuation versus termination probabilities at the gold last row, then against generated prefixes. This would test the proposed mechanism directly. Saved text alone cannot establish that casing, layout, decoding or training mix caused the collapse.

## Reproduction

The scratch directory contains check.py for matching, tokenization, first-error edit and schema replay, probe.py for prefix analysis, error nesting and repeated spans, target.py for target shapes and matched Val examples, footprint.py for raw malformed strings, and section.py for paired array coverage. Run the scripts from the repository root with the training interpreter, repository src and scripts on PYTHONPATH and R, O, B and V pointing respectively to the Phase 4, original V8, Option B and v2 training directories. The aggregate logs contain no source or generated shipment strings. receipts.json records scored-file hashes. The probes used CPU and local files only. They evaluate saved generations. No model or dataset was modified.
