# Frozen extractor evidence and a booking-reference contradiction in synthesis

[Main findings](../r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md) · [Evidence and replay](replay.md)

26 December 2026. CPU analysis of the four completed step-186 files in `artifacts/flow_v8/llg_benchmark` (298 generations on 149 bills). The results describe these saved generations. I ran no inference, model training or paid call.

## A target conflict hiding in an equipment distractor

The current generator deliberately injects a valid-looking ISO 6346 equipment number as an unrelated reference on some bills without equipment. The idea is to teach the model to reject an apparent container when the context belongs to another role. I traced this path after finding spurious equipment in real predictions.

1. `src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py`, around lines 3173–3187, samples the value at a nominal 28% rate among zero-equipment bills. It computes a valid check digit. The code only sets the option on those bills.
2. `src/document_ocr/synthesis/flow_v8/clerk.py`, around lines 261–270 and 2983–2987, picks one of eight labels and prints an additional reference with an empty target-path binding. **One possible label is BOOKING REF.** This is also a genuine positive heading at line 98. See the field binding around lines 3146–3147. The inherited booking rule in `src/document_ocr/label_schemas/bill_of_lading_r34.py` lines 244–251 explicitly accepts Booking Ref. R35 retains this field at `bill_of_lading_r35.py` line 819. Rejecting that value as equipment is consistent with the heading. Ignoring its booking interpretation creates a second problem.
3. I joined every accepted row to its manifest by ID, including D's top-up. I uppercased individual OCR regions and removed non-ASCII-alphanumerics. For a strict local witness I required the **same region** to contain BOOKINGREF immediately followed by the complete normalized value. Adjacent-region possibilities are excluded. A positive uses the final booking answer. A distractor uses the separately generated value. I checked that no distractor equals the answer and that every different, nonempty answer in the conflicting cases is itself visible in a region.

| Bills | C | D |
|---|---:|---:|
| Zero equipment | 219 | 217 |
| Deliberate ISO reference visible in OCR | 55 | 58 |
| Excluded reference under BOOKING REF in a single region | **7** | **7** |
| Of those, no booking answer | 3 | 2 |
| Of those, another booking answer visible separately | 4 | 5 |
| Same local cue with a target booking across the whole file | 6 | 12 |

Six affected seeds overlap, giving eight distinct scenarios across C and D. The last row counts correctly labeled bookings with exactly that cue. The pattern includes only a small fraction of the corpus. It establishes a real contradiction in role assignment without estimating how many KIE errors it caused.

**Change the contract for distractors.** A decoy for one field must have a disposition for every other applicable role. Here use an unambiguous non-booking heading for the unrelated value or make it the single actual booking with correct evidence. A genuine disputed second booking needs review. Apply the same cross-check to donor reflow, office references, shipment versus party identifiers and payment prompts. Verify the disposition after OCR and after token clipping. Preserve examples where an apparent equipment number legitimately serves another purpose.

Simple frequency controls could mislead. A scan for any checksum-valid ISO-shaped substring outside the inventory on zero-equipment bills gave 55/219 C, 59/217 D, 1/20 current real evaluation and 0/36 historical real training. The scan omits split values and can include references and coincidental substrings. The two real denominators are small. Keep this explicit challenge mode separate from a real-frequency comparison. No measured causal effect of the 28% setting follows.

## What schema-aware decoding reveals about the same models

I independently joined all records by document ID, checked their references against the current canonical R35 targets, and rescored all documents, including malformed answers, using the production case-insensitive structured metric. All 64 non-timing entries across the four result blocks in `llg_benchmark_summary.json` reproduce to reported precision, including wins, losses, ties and length counts. Strict means task canonicalization succeeds and no duplicate object keys occur. The production scorer can award facts for parseable schema failures.

| Model and real split | Greedy composite | Constrained composite | Change in points, paired 95% interval | JSON parses before → after | Strict before → after |
|---|---:|---:|---:|---:|---:|
| C Val 60 | .78216 | .81407 | +3.19 (+0.70 to +6.60) | 48 → 55 | 30 → 45 |
| D Val 60 | .68899 | .76288 | +7.39 (+0.92 to +15.14) | 38 → 50 | 19 → 38 |
| C Ext 89 | .71666 | .73425 | +1.76 (−2.43 to +6.10) | 71 → 79 | 35 → 55 |
| D Ext 89 | .69840 | .76044 | +6.20 (+2.40 to +11.47) | 64 → 77 | 27 → 55 |

D minus C on constrained Val is −5.12 points (−11.60 to +0.54). On Ext the ordering **reverses** relative to greedy, from −1.83 to +2.62 points (−2.93 to +7.85 for the constrained comparison). Both between-model intervals include zero. The paired intervals use 10,000 document resamples with NumPy seed 20261226, recomputing the three pooled F1 ratios each time. They exclude training variation and family dependence. These comparisons do not establish which generator transfers better to deployment.

The original malformed cases account for most of the gains. The following entries partition the change in pooled composite exactly, up to rounding. For each of the three components write N = twice the true positives and D = the predicted plus reference count. A group's contribution is (change in its N − mean of the two overall F1s × change in its D) divided by mean overall D. Average the three component contributions.

| Model and split | Originally malformed | Originally parsed, schema failed | Originally passed schema | Both parsed, subset score before → after |
|---|---:|---:|---:|---:|
| C Val | +3.15 | +0.16 | −0.12 | 47 bills, .8550 → .8581 |
| D Val | +10.53 | −3.15 | +0.01 | 34 bills, .8505 → .8481 |
| C Ext | +3.73 | −1.89 | −0.08 | 67 bills, .8280 → .8234 |
| D Ext | +4.43 | +1.75 | +0.02 | 62 bills, .8282 → .8498 |

On the 46 one-unit Ext bills C rises from .6331 to .7433, with ten newly parseable and one newly broken. On the 33 both parse the change is .7885 to .7972. On the 29 multi-unit bills C drops from .7506 to .7269. Overall Ext cargo-relation F1 drops from .7846 to .7724. D Ext improves on both one-unit (.6333 to .7268) and multi-unit (.7401 to .7915) bills. If every non-strict document returned no facts, the constrained Ext composite would be .6134 for C and .6871 for D, illustrating how much the result depends on the application treatment of invalid output. This hypothetical policy is separate from the published score.

### Where the model ordering reverses

Using the same contribution formula, partition the constrained D minus C difference by the reference equipment count. Each contribution is in **percentage points of the whole split's composite**.

| Split | Zero | One | Two or more | All | Of the multi-unit contribution, both parsed |
|---|---:|---:|---:|---:|---:|
| Val | +0.13 | −1.36 | −3.89 | −5.12 | −0.88 |
| Ext | −0.89 | −0.57 | +4.07 | +2.62 | +4.08 |

The last column is part of the multi-unit column. Rows can differ by 0.01 from rounding. On Val, most of D's multi-unit deficit comes from differing parse success. On Ext, virtually the entire multi-unit advantage remains on the 22 bills that **both** models parse. There C scores .8379 and D .9045, with cargo relation F1 of .8935 and .9582. Across all 70 jointly parseable Ext bills the scores are .8143 and .8456. Among the 47 jointly parseable Val bills they are .8439 and .8306. Dropping any one document leaves D behind on Val (−6.20 to −3.28 points) and ahead on Ext (+1.19 to +3.80). This sensitivity check does not address multiple correlated examples, random training variation or uncertainty about future bills.

A blanket claim of a regression in the newer synthetic data would miss this interaction. Retain the single-unit, multi-unit, parse-success and relationship breakdowns on both panels in any baseline. Use common decoding and track the denominator of every selected subset. Neither the split difference nor joint parse success isolates Flow from the clerk, sample selection or model optimization.

## What remains wrong when structure is controlled

All 149 serialized reference strings, re-tokenized with the checkpoint tokenizer and terminated with EOS, pass the current task's compiled grammar. All 261 parseable constrained predictions across the four files also pass that check. The grammar admits syntactically valid strings which fail stricter validation. C Ext has 24 such failures and D has 22. In 15 C and 14 D bills an inventory or placement identifier has the four-letter, seven-digit shape but fails the check digit. In all 15 C and 18 D cases reported as too-short goods lists the list was nonempty with a failing child. A complaint about list length can thus be downstream of a bad value.

Across those 15 C Ext bills there are 25 occurrences of invalid equipment IDs and 15 distinct bill–value pairs. Only three pairs appear verbatim after normalization within an OCR region. None of the 25 occurrences differs solely in the check digit from a gold ID. Four of the 15 bills have **no** target equipment. Ten emit more inventory or placement entries than the reference. Nine of the ten with a parseable original greedy result already had at least one invalid equipment identifier. D Ext shows a similar pattern. Of 30 occurrences across 14 bills, two differ solely in the check digit from a gold ID. Three of the 17 distinct bill–value pairs appear in a region. Three bills have no gold equipment and nine overproduce inventory or placement entries. All nine with a parseable greedy result already had at least one invalid equipment identifier. These results implicate unsupported generation, association, and copying as well as occasional OCR-visible invalid numbers. They do not support repairing check digits by default. Keep the candidate inventory, the validated evidence and decisions about each placement linked. Treat shortfalls in the region test cautiously because OCR can split an identifier.

Among the 55 strict constrained C Ext outputs, aligned exact field matches are 31/57 shipping marks with 78 predicted, 28/55 descriptions with 55 predicted, and 188/256 party-identifier scalar leaves with 294 predicted. Across the 55 strict D Ext outputs these same counts are 21/72 with 39 predicted, 26/55 with 55 predicted and 186/266 with 316 predicted. Only 44 bills are strict in both. The last group counts identifier types and values separately. These counts on selected documents cannot estimate full-panel F1. They suggest concrete tests of scope, segmentation and ownership even if output syntax improves.

## Protocol limitations and replay

The separate benchmark uses `bench_llg_exp_cd.py` around lines 130–213, `eval_r37_v2_gate.py` lines 48–76 and `benchmark_v25_500_gpu.py` lines 214–279 and 339–385 in the local engineering scratch directory. The loader, prompt and spatial settings correspond to both selected checkpoints. The 16 saved spatial companion tensors match those in each adapter. Inputs use normal Paddle alignment and the 6,140-token per-page limit. The decoding loop strips labels, supplies only encoder features, sorts by length and restores the original order. This code review and the input receipts do not prove which tensors a live process actually loaded.

The comparison changes several things at once. The constrained script merges the adapter, runs an ascending-length batch of four, enables a trailing-repetition stop and requests 3,600 **new** tokens. The training evaluator recorded batch two, descending length for scheduled Val and a generation maximum length of 3,600. Any future direct measurement of grammar effect should switch only the logits processor within the same inference harness. Save token IDs and stop reasons. Character length of 8,500 in the benchmark is a proxy. Among malformed constrained strings, 4/5 C Val, 9/10 D Val, 4/10 C Ext and 7/12 D Ext show a trailing repetition by the repository rule after retokenization. This does not identify the actual stop reason.

Use the private decode probe directory with the local training Python interpreter, repository root and src on PYTHONPATH. Set H to the directory containing the three scratch scripts. Run from repository root with CUDA disabled. `prev.py` supplies the previous review's metric helpers. `ana.py` checks source and checkpoint identity and decomposes scores. `grammar.py` validates strings without loading any extractor. `residual.py`, `ids.py`, `decoy.py`, `references.py`, `decoycause.py` and `booking.py` trace failures, candidates and groundings. `decoylabels.py` is exploratory and also counts neighboring cues. Use `booking.py` for the final same-region counts. Check `inputs.sha256` for the prediction-file snapshot and summary. The checks require all four complete step-186 outputs.
