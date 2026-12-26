# What can the existing data teach a table generator?

[Return to the layout experiments](../r38-flow-v7-supervision-and-layout-experiments-2026-12-24.md) · [Original audit](../r38-flow-v7-post-training-second-audit-2026-12-24.md)

**The current evidence supports a new experiment on ordered columns and header layout.** It does not establish that a model can infer the whole table, assign arbitrary shipment facts to individual columns or learn the true frequencies of rare forms. The largest opportunity is to use the evidence already collected about which printed lines form each heading. They provide bounds on possible column divisions even where the exact wall is unknown. A second opportunity is to learn a count with uncertainty, and produce a consistent sequence of occupied columns.

## Population, scope and units

I reused the epoch-300 Run 6 reader split of 2,395 training pages and 127 held-out development pages, with 284 and 52 disjoint isolation groups respectively. This is the same held-out split used for model selection and diagnosis, so it is exploratory. The unit below is one track on one page. A group can contribute to more than one count or quality tier. I report group counts because some templates contribute hundreds of observations. No private heading text, source IDs, generated training labels or permission changes are included here.

The V2 contract in `scripts/r38_v2/contract.py:34–37,89–107` gives each slot four independent masks for occupancy, horizontal start, header divider and body divider. The suffix logic in `scripts/r38_v2/tables.py:26–44` requires proof to declare unused columns. A fully observed count means every occupancy bit is known at the existing seven-slot capacity. Seven active columns reach the capacity and do not by themselves prove there is no eighth. The lower-bound case has a contiguous positive prefix and an unknown suffix. An entirely unobserved track offers no count information. An observed zero means zero columns under the track definition. A body-only panel might still exist.

| Track | Known positive count | Lower bound only | Known zero | No count evidence |
|---|---:|---:|---:|---:|
| Train cargo | 214, 58 groups | 512, 74 groups | 45 | 1,624 |
| Train freight | 150, 16 groups | 145, 15 groups | 192 | 1,908 |
| Held cargo | 17, 10 groups | 11 | 7 | 92 |
| Held freight | 3, 2 groups | 3 | 14 | 107 |

The cover-only training subset has 153 known positive cargo counts, 414 cargo lower bounds and zero observed cargo zeros. It has 100 known positive freight counts, 115 freight lower bounds and 79 freight zeros. An apparent rule that covers always have cargo would therefore confound selection with presence.

| Known positive count in training | 1 | 2 | 3 | 4 | 5 | 6 | 7 at capacity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cargo pages | 6 | 25 | 19 | 22 | 49 | 92 | 1 |
| Cargo groups | 3 | 3 | 4 | 17 | 28 | 8 | 1 |
| Freight pages | 0 | 0 | 4 | 3 | 4 | 137 | 2 |
| Freight groups | 0 | 0 | 4 | 2 | 4 | 6 | 2 |

One group contributes 83 of 92 six-column cargo examples, and one contributes 131 of 137 six-column freight examples. Conversely, five-column cargo appears in 28 groups. There are also 61 training pages with at least one proposal or attribute reader indicating more than seven freight headings. The two inventories have exactly the same ordered eight groups on 38, drawn from only six isolation groups, with 32 in one group. For the separate container schedule the corresponding counts are 12 proposals and seven agreements, six at eight and one at nine. These are review candidates, outside the two released tracks. Agreement alone does not grant full grid geometry or semantic eligibility.

## Count baseline and the cost of censoring

I evaluated simple training-only priors on *known positive tracks*. Presence is a separate choice. This comparison therefore says nothing about false-positive page-level activation. The first baseline uses the most common complete count by page. The second weights each eligible isolation group equally and each page within its group equally. A third uses a group-weighted stop distribution. For each rank j, calculate the fraction of weight stopping at j among rows whose end decision at j is observed. A lower bound m contributes continuation evidence for j < m and no end decision at m. Multiply the stop probability by the probability of reaching j. Remaining mass at seven is a capped tail. The point estimate is the mode. These are diagnostic controls without tuned thresholds.

| Model or statistic | Held complete cargo, exact | Cargo average absolute count error | Held freight, exact |
|---|---:|---:|---:|
| Run 6 decoded | 0/17 | 1.53 | 1/3 |
| Complete data, by page | 0/17 | 1.53 | 1/3 |
| Complete data, by group | 14/17 | 0.53 | 1/3 |
| Group-weighted with lower bounds | 14/17 | 0.53 | 1/3 |

Equal weighting of isolation groups shifts the cargo mode from six to five. Five matches 13/14 held covers with known positive count. It violates two of eleven held lower bounds, where at least six were seen. The group-weighted held accuracy is 70% across the ten groups. In a separate leave-one-isolation-group-out check on the 214 training examples with known positive cargo counts, group-average accuracy is 46.7% for either group-weighted prior and 11.1% for the page-weighted prior. For freight the group-average is 37.4% for all three. No single count is a reliable policy. Conditioning on style did not solve this. The semi-ruled cover training stratum has just nine complete cargo examples and three lower bounds. Its group-weighted stop model picks four and matches one of eight held covers from two groups. That stratum has zero complete positive freight counts.

The terminal decision is selective. Missing labels cannot safely be assumed random. Among observed positive cargo tracks, equal-weighting groups, the proportion that could actually be five lies between 18.1% and 73.5%. The corresponding interval for six is 5.6%–64.3%. For freight six it is 19.0%–67.2%. The minimum uses only exact confirmations. The maximum adds every right-censored row consistent with that count. These separate upper bounds cannot all be attained together and are not confidence intervals. Use the stop distribution as a benchmark. The population prior remains uncertain. In particular 187 cargo lower bounds end at three and 131 freight lower bounds at six. Resolve representative suffixes across groups before using inferred frequencies to calibrate synthesis.

## What the underlying evidence can recover

I joined the active page keys to the original proposal, the associated ownership and record measurements, independent attribute reading, and released change evidence. The checks include page address, proposal binding, native raster identity, indexed record digests and eligibility. The 726 positive cargo tracks contain 3,154 ordered heading groups in 116 isolation groups. The 295 freight tracks contain 1,725 in 29 groups. In each positive case one resolved proposal heading had the matching number of groups with all cited fragments supported as fixed print in that region and at least one corroborating source. Of these, the independent attribute pass explicitly agreed with the ordered groups on 690 cargo and 285 freight tracks. A second region identification by itself is not a second column assignment. See `scripts/r38_refine/verified_columns.py:1–8,246–307,405–428` and `scripts/r38_v2/band_review.py:409–439`.

The model-facing track does not include field names. Group order and fixed-print citations are available upstream. I checked for two distinctive strings in the corresponding native OCR, stripping punctuation and case within each group. This tests how often a recognizable cue survives OCR. It cannot certify a label. The description stem DESCR occurs in one group on 720/726 cargo tracks. PREPAID occurs in one on 286/295 freight tracks. A column can carry combined functions or alternatives. A word can occur in an instruction rather than a label. Missing cues are unresolved. No private source strings need to be copied into a new form.

On complete counts, using zero-based indices, 48/49 five-column cargo headings put the description cue at index 2. Among six-column headings it was 87/92 at index 2 and 5/92 at index 3. In four columns the split was 18/22 at index 1 and 4/22 at index 2. Predicting the training group-weighted modal description index given the **true** column count matched 16/17 held cargo examples, or 90% averaged by group. Only one held complete freight example has the chosen payment cue. Neither this test nor the width proxy can identify the full ordered schema. The result supports learning column functions jointly with order, wrap, width and repeated or compound cells.

**The remaining gap is the mapping from rows to columns.** The released role identifies the corresponding header on 631/726 training cargo tracks and the monetary grid on 182/295 freight tracks. On 615 cargo tracks the first test also sees an issued cargo canvas. The upstream paired record comparison (`scripts/r38_refine/resolution.py:276–332`) has 18,212 record candidates on the training cohort. Only 1,016 have matched status, including 464 clauses, 339 container rows, 143 goods items and 70 summaries. There are 8,516 disputed, 8,297 unresolved and 383 candidate states. Disagreements can produce multiple comparison records per real row. Only 47 training pages have records and every candidate matched.

Intersecting that evidence with positive cargo headings and supported entry ownership gives 220 matched records on 62 pages in 33 groups. This counts a record only if every referenced native line has corresponding layout-supported, objection-free entry ownership in the identified body. Only 11 pages in six groups also have complete counts and all starts. On held pages the corresponding last count is zero. Even these matches do not establish which cell in a record corresponds to which heading. Freight amount-row ownership is not provided by the cargo-specific record type contract. A learned Clerk would still need record membership, cell-to-heading links, spanning content, conflicting attachment handling and continuations. Do not equate repeated line proximity with a column assignment.

## Local geometry and a recoverable interval target

There are three different meanings for a horizontal start. The first is a printed text anchor. An interior location can be a measured stroke center or an open text anchor. `scripts/r38_refine/verified_columns.py:315–369` preserves this distinction upstream. A single list of starts cannot safely be turned into cuts, titles and body placements without the distinction.

For the conditional location probe I required a unique issued owner with both horizontal edges, using cargo header or local freight grid as appropriate. For each fully observed count and interior index I compared the median of within-training-group medians in absolute page units with the same estimator in owner-relative coordinates. The latter is mapped back using the held owner's **true** horizontal edges. I did not use measured held starts as input. For slot zero I pooled counts, since this is an inset. I excluded out-of-owner starts from estimating the priors. Ten first cargo anchors among 555 training frames were outside the nominated header, warranting review before use. This evaluates placement conditional on true region extents and, for interiors, the true count. The end-to-end task must supply those inputs.

| Held quantity | Support | Page x MAE | Local x MAE | Equal divisions MAE |
|---|---|---:|---:|---:|
| Cargo first anchor | 24 pages, 15 groups | .0421 | .0131 | .0195 |
| Cargo interior starts, all bases | 12 starts, six pages, four groups | .0391 | .0337 | .0786 |
| Cargo interior starts with positive stroke | Seven starts, two pages, two groups | .0359 | .0262 | .0663 |
| Freight interior starts, all bases | Three starts, one page | .0184 | .0827 | .0724 |

All errors are normalized by page width. On training leave-one-group-out, 388 cargo interior observations have other-group support for that count and index, while 51 do not. Across supported observations the page-relative comparison is .0681 versus .0489, or .0566 versus .0498 weighting groups equally. There is no confident freight superiority claim.

**The heading groups allow additional interval supervision.** I required an issued owner, matching original and independent attribute heading groups, fixed ownership as above, and all deskewed heading centers inside the owner horizontally. For each ordered pair of neighboring headings I computed the interval from the rightmost OCR extent in the first stack to the leftmost extent in the next. It must have positive width and lie within the owner. This gives a candidate divider-free space between text envelopes. The interval alone leaves the existence, exact center and body extent of any stroke unknown.

| Track | Candidate intervals | Intervals with no released x | Measured drawn starts inside corresponding interval |
|---|---:|---:|---:|
| Cargo train | 1,746 on 512 pages in 88 groups | 596 on 225 pages in 60 groups | 1,096/1,096 |
| Freight train | 815 on 168 pages in 17 groups | 67 on 29 pages in 11 groups | 714/714 |
| Cargo held | 71 on 18 pages in nine groups | 51 on 15 pages in seven groups | 15/15 |
| Freight held | Eight on two pages in two groups | Five on one page | 1/1 |

The measured-center check shares the original heading evidence with the wall search. This tests consistency. Label accuracy needs separate validation. For a held-out test I predicted each gap midpoint using the same median scheme by true count and rank, then asked whether the predicted cut lands anywhere in the held interval. The test target includes held OCR geometry. The prediction uses only training estimates and the true held outer frame and count.

| Test | Equal divisions | Page-coordinate median | Local-coordinate median |
|---|---:|---:|---:|
| Held cargo, 15 pages in eight groups | 27/59 | 37/59 | 41/59 |
| Held cargo, each group equal | 33.5% | 54.8% | 64.6% |
| Cargo train, leave one group out | 208/717 | 222/717 | 375/717 |
| Cargo train, each group equal | 34.7% | 52.0% | 57.5% |
| Held freight, two pages | 4/8 | 6/8 | 6/8 |

The training leave-one-group-out comparison excludes six cargo gaps lacking an independent example for their count and rank. The freight training comparison has 688 supported gaps and ten excluded. Local coordinates improve the per-gap freight hit rate from 427 to 529 of 688, but the equal-group rate falls from 56.5% to 54.5%. That dependence on weighting is a reason to challenge the representation on additional forms.

## A practical contract for the next experiment

1. **Bind grid identity before geometry.** Keep page intent, local monetary grid, payment panel/list, no grid, body-only and unknown distinct. Bind each heading, body and optional continuation to a specific local object. A local negative applies to its own region only. A count of zero should emit no headings. Avoid a fixed seven-column ceiling in the internal representation. Preserve overflow and conflicts for review.
2. **Predict one ordered schema and its count.** Use a distribution over complete ordered column groups or continuation decisions. A verified count k contributes the likelihood of k. An unclosed prefix of length m contributes the probability of at least m, without a stop at m. Leave fully unknown counts out of the count objective. Use explicit support and true group sampling weights per head. The occupancy predictor must not receive the ground-truth availability pattern of x, an actual number of input query tokens determined by the target, or other annotation-dependent leakage.
3. **Use separate semantics and physical evidence.** Sample column functions, including compound or spanning labels. A caption location has a text extent and inset. A physical column cut is a separate shared coordinate with independent header and body stroke masks. Among 623 cargo interior locations with both stroke statuses observed, 336 have both, 276 have header only and 11 have neither. The header-only cases span just five groups. Freight has 656 both and two header-only. An unobserved combination is not a prohibited one.
4. **Represent cuts with positive widths normalized to the parent.** For K occupied columns generate K positive widths summing to one. The K−1 interior cuts are cumulative fractions. Give measured physical centers a point objective, measured empty intervals an interval objective, observed text offsets their own objective and missing evidence no loss. Fit synthetic titles and entries in those same lanes. Recheck measured typography and neighboring content after placement, constraints and pagination. Never use a first text anchor as a cut or silently clip identifiers. At synthesis time the generated headings and values must fit, regardless of where training OCR happened to land.
5. **Validate sequentially.** Test exact count on fully observed positives, zero activation and true absences separately, contradictions on lower bounds, distributional calibration on group-held-out records and shape conditional on known counts. Score title function and correspondence to entered values, stroke state per section, off-frame starts, duplicate cuts and ownership. Then repeat with predicted parent geometry and predicted schema. Compare both vector entries and OCR-visible values against the synthetic facts. Report complete-case denominators and group counts, especially for rare cases.

Just 35 training cargo examples in 12 groups jointly have complete occupancy, all used starts, both divider states at every interior boundary and fully located header and body. For freight the corresponding total is 99 in three groups, 97 from one group. On held data there are three cargo examples including two single-column cases and zero freight examples with a fully located grid. Training every output exclusively on complete rows would discard most useful evidence. The next data pass should link printed groups, independent terminal counts, geometry and the entered logical records. Prioritize diverse unresolved suffixes, confirmed heading functions and compound labels, independently reviewed freight families, and matched body rows across interruptions. Retain the current split and all field restrictions. The described probes are read-only and do not authorize any additional supervision.

## Reproduction

The temporary audit directory contains `counter.py` and `counter.json` for the count probes, `limits.py` and `limits.json` for partial identification and overflow, `census.py` and `census.json` for ownership and cues, `relative.py` and `relative.json` for point estimates, and `cues.py` and `cues.json` for gap and semantic tests. The scripts use the existing private replay, checked against the archived checkpoint and validation group hash, in the separate Run 6 audit directory. Run census before cues. The report contains aggregates only. The interventions are diagnostic controls, with no training, external requests or changes to previous artifacts.
