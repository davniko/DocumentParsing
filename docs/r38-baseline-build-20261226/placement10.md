# Three Flow-assisted channels in the updated historical baseline

The candidate builder produced **794 examples from 635 sampled layout packets**. It drew content from 57 original forms with qualified surplus replays. The runtime reference bank contains 200 forms. The number of distinct usable content parents was smaller. Every pair shares a layout and original form. The two shipments differ.

**Interpretation.** Fresh means a newly sampled conditional V4 blueprint. Actual placed OCR retains the donor's page roles, row order and printed text dimensions. Inpainting locks occupied regions and adapts the others. Editing starts the Flow solver partway from the donor geometry. These three channels test Flow-guided changes to native OCR placements. A gain in this arm would support the combined donor-based recipe. It could not establish the performance of a fully unconstrained layout synthesizer or the effect of improved generative quality in isolation.

## Why the physical treatment changed

The [earlier replay](../r38-baseline-qualification-20261226/placement.md) lost 32 of 131 observed party identifiers when independent donors were combined across a page cut. That cut sometimes left the declaration with the discarded portion of the source. It could also import another party's identifier. Here one approved R35 replay owns every region and every target in a complete packet. A placement may move a region but cannot replace its owner, excerpt the lower part of a different document, resize a string to fit, add a repeated line, reorder the packet or change a label. This also means less independent variation in presentation than the old multi-donor mixer. All existing errors in upstream text or assignments that survive review can propagate.

This is a fixed-exposure, modernized historical comparison. No labels from the old mixer enter the build. There is no second jitter or new image OCR on these branches. Their shipment distribution is that of eligible replay actions after the native reservation. It is not a draw from the current donor-free shipment generator.

## Allocation and generation

The source loader in scripts/r38_baseline/layout_sources.py checks the exact revised 200-source register and both historical blueprint files. Only listed IDs can enter the 200 cover and 192 continuation reference set. The layout CLI verifies the clean fit and rejects intersection of the runtime bank and the generator validation IDs. The fit population is wider than the runtime bank. A sequence prior is constructed on those scoped references. Explicit page counts and archetypes override random page-plan selection because every entered region must survive its own packet.

Conditions use the V4 training feature extractor on each replay with the parent blueprint's style. Carrier tier, corridor and negotiability are coarse control features inferred from the text and target. They are not verified commercial facts. The page and container counts are bucketed. Neither printed string length nor an exact count beyond four units enters this vector. The fitter uses the full measured line extents separately.

The builder verifies the donor manifest, split, review decisions, canonical targets and raw-text hashes. It reserves 641 native examples. It groups spare actions by parent and packet condition. Within each branch it rotates parents and gives priority to replays with fewer unsuccessful attempts, then to sources with lower use. Pairing requires distinct document IDs, text digests, normalized B/L numbers and a change to parties, equipment or cargo. There is no independent use of one surviving member of a rejected pair. A subsequent draw may use an unconsumed action. The attempt ledger records rejected layouts as well as approved ones.

| Track | Layouts tried | Layouts accepted | Rows | Original forms | Pages | Median regions moving at least half a line on cover | Median relative motion in lines |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh | 362 | 361 | 361 | 24 | 728 | 113 | 4.31 |
| Pin lower | 109 | 64 | 128 | 35 | 226 | 28.5 | 1.30 |
| Pin upper | 99 | 56 | 112 | 37 | 202 | 30.5 | 1.75 |
| Local change | 110 | 39 | 78 | 27 | 152 | 10 | 1.32 |
| FlowEdit | 115 | 115 | 115 | 47 | 232 | 111 | 4.06 |

One line is the median native region height on that page. Relative motion is the larger of the horizontal and vertical ranges of region translations. A uniform whole-page shift has zero relative motion. Counts of original forms overlap across tracks. Among 159 pairs, 159 differ in parties, 159 differ in goods, 151 differ in equipment and 159 differ in route. The remaining unused reserve is 42.

Generation in scripts/r38_baseline/layout.py follows the historical 24-step CFG settings for fresh and pin-conditioned covers, with scales 1.45 and 1.35 respectively. FlowEdit uses the historical partial-noise start of 0.45 with the solver's default adjusted step count. Fresh cover geometry must be at least 0.015 mean absolute distance from the scoped reference bank. Edited proposals must fall between 0.008 and 0.16 from their own parent. Distances use the 21-slot center and size representation after decoding. The 14-slot continuation model receives a cover style summary and previous-page summary for each successive page. The old special handling of inpainting the first continuation applied to uncompiled donors. These content parents are compiled.

Across all tracks, 160 attempted layouts were held. The failed attempt ledger counts are fresh/post_placement_gate = 1, local/less_than_one_line_relative_motion = 39, local/no_material_anchor_motion = 32, lower/less_than_one_line_relative_motion = 37, lower/no_material_anchor_motion = 8, upper/less_than_one_line_relative_motion = 31, upper/no_material_anchor_motion = 12. A rejected attempt does not imply the shipment itself failed. An alternative proposal with the same replay may subsequently succeed.

The actual inpainting mix is 64 lower, 56 upper and 39 local layouts. The historical masks in scripts/build_r34_flow_inpaint_dataset.py are used directly. A lower pin includes the cargo columns. Some decoded proposal coordinates can drift despite an inpainting mask. There were 44 proposals with at least one such difference at stored precision. Every printed lock is enforced on the original donor geometry.

## Fitting and independent checks

* A region requests translation by the center displacement of the smallest shared active slot containing its center. A missing matching slot contributes a zero displacement request. Adjacent groups can move it to retain order. The algorithm does not hallucinate text or call this a new semantic assignment.
* The union of occupied pinned footprints overrides movement. An independent set of intact, word-bounded party names, addresses, identifiers, port names, voyage strings, marks, descriptions and equipment literals is locked for the appropriate pin families. Repeated matches are all locked. The test only constrains movement. It cannot certify a label. It covers contiguous literal matches and does not infer a discontiguous role from similar words.
* scripts/r38_baseline/layout_geometry.py solves once over the union of both fills' numeric footprints. Overlapping row projections move together. Horizontal blocks are split only at complete whitespace cuts in the measured form. Adjacent line pitch retains at least the historical 84% and column whitespace at least 85%. Row displacement is a constrained least-squares approximation with weighted isotonic projections, followed by an exact forward and reverse feasibility pass. Cross-band horizontal drift is bounded to one native line height. Every region retains its printed width and height. Both fills retain all their individual OCR lines and use the exact same displacement for every preexisting common rectangle.
* Admission requires movement of at least one covered anchor by half a line, at least one line of relative cover motion, reduced RMS displacement error, different serialized centroids and all original collision pairs and intersection areas preserved. These are engineering checks for a material intervention. They do not predict extraction F1. Continuations may retain their original coordinates where no effective movement was feasible. Of 746 continuation pages, 2 were unchanged within floating point tolerance and 4 had no region displaced by half a line.
* Each placement repeats the current native gates, including the independent evidence disposition and leaf checks. The independent re-reader scripts/r38_baseline/layout_audit.py verifies raw text, order, target, ID disjointness, page frame, extent, relative ordering of every overlapping row or separated interval, and exact shared geometry against the reserve. It additionally checks a full accounting of accepted proposal IDs against receipts. It permits a sub-10⁻⁸ pixel source gap to round to contact. A pilot found nine such intervals, with the largest original gap below 2.3 × 10⁻¹³ pixels.
* The reread covered **1,540 pages and 136,776 OCR regions**. It checked 20,186 occupied geometric locks and 3,705 literal region locks. These overlap. The literal rule added 609 lock positions beyond the geometric test. All 13,483 exact shared source rectangles retained identical output positions across fills. 4 pair-page comparisons had no exactly equal source rectangle to compare. Maximum absolute text extent change was 4.55e-13 pixels. No placement added or removed an overlap. The accepted pages still contain 19,762 preexisting intersecting pairs, including 132 pages with a nontrivial pair above 0.30 IoU. This diagnostic can include overprints and preexisting OCR overlaps. Preservation does not establish that the source was flawless.

## Changes supported by controls

On 200 diagnostic rows with short clean probe weights, solving each horizontal band independently broke a median 22.4% of aligned left edges on fresh covers and 25.5% on edits. The check counted pairs starting less than six pixels apart and ending at least 24 pixels apart. Limiting lateral drift and fitting the row pitch reduced both medians to zero. Median reduction of displacement RMS error changed from 2.65% to 7.89% on fresh proposals and from 3.90% to 9.52% on edits. In a 0, 4, 8, 16, 24, 32, 48, 96 and 192 sweep comparison, 16 iterations of the weighted pitch solver retained the same number of covers as 24 through 96. This informed the implementation limit. Four of the original 200 placements then required another draw.

A second paired test initially used separate fits for two content replays of the same layout. Only 14 of 159 pairs placed every exact common cover rectangle identically. On the very same proposals, a shared solve retained 131 pairs at the movement bar. Resampling with shared placement restored all 159 pairs. Subsequent checks found that a region can carry a pinned party or port even when its center sits outside the nominal area. This led to the additional literal locks and repeated-occurrence checks.

scripts/r38_baseline/layout_evidence.py handles two independent false alarms in the donor reader. A repeated pair of centered loading and discharge captions can lie to the right of their left-aligned entered values. A nearest-caption test could therefore treat the discharge value as a loading entry. The supplemental rule requires both explicit headings, the same directed row pitch and named values on every page, with at least two pages. A second rule checks an exact CBM reading under the measurement column on the same total row as the exact gross weight, with the number of containers also verified. On the first 75 reviewed families these checks resolved 98 of 119 port alarms and 173 of 173 CBM alarms. Swapping the two targets or increasing the requested volume by one unit failed all 292 controls. This tests those corruptions on the investigated forms. It does not estimate precision on new families.

The upstream geometry review also compared native replays with the original OCR. A severe IoU screen identified 11 records with an alarming pair on a previously unaffected page. An additional three records appeared new under a text-only comparison but had essentially the same overlap at the same original location. The wider measured-fragment check identified cases where a long changed string covered a shorter numeric field while the IoU stayed modest. Those findings were sent to the donor builder before final selection. The final donor selection removed 71 of the preceding 1,548 eligible replays. The screen identified 64 adjacent dynamic-slot cases, one inherited full-heading overlap and six ambiguous continuation markers over a destination port. These counts include exclusions from the upstream review and are not additive to the 11 earlier flags.

A strict independent readback of a rehearsal detected a reversal of one floating-point step on a continuation. A gap of 5.68 × 10⁻¹⁴ pixels had become an overlap of the same size. This happened because the solver regarded numerical contacts as freely movable groups. It now groups edges within one binary64 step at full page scale before computing translations. The original failing proposal retained its positive 5.68 × 10⁻¹⁴ pixel separation on replay. The corresponding unit test failed before the change and passed afterward. The final readback still rejects every negative interval.

There is a second comparison against the real OCR before template substitutions. Of 1,540 layout pages, all 132 with a region pair above 0.30 IoU already had a pair above this level on the corresponding real page. The same was true of the 75 flagged pages in the 1,236 native pages. The comparison uses all region pairs with at least three characters after stripping outer whitespace per string. Page-level agreement does not prove that the *same* fragments overlap. For 462 of 464 layout pairs at least one of the two texts already occurred on the same side of a flagged real pair. Each of the remaining two occupied nearly the same space before the substitutions. Its largest absolute endpoint difference was below 0.8% of the median original pair extent on the corresponding axis. The later Flow placement preserved those intersections against its exact substituted parent.

## Runtime and audit trail

With two CPU threads on the same 794-row development target, independent per-fill placement took 85.44 seconds and joint placement took 88.25 seconds, excluding interpreter and source preparation. The 3.3% increase paid for simultaneous capacity constraints and more rejected draws. A 32-proposal CPU sweep took 3.97 seconds with one thread, 2.58–2.73 seconds with two, 2.08 seconds with three, 2.15 seconds with four and 2.52 seconds with six. The final execution used 3 threads. End-to-end wall time was 1:34.44, including the clean-checkpoint check, donor receipts, repeated evidence gates and full readback. The generation loop took 79.38 seconds. Peak process RSS was 970.8 MiB. No extractor training, inference API or GPU work was part of this layout command.

Run the layout module from the project root with the approved training environment, the frozen register, reviewed donor directory and clean ancestry directory. Use a new private output directory. The private output is in placement/final under the same build root as donors and ancestry. The training candidates are in layout.jsonl. Their parentDocumentId joins to the selected reserve and decisions. Their layoutId joins to layouts.jsonl and attempts.jsonl. Each successful and rejected layout has a receipt. dispositions.jsonl records final replay use. summary.json binds input and output digests, seed 20261226, batch size 64, code fingerprints and readback. The layout candidate SHA-256 is 93a73afe2fbe3a5d34f31cec98c8b4cd342b428d01f5bc9e7910cce001c3bf93. The common assembly and collator gate have separate reports.


The layout and evidence test files cover shared footprints with different wrapping, unchanged pin geometry, out-of-slot and repeated literal protection, frame roundoff, invalid boxes, separated columns, identity rejections, replay reservation, atomic pairing, wrong target mutations and tamper controls. The targeted test run passed all 30 cases in 9.07 seconds. Ruff check and formatting passed on all seven owned files.

Reproduction from the repository root, with the project training environment and the same frozen inputs, uses the following command. Use a new output path that does not yet exist.

    python -m scripts.r38_baseline.layout --register "$K/root/fenced200.jsonl" --donors "$W/donors/all10" --ancestry "$W/ancestry" --output "$W/placement/recheck" --seed 20261226 --batch-size 64 --threads 3

Here K is the private donor refresh checkpoint directory and W is the private baseline build root. The command operates offline.

## Independent proposal sensitivity

The question is whether the final motion is specific to the sampled Flow proposal. For each accepted layout, an additional independent proposal used the same conditions, parent where applicable, mask and explicit page sequence. New seeds started at 93,010,000 and increased by 10,000 per batch of at most 64 layouts. This diagnostic did not alter candidate selection.

For each cover use the vector of all requested x and y translations after pinning. Compare how much the realized translations reduced the norm of the requested vector versus doing nothing. Subtract the realized motion before measuring the remaining norm. Evaluate the identical printed motion against the alternative request as a control. The table shows arithmetic means across covers with nonzero request norms, the fraction where the chosen request improved more, and directional cosines between requested and observed motion. Paired fills share a layout and are statistically dependent.

| Track | Covers | Mean reduction, chosen | Mean reduction, other | Chosen wins | Cosine, chosen | Cosine, other |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 361 | 7.8% | 3.8% | 72.0% | 0.430 | 0.335 |
| Pin lower | 128 | 2.1% | 1.6% | 78.9% | 0.393 | 0.313 |
| Pin upper | 112 | 3.0% | 2.3% | 67.0% | 0.374 | 0.294 |
| Local change | 78 | 1.9% | 1.5% | 70.5% | 0.323 | 0.265 |
| FlowEdit | 115 | 9.6% | 6.3% | 67.0% | 0.472 | 0.373 |

The original proposal had to clear a positive movement test. The additional proposal was drawn after acceptance and did not face that selection. The result measures direction and the extent of the constraint, with selection bias. It is not a causal estimate of downstream performance. Small reductions indicate that much of the requested motion remains unrealized even when the physical intervention is unmistakable.

## Changes visible to a reader of positioned OCR

The Paddle serializer rounds region centers to an integer 0–1,000 page frame. I compared the actual serialized cover and continuation lines with the exact reserved replay, independently of the continuous motion tests. Empty and whitespace-only regions are excluded. This tests visibility after coordinate rounding. A changed center does not imply a different sequence of OCR text or a new type of table.

On the covers 70,324 of 95,337 nonempty lines changed their serialized centroid. There were 0 covers with no such change. On later pages 40,728 of 41,426 changed, with 2 of 746 later pages unchanged at this resolution.

| Track | Minimum nonempty cover lines changed | Median share of lines changed | Largest parent's rows | Five largest parents' rows | Effective parent count |
|---|---:|---:|---:|---:|---:|
| Fresh | 84 | 100.0% | 44 | 197 | 11.8 |
| Pin lower | 16 | 36.5% | 6 | 30 | 28.8 |
| Pin upper | 22 | 47.3% | 6 | 24 | 32.0 |
| Local change | 3 | 13.9% | 8 | 28 | 20.8 |
| FlowEdit | 81 | 100.0% | 5 | 25 | 33.3 |

The effective count is one divided by the sum of squared parental row shares. It measures concentration under equal redistribution, without estimating statistical independence. Across 794 examples the top five source forms supply 243 and the effective parent count is 27.6. The initial pairing and edit rounds use many low-supply forms. The largest fresh round draws heavily from forms with enough surplus to remain available. Treat this as a distributional limitation in any comparison, even though no replay itself repeats.
