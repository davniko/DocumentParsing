# Which examples actually reached training?

[Main review](../r38-flow-v8-phase5-independent-review-2026-12-26.md) · [Methods and replay](replay.md)

All counts are from local files on 26 December 2026. Generation manifests, OCR JSONL, enrichment caches, accepted corpora, trainer configuration, Arrow records and score archives answer different questions. I joined them by document ID, checked seeds, compared parsed objects and page indices, verified joined text digests and checked final file hashes. See `root/pair.py`, `topup.py`, `mode.py`, `gallery.py` and the independent [input](realism.md) and [score](score.md) checks.

## One shipment, two layouts, two extraction tasks

Open the two accepted synthetic covers for `fv8_950001_00000`.

* [C, Phase 5](../../artifacts/flow_v8/stage3_phase5_r35_1488/gallery/fv8_950001_00000_p0_digital.png) uses five cargo columns. Seven marks run down the left in separate entries, the package total sits in its column, and two equipment rows begin below them.
* [D, V8.1](../../artifacts/flow_v8/stage3_v8_1_r35_1488/gallery/fv8_950001_00000_p0_digital.png) has six headers. The cargo body spans the width. The seven marks are joined by slashes into two OCR regions, the package total gets a label on a line of its own, and one equipment entry precedes the continuation notice.

I inspected both images. Both have three pages and exactly the same final answer object, including four equipment entries. After ASCII alphanumeric normalization, **five of seven marks equal a whole OCR region in C and zero of seven in D**. There is also a different freight charge schedule. The target asks only for arrangement and place. Those additional numbers still enter the model. The clerk samples the freight rows at `clerk.py:1995–2043,4365`. This pair illustrates how the same labels and writer can produce different extraction problems. It is selected for clarity. See [the full population and 626 comparable pairs](samples.md) for prevalence.

## Acceptance and identity

| Stage | C, Phase 5 | D, V8.1 |
|---|---:|---:|
| Base manifests | 1,720 | 1,720 |
| Base visited during acceptance | 1,697 | 1,720 |
| Base accepted | 1,488 | 1,484 |
| Additional raw / passed / retained | 0 | 12 / 11 / 4 |
| Final bills / pages | 1,488 / 3,222 | 1,488 / 3,244 |
| Final bills with legal sheets | 460 | 456 |
| Language-model topology / compositional | 1,277 / 211 | 1,284 / 204 |
| Distinct final joined OCR hashes | 1,488 | 1,488 |

C accepted 87.68% of visited scenarios. The remaining 23 in its source population are outside this acceptance denominator. D's base accepted 86.28%. Pooling the top-up gives 1,495 passing out of 1,732 (86.32%), with 1,488 retained (85.91%). The engineering table mixes the last numerator with the former percentage. All accepted page arrays matched their sorted raw OCR pages. The saved four extra D rows equal the first four top-up successes exactly, as parsed JSON objects.

D's `build_summary.json` keeps the base metrics, including its initial 1,418 carriers, alongside final count and digest fields. The finalizer in the supplied report's `scratch/finalize_exp_d_corpus.py:87–115` rewrote the JSON. Serializing the first 1,484 parsed objects without optional whitespace and LF endings reproduces the original digest beginning `c6dd208e`. Rewriting with default spaces and the four added examples reproduces the final digest. The final 1,422 normalized carrier labels are supported. A reader consuming only the base manifest, hash or counts will miss this distinction.

| Final file under `artifacts/flow_v8` | SHA-256 verified against trainer |
|---|---|
| `stage3_phase5_r35_1488/flow_v8_r35_train.jsonl` | `f2843f5482d64197e909271094b327fd6e529df039dda8d9c882787761a7652d` |
| `stage3_v8_1_r35_1488/flow_v8_r35_train.jsonl` | `e8fcc08d31734ebd162322d144637e2dd3b2dfe65e4b0e41b371fc5f29e3b209` |

## What was held fixed

1. **Phase 4 to C.** All 1,720 raw seeds and IDs match. Every raw target and option object differs. There are 1,356 common retained bills and 132 unique to each set. The frozen layout family is a meaningful control. Linguistic augmentation, the writing and filtering rules, presentation and accepted population all changed. The evidence supports a package comparison.
2. **The 168-scenario screen to C.** All 150 screen successes recur in C. Among them 141 final answers match exactly, only 27 page arrays match. Among all 168 raw cases caption casing changes on 56 and the bare service mode decision changes on 16. The screen was development feedback. It does not provide an independent replication.
3. **C to D.** All 1,720 base IDs, seeds, raw targets and render options match. The topology source agrees on 1,478 language-model cases and 242 compositional cases. Form style, freight-grid request, typography profile, caption case, carrier placement, planned rider count and legal-page counts match. Both have 1,187/416/117 requests with zero/one/two legal pages. The aspect ratio changes on 1,715, equipment disclosure mode on 230, bare service mode on 13, overflow rider count on 345 and total pages on 331. The sampled writing and fitting choices depend on the layout and prior random draws. See `packets.py:361–468` and `clerk.py:2655,5220–5366`.
4. **C and D after filtering.** 1,349 common, 139 unique to C and 139 unique to D including four top-ups. Of the common cases none have identical full page arrays. There are 829 identical final targets and 520 differing ones, with differences under parties on 417, goods on 136 and transport on 18 (overlap). [The alignment replay](realism.md) counts 671 changed string leaves, 107 remaining after alphanumeric normalization. No structured numeric field or schema path changed. That is compatible with ordinary transcription alignment. The [missing description issue](samples.md) occurs before this comparison and can affect both arms identically.

The total effect of replacing the generator in a complete system includes these changes. Estimating the effect of only the geometry weights requires separate control over topology, content and fitting decisions. For KIE compare both common input scenarios and actual deployable yield, since selecting only common successes can conceal meaningful differences in rejection.

## Compositional coverage and control

Using `packets.py` and `compositional.py:346–446`, I re-created the mode, style, freight and density decisions from the source seeds, asserted the stored mode, style and freight choices, and replayed the current compositional sampler on the V8.1 training bank. This reconstructs the proposal. It does not prove that the rendered Clerk used the proposed columns as separate columns.

* The 243 compositional requests including top-up give 23 six-column proposals. Of 204 retained, 20 are six-column (9.8%). The source bank offers five six-column entries. That is a real recovery from zero. The 13–17% figure in the report is specific to its test draws.
* Of 46 retained sparse requests, 45 return sparse and one returns medium. All 103 medium and 55 dense requests agree. The generator increments `mode_b_compositional:density_relaxed`, which I did not find in the build summary.
* I also drew 500 seeds starting at 20261226000 per density and freight state with full ruling. Sparse matched 500/500 with freight and 499/500 without. Medium and dense matched throughout. Six-column appearances ranged from 58 to 69 per 500. These results support high feasibility, with a residual relaxation path.

`scripts/build_flow_v8_stage3_dataset.py:187–235` accepts optional topology, Flow and compiled-dataset paths. The current stats alone do not pin the bytes used by every historical worker. The generator checkpoint comparisons in [geometry](geometry.md) load the saved versions directly. The same script declares `--legal-page-rate` at line 948 but never passes it into the packet request. The count is determined in `packets.py:392–468`. Legal text density also depends on `clerk.py:777–815,3959–3965`. Editing only that CLI argument would not run the proposed length experiment.

## Cost basis

I checked the saved request counts and summed recorded costs, without accessing the provider. The 1,720 unique cache keys cover the base seeds. Their records contain 863 one-call, 681 two-call, 158 three-call and 18 four-call cases. That makes 2,771 calls, with 1,051 validation retries and zero transport retries. The cached total of $2.331256 is common to the two builds. The extra 12 scenarios used 18 calls and $0.020041. I would count the common cache once.

At these historical rates, 5,000/10,000 fresh raw requests project to about $6.78/$13.55. Using the D yield and $2.351297 for 1,495 passing scenarios gives **about $7.86/$15.73 for 5,000/10,000 passing bills**. Reusing the existing 1,488 without replacement would leave about $5.52/$13.39 for the additional bills if the same rates held. Changes to enrichment, errors, acceptance rules, retained examples and prices change those figures. They exclude rendering, OCR, GPU training and review. A controlled comparison using the stored scenarios and unchanged enrichment inputs needs no additional API calls.
