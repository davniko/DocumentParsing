# A real form bank from issued bills

28 December 2026 · [Release decisions](../r38-layer1-release-plan-2026-12-28.md) · [Counts, definitions, hashes and statistical checks](measurements.json) · [Original blanks](source.md) · [Native PDFs](native.md) · [Repeated designs](repetition.md) · [Existing Clerk projections](reverse.md)

## Answer and scope

**Yes, the real documents can support a useful bank.** Start with measured observations, promote verified components independently, then rebuild complete editions when the evidence warrants it. I built a private index of all 3,361 Stage C pages and a review list. It contains references, geometry, masks and dispositions. No shipment strings, source PDF artwork or contact details were copied into the index. No complete reusable blank has been certified by this work.

The distinction that matters is what the bank is allowed to prove.

| Collection | Contents | Use | Exclusions |
|---|---|---|---|
| Source observations | Traceable line, cell, side, caption, table, typography, document linkage and measurement evidence | Development statistics, finding source examples, fixing labels, diagnosing generation and reconstructing paper | Does not confer permission to print, train on raw content or export |
| Reconstructed editions | New vector drawing of an identified design, explicit printed functions, reviewed safe wording and verified writable areas | Real-derived control for testing new shipments, study of the gap from reconstruction to generation, optional training only in an explicitly named donor arm | Reconstruction artifacts and shared tools can make two sides look alike. A source previously seen in training stays seen |
| Genuine empty sheets | Actual unused forms, design proofs or source layers independently confirmed to be the original complete paper, with rights and lineage | Blinded intact comparison for the particular form classes represented | No residual entries, reconstruction, ambiguous edition or tuning on the confirmation panel |

A fourth asset is useful immediately. A controlled **paired blank and completed fixture** has known static and entered content. It tests recovery machinery with exact answers. It supplies no independent evidence that the underlying design looks real.

## What is actually available

* [The original queue](source.md) was rechecked across 210 pages from 173 files, including all eight original form candidates. Two ordinary empty marine faces and one mixed-mode comparator remain useful for inspection. One apparent extra has the same 120 ordered path operations as another. None of these is an unopened independent release set. This screen does not claim exhaustive visual reinspection of every page in the 4,178-file historical inventory.
* [The Stage C source](../../artifacts/flow_v8/dataset_r38_stage_c/manifest.json) has 3,361 pages from 1,723 distinct source hashes. Its 1,658 fronts come from 1,564 source hashes, 1,505 shipment groups and 350 isolation groups. The largest isolation group has **902 fronts**. An isolation group is a leakage boundary, potentially joining several designs. A source file may contain several bills. Neither count is an edition count.
* [The existing real Clerk control](reverse.md) can accelerate reconstruction. It has 251 final records and no complete reusable multi-page master library. All 29 rendered GEPA cases use their original target. Nineteen are exact Layer 1 training fronts, seven are exact validation fronts, and 27 of 29 overlap by isolation group. This corrects any reading of “unseen carrier” as “unseen throughout the pipeline.” There is no finding here of leakage into KIE evaluation. Its own split must be tested separately.

### Line and field support, measured from the beginning

The private index joins the [Stage C role decision](../../scripts/compile_flow_v8_stage_c.py#L233), Stage C compiled row, dataset-12823 source manifest, extraction-12823 page, proposal, second cell reading and native OCR observation. Use SHA-256 over source digest and physical page as in the repository key, check uniqueness, then confirm the unabridged native, proposal, raster, shipment and isolation bindings. Preserve logical page number separately. I verified the two entire Stage C row files, evidence streams and per-record native digests. One retained later sheet still has a raw cover proposal, correctly overridden by a granted continuation. Count effective role.

I used three nested screens to find **where to look**. They never assign new certified training labels.

1. For a native line require one unambiguous proposed static owner, an answered second reading covering all nonspace characters as fixed or issuer and assigning every span to the same owner, native OCR confidence at least .95, and a compiled field with matching granted role, no explicit role objection and no adverse instance. The .95 diagnostic convention matches the [previous caption evidence compiler](../../scripts/build_flow_v8_stationery_evidence.py#L67). OCR confidence is no measure of factual correctness. A typed issuer can be mistaken for stationery. A true graphic without OCR is outside this count.
2. Within that owner require all the proposed static lines to pass and no mixed or unresolved line IDs in the proposal. A separate entered line within the same region is allowed. This checks proposed coverage only. Neither reader can prove there is no other text.
3. For a positioned component add all four observed edge masks or all four allocation masks together. Carry the distinction. An allocated rectangle supplies no proof of a drawn wall. This screen applies to its own owner. Another disputed owner stays visible independently.

| Effective function | All pages | With second reading | With screen 1 | Candidate lines | With screen 3 |
|---|---:|---:|---:|---:|---:|
| Front | 1,658 | 1,559 | 1,398 | 39,576 | 1,393 |
| Continuation | 693 | 588 | 219 | 1,560 | 198 |
| Hybrid | 842 | 506 | 333 | 9,212 | 329 |
| Terms | 168 | 111 | 87 | 27,827 | 79 |
| **Total** | **3,361** | **2,764** | **2,037** | **78,175** | **1,999** |

The 78,175 lines occupy 27,321 distinct page-region pairs. Three quantities explain why this is valuable and why a page count alone is a poor measure of readiness.

* Of 90,727 front lines initially called static with a second page reading available, 88,422 also have complete second fixed-or-issuer coverage and the same owner before role and confidence screening. **1,121 touch an entry span on the second reading**, across 202 fronts. In the other direction, 3,166 initially entered lines intersect a fixed or issuer reading on 764 fronts. Measure disagreement separately from reader accuracy. Both readings can share mistakes.
* 1,164 fronts have an initially mixed line. Across the two readings just 12 fronts fall entirely into simple same-owner fixed lines and first-clerk versus fully entered lines according to the test. That strict whole-page screen also excludes legitimate counters, status marks and split runs. Imposing it would waste evidence. Of the 1,398 fronts supporting at least one candidate, 175 contain a static-versus-entry objection somewhere on the page. Recover the supported material and quarantine the disputed run.
* 1,393 fronts have at least one positioned component. As soon as joint requirements are applied the counts contract sharply.

| Screen 3 task, at least one supported owner per named function | Train fronts / groups | Previously examined validation fronts / groups |
|---|---:|---:|
| Any positioned component | 1,319 / 237 | 74 / 41 |
| Shipper, consignee and notify | 821 / 152 | 41 / 25 |
| Loading and discharge | 698 / 153 | 44 / 22 |
| All five | 512 / 112 | 28 / 15 |
| Five plus cargo heading | 236 / 55 | 13 / 6 |
| Six plus issuer mark and document title | 134 / 29 | 9 / 6 |
| Both legal prose and carrier receipt | 233 / 34 | 9 / 4 |

For the five-field training test, 307 of 512 are in one group. For the eight-field test, 104 of 134 are in one group. Weight by independent group as well as by frequency. Eight fields are a joint diagnostic, never a rule that valid paper must print all eight.

**Restrictions.** All source manifest records retain false flags for raw training, unseen evaluation, caption reuse, Clerk and transfer. The [separate V2 release](../r38-flow-v7-refinement-v2-release-2026-12-24.md) authorizes specific masked measurements under its own scope. The flags do not invalidate those or permit broader reuse. The two source block indicators cover 434 and 2,286 pages with overlap. Excluding either leaves 726 pages, including 478 fronts. Restricting further to training, development lane, front and neither block leaves 177 fronts, of which 133 have a screen 3 component in 111 groups. These restrictions define a sensible **initial local diagnostic queue**. They are not a second filter to apply to the existing masked model data.

### A finite first review

I materialized a deterministic list of **57 fronts in 56 isolation groups** from those 177. Each test selects one example per represented group. Prefer no known static-entry dispute, prefer granted controls for the lower-right tests, then reuse a selected example if tied and break remaining ties by deterministic hash. Keep the tests separate and count the union once. This chooses informative, easier controls for debugging. It cannot estimate success prevalence.

| Diagnostic | Candidate fronts | Representatives | Without a known static-entry objection |
|---|---:|---:|---:|
| Eight-field combination | 9 | 9 | 8 |
| Three parties and two ports | 56 | 41 | 37 |
| Fully ruled with freight grid and a receipt or legal owner | 18 | 18 | 17 |
| Fully ruled without grid and a receipt or legal owner | 18 | 12 | 12 |

These last two are **owners anywhere on the sheet**, to locate and review against the earlier lower-right measurement. Among the selected groups only eight and six respectively have both style and freight controls granted. Others use the existing resolved proposal controls for retrieval only. Confirm physical ruling, position, grid type, intervening content and receipt function visually before promotion. Five distinct queue pages have an objection. Retain the issue as an explicit review task. Do not select only these examples to estimate missingness. Include negative examples from the rest of the 177 and all failed attempts in the qualification ledger.

For each of 57 give a disposition per task and per printed owner. An intact reconstruction is just one possible outcome. Others include usable measured fragment, plausible variant requiring another source, missing evidence, out of scope and sensitive content requiring replacement. Claims about a field do not automatically extend to its sheet. This keeps small owners and sparse documents useful. Newly found evidence cannot silently migrate a validation family to training.

## Recovery experiments and the method to use

### Can we just erase the entry boxes?

I ran a best-case control using the paired v5 surfaces. I took **every digital cover** from the earlier 100 and Step 1 48, 40 and 17 respectively. These 57 synthetic pairs are unrelated to the 57 real review candidates above. I re-rendered completed PDFs at 200 dpi, verified all completed image hashes against their manifests and verified the archived blank hashes. Every blank vector line was still present in the corresponding completed vector document. A clean blank supplies the answer at every pixel. The question is whether any choice of whole detected rectangles could recover it by setting selected rectangles to paper white.

For grayscale threshold 160 let A be pixels dark in the completed image and light in its true blank. Let B be pixels dark in the blank. Every A pixel outside the union of **all** detected regions must survive. Within each rectangle's exclusive area, keeping the rectangle leaves its A pixels, erasing it loses its B pixels. Sum the smaller cost for every exclusive area and add the uncovered count. This deliberately ignores all shared pixels even where they must be wrong. It is an optimistic lower bound on binary pixel errors for this operation. It does not penalize altered paper color, degraded strokes or hidden data.

| Padding on each side | Pairs with nonzero minimum error | Uncovered added pixels | Additional unavoidable exclusive-area errors | Median minimum error as share of added ink |
|---|---:|---:|---:|---:|
| None | 57/57 | 104,967 | 13,069 | 2.41% |
| 2 px | 53/57 | 95,508 | 19,429 | 2.28% |
| 5 px | 56/57 | 83,781 | 81,866 | 3.53% |

Without padding, all 57 still fail exact recovery at thresholds 100 and 210. This control measures only binary pixel error on synthetic paper. Larger rectangles trade missed entries against damage to permanent ink. **Do not use box deletion as evidence of a true blank.** Keep these known pairs as positive and negative controls for any proposed reconstruction. The [form registration study by Konica Minolta](https://research.konicaminolta.com/jp/pdf/technology_report/2021/pdf/18_xu.pdf#page=2) also distinguishes template creation from filled forms with explicit label and exclusion review. The operating decision here comes from the controls.

### Use the best source for each object

1. **Native digital.** Parse actual paint, page transforms, clipping, paths, text, images and nested Forms. Match visible objects to two readings and compare renderings with candidate paint deactivated locally. On 120 training covers the selective test preserved 6,574/6,578 static lines and removed 5,594/6,238 scored entries. Only 37 cleared every scored entry and all 140 mixed regions survived. [Detailed controls](native.md) include independent measurements on 41 validation covers. Take the useful shape and type evidence. A blank vector region can still contain invisible text or underlying images in the original file.
2. **Large background plus entry overlay.** Test the background alone. Of 54 strong candidates, 20 retained at least 90% static and removed every evaluated entry under the diagnostic criterion. Verify all regions, mixed objects, stamps and underlying imagery independently. A recovered background is a candidate for reconstructing that edition, never an automatically safe asset.
3. **Scanned or repeated designs.** Retrieve related forms by stable anchors from different shipments, estimate scale and translation, check local ruling, test held-out anchors, and split incompatible variants. On raster-like pages two-peer positional support increased from 5.3% to 63.5% with registration. On 80 raster-like sources long-rule F1 was .218 for matched random peers, .478 for the retrieved peer and .732 after alignment. In a separate two-vote text experiment recurring entered or mixed content still caused disagreements on 204 training fronts. [Repetition probes](repetition.md) make a case for alignment and independent ownership checks. Avoid copying a median raster.
4. **Singleton or unresolved.** Use observed line segments and validated local spans. Save uncertainty in coordinates, ink, ownership and occlusion independently. A source with no embedded text remains eligible. Use a second local reviewer on disputes, especially contacts, mixed freight rows, neighboring offices, unit prompts and status text. Any external review requires the applicable data scope and budget. No such calls were used here.
5. **Rebuild.** Construct fresh vectors from permitted measured components with new IDs, consistent fictional issuer and reviewed generic language. Keep every changed function and substitution explicit. Preserve original language, typography, line breaks and width where authorized and feasible. Seal all authored text under a provenance policy. No original PDF object tree, fonts, attachments, embedded rasters, hidden layers, raw contacts, copied brand marks or shipment facts in a reusable template. Check a fresh render, OCR, PDF extraction and staff review against the source before acceptance. Keep identity-modified controls separate from intact real references.
6. **Cross-page.** Verify document membership, source order, field inheritance, alternate signatures, sheet roles and the page family. Keep a single-sheet reference single unless other sheets have recoverable links. A complete front does not imply a known rider design. A headerless continuation needs a separate visible state and inherited meanings. Record absent, unknown and unsupported as different states.
7. **Challenge with fresh facts.** Supply new compatible minimum, typical and near-capacity requests, plus a controlled overflow case. Split compatibility from success and record original versus redirected attempts. Verify stability of the resolved paper across writers. A template suitable only for the original facts remains a reconstruction diagnostic. This is an independently retained control, never a donor dependency of the proposed synthetic-only system.

### Promotion record

Keep a source locator and split component, versioned edition and page type, owner ID and role set, coordinates and uncertainty per side, caption and continuation lineage, observed versus inferred fixed features, OCR and PDF evidence pointers, contradiction IDs, allowed uses, substitutions, status, reviewer and event history, output fingerprint and rejection codes. One unresolved static/entry dispute blocks reuse **of that object**. A whole sheet requires complete disposition of every visible and potentially private element, a second inspection and all mechanical checks. Unknown anatomy stays local. Neither a detector pass nor a second reading alone grants reuse. Preserve separate statuses for observation, measurable region, safe printable control and intact reference.

### When is a reconstruction independent?

Only independence of the *source family and the test* can be achieved by withholding a new reconstruction. This does not turn a redrawn sheet into a genuine empty example. A useful exception is an actual literal original paper layer stored in a source document whose completeness can be verified against a separate master. It still needs provenance, permissions and isolation. We have no such untouched verified panel here. Use issued sources for independent regional measurements with masks and matched processing. A later blind whole-sheet test must avoid artifacts from the same reconstruction or renderer on both sides.

## Reproducibility

The private directory `~/.local/share/documentparsing/checkpoints/r38-bank/controls/` contains `private_index.jsonl`, `private_parts.jsonl` and `private_queue.jsonl`. Join by `key`, then use `stage_file` and zero-based `stage_row` to locate the source record. No entries in these files grant new rights. The source remains in place. Run from repository root with `S` set to the absolute private `r38-bank` directory, `P` and `D` set respectively to its sibling `r38-blank-form-audit` and `r38-form-decision`, `X=artifacts/flow_v8`, `F=src/document_ocr/synthesis/flow_v8` and `B=docs/r38-form-bank`. Use the training environment with local synthesis dependencies and the project root, `src` and `scripts` on the module path. Set a private umask and run `index.py`, `parts.py`, `panels.py`, `choose_panel.py`, `catalog.py`, `fixtures.py` and `oracle.py`. `package.py` verifies and binds the aggregate measurements to the local stress-test receipt. The [aggregate file](measurements.json) contains no source text or individual document ID.

The index, component pass and pixel control took 16.07, 12.64 and 11.15 seconds respectively in this environment. Their individual peak resident memory was about 484, 255 and 992 MiB. No change was made to production throughput. The overlapping source populations, exploratory screens, confidence cutoffs, previously used families and reader disagreement all limit interpretation. These results are evidence of **recoverable observations**, without an estimated number of completed editions or a forecast of downstream F1.
