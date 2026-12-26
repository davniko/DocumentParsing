# What the other inputs teach, and what the current generator can actually print

[Return to the data audit and rebuild specification](../r37-v62-training-data-audit-and-rebuild-2026-12-22.md) · 22 December 2026

> This chapter records the audit before the 11:25 corpus rewrite. Where V3 differs, use the [new training data comparison](v3.md). For the subsequent pilots see the [later measurements](pilot-alignment.md) and [processing requirements](model-data-contracts.md). Links to source files open the working tree, which can change after the recorded measurements.

## Which experiment the measurements describe

I used the December 22 local snapshot. In `artifacts/flow-v62-decoupled-cert-120` and its `-v2` sibling, all 120 seeds and canonical target objects agree in order, 233 OCR pages in each arm. The two batch manifest SHA-256 prefixes are `370038bf3d4a3bbf` and `0633a1a097f0b32d`. The reports completed around 10:39 and 11:07 CET respectively (`54143d441bbc0564`, `5c88a34744b1db75`). The intermediate corpus and model files were replaced between certifications. The second arm is the current comparison here. The manifests lack checkpoint and source hashes. A replay from today's default paths cannot recover the earlier weights by implication. Keep immutable model, data, planner, vocabulary, render, OCR and policy hashes per arm, alongside the random seeds and actual sampled settings.

I replayed both acceptance functions from [the certification driver](../../scripts/certify_clerk_gpt.py#L607) on the saved OCR, joining by document ID. The ClerkGPT name survives in that driver and the audit keys. The new [generation path](../../scripts/certify_decoupled_block_flow.py#L89) uses a style planner and block Flow.

| Same shipments | First | Second |
|---|---:|---:|
| CURRENT passes | 23 | 83 |
| Verbatim and contradiction check passes | 25 | 63 |
| Both pass | 18 | 56 |
| CURRENT only | 5 | 27 |
| Neither | 90 | 30 |
| 26-feature / 174-feature / footer AUC | .9917 / .9703 / .8494 | .9892 / .9410 / .8399 |

68 bills gained a CURRENT pass, 8 lost one. Verbatim gains and losses were 48 and 10. Inspect both directions. The gates have different semantics. A failed literal check by itself does not establish a wrong label. The better batch still averaged 68.7 cover regions vs 111.443 real and a same-line rate of .2691 vs .44. Multiple components changed, so the improvement cannot be assigned to training data alone.

## From scenario to text

The [scenario sampler](../../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py), carrier phrase bank and [open vocabulary](../../src/document_ocr/synthesis/direct_layout/open_vocab_entities.py) supply facts. I counted 48 carriers, 72 companies, 63 vessels and 76 commodities in `data/synthesis/pillar1_carrier_phrase_bank_v2.json`. Separate geographic, HS6 and vessel resources contain 34,106, 5,612 and 16,356 raw entries respectively. Raw inventory size says little about realized combinations or the probability of repeated strings. This certification canonicalizes the sampled target directly. The historical Option B language rewrite and template routing are separate variables in comparisons.

The [planner](../../src/document_ocr/synthesis/flow_v6/planner_6a_v61.py#L770) is asked for a compositional mix with probability .70, otherwise it can sample a whole skeleton. Its builder specifies rider probabilities 0, 0, .38, .88 for 0, 1, 2–3, 4+ containers. If a rider is chosen, 10+ containers get two rider pages. At 3+ the cover has a .24 chance to carry one or two. The planner passes total container count into rider demand while the certifier later partitions the remainder. The blank geometry is already conditioned on content. Learn separately from real bills which form variant was chosen, what its fixed cells permit, and which rows actually occupied each page. Preserve continuation links, repeated rows, summary-only rows and non-equipment attachments. Validate counts and measured text widths on the same assigned rows at each stage.

| Target condition counted directly in JSON | New 120 | Option B 1,488 | Real 60 + 89 |
|---|---:|---:|---:|
| Multiple notify parties | 6 | 44 | 6 |
| Both delivery and final destination | 4 | 30 | 3 |
| Multiple goods items | 0 | 0 | 0 |
| Five or more containers | 27 | 259 | 25 |
| Delivery agent | 57 | 743 | 91 |

**Ten distinct bills already lose required information before OCR.** [The block builder](../../src/document_ocr/synthesis/flow_v6/decoupled_block_schema.py#L704) selects the first notify party and only emits final destination in the absence of delivery. I concatenated HTML text nodes excluding scripts and styles, normalized NFKC, uppercased and retained alphanumerics. All six first names and four delivery names were found. None of the six second-party names or four coexisting final destinations appeared. All ten failed both gates. This generous substring search tests absence only. A matching string may still have the wrong owner. Filtering the output eliminates both combinations entirely even with perfect OCR. More examples of either structure cannot repair this omission without a payload representation for every occurrence.

Before learning frequency priors, measure eligibility, attempted, serialized, placed, visible, OCR-supported and accepted counts by role, multiplicity, owner, page and combination. Each reference needs an occurrence ID, including alternatives such as an explicit same-party reference. Verify every synthetic obligation against that ledger. Explain each omission by the target contract. Confirm the goods cardinality allowed by that contract before expanding it. Measure lexical diversity after canonicalization and rejection, audit entity-pool provenance and duplicates, and keep surface wording, carrier identity, geography, scan quality and form family independently traceable.

## What the trained clerk actually receives

For `artifacts/flow-v62-decoupled-data/decoupled_{train,val}_pages.jsonl` (SHA-256 prefixes `ae6e708be4914f60`, `87e186636e126826`), I grouped by PDF, reconstructed [label lookup](../../scripts/compile_decoupled_block_corpus.py#L169) for the fields below and ran the two [demand helpers](../../src/document_ocr/synthesis/flow_v6/clerk_style_planner.py#L180). The newer booking, originals and service-mode supplements do not enter those ten fields. There were 1,557 training covers, 1,554 linked targets. These are interface checks. Historical targets have differing schemas and uncertain completeness.

* **Count units differ.** Training takes the cover manifest's `n_subitems`, a count of selected OCR regions [in extraction](../../src/document_ocr/synthesis/flow_v6/decoupled_block_extractor.py#L954). Generation passes shipment container cardinality to the style planner. They differ for 1,237/1,554, with 1,082 higher in training. Restricting to single-page bills with one labeled container, 321/366 encode at least two, including 97/104 gold-source bills. [Block Flow](../../src/document_ocr/synthesis/flow_v6/block_clerk_flow_model.py#L356) also consumes item and estimated-line counts. At generation, these represent payload entries or assigned containers with a line floor. Store separate document and page counts, logical rows, text fragments, observed OCR regions and prospective wrapped lines. Train on quantities knowable at synthesis.
* **A second page is an ambiguous signal.** Training treats every multipage bill as containing equipment and a rider. Of 1,007 multipage bills, 923 have a later page marked rider table or inline. Review the other 84 rather than assigning a rider by page count.
* **Presence and placement are conflated.** In training the ID flag equals .5 on 1,513 covers, all labeled inline, and 1 on 44 with corner evidence. The generation helper uses shipper or consignee identifier presence, 0 on 8 and 1 on 112. Freight presence uses an observed block on 1,213 training covers but asks for `freightPaymentTerms` at runtime, present on zero. [Printing](../../src/document_ocr/synthesis/flow_v6/decoupled_block_schema.py#L865) consumes `paymentArrangement`, present on 109. All 370 covers without an extracted on-board stamp block and 344 without a freight terms block have footer placement labels. Recover true absence, extraction failure and observed placement separately. Mask unobserved placement labels.
* **Style exposure differs.** Training covers include 1,537 bill-of-lading and 20 sea-waybill codes. Validation has 169 of the former. Generation includes 92 and 21 plus six multimodal and one master. Stamp and logo flags occur on 186 and 862 training covers. The certifier alternates stamp flags and uses carrier-name presence for logo, giving 60 and 116 of 120. Audit actual printed stamps and logos by form variant before estimating those priors.

I loaded `clerk_style_planner_v1.pt` (SHA-256 prefix `6d46ec48ef096600`) on CPU and reproduced mean teacher-forced cross-entropy .66381004 across eight heads on all 169 validation covers. Holding every other feature and the preceding true choices fixed, switching the freight input from zero to one changed the most likely freight location on 27 covers, mean total variation .0763. The same test for on-board presence changed 16, .0712. Changing ID input from .5 to one changed none, .0004. This isolates sensitivity of the checkpoint. It gives no estimate of a retrained generator's gain. Use one versioned pre-placement feature builder for observed and generated bills and test exact parity on paired records before fitting. Compare teacher-forced and sampled chains separately.

## Does the blank survive entry?

The [realizer](../../src/document_ocr/synthesis/flow_v6/block_realizer.py#L165) takes target-dependent title, legal text and cargo decisions. The [browser fit](../../src/document_ocr/synthesis/flow_v6/clerk_autofit_js.py) allows target expansion and hides non-target lines including captions in conflicts. The saved physical summary reports no PDF overflow, but omits those evictions.

I loaded each saved HTML twice through the certification driver's print-mode Chromium wrapper on CPU. For the control I removed `.cf-line` elements whose `data-layer` was not `BLANK_FORM_STATIC` before running the same fit script. For the second copy I applied the script unchanged. I paired the static lines marked for fitting by DOM order, checking page and subclass, and compared inline display, width and font size. The control retains any target-conditioned content already written into the static HTML. This measures the additional effect of entry during fitting, a narrower test than full template reuse.

| Browser measurement | First | Second |
|---|---:|---:|
| Visible fitted static lines in control | 6,061 | 7,655 |
| Hidden after entry / newly shown / still shown but resized | 898 / 1 / 12 | 96 / 0 / 54 |
| Bills with any such change | 120 | 79 |
| Caption lines lost / visible control captions | 540 / 2,138 | 49 / 2,493 |
| Bills losing captions | 118 | 35 |
| Target pairs at risk of overlap / bills affected | 229 / 100 | 2 / 2 |

Print replay reproduced the fit counters of 1,075 expansions and 2,809 scaling actions in the first batch and 1,205 and 3,276 in the second. These count operations. The second batch hides 1,722 lines in total including 1,594 legal lines, many already hidden in the control. Among the 96 additional static losses, 49 are captions, 22 legal and 25 other. 46 caption losses occur on covers. In the filled second batch, 22/5,595 target lines in 10 bills fall below 5 pt. The overlap screen counts each unordered target pair once per page if any selected text rectangles intersect by over four CSS pixels horizontally and over half the shorter height vertically. This is a risk indicator for inspection. It measures neither ink overlap nor OCR causality.

Give the source annotation separate levels for immutable printing, selectable form variants, clerk entries and post-entry marks. Verify a form's invariants by registering multiple originals of the same version. Record the observed support count and uncertainty on singleton forms. For synthesis, freeze a form instance, refill it with short, long, missing, repeated and multilingual values, then compare fixed artwork, captions, cell extents and visibility before and after fit and print. Require explicit legal variant changes and account for every hidden or resized line. Resolve impossible occupancy by an admissible variant, alternate placement or continuation with a recorded reason. Fit failures belong in the denominator by family and content demand.

## A comparable control for the extractor

In `artifacts/r37-option-b-v51-gate-1500`, `assembly_report.json` gives **1,860 raw → 1,665 clean (89.52%) → 1,488 selected**. The first 744 of 854 eligible large-carrier and 744 of 811 boutique examples were interleaved. The remaining 177 were eligible. 1,365 selected examples use Jinja and 123 use boxed layouts. The one-through-five page histogram is 493, 633, 256, 73, 33. The raw linguistic summary reports 1,859 cached and one new generation. This acceptance rate is specific to the archived assembly procedure. The design note's 95% figure requires its own cohort and gate definition.

The [audit](../../src/document_ocr/synthesis/direct_layout/realism_audit.py#L272) compares **all** current candidates against a seed-3401 random sample of 120 **selected** Option B examples, each versus Val60 + Ext89, with balanced subsampling and five shuffled folds. No seed or exact target from the new 120 occurred in the historical 1,860 raw records. The 26 features include target-dependent matching. The 174 features describe covers only. The reported 100% novelty compares against those 149 references because no template fingerprints were supplied. It cannot certify novelty against training forms, skeleton combinations or phrasing.

I also ran a fairer size and complexity control. I used the 83 CURRENT outputs after normalization, 83 selected Option B and 83 real bills, exactly matched in joint cells of page counts 1 / 2 / 3+ and equipment counts 0 / 1 / 2–4 / 5+. Every current pass could be retained. For each of seeds 3401 through 3410, I sampled without replacement within sorted cells using a separate Python random generator with the same seed per source, used the same real draw for both comparisons and passed the seed to the existing five-fold audit. Median AUC and observed range were as follows.

| Input | Current accepted | Option B selected |
|---|---:|---:|
| 26 features | .98845 (.9835–.9978) | .79145 (.7266–.8259) |
| 174 cover | .93980 (.9139–.9638) | .91145 (.8647–.9316) |
| Footer | .82505 (.7674–.8486) | .67110 (.5962–.7596) |

Selection and these two coarse complexity variables cannot by themselves explain the remaining separation. These dependent repeats are sensitivity checks, with no independent confidence intervals. Family, typography, routing, language rewrites and capture are still confounded. Re-run both engines on identical obligations, wording, scan settings and split-safe form families. Report attempted and accepted outcomes, paired gains and losses, field-specific survival, occupied line density per zone, encoder token positions and coverage by family. Include real-to-real calibration and an explicit comparison against all source skeletons and training fingerprints.

The [extractor configuration](../../configs/training/deployment/r37_option_b_v51_gate_1488_fg0_local.yaml) pins the verified training hash starting `a5408e99cb4876ad`. Preserve the T5Gemma2 270M/270M revision, compact R35, spatial Fourier MLP with hybrid continuous pages, rank-64 LoRA, EVA initialization, bf16, six epochs, effective batch 48, 186 updates, schedule-free AdamW at 1e-4 (spatial ×5), 40 warmup steps, .01 smoothing, focal gamma zero, bucketed shuffle and seed 424 for reproduction. Audit 6,140 page, 19,200 source and 5,500 target token limits, plus the 3,600 generation cap in this config, especially on expanded tails. Compare by equal accepted examples and separately equal compute. Preserve masks for observability independently of historical gold/silver tiers.

I joined the archived `scratch/preds_r37_optb_v51_fg0_st186_*` files from the external investigation directory one-to-one to the pinned real split IDs, canonicalized R35 references, then recomputed case-insensitive [structured metrics](../../src/document_ocr/training/metrics.py) and [shared projection](../../src/document_ocr/training/shared_projection.py). No training was run.

| Step 186 composite F1 | R35 Val60 | R35 Ext89 | Shared Val60 | Shared Ext89 |
|---|---:|---:|---:|---:|
| LLGuidance | .86805 | .85353 | .89175 | .87876 |
| Unconstrained | .79260 | .80559 | .80196 | .82806 |

These agree with the archived Option B evaluation. The pair .892 / .857 in `decoupled_blank_form_and_block_clerk_spec.md` does not reproduce under either consistent definition. The separate historical R37 v2 constrained shared Ext89 rescores to .85734. Keep metric, projection, decoding, checkpoint and reference population attached to each number. Both reference cohorts have already influenced development. Reserve independent source families and a deployment-representative UAE panel for a final claim.
