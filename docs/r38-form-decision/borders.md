# Blank form ruling · What can be fixed without retraining?

**Two distinct mechanisms are visible in the same border system.** The renderer removes useful vertical dividers below the cargo area of semi-ruled forms. An isolated change in which already predicted segments it may draw recovers most of that signal on held-out, style-confirmed forms. On full-ruled forms the model itself requests long side walls, especially on edges with no training label. Moving a probability cutoff did poorly at preserving real positive examples while recovering the missing variety.

[Aggregate probes](borders.json) · [Earlier blank comparison](../r38-blank-form-audit/physical.md) · [Fixed geometry draws](../r38-layer1-qualification/geom.md)

## A localized change for semi-ruled forms

The [current shared-edge resolver](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L1262) treats a semi-ruled sheet as open horizontally arranged bands. It suppresses vertical edges even when both neighboring cells request a divider, except at eligible inner freight tables. The style can also mean an open upper body with a ruled lower section. The distinction can be recovered in the existing evidence.

* On the training side, **27** fronts have confirmed semi-ruled style. Of 109 V2-granted drawn internal vertical sides, 101 have their midpoints below the bottom of the main cargo canvas. Twenty-one pages contain at least one such side.
* On validation, **16** fronts across six isolation groups have that style confirmed. Of 113 granted drawn internal vertical sides, 112 are below the cargo canvas. Independent raster evidence supports 109 of the 113. For 94, raster, a confirmed role and an interior edge outside the cargo, container header and freight charge sections all agree. Examples include issue place and date, signature, delivery agent, original count and legal text.
* On the **29** remaining semi-ruled validation fronts the style is a proposal. Of 123 confirmed drawn internal vertical sides, 82 are above the cargo start. The same split appears in training. In the 221 proposed-style training fronts, 1,817 of 2,400 positives are above the cargo start. One isolation group contributes 1,119 positives. These are counts of supervised sides. Adjacent boxes may supply two sides of one physical line.

This changes the diagnosis. A categorical semi-ruled value is currently performing two jobs, as a possibly noisy global description during training and an almost absolute local instruction during rendering. The shape of the evidence varies markedly with style provenance.

### Intervention with the same model, scores and geometry

I retained every current horizontal and vertical line, requested the candidate verticals from the existing full-ruled resolver on the **same boxes and votes**, and added only internal portions below the main cargo canvas. I kept the original open perimeter. I excluded candidates within .015 of the outside of the frame, subtracted existing vertical spans within .0025, then used the resolver's .004 minimum length. As a second check I counted how many new endpoints met an existing horizontal rule within .0025. A one-contact variant requires at least one such endpoint. These are test policies. A production solution should resolve ownership in a single pass.

| Intervention on 16 style-confirmed fronts | Drawn length recovered on 113 positives | Unwanted ink on 170 open sides | Ink on 26 withheld likely drawn | Ink on 318 withheld likely open |
|---|---:|---:|---:|---:|
| Current resolver | 0.0% | 0.0% | 0.0% | 0.0% |
| Allow verticals throughout the form | 91.1% | 48.6% | 84.6% | 68.3% |
| Allow internal verticals below cargo | 91.1% | 3.9% | 84.6% | 4.7% |
| Same lower section, at least one endpoint connected | 91.1% | 2.9% | 84.6% | 4.7% |
| Same lower section, both ends connected | 56.6% | 0.6% | 62.8% | 2.2% |
| One connection on model-projected geometry | 88.8% | 2.2% | 84.6% | 4.7% |

The first five rows fix the source tree and dimensions. They vary only the request handling. All scores measure **the mean fraction of each side covered after segment resolution**. Length is normalized per side. I use the same local geometry checkpoint's .5 vote threshold throughout. For the last row I used the three projected geometry draws and kept the corresponding original side identities. A simple negative control permuting the lower rows' four-vote vectors within each page reduced unconstrained lower coverage from 91.1% to 80.2% and increased erroneous coverage from 3.9% to 7.5%. There is substantial information in *where the renderer permits a rule*, and also some information in which cell requested it.

The result persists across checkpoints. On projected shapes the one-contact policy recovered 91.4% of confirmed drawn length with 2.7% unwanted ink for direct, and 92.7% with 7.1% unwanted ink for public → local. On the 29 proposed-style validation forms the same policy with local on recorded geometry recovered just 30.9% of drawn length. A blanket change for all pages carrying a semi-ruled proposal would miss most of the upper-section disagreement.

I tested the same candidate geometry against the three saved sets of 35 semi-ruled blank covers. None of the 375 proposed new spans had its centerline cross a stored blank text-line rectangle, overdraw a previously owned near-coincident vertical or traverse a cell interior by more than .0025. The one-contact test retains 354 spans. Of the 124 proposed locally, 79 have two horizontal contacts, 38 have one, and seven have none. This is a geometric compatibility check. It leaves font ink beyond recorded rectangles, stroke thickness, line endings, new generated families, and filled-document safety untested. No page was rewritten.

## Why changing a cutoff does not repair full-ruled forms

On the 47 validation fronts described as full-ruled, 105 outer vertical sides are confirmed drawn, 70 confirmed open and **968 unlabelled**. The open labels come from 17 pages in ten groups. The following interventions vary the **outer vertical** probability threshold only. The table shows the result after shared edges and geometric constraints. Here and below, outline refers to average coverage of the two outer frame edges. Its source raster reference is **.249**.

| Local threshold | Drawn coverage | Ink on confirmed open | Coverage on 175 withheld likely drawn | Ink on 718 withheld likely open | Outline |
|---|---:|---:|---:|---:|---:|
| .50 | .971 | .614 | .870 | .766 | .727 |
| .90 | .930 | .567 | .764 | .665 | .657 |
| .95 | .924 | .471 | .710 | .611 | .617 |
| .99 | .876 | .338 | .640 | .489 | .522 |
| .999 | .740 | .138 | .501 | .285 | .316 |
| .9999 | .422 | .067 | .314 | .115 | .136 |

Even using held positive scores themselves to pick the largest scalar cutoff retaining 95% of raw positive votes yields .7423. Replaying it leaves .614 ink on confirmed open sides and a .698 outline. This is an optimistic calibration diagnostic. A monotone remapping shared by all these decisions followed by a single threshold cannot reorder them.

For a separate check, I left each isolation group out in turn. On the rest I selected the highest tested cutoff retaining positive coverage within a specified absolute drop from baseline, then evaluated on the omitted group. Allowing a five-point drop yielded .905 positive coverage, .471 ink on open sides and .619 outline. A ten-point allowance yielded .876, .338 and .527. On model-projected dimensions these allowances gave .636 and .532 outline. A small calibration subset cannot guarantee the requested retention on other groups. Restricting the data to 23 confirmed full-ruled validation pages still gives a .716 baseline outline against a .287 source reference, and .551 erroneous ink on 49 confirmed open sides.

### Missingness intervention

I fixed the original dimensions, left the current resolver intact, and supplied different subsets of source information to the model's original requests. These comparisons identify where a more informative predictor could help. They depend on evidence unavailable when generating a new form.

| Information supplied to the resolver | Mean outline | Mean per-page outline error |
|---|---:|---:|
| Unchanged local votes | .727 | .503 |
| Correct every available V2 side, leaving withheld votes intact | .697 | .472 |
| Supply only withheld likely drawn sides as positives | .738 | .497 |
| Switch off only withheld likely open sides | .295 | .096 |
| Supply both classes on high-confidence raster witnesses among withheld sides | .306 | .085 |
| V2 first, then both raster witness classes, model elsewhere | .275 | .055 |
| Treat every withheld side as open, drawing only known positives | .070 | .186 |

Thus the decoder can express the less enclosed forms when supplied suitable decisions. **The main leverage is in the treatment of open sides outside the certified population.** A withheld side is ambiguous by construction. Treating every such side as absent discards real lines. The raster intervention shares its source image with the reference outline, so it measures the room available for improvement and cannot predict held-out performance of a replacement model.

### Could a small model learn the correction?

I fitted independent, inexpensive logistic regressions on **training pages only**. All 1,564 training fronts supplied 35,051 candidate vertical outer sides. At a .5 cutoff, changing the training labels in the same model dramatically changes its behavior. This is a controlled comparison of the label choices within this simpler estimator.

| Estimator and cutoff | Held drawn | Held open ink | Withheld likely drawn | Withheld likely open ink | Held outline | Simulated outline on 113 new full-ruled covers |
|---|---:|---:|---:|---:|---:|---:|
| Frozen local .5 | .971 | .614 | .870 | .766 | .727 | .828 |
| Regression, grants only .5 | .971 | .700 | .714 | .767 | .689 | .808 |
| Regression, raster evidence only .5 | .752 | .171 | .531 | .214 | .334 | .567 |
| Grants plus raster on withheld .5 | .771 | .229 | .543 | .223 | .343 | .577 |
| Same labels with group weighting .5 | .876 | .257 | .589 | .285 | .364 | .435 |
| Group weighting .25 | 1.000 | .471 | .663 | .464 | .504 | .574 |

The regression uses 402 observed features from role identity and page inventory, geometry and side, form style, freight-grid state, cell count and free area, including role counts along each side. The fitted rectangles and frame supply geometry. No reference pixels are regression inputs at inference. The solver is L-BFGS on logistic loss with training root-mean-square feature scaling and an L2 coefficient of 100 on summed loss. For the grouped variant each side initially receives a weight inversely proportional to the group's total eligible side count. Selected weights then have mean one. The fitted classifier replaces only the candidate vertical outer votes, using the original resolver again. The new-cover simulation uses archived binary requests elsewhere, with layout and stationery material held fixed.

**A successful-looking average can hide a regression.** The group-weighted .25 probe retains all confirmed positive length yet drops from .870 to .663 on the separate pool of likely positive withheld sides. The .5 version gets close to the group-matched real outline on generated forms but loses confirmed positives too. I would not deploy any of these cutoffs or the fitted probe. They show that label coverage changes the learned decision and that a cell-by-cell classifier still has difficulty choosing a coherent perimeter. They do not establish how a refitted Flow head would perform.

## Evidence, independence and reproducibility

* I reused the 94 Stage C validation fronts, 54 isolation groups, the archived three 24-step CPU draws per reference per checkpoint, and all 1,564 C training fronts. Training and validation isolation groups are disjoint. The 47 full-ruled, 45 semi-ruled and two borderless validation pages use the resolved style. The two borderless cases do not support either requested intervention. The lower-section test splits the 45 semi-ruled cases by whether that style was granted or proposed. Validation has been used repeatedly for diagnosis.
* Of the 113 positive sides on confirmed semi-ruled references, **71** come from one group. Removing the largest group leaves 42 drawn and 40 open sides. The one-contact intervention still recovers 83.3% on recorded and 83.4% on projected shapes with zero ink on those 40 open sides. This helps establish that one family does not explain the whole effect. It remains a small, selected sample.
* The [training code](../../src/document_ocr/synthesis/flow_v8/flow_model.py#L765) applies masked binary cross entropy to each side. I evaluated the resulting rule segments after clipping, suppression and shared-edge merging. I used the original leaf box to determine whether a measured vertical side was within .015 of the frame. The intervention itself has only the fitted or predicted coordinates. I took the union of coincident spans within .005 of the corresponding side, divided by its own length, then averaged across the three draws and eligible sides. Frame coverage uses .015 at both outer sides. Mean coverage and the mean of per-page errors are reported separately. Opposing sides of the same line remain distinct opportunities to supervise it. The segment union counts any ink once.
* I supplied the record's region kind or the proposal where kind was absent to hold this condition fixed in the decoder. On semi-ruled forms this matters for exceptions involving freight tables. The estimated lower intervention supplements the existing single-owner wall layer. Additional table strokes are separate. The 105-blank safety screen used actual stored packet kinds and every existing blank rule. No entry was generated or scored.
* Raster witnesses are diagnostics for missingness. I verified the recorded image digests, deskewed where recorded, resized to a normalized 1,024 square grayscale grid and closed two-pixel gaps along the side. Within five pixels of its position, a likely drawn side requires at least 90% coverage after retaining dark runs at gray below 170 of length at least 21. A likely open side allows at most 10% even at gray below 200 and minimum run 11. Everything else stays ambiguous. Of the 105 granted drawn full outer sides, 89 had clear raster ink, five looked open and 11 were inconclusive. Of 70 granted open sides, 67 looked open and three were inconclusive. The five contrary positives make an automatic absence rule unsafe. Across all training outer candidates there were 11,748 withheld likely open, 8,626 withheld likely drawn and 4,591 inconclusive sides. None was promoted.
* The raster outline comparator uses a wider perimeter corridor than the individual side probes. This independent measurement on original pages is a proxy for the frame. Real scans, faint strokes and tall entry text can affect both. Estimates conditioned on the original shape are useful for diagnosis without requiring a generated blank to reproduce one particular source document.

## Decision for the next implementation

1. **Renderer.** Test an explicit semi-ruled convention allowing supported internal footer dividers. Retain the upper open region, prohibit unowned exterior walls and use connected single-owner segments. The one-contact test is the leading experimental candidate. Check held-out families, actual printed stroke clearance and filled overlays before release. Keep a second convention for genuine upper dividers and isolate provisional style mistakes from it.
2. **Supervision.** Recover positive and negative examples separately by style provenance, section, outer or shared edge and group. Start with high-confidence raster evidence and corroborate open cases against independent vector or differential image evidence before using them as confirmed targets. Preserve the remaining uncertainty. Audit the concentrated group of proposed semi-ruled examples with upper verticals.
3. **Learning.** Freeze geometry and vary a border head first. Compare current supervision, recovered paired classes, and a joint predictor of perimeter convention plus shared segments. Evaluate final ruled geometry and held-out positive retention, including a blinded review of formerly withheld sides, presentation by family, and graphical regressions. The held-tree interventions give no reason to replace the geometry backbone to address these particular errors.

Private scripts are in the local checkpoint archive. Run the following from the repository root, omitting `--extract` when reusing the measured sides. The raster pass took 135.74 seconds with 230,584 KiB peak RSS. The input assembly took 13.48 seconds and 839,004 KiB. The single-thread replay from cached observations took 50.31 seconds and 913,308 KiB peak RSS and reproduced the JSON byte-for-byte. No production code, existing labels, saved models or blank pages changed.

```bash
bash "$HOME/.local/share/documentparsing/checkpoints/r38-form-decision/borders/run.sh" --extract
```
