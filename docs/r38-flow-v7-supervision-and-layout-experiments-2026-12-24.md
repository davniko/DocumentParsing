# R38 after Run 6 | What should the form model learn?

24 December 2026 · Follow-up to the [independent post-training audit](r38-flow-v7-post-training-second-audit-2026-12-24.md) · Read-only data probes, fitted statistical baselines, frozen checkpoint inference, vector rendering and actual local Paddle OCR

**[V8 cross-check and local replay](r38-flow-v8-independent-cross-check-2026-12-24.md)** compares the proposed tree generator with Run 6 on the same field inventories, checks the training targets and follows the generated entries through OCR.

## Decision

**Use the existing bills now for learning form components, their relationships and the range of space they occupy. Keep V2 intact. Build a separate view of every proposed compartment, including uncertain ones. Require a complete, internally consistent form at generation time. Accept partial observations of that form at training time.**

There is enough evidence to test this approach seriously. I would defer both a blanket relabel and another large end-to-end Flow run. Three experiments changed my view of the problem.

* **An existing physical rule rejects real cells.** In 300 carefully selected real field allocations in internal validation, one printed line and one entered line were visibly represented by separate, contained OCR boxes. The current renderer classified 157 as too small to take one entry. Allowing the first line to use its actual emitted line rectangle recovered 136 short synthetic test values through OCR while retaining all existing caption matches in this isolated test. A renderer that cannot fill real dimensions will penalize a generator for reproducing them.
* **A workable arrangement can be estimated from incomplete examples.** For the same 52 held requests, Run 6 produced zero collision-free layouts of the comparable named fields. A simple model of position, ordering and contact, followed by a constrained solve, produced 52. With the released field evidence alone, contact F1 rose from .129 to .461. Using experimental statistics from the original proposals gave .528 on this panel. That extra improvement was much smaller in a different group test. Precise location and design variation remain open.
* **There is a large, reproducible effect on the input to the extractor.** On 30 new synthetic covers the constrained layout with a minimum writing allowance preserved 426 of 436 tested field values through OCR, against 229 for the frozen generator. After simulated photocopying it preserved 422 against 230. This is a joint intervention on placement, table handling and space. Section 5 separates their effects. Only 18 of 30 improved photocopies retained every tested value. Three fixed shipments make the job substantially easier than actual traffic.

The proposed output is a **design for a blank form**. It specifies which compartments belong together, which boundaries they share, where ink and entries can go, how the table works and which later sheets are compatible. The model learns the choices that vary across designs. A layout solver realizes their dimensions jointly. A clerk places an independent shipment into an instance of that design. One failure should produce an explicit reason such as “the fifth address line does not fit,” with an allowed next action. Removing the field, truncating a value or treating a missing annotation as an empty box would hide the failure.

**Reading guide** · [Side-by-side example](#1-what-happened-on-an-actual-request) · [Real cell test](#2-first-test-the-writer-on-real-dimensions) · [Dataset decisions](#3-what-we-actually-have-for-supervision) · [Solver and variation](#4-can-a-model-fit-useful-arrangements-with-these-data-today) · [OCR experiments](#5-does-any-of-this-help-the-values-that-the-extractor-will-see) · [Sample sufficiency](#6-do-we-need-more-bills) · [Proposed contract](#7-a-revised-supervision-and-prediction-contract) · [Model](#8-which-model-would-i-put-behind-this-contract) · [Decision tests](#9-order-of-work-and-evidence-required-to-advance) · [Appendices](#10-evidence-index)

## 1. What happened on an actual request

These are diagnostic renders of request 17, zero-based, from the archived 30-cover suite. The shipment and form request stay fixed. All content is from the repository's fictitious renderer scenarios. Click the previews for detail.

| Run 6 | Constrained placement with a writing budget | One draw with learned layout variation |
|---|---|---|
| [![Overlapping original fields](r38-flow-v7-probes-20261224/raw17.png)](r38-flow-v7-probes-20261224/raw17.png) | [![Rearranged fixed field inventory](r38-flow-v7-probes-20261224/payload17.png)](r38-flow-v7-probes-20261224/payload17.png) | [![Draw from the eight-mode probe](r38-flow-v7-probes-20261224/mix17.png)](r38-flow-v7-probes-20261224/mix17.png) |

On the left, receipt prose overwrites the forwarding agent, the cargo heading crosses the entries, the equipment numbers are cut short and the issue field intrudes into the table. In the middle, heading and body meet, the three IDs fit, and the forwarding agent and receipt are separate. On the right, the movement cell has migrated to the extreme page edge and its value is clipped. In both challengers whitespace remains awkward, especially below the cargo rows. These are counterexamples to using either a low overlap count or successful OCR as a complete release criterion.

There is a separate consistency error visible in all three. The signature names **Vectra** while the rotated notice names **Meridian**. The notice comes from [a literal caption](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L158) used by the [rotated branch](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L724), while the signature comes from the chosen [synthetic shipment](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L235). If carrier identity is part of the design, bind all carrier-specific print to that identity and require a compatible shipment or an explicit agency relationship. A geometry model cannot fix an inconsistent string source.

### Scope and controls

The [V2 release and its provenance](r38-flow-v7-v2-targeted-reprocessing-2026-12-24.md) and Run 6 epoch-300 weights have the exact digests in [the parent report](r38-flow-v7-post-training-second-audit-2026-12-24.md#10-evidence-register-and-reproducibility). The operative population is 1,924 eligible starts, 1,649 covers with some issued evidence, 1,643 loaded, 1,553 training covers and 90 validation covers. Across page types the split has 2,395 training and 127 validation pages, with 284 and 52 disjoint isolation groups. The 52 dense **covers** in the geometry comparison come from 30 groups. The number 52 also appears in several unrelated denominators.

Validation here is the repeatedly used **internal development** split. None of the protected extractor evaluation bills was used for fitting or retrieval. Where a probe intentionally looks at unapproved original proposals, it is an offline sensitivity check confined to the indicated lane. No publication, permission, source label, training split or model weights changed. No external document inference was requested. The probes estimate descriptive statistics and fit small baselines. There was no generator or extractor retraining.

I corrected the earlier seed comparison. The [exact paired replay](r38-flow-v7-probes-20261224/seedcheck.md) reproduces the archived evaluation with suite seed 7537. In 16 requests supplying both omitted cargo kinds reduced direct collisions from 14 to one. Total overlaps went from 207 to 182 on those requests. All 30 covers still failed in both arms. This is worth fixing at the request boundary. It cannot explain the entire failure. The following comparisons keep the original requests, including their weaknesses.

## 2. First test the writer on real dimensions

The underlying requirement is that the static print and the variable entry both fit. Training the model to make larger cells everywhere risks losing precisely the dense route and reference strips that occur on real bills.

### A controlled failure without any generator

I joined released positions and caption observations back to the first proposal and deskewed native lines. The broad training check has 10,437 general fields with complete coordinates, a known aspect, compatible role, assigned entry, chrome, placement and caption height. Among those, 4,206 failed the current minimum of one line and four characters. On internal validation the counts were 227 of 629. The broad check includes several reasons a field could be hard to reconstruct.

For a stricter comparison I required one static and one entered line, no unresolved or mixed assignments, a recognized printed caption above the entry, both nonblank OCR envelopes completely inside the issued field, and the upper envelope ending at or above the start of the lower one. I used the observed aspect and the bridge's 595.28 pt width convention. Font, caption policy and profile follow the current renderer with seed 7506. The test only instantiates the relevant fields. It neither reuses real words nor attempts to recreate the whole page.

| Strict subset | Fields | Groups | Current capacity rejects | Remove caption for diagnosis only |
|---|---:|---:|---:|---:|
| Training | 5,148 | 220 | 2,360 | 7 |
| Internal validation | 300 | 39 | 157 | 0 |

In training this includes **228/537** loading ports, **405/775** discharge ports and **131/151** booking references rejected. Every strict rejection failed on height. The median rejected cell was 22.33 pt tall in this convention. The observed caption and entry envelopes were 6.47 and 7.56 pt high with a gap of 1.44 pt, each a separate median. After laying out its caption the bridge left a median of 10.11 pt for the entry. A normal 7.2 pt line needed 12.00 pt according to the test.

The [caption path](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L718) takes insets, line height and a gap. The [general entry path](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L1180) then passes the remaining space to [estimate_cell_capacity](../src/document_ocr/synthesis/vector_pdf/metrics.py#L141), which reserves another 3 pt vertically and charges a full 1.25 × font size pitch for the first line. The writing loop uses a first-line rectangle of .85 × 1.24 × font size and a pitch of 1.24 on subsequent lines. In the training rejections, 2,142 of 2,360 had at least that much residual height. This identifies a measurable mismatch. A rectangle alone cannot guarantee glyph clearance, readable text, or enough width.

### Test the suspected mechanism with ink and OCR

I rendered the 300 fields on 69 sparse synthetic sheets at the observed relative locations, with the bridge's captions, no source text or pixels, no inferred borders and the same general-field writer. Both arms use the same font and sizes. The only intervention allows one first line when the helper returns zero lines and the actual emitted line rectangle fits. It keeps the width check, subsequent lines, wrapping and other behavior unchanged. This is a diagnostic override in a private process.

In the first run I inserted a six-character test string unique within the sheet. All 143 previously admitted entries remained printed and readable. Among the 157 rejections, **136 became printable and all 136 were read locally**. Both the caption and value matched for 124 of those 136. Exact normalized caption matches remained 141/143 and 144/157 in the two groups with zero previously matched captions lost. Both arms passed the bridge's geometry check on all 69 sheets. The remaining 21 were still too shallow. This is direct evidence of avoidable loss even if the limited fixture B/Ls are set aside.

I repeated the same test using real *types* of values from the three fictitious shipments, cycling once per sheet. Here I required the entire whitespace-token sequence after the caption in the vector object and a normalized local OCR match. These values include places, references and vessel names.

| Held group | Complete in vectors | Complete in vectors and OCR | Also full caption in OCR |
|---|---:|---:|---:|
| Originally admitted, before and after | 136/143 | 130/143 | 130/143 |
| Originally refused, before | 0/157 | 0/157 | 0/157 |
| Originally refused, first-line change | **129/157** | **115/157** | **111/157** |

One of the 144 previously matching captions on refused fields lost its ending. On sheet 36 Paddle returned “PLACE OF DEL” and the correct synthetic “SAVANNAH CFS” in that field. All 69 sheets in both arms passed the vector geometry check. This is a reason to require **caption and entry legibility together**. These isolated sheets lack surrounding clutter and use synthetic text lengths. The contained native OCR rectangles and initial assignment are strong evidence of observed occupancy, subject to ownership mistakes. They do not prove any shipment can use those cells.

**Implication.** Give the blank form a *writable area* after static print. Compute first-line space from actual font bounds, baseline and optical clearance, add pitch only between lines, account for padding once, and measure shaped widths for each unbreakable value. Treat minimum character estimates as screening hints. Simulate the final text, then check legibility, attribution, overflow and actual Paddle output. Do this before using rejection statistics to choose the distribution of form sizes. The one-line override itself has a measured regression and is unsuitable for adoption unchanged.

## 3. What we actually have for supervision

### The answer depends on the unit we ask the model to predict

The [semantic audit](r38-flow-v7-probes-20261224/semantics.md) rejoined every original proposal, including objects that disappear before collation. The following are **supply bounds** on the training fold. Keep the current labels. Hypothetically add a compatible original role and kind wherever both were supplied. In the last column also require agreement with the second reader and primary or distinct instance status. Hold positions fixed. The eight roles are the three parties, B/L number, two ports, cargo heading and body defined by the [request sampler](../src/document_ocr/synthesis/flow_v7/blueprint.py#L77).

| Successful cover out of 1,553 | Current | Add compatible first pairs | Require paired support |
|---|---:|---:|---:|
| Every original region has both types | 13 | 1,193 | 28 |
| Every original region has both types and position | 4 | 65 | 4 |
| All eight reference fields have both types | 413 | 1,535 | 1,353 |
| All eight also positioned | 280 | 283 | 282 |
| Both ports and delivery typed and positioned | 549 | 599 | 593 |
| Three parties typed and positioned | 984 | 1,009 | 1,009 |
| Those six together typed and positioned | 415 | 456 | 450 |

Even perfect type recovery can yield only **79** covers with every original box positioned under the current geometry masks. A count of all proposed boxes says nothing about content that both readers missed. A good near-term use of the additional agreement is to learn that particular roles co-occur. In the port example, one can also investigate 44 additional positioned triples. Membership, repeated instances and compound cases still need their own checks. The eight-field set is a diagnostic inventory. It must not be used to require every real design to contain those exact isolated cells.

I also tested whether the first reading is usually right when evidence was withheld. Of 567 historically difficult positioned fields, 247 had an agreed alternative reference from two visual reviews and two focused model views under the support conditions in the appendix. The initial proposed pair disagreed on 78, including 69 kind conflicts and 20 role conflicts, with overlap. Even where the two initial readings agreed and the four-view comparison existed, 12/123 disagreed with that comparison. Removing freight-related cases left 5/116. This is a selected diagnostic with correlated readers, **not an error rate for all 1,553**. It rules out assuming blanket restoration is harmless. For instance, of 554 historical freight-table tokens the refined evidence distinguishes 205 grids, 237 panels, 15 lists and 97 unspecified. Completing the layout with the old class would undo a substantive correction.

### How many potential whole geometries are hidden in the data?

The [independent geometry probe](r38-flow-v7-probes-20261224/geometry.md) asks a different question. Start from **all** proposed non-sidebar cells, including uncertain ones, and require disjoint positive rectangles containing their assigned OCR centers. At every step keep the original candidate inventory.

| Training covers reaching the indicated screen | Count |
|---|---:|
| Initial raw rectangle layer | 1,204 |
| After first alignment to measured edges | 620 |
| Overlay issued coordinates on that alignment | 622 |
| Final protection checks, unchanged | 616 |
| Final checks allowing constrained movement up to .003 | **708** |

Local alignment improves some edges while breaking relationships elsewhere. Raw overlaps total 782 pairs on these training covers and aligned overlaps 2,283, even as the escaped-center count falls from 76 to 57. Independent snapping can move two sides of one corridor differently. Conversely, replacing everything with the raw layer discards real physical evidence. The final construction freezes issued and physically witnessed sides, preserves existing contacts, screens sidebars, and avoids worsening assigned polygon protrusion. Among the 92 edited candidates only eight have completely clear edited strips under a strict raster check. A dark strip could be a rule. A clear strip cannot prove the correct semantics.

The 708 are **candidates for geometry supervision**. They span 110 of 269 training-cover groups, 414 in one group. They occupy a median 93.89% of their tight frame and 543 admit recursive separating cuts allowing gaps. Only 77 lack any assigned OCR envelope protrusion. Three unique core roles have corroborated types on 693, whereas agreement on every early type comparison with populated initial kinds is present on only 18. Later adjudication can supersede an early conflict. The release supplies 55,965 of the 79,824 coordinates these rectangles would need. A solver producing values for the other 23,859 does not convert them into observations. The same test across all 1,924 starts gives 824 candidates, including 41 internal validation and 75 outside both folds. Leave those lanes separate.

This explains why the previous audit's 99.57% separability result cannot be read as supervised data volume. A sparse subset is easy to separate. Putting the omitted occupants back changes which cuts are possible.

### Repetition is useful for annotation, with sharp limits

In [training-only leave-one-cover-out registration](r38-flow-v7-probes-20261224/families.md), the query labels were hidden during retrieval and prediction. A wide OCR-anchor method proposed 7,138 of 22,540 known positions. Of those, 6,666 met both IoU ≥ .80 and maximum normalized edge error ≤ .01. Suppressing all OCR boxes intersecting the upper 46% on both pages still gave 983/1,051 good predictions on selected party and reference fields. A pure vector route passed 4,209/4,279 predictions in only three isolation groups.

Those are conditional results. Outside the giant group the wide OCR comparison was 216/295. For 1,457 known-role singletons missing sides, 341 proposals avoided the tested conflicts, **334 in the giant group**. Most cannot improve rare designs. Use these as alternatives for missing sides, compare against the original image, physical evidence and competing occupants, and hold them out of references used to validate the same repair. Reserve manual or targeted model review for unusual designs, hard membership conflicts and areas where the alternatives disagree. Keep the ability to generate without retrieving a real form.

### Cargo, tables and continuations need different targets

| What we can already observe | What is missing | Consequence for the contract |
|---|---|---|
| [Cargo components](r38-flow-v7-probes-20261224/cargo.md). 392 typed heading/body pairs with complete extents in 91 training groups, 259 exactly flush across 65 groups, 14 more with the vertical outer endpoints. | 133 complete pairs have a gap or unequal widths. Of 31 further review candidates, 21 have conflicting internal seam readings and only six have measured support on all exterior sides. | Derive the parent envelope and observed child constraints independently. Learn optional gaps, insets and spanning. Share a seam only when that is the design. Keep the printed rule a separate variable. |
| [Ordered cargo and freight](r38-flow-v7-probes-20261224/tables.md). Across training page types, 214 and 150 positive counts observed through the current capacity, plus 512 and 145 lower bounds. | Only 35 cargo tracks in 12 groups and 99 freight tracks in three groups jointly have occupancy, used starts, both divider states and located owner regions. One group supplies 97 of the latter. | Bind each track to its local owner, generate its ordered functions and count once, then use positive widths and shared local cuts. Separate payment panels, lists, monetary grids and unknown structures. |
| Neighboring heading envelopes provide **596 cargo and 67 freight** potential interior intervals with no released x. | A text gap permits several partitions. A start can refer to an inset, a stroke or an open text anchor. | Use interval supervision for a permitted break. Keep individual heading alignment and header/body stroke observations independent. Do not invent a wall at the midpoint. |
| 220 supported cargo records on 62 training pages have compatible heading and body evidence. | Only 11 pages in six groups also have complete counts and used starts. Even that intersection lacks complete cell-to-heading links. | Keep repeated mentions, logical record, displayed row, spanning entry and column function separate. Use explicit synthetic assignments for rendering and verify them independently. |
| [Compatible later sheets](r38-flow-v7-probes-20261224/sequence.md). Across eligible packets, 448 proposed links have the packet and historical evidence, 123 also intersect the issued page-role controls. | Just 34 of those 123 have a located body at both ends, three also have evidence of a proposed additional equipment row, and the strict audit yields zero verified broken-record continuations. | Learn observed design compatibility as a positive relation. Do not train a record continuation rule or automatic stop from those links. Match the available sheet type and remaining shipment content at entry time. |

**Two tests support the proposed change to tables.** On training covers the unweighted modal positive cargo count was six. Giving each observed group equal influence moved it to five. Across page types a single group supplied 83 of 92 six-column cargo examples. Five happened to match 13 of 14 held covers with known positive counts, but violated two of eleven held lower bounds. It is an informative control and a poor universal rule. The original readers also agreed on eight ordered freight groups on 38 training pages in only six groups. Allow variable-length schemas and explicit overflow. This does not justify converting every long reading to a verified grid.

Given the true owner and count, local-coordinate medians placed 41 of 59 held cargo cuts inside the permitted heading gaps. Page-coordinate medians placed 37 and equal spacing 27. Leaving each training group out gave 375/717, 222/717 and 208/717 respectively. The freight result was weighting-sensitive. Both tests are conditional on information that the end-to-end generator must produce. The measured stroke consistency in the appendix shares evidence with the original search.

**Complete-case filtering would teach the wrong document length.** Of 1,747 packets with primary occurrences only, requiring every observed page to load with page-role control retained 282/490 single faces and 51/1,078 packets with riders. The proportion with riders fell from 61.7% to 14.1%. Preserve ordinal gaps, unresolved page functions and uncertain sequence endings. A consumed page is evidence for one observed use of a design. A shipment that did not need a rider cannot establish that its form lacks one.

## 4. Can a model fit useful arrangements with these data today?

I built a small statistical control to test how far the current observations can go. This is a private inference experiment. It does **not** solve unconstrained inventory generation. It deliberately gives all methods the identities available in the request, in order to isolate arrangement.

### Comparisons on the same real requests

Start with the dense subset used in the original audit, at least 15 typed and positioned fields. For each request retain all singleton named non-sidebar roles, including those without a target position. There are 1,078 requested fields on 52 covers. Of these 1,036 have measured positions and contribute to IoU and contact. All 1,078 participate in solving and collision checks. There were no unsupported role names with the full fit. Repeats, unnamed slots and sidebars are outside this particular experiment. Results therefore differ from checks on every active Run 6 token.

For each role estimate four endpoint medians, width and height medians, and 10th percentile spans. For each pair estimate the frequency of each directed separation, facing contact, and matching left, right, top and bottom positions. A group has unit weight within a role or pair it supports, divided among its contributing observations. Contact uses the original .002 normalized tolerance and greater than .015 orthogonal overlap. A lower size quantile is an experimental safeguard against collapse, not a writing guarantee.

Given only the names, rank the four possible separating directions for each unordered pair by group support times the sum of precedence and contact frequency, with support factor *g/(g+1)*. Break ties with the signed gap relative to the typical size. Process pairs in order of confidence margin. Choose a separating direction that preserves an acyclic ordering on that axis. Where no pair evidence exists, only the typical geometry informs the choice. Solve for joint positions with a linear program in the unit frame. Separation and minimum spans are hard inequalities. Penalize absolute endpoint and span deviation and violations of majority contact and alignment preferences, with the latter weighted by support. Infeasibility is counted. An acyclic order alone cannot guarantee that all required sizes fit.

| Geometry source and method | Feasible / evaluated | Conflicting pairs | Mean slot IoU | Directed contact F1 |
|---|---:|---:|---:|---:|
| Run 6, archived draw | 0/52 | 627 | .210 | .129 |
| Run 6 plus published projection | 48/52 | 4 | .184 | .325 |
| Independent medians of issued endpoints | 0/52 | 1,117 | .215 | .134 |
| Issued priors, separation from typical shapes alone | 52/52 | 0 | .201 | .386 |
| Issued priors, learned order alone | 52/52 | 0 | .198 | .387 |
| Issued priors, learned order and soft spatial relationships | **52/52** | **0** | .200 | **.461** |
| Same with Run 6 proposals as preferred sizes and positions | 52/52 | 0 | .192 | .371 |
| First proposed positions and roles, same solver | **52/52** | **0** | .193 | **.528** |
| First aligned positions and proposed roles | 52/52 | 0 | .193 | .493 |
| Issued where available, first proposals elsewhere | 52/52 | 0 | .191 | .493 |

Feasible here means passing the subset geometry screen, including positive size, frame and pair-overlap tolerance. Solved arms also enforce numerical separation. All scores concern the same visible objects. The raw proposal arm estimates statistics on the original reader's inventory, including objects not certified and ignoring later restrictions for **this comparison only**. The hybrid respects active names and full boxes where available but cannot restore a partial coordinate guarantee when it takes the original four numbers. Neither is a proposed overwrite.

For the first-proposal solver, contact precision was .573 and recall .489. Its mean summed box area on scored fields was .409 of the page, against .459 measured. In 127/1,036 fields one dimension was less than half its measured value. The placement is visibly improvable. The collision guarantee comes from the solver. Contact recovery shows learned signal beyond that guarantee. There is **no demonstrated IoU win**. A plausible layout can differ from another layout containing the same roles, and the solver can also place items badly. A paired IoU is useful for reconstruction and insufficient for generation.

### Is using incomplete or uncertain data worthwhile?

On these 30 validation groups, 10,000 paired group bootstrap draws give a contact F1 difference of +.067 for original proposals versus issued estimates, central 95% resampling range +.030 to +.093. The IoU difference is −.007, range −.023 to +.005. This comparison varies selection, meaning and positions together. It cannot attribute the contact gain to a particular set of discarded slots.

I challenged this finding inside train. Select the first dense cover in release order from each of 177 groups with one available, hold out whole groups in five folds, refit all priors, and count failures. Two groups each had one unsupported name removed for all methods. Four issued-based requests and one original-based request could not be solved. On the shared **172 representatives and 3,208 measured positions**, contact F1 was .405 issued, .414 original and .410 hybrid. The paired original-minus-issued difference was +.0085, interval −.0046 to +.0214. The extra benefit is uncertain across forms. The case for retaining the *evidence* is much stronger than the case for certifying the original labels.

### Why a single plausible form is also a failure

The global solver nearly collapses to one layout. I measured variation on the same 52 requests by taking the endpoint standard deviations for each role seen at least 20 times, averaging the four for that role and reporting the median over 24 roles. I also compared the 4D box distributions by role using the empirical quantity 2 E‖X−Y‖ − E‖X−X′‖ − E‖Y−Y′‖, then averaged across roles. Smaller is better for this marginal comparison. It cannot detect inconsistent relationships among roles.

For an exploratory alternative, fit weighted k-means on 21 common role positions in the training proposals. A field enters clustering if at least half the group-balanced page mass has one identifiable occurrence. Use a weighted mean for missing cluster features only, never as a target. Use inverse group size, ten weighted initializations and seed 12823. Re-estimate positions and optionally relationships within a cluster with explicit global pooling for unsupported estimates. Enumerate the cluster choices on each request. The prior is the training cluster mass. No held reference chooses the layout. Report remaining mass **before** conditioning and scores after renormalizing feasible options per request. Every request retained at least one choice.

| Method | Feasible prior mass | Contact F1 | Endpoint spread | Mean distribution discrepancy |
|---|---:|---:|---:|---:|
| Internal reference | — | — | .0840 | 0 |
| Run 6 | Geometry fails throughout | .129 | .0724 | .0713 |
| Global proposed-field solver | 100% | .528 | .0063 | .1848 |
| Eight modes for positions and sizes only | 99.2% | .514 | .0314 | .1373 |
| Four modes including relationships | 87.9% | .472 | .0612 | .1023 |
| Eight modes including relationships | 81.7% | .516 | .0590 | .0991 |
| Sixteen modes including relationships | 80.0% | .467 | .0832 | .0707 |

This is a reason to model *joint* design variation and expose the cost of incompatible requests. It is not evidence that sixteen clusters is optimal. A design sampled independently of its inventory loses up to a fifth of prior mass. An eight-mode model lost 152/416 equally enumerated request-mode combinations before frequency weighting. The impressive spread at sixteen modes accompanies worse contact recovery. Run 6 already scores well on a marginal measure despite severe collisions. Measure whole designs, including their conditional diversity.

## 5. Does any of this help the values that the extractor will see?

### One intervention at a time on the original 30 covers

I reproduced all 40 archived CUDA requests and checked **every generated box** against the frozen replay before restricting to the 30 covers. Keep the requested role lists and the frozen model's remaining attributes, including page aspect, caption and edge predictions. For generated inventories, disambiguate repeats by an ordinal estimated in training by sorting top then left. Generation uses request order. This arbitrary treatment of multiples is a limitation. Leave the six sidebar placements to the frozen generator. For the constrained arms use the proposed-field statistics from training. The issued-only arm could solve 27/30, with two unsupported third generic boxes and one infeasible. None of those three was silently replaced in that comparison.

I used the following controls.

1. **Run 6 and projection** use the existing paths with no overrides.
2. **Constrained geometry and local cargo** replaces non-sidebar coordinates, rescales the other table with its owner, and uses the group-balanced modal positive cover cargo schema as a diagnostic. In 21 training examples from 13 groups with five columns and compatible observed starts, take the median of group medians in local body coordinates. The interior fractions are .1921, .3483, .7318 and .8760. Insert the owner origin as the first start and omit that anchor when deriving spans. Retain the predicted divider flags for the four boundaries. These fixtures have five positional cargo fields. A fixed five-column solution exploits that compatibility and would be wrong on many other bills.
3. **One-line allowance** adds a lower bound for each mapped general entry, including relevant payment prompts, using a four-character floor, one line, current insets, font sizes, pitch and caption allowance. It does not read the field's actual length. This test preserves the existing capacity function. It changes the space given to the writer. It is separate from the first-line override in §2.
4. **Fixture allowance** uses the maximum explicit line count and longest word by role over the three synthetic fixtures as additional minimum demand. The layout stays fixed when changing shipment. These lengths are privileged information about the test fixtures. The estimate cannot anticipate all wrapping.
5. **Eight-mode draw** applies the same fixture allowance with the variable arrangement priors from §4, global estimates for missing ordinals and a draw from the feasible prior for each request. Of 240 mode/request combinations 166 were feasible, carrying mean prior mass .878. Seven modes actually appeared. Each request retained at least one. No selection used OCR or visual quality.

A separate table ablation on the original *invalid* Run 6 placements changed retained equipment IDs from 31 to 35 by omitting the anchor alone and to 60 with the local five-column control. No cover became valid. On constrained geometry, retaining the original track, omitting only the anchor and using the local control gave 45, 49 and 60 respectively. This isolates an independent table problem. The [span logic](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L938) and [line drawing](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L1254) must agree on one interpretation of the track.

| Original 30 covers | Raw geometry passes | Too-small cells | Full general entries in vectors /445 | General OCR matches /445 | ID OCR /60 | All tested values in OCR /30 |
|---|---:|---:|---:|---:|---:|---:|
| Run 6 | 0 | 180 | 265 | 233 | 31 | 0 |
| Existing projection | 18 | 195 | 241 | 235 | 27 | 0 |
| Constrained geometry and local cargo | 30 | 219 | 229 | 220 | 60 | 0 |
| Add one-line allowance | 30 | 4 | 439 | **421** | 60 | 13 |
| Use fixture allowance | 30 | 4 | 444 | **426** | 60 | 17 |
| Eight-mode draw and fixture allowance | 30 | 4 | 429 | **415** | 60 | 11 |

**Getting the geometry valid by itself made general entry recovery worse.** In the constrained arm only 4/30 values for each port survived locally. Adding the first-line allowance brought loading to 29/30 and discharge to 30/30. The current [writer](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L1204) skips cells below the minimum, while [word wrapping](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L490) can slice an overlong token. Partial entries can be marked populated.

For a separate vector check I required raw validity, in-order contacting cargo children with aligned sides, consistent span count, clerk geometry validity, all requested general values and IDs, no dropped, undersized or truncated cells, and all fillable cells marked populated. The six arms passed on 0, 0, 0, 19, 23 and 16 covers. Applying the first five arms to **all three shipments on every fixed layout** gave 0, 0, 0, 54 and 66 passes out of 90. The one-line arm preserved 1,312/1,335 general entries and 180/180 IDs in vectors in that cross. These tests still omit some facts and do not certify every cargo row or ownership relation.

The variable challenger changed the mean of the four loading-port coordinate standard deviations from .0054 to .0755 across the 30 covers, with a cost of 11 general OCR matches versus the global fixture-aware version. This is a working way to test diversity and utility together. The example at the top shows the residual failure.

### Fresh draw and capture conditions

Before scoring, I kept the placement and cargo estimates fixed and drew a second 40-request suite with base seed 28191, blueprint seed 28222 and noise seed 28291. The first 32-sample CUDA batch contains the 30 covers. Renderer profile varies by base seed plus index. Each photocopy is the program's calibrated scan transformation of that exact digital page, same seed policy and 200 dpi. This repeats the exercise with new requests and noise, still using the same sampler and three test shipments.

| New 30 covers | General /436 | IDs /60 | All tested values /30 |
|---|---:|---:|---:|
| Run 6 digital | 229 | 37 | 1 |
| One-line digital | **426** | **58** | **20** |
| Run 6 simulated photocopy | 230 | 37 | 1 |
| One-line simulated photocopy | **422** | **58** | **18** |

Fixture-aware results tied the one-line arm here. Their digital rasters were byte-identical on 29/30 fresh cases and 26/30 original cases. There is little independent evidence for the more elaborate allowance. The simpler change improves general matches on all 30 original requests and on 29 fresh requests, with one tie in each fresh capture condition. Central 95% paired request-bootstrap ranges for percentage-point gains over raw are +36.2 to +47.7 original, +38.4 to +51.6 fresh digital and +37.4 to +50.4 fresh photocopy. These ranges condition on the three fixtures and the chosen sampler. Reusing the same forms for photocopies does not increase the number of independent requests.

### Can we explain the two missed IDs?

Yes, on this panel. Both were on fresh cover 18. The two complete synthetic numbers are present in its vector objects. On the digital page the local reader lost the U in both MRDU prefixes. The photocopy changed one U to 0 and lost the other. The rotated notice starts inside the cargo area, and the printed string extends above the nominal box. The two IDs fall under it even though the bridge passes the page.

I tested every fresh one-line layout containing a sidebar, covers 8, 13 and 18. The original renders were reproduced byte for byte. Removing just the sidebar increased local ID recovery from 4/6 to 6/6 in both capture conditions with unchanged general-value counts. On 18 I then **kept the notice** and translated it horizontally by −.04872 page width, centering its declared width inside the free .048-wide left strip at that height. With the text, font, height, cargo and shipment unchanged both IDs were read in both captures. This is a local causal check on a selected failure. It is separate from the scores above.

| Notice inside the cargo column | Same notice moved to free space |
|---|---|
| [![Rotated text crosses equipment IDs](r38-flow-v7-probes-20261224/notice-before18.png)](r38-flow-v7-probes-20261224/notice-before18.png) | [![Moved notice clears the IDs](r38-flow-v7-probes-20261224/notice-after18.png)](r38-flow-v7-probes-20261224/notice-after18.png) |

[The bridge](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L724) disables width matching on this rotated label. [The vector writer](../src/document_ocr/synthesis/vector_pdf/renderer.py#L180) emits it at natural advance from the lower end. [The geometry check](../src/document_ocr/synthesis/vector_pdf/schema.py#L173) compares declared rectangles. The actual printed extent can therefore exceed the rectangle used for the test. The logo and B/L number area also remain crowded in this example. Reserve room for **transformed ink**, including rotated text, logos and stamps, and test interference with both static and entered content. Overlay status should allow specific intended intersections, never blanket invisibility to the checks.

### What these OCR numbers measure

The unit is one occurrence requested by the [general field dispatcher](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L599), plus a separate test for every equipment ID from the cargo rows. Repeated roles remain separate. The 445 and 436 denominators exclude dedicated table cells and special payment paths. Too-small counts cover the broader renderer, which explains the different denominators. A vector match requires the whitespace-token sequence in lines attributed to the same region. The OCR score uses local PP-OCRv6 medium detection and recognition at 200 dpi. Keep native order, select lines with box centers in the assigned region, concatenate, uppercase and keep only alphanumerics. Count one contiguous full normalized match per request. The ID check uses the cargo body, without resolving the row. Input PNG digests were checked against the recognition cache.

Short or repeated tokens can match by accident. Punctuation, field ownership, interleaving, headings, row links, subword position features and unrelated extra print can all matter beyond this score. Requiring the entire general value to occur on a single local OCR line gives 130 → 306 matches on the original panel and 124 → 302 on fresh digital, an intentionally harsh comparison for multiline parties. The PDF rasterizer permits previews even when text-overlap validation fails. The original, projected and one-line arms passed the separate clerk geometry check on 4, 25 and 29 of the original 30. All attempts remained in the denominator. The synthetic request 17 illustrations are 85 dpi previews and the notice comparison uses 100 dpi. No metric in this section is MPCI accuracy or F1.

### Challenge the short fixtures with lengths from other bills

I selected held shipper, consignee and notify blocks with complete placement and caption observations, role agreement, explicit entry assignments, no mixed or unresolved lines and every nonblank entry envelope inside the field. For the 54 shippers, 62 consignees and 53 notify blocks the median number of native entry lines was five, five and four, with maxima of eight. Each fixture supplies three lines per such role.

Replace every word by a same-length sequence of a neutral character. No real word is carried into a generated sample. Cross each of the 169 length patterns with the corresponding slot on all 30 original designs. Run the existing character-capacity and wrapping calculation and demand that the entire placeholder word sequence survive within the available lines. For an optimistic alternative allow reflow at every word boundary. The 5,070 combinations share both layouts and demands. These are **capacity stress tests**, without rasterization or OCR.

| Method | Three fixtures, preserve breaks /270 | Held shapes, preserve OCR breaks /5,070 | Held shapes, allow all breaks to move /5,070 |
|---|---:|---:|---:|
| Run 6 | 258 | 3,814 | 4,863 |
| Projection | 237 | 3,466 | 4,699 |
| Constrained without added allowance | 270 | 4,055 | 5,060 |
| One-line or fixture allowance | 270 | **3,876** | **5,045** |
| Eight-mode draw | 270 | 3,931 | 5,022 |

The one-line arm solves a route problem at some cost to party capacity. It fits every fixture block yet only 76.4% of these held patterns with fixed breaks. Notify alone retains 1,144/1,590. At the opposite extreme, reflowing everything could join separate addresses, identifiers and organizations. OCR regions may also fragment a single printed line. The useful data to extract here are **logical hard breaks, optional wraps, unbreakable tokens, usable width per line and minimum height**. The printer must measure actual words. The clerk must know which lines it may combine. A single “typical text length” feature cannot implement this distinction.

## 6. Do we need more bills?

### The bottleneck moves as the field set expands

The same fitted layouts allow a cleaner test than looking at an overall page score. I split the 1,080 directed reference contacts into three disjoint sets. The core consists of the eight reference roles plus place of delivery. The geometry is solved with **all** comparable requested roles in every method. Only the scoring changes.

| Contact F1 | Within core, 238 observed | Core to other, 424 | Other to other, 418 | All |
|---|---:|---:|---:|---:|
| Run 6 | .186 | .162 | .061 | .129 |
| Projection | .579 | .284 | .219 | .325 |
| Solver using issued statistics | **.800** | .403 | .324 | .461 |
| Solver using original proposal statistics | **.887** | .485 | .352 | .528 |
| Same original proposal fit excluding the largest group | .904 | .486 | .353 | .533 |

The 394 core requests have 378 observed boxes. Run 6 predicts only 31 directed core contacts, 25 correct. The issued solver predicts 197, 174 correct. The proposal solver predicts 233, 209 correct. Mean core IoU is .309, .311 and .314 respectively. **Local connectivity is much more recoverable than exact location.** The strong core score is conditional on supplied names. It cannot certify a complete form. Of the 552 missed contacts in the proposal solution (1,080 minus 528), only 29 were inside the core. Learning how surrounding modules attach is now a higher-value target than further refining a generic shipper-versus-consignee distinction.

I reran that solver with just the nine core names when present. Its core contact F1 fell from .887 to .849 with proposal estimates and from .800 to .639 with issued estimates. Neighboring occupants help determine how the core fits. A hierarchical design should preserve external interfaces and space reservations even if the internal labels of those neighbors are incomplete.

### Training-group sensitivity

I also refitted the simple estimator from whole-group subsets. I used ten seeded group permutations, taking nested prefixes of 32, 64, 128 and 200 of the 269 training-cover groups. Unsupported names cause a failed request. Infeasible requests are also failures. The table shows the range of solved requests out of 52 and median contact F1 **among solutions**. F1 at different support levels can involve different pages. The full and leave-largest-out entries each use a single deterministic fit.

| Groups included | Issued solved | Issued F1 | Proposal solved | Proposal F1 |
|---|---:|---:|---:|---:|
| 32 | 25–44 | .487 | 28–52 | .488 |
| 64 | 31–49 | .484 | 45–52 | .503 |
| 128 | 43–52 | .476 | 49–52 | .506 |
| 200 | 44–52 | .468 | 52–52 | .504 |
| 269, 1,553 covers | 52 | .461 | 52 | .528 |
| 268 excluding the 920-cover group, 633 covers | 45 | .469 | 52 | .533 |

More groups increase feasibility. The proposal result on these common relationships does not hinge on the largest group. The issued solver loses seven requests when deprived of it. Equalizing group influence has already downweighted repetitions. The experiment cannot tell us how much data a Transformer will require, how many truly independent families there are, or whether the rarest designs are represented. It says we **already have enough evidence to build a competitive structural baseline**, and more copies of familiar bills alone look like a weak first investment. Acquire or annotate against measured gaps in external connections, alternative freight layouts, rare designs, legitimate empty states and long packets.

## 7. A revised supervision and prediction contract

### Keep design, use and observation distinct

A carrier can print a fixed form before any particular shipment exists. Multiple independent shipments can use the same print. A shipment can also be represented on more than one suitable design. Therefore the learning problem has at least three sources of variability. Design determines topology, print, capacities and compatible later sheets. A clerk chooses where and how to express the shipment under those constraints. Rendering and capture determine which evidence survives. One observed page is a joint outcome, with some parts unobservable. Inferring an exact blank page or a universal filling policy from every outcome is unnecessary for learning their individual regularities.

**At generation time**, sample a design from the requested document function and supported design controls. Optionally select among available designs using a demand class if the application allows it. Freeze the resulting print. The clerk may choose approved abbreviations or line breaks, repeat a reference, use a linked continuation or explicitly reject an incompatible shipment/design combination. For a genuinely responsive digital form, the design may declare elastic rows or repeatable groups and their limits ahead of time. Record which variant was selected. Arbitrarily resizing a company's immutable form after seeing an address would teach the wrong dependence.

**At training time**, break each document into the largest verified units available. One page can supervise a route strip, a payment panel, an unknown occupied neighbor and a partially observed cargo body. It may provide no observation of the complete inventory, title, page sequence or absence of any other field. A complete *candidate* geometry can support a separate noisy training experiment with its own lineage and metrics. It must not be used as the clean evaluation target.

### Exactly what to extract, predict and execute

| Unit | Evidence and model targets | What the executor must do |
|---|---|---|
| Design and page family | Page function, sheet aspect, supported design controls, group arrangement, optional or repeated modules, and positive compatible-sheet links. Preserve unknown functions. | Select a valid design and compatible continuations. Keep one coherent identity and print convention across sheets. |
| Module inventory | Functional group, instance identity, parent, exact or lower-bound multiplicity, required versus optional where proven, repeated/spanning/compound state. A generic occupied area can have an unknown name. | Maintain references and account for every chosen occupant. Keep background, overlay, rotated sidebar and partition siblings in their proper layers. |
| Interfaces and topology | Which group precedes another, local lanes, shared edge IDs, contact versus gap, alignment, crossing/spanning, containment, external attachment and orientation. Learn one compatible set of choices conditioned on the rest of the design. | Enforce selected shared boundaries once. Require parent containment, acyclic separation and positive dimensions for exclusive siblings. Preserve permitted overlaps between distinct layers. |
| Metric shape | Fractions of parent extent, relative widths, clearances, insets, line and baseline relationships, preferred sizes and admissible ranges. Preserve observed opposing sides when their partner is missing. | Allocate dimensions jointly with known print and minimum writing demands. Enforce shared variables and feasible limits. Report the exact constraint or unsupported reference on failure. |
| Printed and writable area | Caption function and placement, occupied strip, printed side state, open writing area, observed usage, hard and soft breaks and line demand. Distinguish blank, unobserved, occupied and ambiguous. | Use approved or generated static wording, actual font metrics and final ink checks. A border can be absent on a genuine logical boundary. Keep optional decorative factors separate. |
| Table | Local purpose and physical type, ordered column functions and spans, closed count or prefix, local width proportions, anchor insets, drawn segments and links to bodies/continuations. | Generate *K* positive widths totaling one, hence *K−1* interior cuts. Fit headings and data into the same declared lanes. Retain the identity of each logical record across displayed lines. |
| Clerk and packet | Map fact ID to mentions, owner, role, allocation, row/column and page. Record repeated, split, supplemental, cross-referenced and intentionally omitted evidence separately. | Pack typed facts, measure the actual result, continue with explicit links and detect any lost or competing evidence before applying the extraction policy. |

The full contracts [before refinement](r38-flow-v7-supervision-contract-and-gap-proofs-2026-12-23.md), [its addendum](r38-flow-v7-supervision-contract-addendum-2026-12-23.md) and [the scope of V2](r38-flow-v7-refinement-v2-release-2026-12-24.md) remain audit inputs. I would keep previously retired decorative attributes outside the essential loss. Some typography, padding and stroke presence remain critical because they affect legibility and segmentation. A generated font can be independent of predicting the historical font label. Useful page controls should survive repeated-design tests and have a source at generation time.

### What the label store would contain

Use a versioned derived dataset keyed by immutable source, page occurrence, proposed local ID and reviewed instance. Give each relation stable endpoints. Keep observation source, coordinate transform, lane, group, restriction, basis, alternatives, measured value or admissible range, support for negative claims and explicit dispute reason per attribute. Keep the original reading, aligned reading, released observation and any repair separately. A value synthesized by optimization also retains the evidence and solver version that produced it. Never feed source IDs, audit status, missing-label patterns or identity-group IDs as cues to the generative predictor.

| Evidence state | Appropriate learning use |
|---|---|
| Measured exact side, ordered pair, role or count | Supervised loss for that component with the original scope. Derive a relation only from compatible observations of its endpoints. |
| Bounded side or feasible interval | Penalize violation of the bound, or use probability integrated over the interval. A midpoint is only a prediction control. |
| Confirmed positive prefix of *m* columns | Score probability of *K ≥ m*. Only closed counts train a stop. A true zero is a different observation. Account for the seven-slot censoring limit. |
| Named field with an unknown edge | Train presence, identity or interface to the extent observed. Include the occupant during arrangement. Do not penalize any legal value of an unknown edge. |
| Unnamed object with credible occupancy | Reserve its extent or lower bound in context. A name is unnecessary for geometry. Keep its ownership unresolved. |
| Competing hypotheses or two readers | Retain alternatives. Use set likelihood only when the set is credible and exhaustive. Otherwise test aggregate statistics or explicit weak supervision in a separate arm calibrated on withheld evidence. |
| Proven absence or complete inventory | Train absence or termination within that inspected scope only. An absent local grid says nothing about another panel. |
| No observation | Omit that target. Missing slots do not become training negatives, filler, white space or latent empty rows. |
| Restricted or uncertain source text | No reusable print or value target. Keep the existing restrictions independent from geometric eligibility. |

For a concrete example, a cargo heading, evidence of five ordered stacks, a bounded gap between stacks two and three, a confirmed printed header line and an unmeasured body can teach parent presence, *at least* five stacks, an interval for one boundary and the visible stroke on the header. There is no evidence here for an exact stop after five, a stroke in the body, a particular goods column or no equipment list. An independently verified body extent would add its own target without changing those conclusions.

Completing inputs for computation and trusting them as targets are separate decisions. For a stochastic model that requires dense states, sample compatible missing geometry conditionally, retain multiple possibilities where identifiable, and exclude those completions from point losses and reference evaluation. A generative corruption process must not train on arbitrary zeros for hidden coordinates or expose the answer via its mask. First verify on fully observed components with realistic held-out masks and an independent hard-case panel. Missingness is selective in this corpus, so a random-hole task alone cannot validate recovery.

## 8. Which model would I put behind this contract?

**First choice for a learnable baseline** — a shared, small conditional model for module inventory and arrangement, with a constrained geometric decoder. Compare this against the statistical solver here. Predict the uncertain *choices*, including which design modes go with an inventory, where a route strip attaches and whether the charges area is a grid. Reserve the exact enforcement of shared boundaries, positive dimensions and text clearance for the decoder.

1. **Sample a page design and modules.** Use optional real generation controls such as function, format or requested features and a sampled design variable. Predict typed groups, count ranges, occupied yet unidentified neighbors, and an interface for each group. Start with training on observed positive groups and independently verified inventories. Permit a supplied inventory during the first geometry comparison. A free generator must separately learn which alternatives can coexist and when to stop.
2. **Predict relationships in context.** Use a shared model over the set of groups with per-instance identity and a local representation of their children. Output probabilities for precedence, alignment, shared edges, insets, orientation and relative spans. A repeated office or table needs a distinct owner. Represent alternative valid separating axes as a set. A diagonal pair need not be forced into one supposedly observed direction. Fit local arrangements jointly with their external connections. Score held-out relationship probabilities and effective support per group. Avoid a dense loss dominated by obvious non-neighbors.
3. **Compile a feasible layout.** Select compatible relationships jointly. Prefer a shared edge variable to two matching coordinates, and a common parent coordinate frame for local children. A recursive partition is useful on verified slicing components. Keep general adjacent groups, overlays and spanning structures available where a global cut fails. Solve hard constraints first and minimize learned soft costs for positions, proportions and distances. Record failed branches. If the highest-scoring choice is impossible, evaluate other explicitly proposed topologies under the same constraints and report the change in sampling distribution. The test solver's greedy ordering cannot establish global infeasibility.
4. **Only then test Flow as a shape model.** Conditional on a sampled topology and compatible capacity, predict joint residuals for free boundary positions, insets, gaps or positive sibling width fractions. Sample one value for one physical decision. Compare with empirical conditional quantiles and a small mixture on the *same* topologies. Require the learned version to improve held-out diversity, dimension calibration or fit without undermining other measures. The current checks cannot establish whether Flow Matching, a discrete model or the mixture will win.
5. **Keep the clerk test independent.** For a fixed blank, independently sample shipments of different length and disclosure. Preserve semantic IDs, captions and bindings. Measure titling, overlap, glyph widths, remaining line room, explicit overflow, repeated references and row continuity. Export a complete trace of which synthetic facts were printed, omitted under policy, repeated, split and recovered, then derive the extractable answer from the final observed evidence. No unmarked truncation.

These choices have external precedents and specific limits. [Para et al., ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Para_Generative_Layout_Modeling_Using_Constraint_Graphs_ICCV_2021_paper.pdf#page=5) generate element and relational constraints and then optimize continuous placement. This supports separating learned choices from geometric enforcement. Their task does not establish multipart freight semantics, clerk capacity or the data requirements here. [Sarkar et al., ECCV 2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123730647.pdf) study basic and composite entities in dense forms, useful precedent for recovering parent structure from line and widget observations. [LayoutDM](https://arxiv.org/abs/2303.08137) provides a discrete conditional generation comparator, with designed corruption of layout attributes. Its masking approach does not by itself address systematically missing real labels. The representation and solver above are motivated most directly by the R38 tests.

### Competing explanations and what would change the decision

| Alternative | Value | Evidence needed before choosing it |
|---|---|---|
| A V6-style recursive partition for every layout | Hard shared cuts and compact geometry. | Show whole-inventory reconstruction and writing fit, including the 165/708 geometric candidates outside the strict slicing result. Score joins, open space and overlays. The [older-model comparison](r38-flow-v7-post-training-second-audit-2026-12-24.md#8-why-v61-looked-better-and-what-to-borrow) explains why a good tree-conditioned result is only part of the task. |
| A single neural generator for all structural decisions | Can capture interactions between design, inventory and geometry. | Win with the same held-out forms, inventory controls, capacity checks and number of attempts. Independent masks or explicit marginalization must prevent invented labels, answer leakage or training-time hints that disappear at sampling. |
| A bank of complete real layouts or nearest-neighbor retrieval | Strong reconstruction control on recurring designs. | Demonstrate performance outside matched families, compliance with reuse restrictions and meaningful structural novelty. Retrieval is especially useful for review and as a diagnostic ceiling. The goal remains donor-free sampling. |
| More whole-page reading or weaker automatic acceptance | Can improve coverage of names and suggest missing units. | Show incremental usable interfaces, position bounds, diverse complete designs or attached rows per reviewed group. The raw type-restoration ceiling and controlled disagreements make wholesale promotion a poor starting choice. |

## 9. Order of work and evidence required to advance

1. **Make the physical contract executable on observed examples.** Freeze a test set of actual allowed allocations, ordered table groups, dense port strips, occupied party blocks and edge cases, stratified by isolation group. Compare the present writer, a font-measured first line, and alternate wrapping policies under identical print. Run the short sentinel test, realistic values, long indivisible codes, digits touching neighboring cells and scan variants. Require traceable refusal of impossible values, intact owner and caption, and zero silent clipping of accepted values. A perfect result on isolated boxes still needs a replay with neighbors.
2. **Build the derived data view and a compact independent reference.** Retain all permitted proposed occupants without granting their uncertain attributes. Rank the 616 untouched and 92 small-edit candidates by separate design support, severity and missing relationships. Select representatives by design and rarity inside train, preserve a disjoint challenge set, and sample hard rejections as well as clean cases. Review blank structure, external module connections, ownership, legitimate voids, terminations and competing splits before showing prior predictions. Escalate only disagreements. Check by source render, measured rules, native ownership, independent review and reconstruction. Assess recovery on originally withheld fields as well as artificially hidden positives. Do not equate any fixed number of covers with success.
3. **Establish a structural comparison with known tasks.** Re-run the issued-only statistical baseline, the isolated weak-evidence arm, a hierarchical model, a slicing baseline and an optional conditional Flow arm. Freeze roles, then add oracle coarse structure, then predict that structure. Reverse the control by holding topology and varying dimensions. Report failed and rejected attempts, full geometry, pair contact by the three categories in §6, alignment and gaps, credible area, compactness, group calibration, novelty and repetition. Compare on shared support and on all requests. Require improvements outside the core and outside the giant group without losing core connectivity or writing space.
4. **Release the inventory constraint.** Generate designs without any page donor or held labels. Measure missing and spurious compartments, stop decisions on verified inventories, distinct layouts under identical requests, cross-family copying, valid header/body bindings, coherent print and relative frequencies by support. Test a mode's acceptance rate before and after the solver. A generator that succeeds only by repeatedly resampling away difficult forms changes the target distribution.
5. **Test actual use, then transfer.** Cross many independent short and long synthetic shipments with fixed blanks and the same shipments with multiple designs. Include true empty options, competing offices, repeated references, mixed column layouts, many equipment rows, interrupted records, page transitions and legal sheets. Measure legible and attributable values and exact approved omissions, then native Paddle segmentation, spatial input features, contextual coverage and held-family two-sample tests against real-to-real variation. Keep a complete accounting of failed requests. Only after comparing all those outcomes commission a matched extractor probe with fixed schema, initialization, input budget, real evaluation sets and checkpoint policy. Report per-field and whole-document results, including the shared R34v2 schema subset, the expanded targets, and UAE versus available Egypt evidence separately.

**What would falsify this direction?** If the writer fails on real approved allocations even after calibrated typesetting, revisit the allocation definition, OCR-to-print mapping and application requirements first. If true grouping and the measured writer work but inferred grouping fails, target inventory and external interface supervision. If the correct topology still gives poor variation or capacity, concentrate on conditional dimensions and the solver. If complete, varied and attributable pages still transfer poorly, test content/disclosure, capture, target policy and extractor training independently. The current experiments cannot predict an F1 gain or guarantee a result above R34v2.

## 10. Evidence index

The [original audit](r38-flow-v7-post-training-second-audit-2026-12-24.md) contains earlier model, loss, release, gallery and historical cross-checks. The research and implementation context includes the [renderer and clerk proposal](r38-extraction-renderer-clerk-and-flow-v7-spec-2026-12-23.md), [record of the actual V2 reprocessing](r38-flow-v7-v2-targeted-reprocessing-2026-12-24.md), [reader pilot](r38-flow-v7-reprocessing-pilots-2026-12-24.md), [Run 6 configuration](../configs/training/flow_v7/exp6_geo_selfcond_relsize_v2_kinds.yaml), [loader](../src/document_ocr/synthesis/flow_v7/dataset.py#L402), [evaluation](../src/document_ocr/synthesis/flow_v7/evaluate.py#L609) and [renderer](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L642). The earlier design documents describe intentions. The probes check the actual paths and rows.

| Detailed appendix | Question |
|---|---|
| [Type and membership evidence](r38-flow-v7-probes-20261224/semantics.md) | What would blind or corroborated restoration gain, and what errors would it import? |
| [Geometric recovery](r38-flow-v7-probes-20261224/geometry.md) | What can be made consistent with physical evidence and retained occupants? |
| [Recurrent designs](r38-flow-v7-probes-20261224/families.md) | Can other training bills predict a hidden location, and how far does this generalize? |
| [Cargo components](r38-flow-v7-probes-20261224/cargo.md) | Which parent extents and seams can actually be recovered? |
| [Table observations](r38-flow-v7-probes-20261224/tables.md) | What survives as count, lower bound, cut interval, stroke or row? |
| [Page sequences and use](r38-flow-v7-probes-20261224/sequence.md) | Where do multi-page effects and record links disappear? |
| [Benchmark reproduction](r38-flow-v7-probes-20261224/seedcheck.md) | What exactly changed when supplying the missing kinds? |

The new private WSL evidence folder is `/home/davidn/.local/share/documentparsing/checkpoints/r38-flow-v7-probes-20261224`. It includes a replay guide, scripts, checksums and local numerical results. The earlier audit folder remains separate. Inside the new folder, `graph/` contains the following.

| Files | Purpose |
|---|---|
| `input.py`, `fit.py`, `robust.py` | Pinned joins, group-balanced solver, 52-cover comparison, bootstrap and grouped refit |
| `core.py`, `by_pair.py`, `curve.py` | Same-request role subsets, contact decomposition, group subsampling and largest-group ablation |
| `style.py`, `variation.py`, `mix.py` | Conditional variation, support, visualization and a mixed draw |
| `realcap.py`, `slottest.py`, `slotlarge.py`, `slotscore.py`, `slotlargescore.py` | Real occupancy and matched first-line interventions |
| `render.py`, `capacity.py`, `stress.py` | Frozen suite, track interventions, fill checks, three-shipment cross and held party length stress |
| `raster.py`, `newpanel.py`, `ocr.py`, `score*.py` | Digital and degraded pages, local PP-OCRv6 and regional matching |
| `sidebar.py`, `translate.py` | Paired removal and translation of rotated notices, including byte comparison with fresh digital and photocopied baselines |
| `qa.py`, `check.sh` | Raster and score consistency, paired requests, contact denominators and deterministic numerical replay |

The 150 original digital pages, 30 mixed draws, 180 fresh digital/photocopy examples and 276 isolated before/after sheets make **636 raster evaluations**. The notice interventions add 16 more, for **652** including identical repeated inputs. These are paired controls on a much smaller number of forms. The original 150 renders took 23.58 s and their OCR process took 103.41 s including startup, peak host RSS 3,190,288 KiB. The new 180 took 66.70 s to produce and 116.41 s to read. The separate grouped estimator comparisons ran locally on CPU. An independent rerun of the geometry evaluation, contact decomposition, group subsampling and main OCR scoring produced ten byte-identical result files. The 52-case solver comparison took 8.07 s on replay with peak host RSS 226,300 KiB. These timings describe the probes only. No production code, labels, inference endpoints or model artifacts were changed.

