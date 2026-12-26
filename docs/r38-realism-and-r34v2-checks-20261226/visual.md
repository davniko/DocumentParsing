# Visual review of real, earlier and current bills

[Decision and proposed comparison](../r38-realism-and-r34v2-baseline-2026-12-26.md) · [Open the private gallery](../../artifacts/r38-private-visual-review-20261226/index.html) · [Riders and legal backs](riders.md) · [Input measurements](inputs.md)

## What I would open first

On the project machine open `D:\Projects\DocumentParsing\artifacts\r38-private-visual-review-20261226\index.html` in a browser. The page reads files from the local checkout. Keep the entire folder and the source paths private. The images **and** embedded OCR contain original shipment details. A Markdown preview may block local HTML. Use the file directly in that case.

1. [Case 00, four images](../../artifacts/r38-private-visual-review-20261226/index.html#case=0&view=RPCD&mode=image). Read down the marks, across the goods band and into the attachment. Then use the rider selector. The three synthetic bills have four units. Count how many are entered on the cover. The answer changes from zero to two to one.
2. [Case 00, OCR overlay](../../artifacts/r38-private-visual-review-20261226/index.html#case=0&view=RPCD&mode=overlay). C gives five of seven marks a whole OCR region each. D gives none that treatment. Both have the same final answer. Follow the reading order to see why the extra headings alone cannot make the job easier.
3. [Case 07, sparse form](../../artifacts/r38-private-visual-review-20261226/index.html#case=7&view=RPCD&mode=image) and [case 15, divided equipment](../../artifacts/r38-private-visual-review-20261226/index.html#case=15&view=RPCD&mode=image). One illustrates a weak use of the available space. The other shows a useful new extraction problem.
4. [Case 00, donor lineage](../../artifacts/r38-private-visual-review-20261226/index.html#case=0&view=RATH&mode=text). Follow the source through anonymization, template filling and recombination. [Compare the historical and new OCR](../../artifacts/r38-private-visual-review-20261226/index.html#case=0&view=ATCD&mode=text). This is the closest visual comparison to the KIE input. Select a box to see its recognized string. The positions are region boxes, before the tokenizer interpolates within them.

For direct comparison without the viewer, the synthetic face of case 00 is available in [Phase 4](../../artifacts/flow_v8/stage3_phase4_r35_1488/gallery/fv8_950001_00000_p0_digital.png), [Phase 5 C](../../artifacts/flow_v8/stage3_phase5_r35_1488/gallery/fv8_950001_00000_p0_digital.png) and [V8.1 D](../../artifacts/flow_v8/stage3_v8_1_r35_1488/gallery/fv8_950001_00000_p0_digital.png).

### What these views mean

| Column | Source and interpretation |
|---|---|
| R | A real training PDF raster with its original nonempty Paddle regions. An independent example with a similar page and equipment profile. |
| P | An accepted Phase 4 V8.0 synthetic page. This is the earlier matched comparison. |
| C | An accepted Phase 5 V8.0 synthetic page with updated linguistic and Clerk processing. |
| D | An accepted Phase 5 V8.1 synthetic page. Same starting shipment as C, with different generated layout and potentially different final observation. |
| A | Archived R34 real training observation for R's source, including historical anonymization. |
| T | Archived native OCR template descendant of A's source. |
| H | Archived R34 Flow recombination. R's parent contributes to cases 00, 03, 07, 08, 13 and 15. The other five are independent historical examples. A shared parent never means all the facts match. |

The historical columns display approximate typography fitted to **actual stored regions**. Native reflow and block composition did not produce the equivalent new scanned pages. The R image is the original before historical transformations. It must never be treated as the pixel-level truth for the anonymized answer. On every page the gallery shows the retained region count under today's 6,140-token page rule. A dotted red outline identifies the excluded suffix. This is a current-budget diagnostic on the historical columns. Page functions follow selection records or the synthetic manifest. Even a real sheet tagged as terms can contain a repeated face with clauses.

## Selection and limits

I joined saved cover filenames to accepted training rows and manifests. The intersection has 11 indices across P, C and D. All 11 seeds match across the three runs. There were 21, 14 and 14 accepted saved covers respectively in the three main galleries. This is a review of **every comparable saved case**. None of these 11 is a single-page synthetic bill. Early saved successes, related designs and the shortage of actual one-page views limit any population conclusion. For a future gallery freeze a stratified random draw before acceptance, keep the rejects and make a separate sample of one-page and high-volume cases. The earlier impressive 11-unit Phase 2b illustration is discussed in the rider appendix. Its identity as the particular page previously seen is uncertain.

For R, 139 of the 200 dry-draw sources had template descendants and directly usable, unrotated original primary page sequences under the gallery join. I selected without replacement by C's equipment bin (0, 1, 2+), absolute page difference, absolute count difference, preference for a new family, legal-count difference and stable ID. This yielded nine distinct family keys. R and C match both counts in nine of eleven cases. Case 08 has 3 versus 4 pages and case 14 has 8 versus 6 units. For T and H use closest equipment count, then page count, then file order within the qualifying branch. This is a visual aid. It is not a blinded human discrimination test.

I checked the selected originals' raster and native JSON digests, source identity, dimensions and OCR coordinate-image binding. The gallery holds 77 document views, 188 page views, 110 linked rasters and 78 OCR-only pages. I inspected the 44 side-by-side covers, the rider, back and historical views of case 00, and compared the additional examples and measurements in the rider audit. Browser checks loaded all image links, exercised the four-way views and overlays, selected boxes, checked zoom and narrow-screen width and found zero script errors or external requests. See [replay](replay.md).

## Case notes

These are observations on the displayed pages. A difference from a given independent real comparator is not automatically a defect.

| Case | What stood out and where to look |
|---|---|
| 00 | P and C have a similar frame. P delegates equipment and devotes much space to capitals. C separates marks down the left and divides the allocation. D repeats the brand four times and prints a nearly full-width body beneath six headings. The real bill combines four cover rows with additional declarations, signatures and bottom clauses. Its next sheet repeats substantial form structure. D's dense third page retains 318 of 372 regions under the current page cap. |
| 01 | C's caption hierarchy and multiple short text runs near codes are more convincing. D concentrates the content at the top left of the cargo area. The real scan makes more use of the lower right. Clean text edges remain noticeable in the synthetics. |
| 02 | Real uses a short narrative with a schedule pointer and room for empty charges. P and C have light, abruptly ending rules and small repeated branding. D moves the unit onto the face with a large void beneath. This is a reason to compare the relationship to the attachment before judging blank space. |
| 03 | C and D use a compact inline equipment block under quantity or charge headings with little on the right. Real also uses compact inline records, five rows plus units and visual clutter. Strict alignment to every printed rule would remove a genuine convention. |
| 05 | C has an attachment pointer, a summary and wide signature area. D repeats information for the one unit, leaving much of the remaining band empty. Real uses a prominent central pointer with dense lower text. Check the necessity of the continuation and the coherence of the repeated declarations. |
| 07 | D is a plausible open form at first glance. At normal reading size tiny separated captions, empty bands and very little cargo make the hierarchy weaker. The ruled real example is much denser. Evaluate open forms against other open forms before changing geometry. |
| 08 | C has a reserved empty brand area, tiny freight content and an isolated entry. D fills the routing, freight and lower notices more fully. The small wordmark remains detached from the unused band. D is stronger in some local decisions here. |
| 11 | All three pass a quick scan impression. D leaves a conspicuous interval before freight, with cargo gathered high. Real uses a longer centered descriptive list. C has convincing caption casing. The terms pages also expose repeated article subjects. |
| 13 | C and D are convincing no-equipment photocopies. The real example is rich in small clauses and graphic marks. D compresses the fields and puts the agent near the brand in a routing band. C reads more coherently to me. |
| 14 | C has a credible open table with varied casing. D uses a uniform left block beneath headings and reduces four sheets to three. Review whether the split follows the content or simply reflects page selection. |
| 15 | P repeats the title and misses the new divided-allocation pattern. C and D put two units on the cover and two later. D wraps beneath a narrow column in a sparse frame with isolated lower boxes. Real repeats compact allocations with more complex signature and terms content. |

## Did the visual diagnosis hold across the corpus?

I measured first-page region content in the actual KIE files for P, C, D, 600 historical real, 11,052 template and 6,493 historical Flow bills, plus Val and Ext. I used the same 148-reference page × equipment counts as the [encoder study](inputs.md), with 300 samples without replacement per population, seed 20261230. Entries are medians of draw medians, rounded. Positions use region centers. Character counts use the strings exactly as stored, including spaces, except for the bottom quarter, where the column counts alphabetic characters. The upper right uses x > 0.50 and y < 0.50 in top-origin coordinates. The next band is 0.50 ≤ y < 0.75. The last column requires at least four bottom-quarter regions with 35 or more alphabetic characters. These are diagnostic slices, independent of any assumed role.

| Source | Regions | All characters | Upper right characters | 50–75% band characters | Bottom-quarter letters | ≥4 long bottom regions |
|---|---:|---:|---:|---:|---:|---:|
| Real reference | 110 | 3,193 | 547 | 627 | 807 | 71.6% |
| Historical real | 113 | 3,772 | 596 | 750 | 939 | 78.4% |
| Historical template | 119 | 3,984 | 667 | 877 | 963 | 79.1% |
| Historical Flow | 111 | 3,609 | 622 | 831 | 904 | 79.7% |
| P | 99 | 2,994 | 352 | 421 | 918 | 70.9% |
| C | 98 | 2,704 | 338 | 427 | 799 | 72.3% |
| D | 98 | 2,661 | 350 | 407 | 769 | 67.6% |

**The footer impression does not generalize as a simple shortage of footer text.** C is already close on both footer measures. The upper right and middle-lower body are more persuasive differences. For the 50–75% band the draw-median upper quartile in D is 634 characters, near the real median of 627. Real's upper quartile is 1,026. Median region height is close at 0.90% of page height for real, 0.94% in C and 0.93% in D. Neither shrinking all text nor adding standard legal paragraphs follows from this evidence. Historical templates can overshoot real density too.

### What this localizes

* **Shipment planning and the Clerk.** The same form can carry a pointer, a compact schedule or a continued block. The distribution of which fields and declarations go together, where they start, and which page owns them is consequential. Test those choices with fixed facts. Preserve sparse genuine cases.
* **Placement and the renderer.** Compare planned columns to actual ink per column, used row heights, interruption by declarations, neighboring labels and verified use of blank bands. Look for overflow and incomplete strings after composition. Treat generic attachment headers and repeated brand slots as joint planning and placement issues.
* **Observation and labels.** Compare native segmentation, order and clipping after rendering. Protect ownership, negative evidence and visible relationships. A denser page can increase the difficulty or destroy a required fact. Use the post-OCR contract to distinguish these outcomes.
* **Model and measurement.** A better visual result can still be lost to generation errors. For every comparison report malformed outputs and fully paired all-document scores. A pleasing sample or high nearest-neighbor coverage alone cannot validate a training recipe.
