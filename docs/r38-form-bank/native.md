# Can the original PDFs supply clean form masters?

28 December 2026 · [Aggregate measurements](native.json) · [Print and OCR evidence](../r38-form-decision/print.md)

**Yes for reconstructing parts of an existing form family. No automatic clearance for any original PDF.** I tested whether real static print can be isolated by manipulating the original paint objects in memory. Keeping a form's original placement is promising, particularly when we can compare multiple shipments. Original streams can retain identifying data even if every visible entry disappears.

## What the sources contain

I joined all Stage C fronts (1,564 training and 94 validation) to the [indexed PDF primitives](../../scripts/r38_supervision/vectors.py#L198), validating address, compressed and logical hashes and the selected raster identity. I used the [PDFium object hierarchy and transforms](../../scripts/r38_supervision/vectors_native.py#L233), with the same line assignments as the print audit. Across 1,635 PDFs and 23 images, 898 covers have active alphanumeric PDF text candidates after excluding invisible and clipping-only text modes. Actual painting still depends on clipping, opacity and occlusion. 667 have an image spanning at least 80% of page area by bounding rectangle and no such text. Such an image can contain the entire completed form.

For each OCR region with confidence ≥.95 and at least three ASCII alphanumerics, order PDF text objects whose centers land inside by left edge. Require identical lowercased alphanumerics and reject object reuse across matches. This conservative join confirms **42,027 of 92,438 eligible static regions and 39,511 of 89,164 entered ones** against the reader assignments. Split runs, vertical text, accents and OCR differences can defeat it. It cannot certify semantics.

* 824 pages have at least five exact matches of each type. On 781 of these, first object indices interleave by type. 805 share a font index. Only 54 admit a perfect split of matched examples by either a single paint-order threshold or disjoint font indices, even knowing the labels.
* 286 fronts contain a PDF Form object. On 134, a single outer Form contains both classes of evidence. On just four do at least five matched static lines all fall inside Forms and at least five matched entered lines all outside, with no reverse matches under the same grouping. This is a narrow test of a particular shortcut.
* There are 84 large-image plus native-text fronts. Exactly 15 large-image stream fingerprints (raw bytes plus pixel dimensions) recur across shipment groups, covering 49 pages. None recur across isolation groups. Reuse establishes common artwork bytes, without proving they are safe or complete.

## Actual PDF knockout tests

I verified source bytes, opened only the selected authorized PDF pages, rendered the original, deactivated selected text via PDFium in memory and rendered again at the original orientation and approximately the native raster size. The test counts the fraction of originally dark pixels still dark inside each scored OCR rectangle. Use at least 15 original pixels below gray 145, with ≤20% retained classed as removed and ≥80% retained as surviving. Rules and nearby text can register residual ink. Small private remnants can escape this test. No PDF was saved.

On all 84 large-image plus native-text pages, turning off all PDF text left ≥90% of static regions and removed ≥90% of entered regions on 46. Screening first for at least five exact entered matches and at most two static matches selects 54 likely overlays. Of those, 45 pass both 90% tests. **Thirty of the 54 still have at least one surviving entered region.** Twenty pass the more demanding screen of all scored entries removed and ≥90% static retained, spanning 12 isolation groups. Changing the gray threshold to 110 or 185 gives 22 or 19. These are review candidates.

A second paired test used all 41 validation fronts with at least five exact matches of both types, spanning 39 shipment groups and 14 isolation groups. Selection and scoring both depend on existing reader labels. This tests the physical operation when those labels are supplied. It cannot estimate a classifier's accuracy.

| Which text is deactivated | Static surviving / 2,411 | Entered removed / 2,422 | Pages with ≥90% static retained and all scored entries removed |
|---|---:|---:|---:|
| Exact entered matches alone | 2,411 | 2,111 | 6/41 |
| Every active painting text candidate centered exclusively in entered boxes, regardless of recognition | 2,410 | 2,227 | 22/41 |

The second result becomes 23/41 at gray 110 and 22/41 at 185. Only five isolation groups supply those 22 at 145. **All 22 mixed regions survived**. Of 189 entered regions retaining at least 80% of their ink, 125 belong to cargo and 18 to container schedules. These are priority areas for local reconstruction and review. Validation pages remain diagnostic only.

As a check on transfer to the actual bank, I applied the center rule unchanged to 120 of the 783 eligible training fronts (uniform without replacement on sorted keys, NumPy seed 20261228). The sample spans 28 isolation groups. **6,574/6,578 static lines survived and 5,594/6,238 entered lines were removed.** Both 90% screens passed on 85/120. All scored entries were removed on just 37/120 across nine groups. This count ranges from 35 to 46 at the alternate gray thresholds. All 140 mixed regions survived. Even this strong line-level result leaves substantial cleanup at the page level.

## Is repeated wording enough?

I queried the train index with each exactly matched line. Require identical normalized characters and a center within half a percent of page width and height in at least two other groups. Compare plain recurrence with requiring every matching reference assignment to be static. No validation evidence enters the index.

| Query and reference exclusion | Static recovered | Entered incorrectly included |
|---|---:|---:|
| Train, other shipment groups, recurrence alone | 34,990/39,910 | 12,654 |
| Train, other shipment groups, unanimous static | 32,241/39,910 | 88 |
| Train, other isolation groups, unanimous static | 176/39,910 | 0 |
| Validation, two training shipment groups, unanimous static | 100/2,117 | 0 |
| Validation, two training isolation groups, unanimous static | 52/2,117 | 0 |

With shipment exclusion, 363 training fronts recover ≥90% of all eligible static OCR lines without a contrary assignment among predicted lines. The 88 contrary entered lines occur on 18 other fronts, and six further mixed or unresolved lines were selected. Stronger support from five shipment groups still includes 36 entered lines. Family repetition is highly informative within the existing bank. Crossing into new families sharply reduces recall. These results are against machine assignments, with possible shared errors.

## Practical route

1. Keep splits frozen. On the training side, register sibling shipments within each form family. Use agreement to propose printable roles, line geometry and styles. Require separate clearance of every reusable literal and replace identities. Keep differing roles and editions separate.
2. On native PDFs, use selective suppression for visual comparison. Test large backgrounds with and without native text. Preserve independent rules, colors and cell measurements. Route mixed objects, unmatched paths, image-only pages and residual entries to local reconstruction or review.
3. Build a fresh document from authorized primitives. Leave original streams, fonts, attachments, annotations, layers and embedded images behind. Verify the fresh rendering against the source in static regions and independently inspect all entry regions for residual values. Recheck OCR, fit and field ownership after filling with unrelated synthetic facts.

Private scratch under the local checkpoint directory `r38-bank/native` contains `read.py`, `diagnose.py`, `overlay.py`, `selective.py`, `center.py`, `sample.py`, the respective report scripts, `recurrence.py` and `sibling.py`. No source documents, literal strings, source addresses or per-record identifiers are in the published measurements. No data permissions or production code changed.
