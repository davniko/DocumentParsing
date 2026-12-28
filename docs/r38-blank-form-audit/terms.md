# Secondary sheets and the meaning of a printed edition

28 December 2026 · [Article inventory](terms.json) · [Constrained packing](fit.json) · [Dispositions and page counts](current.json) · [Blank gallery](../../artifacts/flow_v8/r38_blank_form_audit_20261228/index.html#071-terms1)

## What is actually supplied

The 100 reproduced v5 blanks include 100 covers, 72 continuation riders, 11 hybrid riders and 24 legal sheets. All 207 pages pass the original horizontal-ink and text-overlap geometry validation. All 207 have text. Within each type each page has a different concatenation of alphanumeric text. This last result is weak evidence of variety. Changing an issuer name or permuting paragraphs could produce it.

These are blank surfaces of the published **v5 control**. They are downstream of sheet selection and extra-page creation. There are 29 bills with additional overflow sheets. The other writers reuse the polished front and plan their own later pages. The [wiring evidence](wiring.md) explains why neither their sheet count nor v5's count measures the quality of a blank rider. [Case 039](../../artifacts/flow_v8/r38_blank_form_audit_20261228/index.html#039-1) is one hybrid example. A good test asks for a particular secondary design and compares that design with the same type of real sheet, regardless of how often the writer uses it.

## What fails even with no entries visible

The [article builder](../../src/document_ocr/synthesis/flow_v8/clerk.py#L686) shuffles and deduplicates by subject, picks a size and starts numbering at one. This works within the article selection for a page. The [page generator](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4704) does this again for each back in the [packet loop](../../src/document_ocr/synthesis/flow_v8/clerk.py#L6717). Its random stream includes the number of already rendered riders. There is no shared edition-level article sequence.

For every terms page I reproduced the random stream and the original numbered plan, including the dense/ordinary choice. The index is one plus the number of riders plus the zero-based legal ordinal. The salt is 3001 times the one-based legal ordinal. I grouped the blank lines by the original named legal cells and checked for complete planned articles including their number, ignoring punctuation and whitespace. I kept unmatched residue, duplicate articles and numbering gaps separate. This cannot certify legal meaning. The exercise concerns internal consistency of fictional preprint.

| Term-sheet result | Original 150 requests × 3 | Latest v5 control |
|---|---:|---:|
| Sheets | 183 | 24 |
| Every planned article found at least once | 174 | 21 |
| Matched complete articles / planned | 2,047 / 2,139 | 263 / 288 |
| No complete planned article | 3 | 0 |
| Extra text traced to the alternate paragraph list | 3 | 2 |
| Repetition of a planned article on one page | 3 | 0 |
| Noncontiguous set of recovered numbers | 3 | 0 |
| Packets with two terms sheets | 24 | 4 |
| Both sheets use a common number for different complete bodies | 24 | 4 |
| Different bodies / comparable article-number pairs | 245 / 256 | 40 / 40 |

The prior 24 pairs repeat the same eight input cases across three correlated systems. A full planned match does not exclude duplicates. The pair comparison strips numbers from the matched complete bodies and compares only common numbers. A skipped block cannot inflate the numerator. The clash shows different text assigned to the same apparent index, without establishing that those clauses conflict legally. Distinct supplements with a new numbering scope could be legitimate. The current generator has no such scope in its plan.

## Three failures with different remedies

**Missing column number.** [Current 071, first terms](../../artifacts/flow_v8/r38_blank_form_audit_20261228/index.html#071-terms1) and [second terms](../../artifacts/flow_v8/r38_blank_form_audit_20261228/index.html#071-terms2) each have `legal_col_1` and `legal_col_3`. The [allocator](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4919) divides 14 articles by two available columns, then indexes by the digit on the label. The first cell gets articles 1–7. The next starts at offset 14. The empty slice invokes an unrelated paragraph inventory, visibly beginning at article 21. Release 143 has just `legal_col_2`. None of its planned 14 articles is present, and its visible numbering begins at 11. The source layout provides space. The indexing assumption loses the articles.

**Several emitters spend the same content.** Release 023's second terms sheet has columns 1 and 2, plus a separate wide prose block. All ten original articles appear. Some print again because the [wide block](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4946) independently subdivides the same inventory. Account for each article once across actual ordered destinations. Explicit reprints are a different policy.

**Too little useful space.** [Current 052](../../artifacts/flow_v8/r38_blank_form_audit_20261228/index.html#052-1) leaves most of the sheet blank. The designated prose area spans approximately 55% of page width and 11% of height. Only two of 13 articles fit. Reading a clean geometry verdict here as a good terms page would be an error.

## Same-space control

I took the seven anomalous sheets in the original Release and latest v5 control, using either missing planned material or residual material as the trigger. I kept existing printed column extents, their parent Y extents, the sampled nominal size and its existing lower bound, face, clearance, unrelated print, rules, page size and article order. For wide prose I used the actual subcolumn extents. I tested contiguous, nonempty allocations, preferring splits near area-weighted character demand. I tried the entire inventory before shorter prefixes. The [same typesetter](../../src/document_ocr/synthesis/flow_v8/renderer.py#L2058) must return the intended string in full, ignoring only whitespace. I validated overlaps and horizontal ink bounds and rendered each accepted experiment to PDF. No original packet was changed.

| Sheet | Found before | Planned | Longest exact prefix in this test | Observation |
|---|---:|---:|---:|---|
| Release 008 | 1 | 13 | 1 | Insufficient capacity |
| Release 023 second | 10 with repetitions | 10 | 10 | All once in four printed areas |
| Release 143 | 0 | 14 | 14 | Single correctly addressed cell suffices |
| Release 146 | 4 with gaps | 12 | 3 | Small subcolumns. A contiguous prefix is stricter |
| Current 052 | 2 | 13 | 2 | Insufficient capacity |
| Current 071 first | 7 plus unrelated text | 14 | 14 | Split after article 7 |
| Current 071 second | 7 plus unrelated text | 14 | 14 | Split after article 8 |

This is a feasibility demonstration under the existing typesetter and observed nonempty subcolumns. It cannot prove a global maximum over reflow, language or typography. The two comparisons on 071 intentionally leave the inter-page conflict visible as a separate problem. A smaller selected inventory may be valid. The selection must be agreed before printing or formally renegotiated when space runs out. The emitter should not silently change the inventory.

## What to lock

1. Give each edition a terms document with article IDs and a numbering scope. For repeated backs, repeat the same edition. For continuation use the next part of the same sequence. Identify annexes explicitly.
2. Collect actual usable surfaces in reading order. Preserve the difference between column rank and a label inherited from a source. Allocate complete clauses once over those surfaces and verify the actual emitted strings. No unrequested paragraphs from a positional fallback.
3. Return a capacity result to selection when the promised sequence cannot fit. A deliberately short terms edition is a separate choice. Keep the failed proposal and its reason in evaluation. Do not solve this by squeezing type or relabeling failed backs.
4. Distinguish the prior 5.8 pt stationery convention on the cover from the deliberately smaller [reverse-page design](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4711). All 77 current covers with an identified legal block respected that floor. Twenty of 24 terms pages have at least one line below it. A blanket rule would conflate these two products. Compare real type height, column structure, ink area and OCR at matched capture before setting a separate back requirement.
5. For riders publish the header, blank table, virtual versus printed dividers, fixed legending and its relationship to the front. Check title, issuer, units, columns and continuation identity per edition. Page ordinal, bill identifier and rows are runtime overlays. Validate genuine repeated blank use and reuse of a correctly preprinted rider on several issue pages. Real rider distribution and blind acceptance remain unmeasured here.

Private reproduction files are `tmore.py`, `legal.py`, `pack.py` and `gcheck.py` under the same local diagnostic root as [the intervention study](separation.md). The article replay also tests the unit and payment controls, and took 5.07 seconds wall time at 728,768 KiB reported peak RSS. The gallery names the experiment for each altered blank.
