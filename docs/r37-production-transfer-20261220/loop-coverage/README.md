# R37 equipment occurrence diagnostic

The training-only evidence supports a contrast between repeated disclosures of one physical record and genuinely distinct physical records. The synthetic sources contain many multi-container bills and many continuation pages. They rarely combine a full repeated list with different disclosures for each mention of the same owner.

## Reproduce

Run from the checkout root in the existing local synthesis environment. No model or OCR engine runs. The first command writes only training and synthetic coverage. The second additionally reads the 149 exposed real references and their frozen baseline decodes. Neither command decodes any other historical record beyond its selection key.

```bash
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=.:src:scripts
P="$HOME/.local/share/venvs/documentparsing-synth/bin/python"
d=artifacts/r37-production-20261220/loop-coverage
"$P" "$d/audit.py" --train-only
"$P" "$d/audit.py"
"$P" -m pytest -p no:cacheprovider -q "$d/test_audit.py"
```

The two reports contain only numeric cohort summaries, method notes and input pins. Zero counts are omitted. The historical selector reuses the hash-checked lineage in `scripts/fit_r37_loads.py`. Only linked, unblocked generator training sources with historical records are admitted. The new production panels use all 336 supplied records per arm, with equal ordered seed, document and equipment rosters. They are paired diagnostics, so their counts cannot be added as independent support. They do not represent any particular filtered continuation training subset.

## Training evidence

Counts below come from `training.json`. A parent is a physical equipment identifier in the authored target. A repeat is a second exact normalized occurrence of that parent in OCR. An entire-list repeat requires at least two occurrences for every parent. The two disclosures may carry different facts. Repeats can be on the same page, on different pages, or both.

| Measure | Historical R34 train | v3+ train | Control | Candidate | Next |
|---|---:|---:|---:|---:|---:|
| Documents | 140 | 624 | 336 | 336 | 336 |
| Positive for equipment | 121 | 548 | 293 | 293 | 293 |
| Two or more parents | 27 | 276 | 149 | 149 | 149 |
| Any parent repeated | 12 | 41 | 15 | 15 | 15 |
| Entire list repeated, singleton | 7 | 24 | 8 | 8 | 8 |
| Entire list repeated, multiple parents | 5 | 3 | 3 | 3 | 3 |
| Partial list repeated | 0 | 14 | 4 | 4 | 4 |
| Parent occurrences per reference parent | 1.238 | 1.030 | 1.019 | 1.019 | 1.019 |
| Different orders in two complete passes | 1 | 0 | 0 | 0 | 0 |
| Equipment IDs on first and later pages | 8 | 120 | 63 | 63 | 63 |
| Above with every ID repeated somewhere | 6 | 18 | 5 | 5 | 5 |
| Above with no repeated ID | 2 | 88 | 54 | 54 | 54 |
| Shared ID pages with high text overlap | 3 | 0 | 0 | 0 | 0 |
| Repeated ID with separate tare and seal | 3 | 0 | 0 | 0 | 0 |
| Repeated ID with separate mass and seal | 4 | 0 | 0 | 0 | 0 |
| Repeated ID with separate package quantity and seal | 2 | 0 | 0 | 0 | 0 |
| No parent | 19 | 76 | 43 | 43 | 43 |
| No parent, checksum-valid candidate visible | 0 | 19 | 14 | 14 | 14 |
| No parent, container caption or term | 4 | 64 | 32 | 33 | 33 |
| No parent, size/type cue | 3 | 0 | 0 | 0 | 0 |

All 12 historical repeat bills come from distinct training groups. Their 25 physical parents appear 69 times. Seven documents repeat within a page, six repeat across pages and one does both. The five multi-parent cases are heterogeneous.

- Four reuse every ID on the same page. For each of these 12 owners the seal appears inline in only one occurrence. Two documents pair a tare list with a separate equipment declaration. One permutes the second list. A third pairs a size and seal pass with a package and mass pass. A fourth places paired ID and mass beside ID, seal and size, interleaving the two statements in native OCR order.
- The fifth has four nearly matching pages with the same six parents. Two additional singleton documents also have high whole-page overlap. Maximum document-level Dice overlap of nonempty normalized OCR region multisets among pages sharing an ID ranges from 0.894 to 0.993 on those three. The next highest is 0.108. At 0.80 the count is three, at 0.90 and 0.95 it is two. No pair has identical ordered OCR strings. This does not establish duplicate images.
- Other singleton cases include a full row carried onto a distinct page, a terse second mention in the cargo section, split seal versus package disclosure, a separate tare record, and a narrative attachment that repeatedly mentions one ID after structured declarations.

All 121 historical positives have the same set of parent and placement IDs. The only case with different target orders has four owners. Its parent order matches the first printed pass and its placement order matches the second pass exactly. No synthetic source here contains this contrast. One example supports testing this case, but cannot establish a general ordering rule.

Inline role counts require literal co-occurrence in the same OCR region. They miss multi-box records. Numeric matching cannot establish ownership on its own. Mass includes printed tare when a mass unit is present, so the role rows overlap. The repeated-ID sets are unchanged with the narrower separator rule that removes only spaces, periods, slashes and hyphens within a region. Removing all adjacent-region joins also leaves the document counts with any repeat unchanged.

### Proposed paired generation experiment

Use the training examples only as evidence for disclosure mechanisms. Draw fresh identifiers, loads, quantities and seal values. Keep one set of owners and a separate list of printed mentions with explicit references to those owners. Track the evidenced order of the equipment list and placement list independently.

1. Hold the underlying bill fixed. Add either a tare list, a weight and quantity list, or a redundant full row. Vary order, same-page placement and continuation independently. Count each owner once in both target lists. Do not copy a printed total onto individual rows.
2. Hold the number of printed rows approximately fixed. Contrast a new owner against another mention of an existing owner. In a separate pair exchange the printed seal or quantity between two owners and update exactly those target associations. Keep all unrelated facts unchanged.
3. Include bills without a container declaration, both with and without size, service or vehicle cues. Contrast an unrelated reference with an actual equipment row. When there is no physical parent, omit both the container list and the placement links.
4. Keep repeated whole-page forms separate from complementary disclosures. Confirm the intended repeat, attributes and ordered lists survive the actual OCR and encoder budget. Track exclusions per attempted pair. Score exact parent and placement lists, wrong-owner links, false positives and invalid output separately on fresh examples.

## Exposed downstream diagnostic

Only this section uses `aggregate.json` with the already-exposed 60 + 89 real bills. It is descriptive and cannot identify the effect of a synthesis intervention. Counts in this section were excluded from the training-only report.

- Of 405 reference parents, 404 are literal OCR candidates and 403 are visible in single regions. There are 432 matching occurrences. All eight repeating bills repeat their complete owner lists. The decoder repeated a parent on 6/8 of these bills versus 4/121 other positive bills. Five of the six had emitted the complete correct sequence before duplicating a parent. The corresponding rates among multi-parent bills are 4/5 versus 2/49. Excluding the one high-overlap repeat leaves 6/7. None of these tiny groups supports a reliable population effect.
- Exact reference count and collection slice permit matched comparisons for six repeat cases against 85 non-repeat cases. Two repeat cases lack a comparison in the same stratum. Weighting non-repeat rates by repeated-document counts within the six represented strata yields 1.1% versus 66.7% parent duplication. Page and lexical difficulty remain uncontrolled.
- All 20 bills without reference equipment received at least one parent or placement string. One has a checksum-valid OCR candidate and warrants separate review. Across the 20 bills, 35/36 distinct within-document predicted IDs have no exact OCR candidate and 30/35 fail the check digit. Among the 17 syntactically valid outputs, seven omitted the parent list but still emitted placements.
- The 15 invalid JSON suffixes end inside eight container sections, two placement sections, four marks fields and one volume field. All 15 have at least three exact character cycles occupying at least 96 trailing characters. This descriptive criterion differs from the token-based stopping guard. Its firing status is unknown. Ten invalid and five valid JSONs repeat an ID within a list.
- Among 134 valid JSONs, 89 preserve the exact parent and placement sequences. Of those, 75 preserve all placement quantities including omissions, and only 58 additionally preserve the exact owner and seal pairs. Across all valid outputs, 10 reuse one seal across distinct parents. None of the reference targets do. These diagnostics do not score incidental attributes such as seal issuer or equipment size.

Printed candidate occurrences and sealed or allocated owner pairs are separate diagnostics. A missing literal match can reflect OCR damage. A visible candidate can be a booking reference. All counts use native records before any model-specific matching or label repair. The full reports record these definitions and separate output validity from the evidence present in truncated text.
