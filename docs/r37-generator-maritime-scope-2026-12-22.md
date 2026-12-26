# R37 generator corpus · Were the flagged documents used?

22 December 2026 · Maritime B/L and sea waybill source review

**Subsequent release.** The [applied filter and source quality review](r37-generator-source-quality-2026-12-22.md) implements these decisions and supersedes the workload projections below. Use the [subsequent source selection](r37-generator-source-selection-2026-12-22.md) for annotation. This report preserves the historical exposure analysis.

**Yes. Of the 39 previously flagged originals, 33 were generator training inputs and six were generator validation inputs in the V6.2 data.** The V6.1 planner and partition model used a smaller pool. The fitted planner contains 31 of the 33. Eight of the 120 V6 pilot plans actually drew structure from this group. That makes this a demonstrated synthesis issue worth fixing. It does not measure an extractor F1 penalty.

**Decision for the next build.** Exclude 38 of the original 39 from maritime positives. Withhold the other one because its title and execution disagree. Also exclude one additional land bill and ten previously flagged test copies. This gives **49 exclusions and one hold** across 44 historical training and six validation originals. Preserve all originals and prior benchmark memberships. No live filter, training manifest, model, protected set or historical result changed in this audit. The private decisions need to be applied when constructing the next dataset.

[Third review and expansion inventory](r37-generator-resolution-2026-12-22.md) · [Earlier selection](r37-generator-recovery-2026-12-22.md) · [Supervision contracts](r37-v62-data-audit-20261222/model-data-contracts.md) · [Flow audit](r37-v62-data-audit-20261222/flow.md) · [V3 Clerk audit](r37-v62-data-audit-20261222/v3.md)

## 1. What changed after opening the originals?

The earlier table described a screening result. I joined its 39 original SHA-256 values to the frozen manifest, reference history, copied originals, label sources and compiled pages. Two AI readers separately reviewed all **68 original pages** using local PDF renders, including the seven pages missing from the compiled records of four files. The readers agreed on the disposition of all 39 sources and on 65 of 68 detailed page roles. I inspected the conflicting and boundary cases against the originals. Neither reader supplied human certification. Both can share blind spots.

| Original screening group | Train | Val | Current determination |
|---|---:|---:|---|
| Road | 15 | 6 | Exclude all 21. Road bills and truck consignment documents, including forms with port fields or generic multimodal terms |
| Air | 9 | 0 | Exclude all nine. Air waybill structure and flight or airport fields |
| Shipping instructions | 3 | 0 | Exclude two. Withhold one pending stronger evidence |
| Booking amendments | 2 | 0 | Exclude both amendments. Check the two linked expansion bills for same-shipment repair |
| Customs | 2 | 0 | Exclude both |
| Other | 2 | 0 | Exclude a forwarder's certificate of receipt and a delivery order |
| **Original total** | **33** | **6** | **32 train and six validation exclusions, one train hold** |
| Additional land bill | 1 | 0 | Exclude. The title and form-type field both identify the land document |
| Known electronic test family | 10 | 0 | Exclude ten copies of one test bill from the positive population |

The two page-role differences in one instruction packet concerned whether two equipment pages should be described as riders or as part of the instruction. They belong to the same instruction packet. The third difference concerned the second page of the held file. None of the additional pages in this panel supplied a separate, clearly usable maritime face.

* **Unresolved issuance.** One cover is headed “BL INSTRUCTION FORM” but gives a B/L number, actual vessel, voyage, ports and detailed vehicles. Its receipt language continues onto the next page, which declares three originals issued and shows a date, stamp and carrier signature. This is stronger evidence than a generic footer. Obtain an authoritative issued version or transaction record before assigning an issuance role. It should stay out of both training positives and definitive negative examples. This corrects the earlier count of three definite instructions.
* **Road and mixed forms.** Two truck documents carry generic multimodal terms on reverse pages. A road leg can be part of a legitimate sea bill. Evaluate the function of the face, terms covering the specific transport, equipment and execution together. In the additional land bill, boilerplate mentions a sea waybill while both dedicated identity fields say land. The preserved record shows exactly how this was misclassified. A separate generic truck/port case with no decisive instrument remains on hold outside the 50.
* **Booking repair.** Both previously held expansion faces classified as `archived_booking` link to the two training amendments. The private decisions record both original digest and face ordinal of the proposed counterpart. Reconstruct the bill independently and check identity, split, completeness and provenance. Do not copy labels from the amendment, count two new independent shipments, or drop the true bill merely because its booking matches the amendment.
* **Test copies.** All ten already had a test alert. They share the bill identity, literal test cargo, empty party fields, placeholder seal and transfer material on a tall page. Nine entered the core pool and one the supplementary pool. All ten are silver training examples. No validation copy was found among the ten. Two other covers in the challenge panel mention test strips as actual goods. A word-level exclusion would be wrong.
* **Other six historical page or mode alerts.** The originals confirm three notices before actual faces, one schedule sequence and one rider sequence without a party face, and the unresolved truck/port case. Rebuild the three from original index 1 and verify successive pages. Preserve the two sequences for parent matching only. One notice-leading file had a gold source grade. A source grade does not verify its page roles.

### Search for omissions

I checked indexed OCR for all 1,726 historical covers against the reference evidence using [the existing retrieval routines](../scripts/r37_recovery/retrieval.py). I used text for retrieval and reviewed original images for classification. Outside the earlier 45 historical flags, I selected 96 distinct covers with at least one of `truck`, `trailer`, `landbill`, `tcn`, `domestic`, `landfreight` or `iata` within one of the first 34 native lines after lowercasing and retaining alphanumeric characters. This bounded search deliberately allows false positives and was supplemented with broader title and missing-cue checks. The readers found one land bill, the ten test copies and 85 other maritime-looking covers. This panel is enriched for specific risks and cannot estimate the error rate of the whole corpus.

Four further historic covers lacked common bill, vessel, voyage, shipper and on-board cues in the normalized OCR. All four appear maritime on visual review. Two need 90° clockwise correction, including a corresponding rider, and one needs 180°. The fourth is a sparse upright express copy. Separate inspection of five expansion covers lacking common markers found three already linked draft forms and two more sideways maritime faces. Turning the last two clockwise 90° makes their titles legible. One says page 1 of 2. The two other pages in that PDF are delivery orders, so treating them as the bill's missing second sheet would be wrong. These are review instructions only. No replacement OCR was generated. There may be further misses outside the panel.

## 2. What trained on them?

Counts below refer to the original 39. The audit follows the actual inputs of the completed pilot and preserves the difference between training and validation. Each row has its own unit. Avoid adding across rows.

| Component | Training contribution | Validation contribution |
|---|---|---|
| Fitted V6.1 structural planner | 31 of 1,468 whole covers, 31 entries in **each** of the four zone banks, 21 later pages | Training banks contain no validation entries |
| Stage 1A partition DiT | 52 of 2,831 pages, 1,343 active nodes including 864 leaves | 7 of 253 pages, 239 nodes including 149 leaves |
| Stage 1B blank-form Flow V5 | 54 of 2,975 pages, 369 active captions and 163 static elements | 7 of 253 pages, 36 captions and 24 static elements |
| Stage 2A Clerk style V3 | 33 of 1,557 covers, eight style choices per cover | 6 of 169 covers, 48 choices |
| Stage 2B Clerk placement V3 | 41 of 2,831 active pages from all 33 sources, 411 of 34,334 blocks | 6 of 237 active pages, 65 of 3,295 blocks |

The core 31 training covers supplied nine table, four inline and eight legal continuation entries. Two additional training covers, an instruction and a road document, entered through the supplemental data after 1A. All 33 training covers had Clerk blocks. They contributed 394 cover blocks and another 17 blocks on eight later pages. The 13 training pages without placement targets could still contribute to other stages. One later road page carried an erroneous OCR join between compact index 1 and original index 2. It had zero active blank-form positives but still supplied negative existence supervision. Removing only its label or only the first page leaves other contributions behind.

The [archival join](../scripts/r37_rebuild/baseline.py#L197) binds original and staged identities, original and compact indices, attached OCR and exact file and line references. I verified the two document files, two flattened 1A files and two decoupled page files against the frozen copies. All 3,228 decoupled rows reconcile by split, source ID, compiled page index and Clerk activity. The older Clerk GPT page files also contain the original 39 at their respective stages, with 52 training and seven validation pages in V1 and 54 plus seven in V2. Those are corpus membership statements.

[Partition training](../scripts/train_flow_v61_dit.py#L291), [blank-form training](../scripts/train_blank_form_flow.py#L213) and [Clerk training](../scripts/train_block_clerk_flow.py#L367) consume these populations. The Clerk style trainer selects compact page zero. [Placement](../src/document_ocr/synthesis/flow_v6/block_clerk_flow_model.py#L880) selects pages with blocks. Inspected collators and training loops include partial batches and have no source-grade discount for these examples. The planner banks carry direct evidence of membership. For the neural stages the conclusion rests on the matching data, executable loaders, masks, training reports, checkpoints and replay. Historical logs do not trace every row through every optimizer update. A validation record can influence checkpoint choice without contributing a training gradient.

### How these became positives

1. **The main input loses document type.** All 1,870 V5 cover conditions lack `document_type`. [The style converter](../src/document_ocr/synthesis/flow_v6/corpus_compiler.py#L517) supplies `BILL_OF_LADING` when absent or unrecognized. Across the original 39, all 61 compiled pages have this encoded type. This field cannot certify eligibility.
2. **The supplementary path also conflates document class with a text cue.** The three supplemental suspect originals have catalog label `blc`. [Admission](../scripts/compile_clerk_v2_corpus.py#L589) checks protection, labels and OCR availability. [Style assignment](../scripts/compile_clerk_v2_corpus.py#L212) uses the source label or the presence of “waybill” anywhere in page text. The new land original contains “sea waybill” in fine print. It became `SEA_WAYBILL` and supplied 11 captions, five static elements and 21 typed blocks. It did not enter the core 1A banks.
3. **Target provenance is a separate issue.** Among the 39, 38 had a silver target and one had none. The latter still supplied a typed block. Across the original 39 plus the land bill, 28 targets came from relaxed historical recovery, one from untapped silver and ten from later R34v2 inference. None was gold. The [compiler](../scripts/compile_decoupled_block_corpus.py#L189) pools different sources into a shared silver label. Successful parsing of a target says nothing conclusive about the mode of transport. Improving a label or changing a silver weight alone would leave the underlying source error in place.

## 3. Did these structures reach generated documents?

Yes. The [planner](../src/document_ocr/synthesis/flow_v6/planner_6a_v61.py#L310) samples observed whole trees, zone trees and continuations. I reconstructed the bank ordering from the 1,468 training documents and compared the saved arrays with a fresh in-memory fit. The only serialization difference was an added `n_other` tag in the current zone entries. I verified that each equals the count of nodes with role `cargo_col_other` before comparing the remaining contents. The saved whole, continuation and four zone arrays then matched exactly.

The replay used the saved planner. For every manifest row I reconstructed [the certification request](../scripts/certify_decoupled_block_flow.py#L106) with its target, style, carrier mapping, seed and 0.70 recombination probability. I recorded random selections by the identity of the returned bank object and its position in that bank. The same seed produced the same plan without instrumentation for all 120 documents. The page counts matched all 233 pages. There were 80 recombined covers, 40 whole covers, 69 legal sheets, 33 table and 11 inline continuations.

| Zero-based pilot index | Structural source | Component sampled | Other sources with the same topology outside the 50 |
|---|---|---|---:|
| 1 | Air | Legal sheet | 79 |
| 52 | Air | Footer | 379 |
| 64 | Booking amendment | Cargo | 425 |
| 76 | Road | Upper area | 1 |
| 77 | Road | Whole cover | 0 |
| 87 | Road | Cargo | 425 |
| 114 | Forwarder's receipt | Whole cover | 0 |
| 118 | Air | Upper area | 114 |
| 42, 45, 74 | Test e-bill | Footer, cargo, cargo | 379, 425, 425 |

These are **eight distinct plans from the original panel plus three more from test copies**. The held instruction and the additional land bill contributed no direct draws. The last column compares the ordered sequence of node kind, parent, sibling position, zone and leaf role in the same bank. It ignores coordinates and text. None of the eleven complete sampled records had an exact duplicate outside the 50. Both whole trees are structurally unique under this test. Several partial trees have many alternatives. The remaining bank is itself unscreened for other risks. A draw establishes where the structure came from, without establishing an erroneous generated label, copied shipment, bad OCR or extraction failure.

As a separate check, replaying the V6 generation path with the saved partition and planner, V5 blank checkpoint and V3 style and block checkpoints reproduced **120/120 archived HTML files and the manifest byte for byte** over 233 pages and 2,733 demands. This used `--block-cfg 1.25`. The current default 1.15 matched the manifest but zero complete HTML files. Testing 1.15, 1.00, 1.20, 1.10 and 1.25 on the initial batch isolated 1.25. A fresh process repeated the full match. This establishes a reproducible configuration, without claiming recovery of the original command line. The check compared generated bytes in memory, without overwriting pilot files or rerunning OCR. See [pilot hashes](r37-v62-data-audit-20261222/pilot-pins.json) and `artifacts/flow-v62-decoupled-cert-120-v6/batch_manifest.json`.

I also instrumented the actual certification call to the saved planner and traced the returned objects to the training order while regenerating the entire batch. All **473 selections** matched the independent manifest replay in order, and all 120 HTML files and the raw manifest still matched. The count is 80 × 4 section draws, 40 whole covers and 113 later sheets. That final run took 15.82 seconds at 1,567,372 KiB peak host RSS including imports and tracing. This figure excludes GPU memory.

### Validation composition

With the V3 checkpoints fixed, I recomputed both validation objectives and changed only which rows counted toward reduction.

| Lower is better | Saved validation population | Six road covers alone | Remaining validation population |
|---|---:|---:|---:|
| 2A mean style cross entropy | 0.64514 | 0.34086 | 0.65634 |
| 2B placement grid loss | 1.69976 | 2.09255 | 1.68950 |

The style result averages the eight teacher-forced choices per cover. The placement check reuses the same model inputs, predictions and noise, seed 6801 + 777, and six time points from 0.10 to 0.92. It changes the block mask after the forward pass and before reduction. A no-op mask reproduced the full objective. The six road records make one score look better and the other worse. Preserve the old validation report for comparability and identify a separately versioned maritime evaluation cohort. Neither this test nor the structure replay measures what retraining would recover.

## 4. What about older Flow and the extractor?

The split is version-specific. Do not apply 33/6 retroactively.

* The original panel supplies 37 covers and 27 continuation observations from 17 sources to each V4 and V5 pool. I replayed [the historical split procedures](../scripts/train_multipage_flow_v4.py#L91) from the respective ordered files and saved seeds 3741 and 3811. For V4 inpaint and V5 pure CFM, the cover split was 34 train and three validation. The continuation split was 25 training pages from 15 originals and two validation pages from two originals. **35 different sources entered at least one of the two training stages.** The unified V5.1 split gives 31 training sources. The replay matched the report split sizes. The additional land bill was absent from those pools.
* **R34v2 and R37 v3+ extractor checks.** I verified all seven file hashes and counts against the two dataset reports. No direct source matches among the original 39, additional land bill or ten test files. The check covers 600 real R34 training rows, 11,052 template examples, 6,493 inpaints, 60 validation rows, 624 R37 v3+ synthetic rows, 60 validation and 89 extended validation rows. I compared original and staged hashes, historical identifiers, source and PDF aliases, donor and record references and the selection crosswalk. All 4,317 distinct inpaint donor record IDs and eight distractor documents resolved to template rows. All 6,493 sets of donor IDs agreed with those resolutions.
* The R34v2 run report is under `artifacts/kie-training/r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2/`. R37 v3+ is under `artifacts/kie-training/r37-v3plus-tier3-624-50lc-50b-fg0/`. See each `dataset-report.json`. [R34 inpaint generation](../scripts/build_r34_flow_inpaint_dataset.py#L1163) could still incorporate learned layout priors and generated or edited blueprints. Source identity matching cannot exclude indirect effects, modified copies with different identifiers or every form of textual similarity.
* **Broader historical check.** I also scanned 106 distinct full-length hash identifiers and aliases associated with these 50 sources against the available files referenced by nine R34–R37 SFT reports. Of 16 distinct path and expected digest pairs, 12 matched their reported bytes and counts. No literal identifier hits in those 12. Four older versions no longer matched the bytes at the reported paths. These were R34v1 inpaint train, R35v1 synthetic train, earlier R35 validation and earlier R37 extended validation. The older versions cannot be cleared with this check. The private file table records each comparison. This audit makes no blanket statement about all historical RL runs.

## 5. What remains to review?

**Expansion screening has a recorded outcome for every source and every proposed face. Source reconstruction, split isolation and supervision approval remain open.** The physical snapshot is unchanged at 4,178 files, including 1,726 historical, 528 separate reference controls and 1,924 expansion files.

| Population | Status |
|---|---|
| 747 expansion proposals | 706 retained for some refinement in 686 files. 41 outside the list in 38 files. No untouched proposed face in those queues |
| Within the 706 | 580 ordinary candidates. Of 126 needing special handling, 41 touch restricted groups, 73 further cases need provenance checks, eight are linked forms, three further cases are edition representatives and one is partial |
| Outside the 706 | 18 overlaps, five other editions, two booking counterparts, ten provenance or missing-sheet holds, four poor observations, one unresolved identity and one test-network hold. This 41 and the 41 restricted alerts above are separate sets |
| Other expansion evidence | Eight unfilled forms, two separately linked riders, two unlinked riders and 15 transport-mode holds. Four format exceptions had no ordinary readable-page pass. Rejected populations were not all independently re-read |
| Historical exclusions and hold | 49 recommended exclusions and one issuance hold. None was removed from the frozen archive |
| Further historical checks | 333 additional originals have at least one explicit reason to check early. These are review priorities, without an implied failure count |

### Derivation of the historical work list

1. The previous history table has 109 explicit task rows and 55 more files with only comparison-group warnings. Among these 164, 39 belong to the initial panel and ten are test copies. The extra land bill had no previous alert. That leaves **115** flagged historical files outside the 50, including 60 with source tasks and 55 with comparison-only warnings.
2. Across historical originals, 4,158 physical pages became 3,228 processed pages. The original-index difference is **930 pages in 257 files**. Seven belong to four reviewed exclusions. The remaining **923 pages in 253 files** should be reconciled against the bill sequence, including copies, notices, legal material, blanks and possible additional bills. A page outside the old projection might already have been examined in another pass. This is different from the earlier count of 887 historical and protected reference pages missing from the OCR index.
3. There are 38 common files between the 115 and the 253. The three newly identified historic orientation cases are outside both groups. The deduplicated count is **115 + 253 − 38 + 3 = 333** historical originals, 295 training and 38 validation. The 13 related sandbox examples already occur in the alerts. The same bill and equipment recur with different overlays. Keep them grouped and verify origin before using them. They are separate from the ten definite test records.
4. The remaining historical records still need ordinary source and label validation. This pass did not certify all 1,726 originals visually or approve a new gold set. The two new sideways expansion observations sit inside the 706.

### Arithmetic if the decisions are applied

| Historical view only | Training | Validation |
|---|---:|---:|
| As archived | 1,557 | 169 |
| After withholding the 40 document-type cases | 1,523 | 163 |
| After also excluding ten test copies | **1,513** | **163** |
| 1A covers / pages after the 50 | 1,428 / 2,770 | 163 / 246 |
| 1B pages after the 50 | 2,910 | 246 |
| 2B active pages / blocks after the 50 | 2,779 / 33,763 | 231 / 3,230 |

The resulting 1,676 historical files would still include 475 gold, 1,199 silver and two ungraded sources by **old** grades. Adding 686 expansion files gives 2,362 physical files on the provisional review list. Counting 706 proposed starts instead gives 2,382 work records. Neither addition deduplicates shipments or resolves training eligibility. These are projections before any repairs or approvals.

### Applying the decision safely

Use the original SHA and original page ordinal to identify each source before any compact numbering. Preserve the frozen control. Build fresh training and evaluation lists with separate role, mode, authenticity and relationship decisions. Carry all withheld source identities through the whole-cover and section banks, continuation and legal pages, learned priors, Flow, Clerk and any statistics derived from them. Rebuild derived supervision and refit the affected components for a clean comparison. An output-only filter cannot remove prior training exposure.

Verify zero withheld identities in every new positive input, no cross-split shipment or edition leakage, correct role and position for each retained page, and separate treatment for confirmed maritime, ambiguous and non-target documents. Keep excluded material for audit or explicitly designed rejection tests. Never turn ambiguous records into hard negatives. Require direct evidence for any recovered subdocument or linked substitute. No case should be accepted on the strength of the legacy style field, one keyword, a silver target or membership in the remaining pool.

## 6. Private evidence and verification

All case records remain under the local, ignored `data/corpora/r37-generator-rebuild-20261222/scope_audit/` directory. Do not share the corpus or copy its identifiers into public reports. No remote model, paid endpoint or cloud request was needed.

| File | Contents |
|---|---|
| `decisions.jsonl` | 50 originals, previous split and grade, original path and digests, page roles, reasons, source label pointer, compiled page links and counts, suggested treatment and any linked booking counterpart |
| `pilot_draws.jsonl` | 11 draws, zero-based pilot and bank indices, source digest, topology and exact-record comparisons |
| `cover_challenges.jsonl` | 96 retrieval results and four missing-cue checks. This overlaps decisions and the priority list |
| `historical_checks.jsonl` | 333 other historical sources, existing tasks, comparison references, omitted original page ordinals and new rotation or face pointers |
| `expansion_checks.jsonl` | Two expansion page addresses for upright review, including the incomplete numbered document |
| `extractor_file_checks.jsonl` | 16 file versions and applicable runs, expected and observed record counts, digests and identifier search results |
| `receipt.json` | Pinned inputs, output digests and per-stage totals. Zero new training admissions |

Original and compiled page indices are zero-based. JSONL line pointers are one-based. The respective column meanings are preserved even when the attached OCR index is wrong. The private decisions are additions to the historical releases. The scoring and historical comparison code paths are unchanged.

**Checks performed.** Two local assemblies of the evidence tables reproduced all outputs and the receipt byte for byte in 6.93 and 7.15 seconds with peak process RSS 517,684 and 517,820 KiB. Independent file, identity, split and page-accounting checks took 1.46 seconds and 27,896 KiB. The broader extractor survey took 48.42 seconds and 44,336 KiB. Before and after adding the sidecar, the unchanged third-release verifier returned identical output in 16.35 and 16.91 seconds with 277,712 and 278,332 KiB peak RSS. These are individual timings on the review machine. They exclude visual readings and checkpoint probes. All 221 existing resolution, upright, recovery, rebuild and intake-index tests passed. No training or inference implementation changed.

The following local check uses Python 3.12 from the repository root with assertions enabled. It verifies the evidence against the recorded snapshot. Changing the live artifacts will cause an intentional mismatch. The visual judgments require the original pages for independent reconsideration.

```python
import hashlib, json
from pathlib import Path
from collections import Counter
root = Path("data/corpora/r37-generator-rebuild-20261222")
p = root / "scope_audit"
def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
def load(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]
assert digest(p/"receipt.json") == "07df02880f8b7c774642e296533131f75efd86deb507d8839bd90bba8d80a9d0"
receipt = json.loads((p/"receipt.json").read_bytes())
for base, key in [(Path("."), "inputs"), (p, "outputs")]:
    for path, expected in receipt[key].items():
        assert digest(base/path) == expected, path
d = load(p/"decisions.jsonl")
q = load(p/"historical_checks.jsonl")
old = {r["sha256"]:r for r in load(root/"resolution/history.jsonl")}
originals = {r["sha256"]:r["pages"] for r in load(root/"local/manifest.jsonl")}
flagged = {r["sha256"] for r in load(root/"recovery/baseline_flags.jsonl")
           if r["status"] == "off_target_cover"}
assert {r["sha256"] for r in d if r["group"]=="original_39"} == flagged
assert len(d)==len({r["sha256"] for r in d})==50
assert Counter(r["split"] for r in d)=={"train":44,"val":6}
assert Counter(r["recommendation"] for r in d)=={
    "exclude_out_of_scope":39, "exclude_test":10, "withhold_conflicting_issuance":1}
for r in d:
    assert digest(Path(r["original_path"])) == r["sha256"]
    assert old[r["sha256"]]["split"] == r["split"]
    assert [v["original_index"] for v in r["compiled"]] == old[r["sha256"]]["processed_indices"]
    assert all(len(v["page_roles"]) == originals[r["sha256"]] for v in r["reading"])
assert len(q)==len({r["sha256"] for r in q})==333
assert not {r["sha256"] for r in q}.intersection(r["sha256"] for r in d)
assert all(not r["training_approved"] for r in q+d)
assert sum(len(r["outside_compilation"]) for r in q)==923
assert all(sorted(old[r["sha256"]]["processed_indices"]+r["outside_compilation"])
           == list(range(originals[r["sha256"]])) for r in q+d)
assert len({r["pilot_index"] for r in load(p/"pilot_draws.jsonl")})==11
print("Verified", len(d), "decisions and", len(q), "further source checks")
```
