# Assigning stationery editions to cover layouts

## Decision and scope

The experimental selector changes **which existing printed form** a synthetic issuer gets before shipment entry. It preserves the revised 500-profile bank, issuer tier, anonymity and SWB compatibility. It uses no real names, reference numbers or shipment text at generation time. The ordinary issuer selector remains available for the control arm. This is an opt-in comparison because the observed style signal is much weaker for unfamiliar issuers, and changes of stationery can affect entry capacity.

The [bank loader](../../src/document_ocr/synthesis/flow_v8/stationery.py) exposes the verified bank digest. The new [selector](../../src/document_ocr/synthesis/flow_v8/stationery_selector.py) uses a pinned numeric reference and a persistent registry. [Stage 3](../../scripts/build_flow_v8_stage3_dataset.py) calls it once on the successful layout proposals before the Clerk sees any results.

## Rebuild and replay

From the repository root, choose a new private destination for the [offline preparation](../../scripts/build_flow_v8_stationery_evidence.py). The regular training environment needs the repository source and project dependencies on the import path.

```bash
umask 077
python scripts/build_flow_v8_stationery_evidence.py --out "$campaign/reference.npz"
```

Add the following arguments to generation for the experimental arm.

```bash
--stationery-bank artifacts/flow_v8/layer1c_stationery_bank_v2/revised.jsonl \
--stationery-evidence "$campaign/reference.npz" \
--stationery-registry "$campaign/issuers.sqlite3"
```

Use one durable registry per campaign across batches. Store it with the outcomes. For a fresh replication, either replay against the registry or start with an unused path and preserve the original batch sequence and boundaries. Order within one batch makes no difference. Different batches competing for the first binding can allocate different editions. A committed issuer never gets a different edition within its instrument family because one packet failed to render, failed OCR or was rejected. The registry records a fingerprint of a synthetic identity, the edition ID and allocation reason. The receipt exposes the per-request assignment, support scope, assignment hash and input digests. SQLite transactions and content checks catch accidental changes and incompatible banks. They provide no authentication against an adversary who can rewrite the whole database.

The compiled artifact has SHA-256 `ab1ae264a17aab978edddcaa0b55d61100c794267bb53aa34599e0facae8ba13`. Two independent builds produced identical files of 449,254 bytes. The revised bank SHA-256 is `30800c48464e789214d7c533b319b33938de1f386a4994b28c0060091aed44f4`. Checks reject unrelated reference bytes. The index is private because it still contains per-page layout coordinates and numeric observations.

## Source and algorithm

The builder pins the V8.3 training file, page index and proposal file by full digest. It joins the 1,564 training covers by physical address and checks the matched proposal, split, shipment group, native observation bytes, raster identity and logical and physical page numbers. No validation, extension, acceptance reserve or transfer reserve documents enter selection. The train split contains historical and expansion sources. An older boundary review designation on a compiled training cover does not establish reusable text rights. No wording is transferred to the bank.

Eligible reference pages have a proposed master or house B/L or sea waybill type. A caption observation requires a singleton role, an agreeing V2 role without explicit reader conflict, and an identified first static OCR line, excluding entered, unresolved or mixed ownership. The original probe used at least 0.95 recognition confidence, three to 100 characters and an alphabetic word. The builder retains those settings. This leaves 1,162 pages with at least one observation from 1,035 shipment groups. The [features](../../src/document_ocr/synthesis/flow_v8/stationery_style.py) preserve only a controlled role list, role counts and mean rectangles, instrument flag, local integer group codes and ten-bit caption indicators. The indicators cover uppercase, trailing colon, numbering, parentheses, star, three length thresholds, number abbreviation and clause cue. A static proposal is still an inference. It can represent a wrapped line or a mislabeled fragment.

Each candidate uses capped multiplicity and centered mean box coordinates across 46 sufficiently supported roles. For the nine scored roles the reference consists of the five closest **distinct shipment groups** with a usable observation in the same SWB or B/L family. These roles cover shipper, consignee, notify, receipt, vessel/voyage, delivery, document number, originals and freight payable. A role contributes only when it occurs once on the candidate. A role's vote is the count of exact indicator matches for the stored full caption. The assignment sums votes over the whole form and all requests sharing an issuer. It chooses complete profiles by maximum-weight matching within the original tier and instrument pool. Each wave offers one slot per currently least-used edition. The weight matrix is bounded by the edition pool size. Exposure counts refer to issuer groups, so repeated named issuers can have more actual impressions.

An MTD or a page with fewer than four measured roles is outside the studied scope. Its receipt says so. Such packets share an existing issuer's edition, including one supported by another bill in the same batch. Without supporting evidence the original deterministic issuer draw is committed and recorded as `issuer_prior`. The classifier never resolves instrument mismatches, gives instructions to bypass a physical gate, or edits a target.

## Generalization tests

I repeated the reference test using the built numeric index. Outcomes require at least four eligible roles. Each row compares the nearest-group modal code with the actual observed code. Ties use nearest-first order. The operator proxy is a unique major-line name match in proposed brand, signature or carrier-header text. It can miss aliases or identify a brand instead of a legal issuer.

| Excluded reference group | Test covers | Each complete code matched | When all five neighbors agreed |
|---|---:|---:|---:|
| Own shipment | 953 | 4,471/5,265 (84.9%) | 3,365/3,462 (97.2%) |
| Also own isolation group | 953 | 2,575/5,265 (48.9%) | 509/787 (64.7%) |
| Own shipment on named subset | 578 | 2,758/2,963 (93.1%) | 2,354/2,413 (97.6%) |
| Also same detected operator | 578 | 534/2,963 (18.0%) | 176/467 (37.7%) |

Even unanimity can be misleading on a novel issuer. The system uses this evidence as a preference between already authored and compatible editions. It cannot certify the wording of a new form from similarity alone.

## Controlled replay on generated packets

The CPU replay used the original pre-change source snapshot and the two earlier layout panels, seeds 1743001 and 990001. I overlaid only the new stationery modules and held packet, seed, scenario, placement code and page budget fixed, without extra generated riders. This reproduced all 299 baseline blank vector covers. The separate panels used fresh registries. A vote counts when the first **printed blank line** of a scored role matches the corresponding training neighbor. Missing headings get zero credit. No post-OCR selection entered these tests.

| Panel | Fresh | Earlier |
|---|---:|---:|
| Layout-supported / all | 143/149 | 138/150 |
| Other packets, all MTD | 6 | 12 |
| Distinct profile IDs before → after | 125 → 146 | 123 → 142 |
| Eligible first lines emitted before and after | 1,070/1,073 | 1,042/1,045 |
| Votes matched before | 729/5,365 (13.6%) | 669/5,225 (12.8%) |
| Votes matched after | 2,012/5,365 (37.5%) | 1,968/5,225 (37.7%) |
| Packets with more / same / fewer matched votes | 122 / 21 / 6 | 121 / 21 / 8 |
| Conserved under the fixed budget | 107 → 107 | 108 → 109 |

This deliberately rewards agreement with the objective used for selection. To check for effects outside the objective, I removed all votes from notify, document number and delivery before allocation. On those three roles alone agreement increased from 292 to 533 of 2,045 votes in the fresh panel and 314 to 517 of 2,020 earlier. Fixed-budget conservation in this separate ablation was 107 on each panel. These are associated headings on the same form. This control does not measure unseen-document extraction.

**Capacity risk.** In the full experiment fresh request 007 changed profile 421 to 169 and lost room for the place-of-issue name. The conservation check rejected that bundle. Fresh 143 and earlier 134 went in the other direction. No test result was used to reassign these issuers or remove them from the comparison. The production-budget experiment with overflow pages and the full physical, OCR and evidence screens determines usable output. The isolated test demonstrates a change in printed conventions, with no claimed extraction gain.

## Reproducibility, costs and checks

* Reversing each request list against a fresh registry, replaying it in reverse against its existing registry, and rereading alternating halves all reproduced assignments exactly. Two concurrent calls in opposite order also agreed. In a separate shared-registry replay, the first panel had three repeated named issuer/family keys and the next had sixteen occurrences of already seen keys. All retained the same profile.
* A scale test using 1,500 artificial distinct request keys on the layouts exercised every one of the 500 profiles in 0.452 seconds. The most-used profile had ten groups. The algorithm balances exposure separately within each tier. This is a resource and continuity check on repeated geometry.
* Rebuilding the private index took 17.89 seconds and peaked at 170,992 KiB including interpreter and imports. Compared with the original 1.75/1.82 ms selector, eight timed cold-registry calls after two warm-ups had median 56.97/53.82 ms per panel. The experimental arm adds about 0.36 ms per packet for evidence lookup, matching and a durable write. The original selector remains unchanged in the control. Peak traced allocations rose from about 6.6 KB to 3.9 MB. Caching repeated authored captions within a batch reduced the initial 58.69/55.75 ms medians modestly. Whole-process peak in the paired test reached 669,352 KiB versus 667,212 KiB on the snapshot. Backend layout generation and OCR are excluded.
* [Selector tests](../../tests/test_flow_v8_stationery_selector.py) and the existing stationery contract suite passed together, 45 tests. Ruff and mypy passed for the five touched modules including the loader, builder and test file. Private diagnostic scripts and logs reside under `r38-ab-20261227/family`. The grouped test uses the earlier private family-proxy diagnostic to identify withheld groups. Production selection uses only the bank, numeric index and campaign registry.

## Two-by-two comparison on fixed packets

I crossed the new edition assignment with [measured print](../../src/document_ocr/synthesis/flow_v8/printed_type.py) on both earlier panels. This time **all four arms used the same updated code**. “Issuer” means the existing issuer selector, “Layout” the new batch assignment. “Standard” and “Measured” toggle only the print option. The experiment retains all 149 fresh and 150 earlier packets, their historical table plans, initial paper and geometry, scenario, metadata, document ID, seed and revised bank. I allowed no extra riders. Each arm started with fresh input objects and the layout arms used independent empty registries. The assignment digests matched across the two print treatments.

The archived plans predate two metadata fields. I reconstructed 319 fresh and 316 earlier table plans in memory from the original spans, inset, name and identical ordered column objects. The new metadata defaults are authored order and zero learned support. No new orders or topology were sampled. All 1,196 calls returned bundles. The Flow V8 module source hashes were stable throughout the test, with prefixes `a75ac1d012a2a43` for Clerk, `9d9809579c793d8` for measured print, `bb4add957b578f4` for the renderer and `a15eb6f60081f64` for the selector. Against the stored blank covers the updated issuer/standard control reproduced 148 of 149 and 150 of 150 exactly. Fresh 034 differs. The comparison below always uses the newly executed controls.

| Panel | Selector | Print | Conserved | Facts placed | Captions shown | Caption votes | Subtitles delivered / tall slot / bound / stock |
|---|---|---|---:|---:|---:|---:|---:|
| Fresh | Issuer | Standard | 107/149 | 5,910/6,054 | 1,070/1,073 | 729/5,365 (13.59%) | 93 / 97 / 137 / 142 |
| Fresh | Issuer | Measured | 107/149 | 5,907/6,054 | 1,072/1,073 | 731/5,365 (13.63%) | 93 / 97 / 137 / 142 |
| Fresh | Layout | Standard | 107/149 | 5,905/6,054 | 1,070/1,073 | 2,012/5,365 (37.50%) | 92 / 93 / 135 / 139 |
| Fresh | Layout | Measured | 108/149 | 5,905/6,054 | 1,072/1,073 | 2,015/5,365 (37.56%) | 92 / 93 / 135 / 139 |
| Earlier | Issuer | Standard | 108/150 | 5,860/6,122 | 1,042/1,045 | 669/5,225 (12.80%) | 91 / 93 / 136 / 144 |
| Earlier | Issuer | Measured | 108/150 | 5,865/6,122 | 1,044/1,045 | 671/5,225 (12.84%) | 91 / 93 / 136 / 144 |
| Earlier | Layout | Standard | 109/150 | 5,860/6,122 | 1,042/1,045 | 1,968/5,225 (37.67%) | 90 / 91 / 135 / 141 |
| Earlier | Layout | Measured | 109/150 | 5,853/6,122 | 1,045/1,045 | 1,973/5,225 (37.76%) | 90 / 91 / 135 / 141 |

Facts placed sum the Clerk's placement counts over **all** attempts. Conservation requires the entire packet to pass. Captions and votes use exactly the first-line rule above. A stock subtitle is supplied by the selected edition. Binding removes incompatible wording for the actual instrument and count. The current [title path](../../src/document_ocr/synthesis/flow_v8/clerk.py) requires a document-title box at least 25 pt tall and assigns its lower 38% to the subtitle. I required case-sensitive exact recovery in that area after ignoring whitespace and line wrapping. Blank and filled subtitle delivery agreed on every packet.

* **Caption agreement primarily changed with selection.** Measured print alone added only two matches on each panel. Its effect on character size or shape needs a separate physical measurement. This test precedes rasterization and OCR.
* **Packet outcomes depend on both choices.** With issuer selection, measured print lost fresh 049 but gained 120. With layout selection it restored 007. The combined treatment retained every packet conserved by the issuer/standard arm and gained fresh 143 and earlier 134. Across all attempts it also placed 12 fewer individual facts. Every missing fact occurred in an already unconserved bundle. More complete packets do not establish greater capacity throughout the distribution.
* **The binding and title box dominate subtitle loss.** Print toggling changed no subtitle delivery outcome. On each panel edition selection gained seven and lost eight. With both changes enabled, 13 of the 135 bound fresh subtitles lacked a title region, 29 had too little height, and one failed exact delivery despite a tall slot. The corresponding counts on the earlier panel were eight, 36 and one of 135. The physical opportunity is usually lost before the final two-line fit. These counts concern optional printing. All shipment facts are assessed separately.

The private replay is `matrix.py` with `matrix_sum.py`, packet-level JSON results and `matrix_hashes.json` in the same family checkpoint. No historical packet, bank, image or registry was modified.
