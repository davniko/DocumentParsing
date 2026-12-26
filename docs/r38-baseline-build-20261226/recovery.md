# Recovery of independently numbered riders and long equipment annexures

This follow-up updates the native donor counts in the earlier qualification record. It describes the **native candidate pool, before layout placement and final benchmark admission**. The private audit ordinals below use the same zero-based ordering of the 143 source IDs. They identify forms for inspection without exposing shipment contents.

## Why the first qualified pool was missing whole targets

The selected native arm had no vessel IMO numbers and no shipment with ten or more equipment units. Those gaps were already visible before extractor training. A veto on a rider's independently numbered page affected every family that could teach vessel IMO numbers. A separate originals-count failure prevented a long annexure from reaching admission. Correcting evidence scope recovered **109 shipments from four more donors**. They add 614 equipment units to the available pool. Selection remains capped at 641 in the native arm.

| Native staging boundary | First qualification | After recovery |
|---|---:|---:|
| Historical synthetic draws | 3,491 | 3,491 |
| Successful current native replays | 3,358 | 3,358 |
| Projected with complete diagnostics | 2,442 | 2,471 |
| Qualified unique draws | 1,477 | 1,586 |
| Qualified source IDs | 74 | 78 |
| Selected native draws | 641 | 641 |
| Remaining draws eligible for placement | 836 | 945 |
| Eligible pool with an IMO number | 0 | 103 |
| Selected native with an IMO number | 0 | 28 |
| Selected native with 5–9 units | 57 | 73 |
| Selected native with at least 10 units | 0 | 6 |
| Selected native equipment units | 1,232 | 1,395 |
| Selected native quantified placements | 1,140 | 1,272 |
| Selected native link-only placements | 92 | 123 |
| Selected native temperature setpoints | 28 | 45 |

The initial recovery replay kept all 1,477 previously qualified children with identical target and text digests. The extra 109 supplied 34 of the new selected native examples and 75 of the reserve. Balanced selection moves some already qualified draws to the reserve, so the selected arm gains fewer units than the full pool. Follow-up location corrections are described separately below.

| Panel | Units per shipment | Checked | Qualified | Selected native | Reserve | Principal reasons for the remaining holds |
|---|---:|---:|---:|---:|---:|---|
| 56 | 2 | 45 | 28 | 9 | 19 | 17 with unreduced fractional digits in printed kg weights |
| 91 | 5 | 45 | 42 | 9 | 33 | 3 with a single-unit qualifier applied to multiple items |
| 110 | 8 | 54 | 33 | 10 | 23 | 17 with ungrounded contact and literal mismatches, plus four other cases involving unsupported text, punctuation, single-unit ambiguity or a missing quantity witness |
| 105 | 14 | 29 | 6 | 6 | 0 | 21 with a bag-marking legend and no matching bags, 2 with contradictory masses |

The new IMO exposure still comes from only three forms. Each of the 103 admitted IMO labels has a valid check digit and one matching printed IMO heading under the existing R35 reader. Every admitted temperature setpoint on panel 56 occurs in a separate equipment interval with exactly one matching Celsius line, 56/56. All six long examples use the **same 14-unit layout**. Their inclusion covers a real gap in supervision but cannot establish generalization across long-document structures.

## Evidence decisions and rejected shortcuts

1. **Rider numbering.** The general evidence reader expected global page 2 of 2. A cover and its attachment can each use their own sequence. The supplemental reader requires exactly two pages, a bill-of-lading title, the exact bill number in a labelled cell on both sheets, a single cover declaration pointing to the attached rider, a cover count of one below the separate rider-count heading, and an isolated rider heading with one aligned page 1 of 1 label. The originals count cannot substitute for the rider count. The diagnostic remains in each readback. The supplemental receipt identifies the nine supporting regions. All 144 affected riders met these conditions, while independent remaining gates held 41 of them.
2. **Equipment and service mode.** After establishing rider identity, a joined full-load endorsement under its own heading can resolve the missing load-mode witness. Any competing load-mode cue invalidates that proof. A separate type and size decision requires the exact printed high-cube reefer description immediately below the corresponding equipment ID, aligned to that row. The reader matches distinct equipment IDs in order. Across the 144, this proved 99 missing load-mode observations and 64 disputed size and type observations. The latter counts individual findings. They do not imply 64 additional bills.
3. **Totals and net weights.** On panel 110 all 54 historic aggregate net targets were arithmetic sums of eight individual net declarations. The rider's total column was gross. Even when gross and net happened to agree, that total could not authorize a net label. The independent reading found 432 individual net lines. The projection verifies unambiguous European decimal-comma net strings in each equipment interval, aligned gross rows, units, positive net at most gross on each row, and exact decimal closure to both the historical net sum and the separately printed gross total. Another net heading or missing row invalidates this removal proof. The 33 admitted examples retain observed gross weights and equipment links, with no manufactured shipment-level net. The source and omitted net evidence remain in the private audit trail.
4. **Mixed package expressions.** A row describing two boxes plus three crates supports both component counts and their association with that unit. An unprinted five is not a transcription. A separate review ledger binds 172 findings on 42 shipments to the bill, text hash, equipment ordinal, identifier region, description region and printed count sequence. The gate checks ordered membership, component sums, explicit plus-separated parts, nearest unique equipment row and absence of the claimed total in the description. It verifies all rows before removing any numeric allocation. All original package rows and all equipment links remain. In the admitted pool 141 such omitted allocations occur on 36 shipments. This is separate from the earlier single-container review.
5. **Overprecision.** Seventeen panel 56 shipments contained numeric mass fragments extending beyond six places after the decimal, even beyond milligram precision for kg. Some wrapped before the unit. This is an upstream synthesis defect visible in model input. Simply rounding a target would preserve the bad input. These children remain held.
6. **Long equipment annexures.** Panel 105 has a misspelled originals heading above an isolated count, with a second heading delimiting the same column below. The bounded-cell proof checks those boundaries, the count and the absence of competing content. A separate gate checks that the fixed marking legend, cargo packaging, both equipment inventories, gross and net masses, packing statements and quantities describe the same shipment. The originals proof alone did not authorize any annexure. Six survived all checks.

The supplementary reader is in `scripts/r38_baseline/native_rider.py`. The annexure logic is in `native_long.py`. Projection, location and membership edits run in `native_stage.py` and `native_projection.py` against the pinned render. `native_review.py` and `native_select.py` account for each finding and apply the remaining qualification checks. Supplemental rules require evidence in the actual page stream. They do not select by panel index. These reviewed archival conventions are specific to this comparison.

## Validation

A local counterfactual probe mutated one actual supporting region at a time. Removing a required counter, number, heading or other sequence witness invalidated the corresponding proof in **1,296/1,296** trials. The fused full-load and reefer checks rejected **198/198** and **128/128** removed cues. The net checks rejected **1,404/1,404** changes to equipment, row values, gross total or added net-total labels. Changing any one of the reviewed mixed-allocation totals failed **172/172** times and left the pre-edit target unchanged. These 3,198 trials are dependency checks on correlated cases. They cannot establish label accuracy independently. The native regression suite passed 88 tests, including wrong columns, competing load modes, altered memberships, partial count ledgers, precision artifacts and stale provenance.

## Role-local corrections after the initial recovery

The native replay can print the same locality differently in a route cell, an office phrase, an issue stamp and a payment term. Whole-text case matching cannot disambiguate these cases. The projection takes case amendments for an explicitly reviewed document ID, source ID, field path and old value, and requires case-insensitive equality for a spelling-only change. The new authorization for delivery locality is scoped to the name field. It does not authorize rewriting the discharge location or adding a country.

- **Initial recovery (`all11`).** The 79 reviewed loading and discharge corrections on the previously excluded rider families entered before selection. The complete candidate panel retained 1,586 shipments. Relative to the earlier 641 selected, 607 remained selected and 34 moved to the reserve. All 836 earlier reserve shipments remained available.
- **Annexure check (`all12`).** Six admitted annexures needed 20 local edits. Twelve unsupported country transfers into the issue and payment blocks were removed. Eight changes restored printed case for origin or payment. All six were in the native branch. The reserve was byte-identical.
- **Cross-family location review (`all13`).** A further 299 case edits applied to 177 admitted shipments. These changed 137 discharge, 53 delivery, 48 loading, 43 issue and 18 receipt names. The 43 include eight issue-role mismatches found in panel 110. Of these 299 amendments, 124 were in 74 selected native documents and 175 in 103 reserve documents. Applying the reviewed field changes to the earlier rows reproduced the complete final records in sequence, including all printed text, region geometry, equipment, placement and provenance. All 3,358 qualification decisions and selection priorities remained unchanged across these two location-only revisions. Comparing against the first 1,477 admitted children, 1,308 final target digests are unchanged and 169 received role-local case changes. Their inputs are unchanged.

The projection now checks the form before applying the placement review, since rider membership assumes a confirmed document type. This changes which blocking reason appears **first** for 45 already held cases. Previously all 45 encountered an unreviewed singleton sum first. Now 35 first encounter a family hold, five a missing owner and five a conflicting mandate. None was promoted. The 29 newly projected annexures are the only increase in complete diagnostic records. Of 3,358 successful renders, 887 remain withheld during projection and 885 after projection.

## Final native staging counts

The 641 selected shipments have **1,239 pages and 109,865 OCR regions**. There are 426 bills of lading and 215 sea waybills, with 149 one-page, 395 two-page, 88 three-page and nine four-page examples. The native subset has 1,404 seals, 1,526 typed party identifiers, 286 carrier codes and 418 marking lines. Of 641, 387 passed without a supplemental diagnostic proof and 254 used at least one such receipt. The 945 remaining candidates come from 61 donors and can supply downstream placement experiments. They do not automatically become additional training examples.

The full pool has 3,075 pages, 276,138 OCR regions, 3,804 equipment units, 3,479 quantified placements and 325 equipment links without a printed aggregate. Independent Paddle serialization, target serialization and SHA-256 verification matched each record. All 3,804 equipment IDs appeared in the input under alphanumeric normalization. The selected native input still matches the archived historical raw text on 182 shipments. For 459 it changed on recompilation. Across the pool those counts are 457 and 1,129.

Balanced selection supplies one to ten examples per donor. The inverse-concentration count is 73.57 equally weighted source equivalents in the selected native subset versus 46.87 in the pool. There are 17 linked groups and 30 distinct printed carrier strings in the selected subset. One linked group contributes 471/641. The prior generator-use register assigns 542 to the known-form lane and 99 to development. Neither lane is a KIE evaluation label. Of 641, 632 still have at least one 19-digit numeric reference, 39 contain a particular Egyptian carrier-office string and 23 contain conditional Egyptian tariff language. The separate numbered full-load endorsement is the only explicit load-mode evidence on 46. These inherited conventions still limit interpretation of a training comparison.

## Reproduction and resource measurements

The approved private source and adjudication files are required. No historical or evaluation material needs to be downloaded or re-labelled by this command. Run from the project root using the configured training interpreter with the synthesis site packages and project import paths. Use a new output directory for each run.

```bash
"$PY" -m scripts.r38_baseline.native_stage \
  --archive "$DONORS/frozen" --forms "$DONORS/form4.jsonl" \
  --marks "$DONORS/marks11.jsonl" --placements "$DONORS/placements11.jsonl" \
  --locations "$DONORS/locations13.jsonl" --workers 3 --output "$OUT/s13"
"$PY" -m scripts.r38_baseline.native_select \
  --source "$OUT/s13" --output "$OUT/all13" --quota 641 --seed 20261226
"$PY" -m pytest -q -p no:cacheprovider tests/test_r38_baseline_native*.py
```

Measured locally with GNU time. The pre-recovery three-worker projection took 24.82 s with a reported maximum RSS of 178,636 KiB. Selection took 10.22 s and 206,184 KiB. The corresponding final measurements were 20.63 s and 180,896 KiB for projection, then 9.36 s and 206,876 KiB for selection. The observed 35.04 to 29.99 s change includes cache and machine-load variation. It cannot isolate a speedup from the new logic. Maximum RSS is measured per process. None of these checks runs inside extractor training or inference.

| Final file | SHA-256 |
|---|---|
| `native.jsonl` | `db0e4f169ef8f49d93d21d7e628dd26d4a4b461686eae2103a9ba82f577f327b` |
| `reserve.jsonl` | `6ca0e78b985fb435cf4d1c9a5c68862219e42c3e61cca9245b587e5736250d7f` |
| `pool.jsonl` | `7dcb9e834d2ef79ec699ee8f86da20b52627ae1336d5b478ec35eb5d874b61d7` |
| `decisions.jsonl` | `bb0cda3fc065361c11393acebafd40346782bb378ad78f5d34aece68b9097845` |

A one-worker replay with a different Python hash seed took 59.72 s for projection and 10.38 s for selection, with maximum RSS of 179,560 and 205,776 KiB respectively. All 286 projection and readback files and all four selected outputs matched byte for byte. The manifests agree as parsed JSON. Issue-count object key order varied across seeds on the earlier recovery run. Compare the parsed maps and file hashes for reproducibility.

The final independent location review reconciled 6,433 location and origin values, 1,924 countries and 960 mark fragments. Across the 1,586 qualified children the cumulative location ledger accounts for 1,078 edits on 604 records, including 674 spelling-case corrections, 403 role-specific country removals and one explicit origin restoration. In the native subset 366 edits affect 214 records. These measurements establish evidence consistency under the reviewed rules. They do not establish that the generated text, layouts or eventual extractor scores match those of unseen real documents.
