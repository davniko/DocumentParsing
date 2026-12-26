# Independent audit of the Phase 5 and V8.1 evidence gates

[Main review](../r38-flow-v8-phase5-independent-review-2026-12-26.md) · [Methods and replay](replay.md)

26 December 2026. CPU replay of saved OCR and targets. All probe scripts and their intermediate files were kept outside the working tree. No synthesis run, training or paid call.

## What reproduces

I replayed the supplied `scratch/probe_gate0_v3_mutations.py` on all three accepted files and counted how many regions changed per gross-weight challenge. These tests run `audit_r35_post_ocr_evidence` on saved targets. They establish sensitivity to particular mutations, conditional on initial acceptance.

| Control | Phase 4 | C | D |
|---|---:|---:|---:|
| Unchanged passing | 1,485/1,488 | 1,488/1,488 | 1,488/1,488 |
| Loading/discharge name exchanges caught | 1,450/1,456 | 1,451/1,458 | 1,438/1,457 |
| Shipper/consignee name exchanges caught | 1,433/1,440 | 1,438/1,440 | 1,435/1,446 |
| Gross edits caught under supplied probe | 945/945 | 936/937 | 928/928 |
| Payment heading exchanges caught | 620/626 | 619/627 | 608/617 |

All Phase 4 reported after-values reproduce. The three newly rejected records had two port and one party objections. Previous exposure to these samples and the fact C and D already passed this gate mean retention here cannot estimate false rejections on new raw data.

The before/after comparison uses different interventions. Phase 4's old party test exchanged objects including identifiers. The new one exchanges names. The earlier gross test required a unique numeral under the configured print convention. The new regex excludes many unit-adjacent and European forms, then alters a matching number in **every** matching OCR region. In Phase 4 it touched 1 region in 514, 2 in 429 and 3 in 2 cases. In C and D it touched multiple regions in 440/937 and 439/928. The new heading matcher permits currency suffixes. The overall improvements are supported, but those exact percentage changes are not paired estimates.

## The most actionable realism difference

The report's `scratch/probe_optb_gap.py` measures the first package quantity somewhere on page one, gross weight rounded to an integer, HS digits in all concatenated digits, and only the first eight normalized characters per mark. I measured entire marks on the first goods item. Normalize to lowercase ASCII alphanumerics. Count a mark as isolated if any OCR region equals it, contained if any region includes it, and spatially present if the full whitespace-normalized text appears in a production page or column stream.

| Population | Isolated | Contained | Full spatial string | Isolated, length 9–16 alphanumerics |
|---|---:|---:|---:|---:|
| C | 1,100/2,007 | 1,570/2,007 | 2,002/2,007 | 612/964 |
| D | 1,041/1,994 | 1,566/1,994 | 1,991/1,994 | 559/952 |
| R37 Option B | 1,740/2,097 | 1,810/2,097 | 2,096/2,097 | 902/990 |
| Validation | 69/81 | 70/81 | 80/81 | 31/34 |
| Extension | 117/119 | 117/119 | 119/119 | 63/63 |

Most mark content is available. The task of recovering boundaries changes substantially. Median normalized mark lengths are 13, 13, 12, 11 and 10 respectively. Within the 9–16 stratum D isolates 58.7% versus 91.1% for Option B and all 63 extension marks. Within bills with just one mark, D isolates 238/458, Option B 405/468 and extension 27/28. These counts describe the available sample. Marks on one document are correlated.

I located a specific source. `clerk.py:3719,3773–3807` supplies newlines in normal columns but joins marks with slashes after a MARKS & NOS. heading in the alternative full-width representation. Lines 2223–2295 check required columns and lines 2421 onward use full-width text if column placement failed. Among marks lacking an isolated occurrence, 277 C and 320 D marks shared a region with at least one other distinct normalized mark. In all 277 and 320 cases a slash separated the matched values. The same region contained the normalized heading in 251 and 293 cases. Only two Option B marks and no validation or extension marks met even the shared-region condition. This is a strong reason to instrument which placement path runs, preserve independent lines when feasible in the full-width path, and retain a natural subset of genuinely grouped marks. Measure per-mark boundaries and packet yield on paired seeds. Changing all authentic combined marks to isolated ones would overfit a small reference.

## What the checks still allow

The following values count **surviving** deliberate errors. For target changes I used the first eligible item/pair per document, then the production evidence, canonicalization and leaf checks on the aligned target. This table is a screen. Replaying all earlier gates can remove additional errors. First 12 survivors per arm in the package, net/gross, address and typed-ID rows also survived a separate raw-target replay through alignment, verbatim, evidence, canonicalization and leaf checks and changed scored facts. The owner-ID test lost one of its first 12 C cases to a separate semantic check.

| Alteration | C | D |
|---|---:|---:|
| Replace aggregate package quantity with unequal existing split quantity | 567/567 | 570/570 |
| Increase aggregate package quantity by one | 602/1,369 | 581/1,371 |
| Exchange unequal same-unit gross and net | 383/396 | 385/394 |
| Exchange entire shipper and consignee ID arrays | 160/866 | 160/859 |
| Swap ID types within a party | 43/298 | 47/298 |
| Exchange shipper and consignee addresses alone | 1,329/1,329 | 1,336/1,336 |
| Swap two split quantities | 0/368 | 0/365 |
| Exchange seal lists | 0/560 | 0/562 |
| Exchange different equipment size/type pairs | 1/82 | 1/82 |
| Change more than one original to one | 7/813 | 6/796 |
| Flip prepaid/collect in the target | 64/1,274 | 65/1,266 |

### Totals, quantities and marks

`evidence_gate.py:780–791` binds split quantities to equipment row bands. The aggregate package check at `scripts/run_pillar1_validation_batch.py:91–92,1475–1485,1606–1607` accepts a normalized substring anywhere, including inside another number. Of the +1 survivors, 326 C and 319 D lacked even a standalone matching integer. In untouched records the first package integer appears as a bounded integer in 1,369/1,369 C and 1,370/1,371 D. The remaining D example has the numerical value under a broader interpretation and an equal split sum.

For a stricter OCR challenge I required exactly one standalone occurrence, no additional numeric occurrence glued to a following unit, and no exact number anywhere after changing its final digit under either US or European interpretation. The complete alignment-to-leaf replay still accepted unchanged targets in 63/202 C and 62/202 D. Even restricting to no numeric splits and a region starting in that amount followed by text, 28/70 C and 23/61 D passed. Compare totals against the correct entered package tier and exact OCR numeral. Do not universally require a sum. In the nested-different mode 9 C and 8 D examples with at least two splits have unequal sums.

`post_ocr_align.py:605–619` allows individually located whitespace tokens if the full string is absent. Reversing the words of one mark into a sequence absent from every normalized production spatial stream survived verbatim, evidence, canonicalization and leaf checks in 634/634 C and 626/626 D cases. All first 20 in each remained altered after realignment of the mutated saved targets. The rarity of missing intact spatial strings in the untouched data argues for validating ordered spans with explicit exceptions for interleaving.

### Measures, aliases and over-rejection

All 1,433 gross values in each set, 398/396 net and 920/921 volumes have exact numeric tokens somewhere under either locale interpretation. No untouched same-unit net exceeds gross. The counterfactual net/gross result therefore identifies missing relationship checks, without establishing widespread wrong labels.

With a unique original gross value under the declared convention, 14/730 C and 13/736 D final-digit changes passed. Every miss was European, 14/52 and 13/52 in that subset. No exact numeral remained. All 27 matched the US view's prefix before the decimal comma at `evidence_gate.py:364–423`. A standalone fixture `1234,01 KG` incorrectly witnesses 1234 while `1234.01 KG` does not. Leading significant-digit mutations were all detected.

The largest first evidence rejection was missing equipment size/type, 59 C and 62 D in the visited base manifests. In 53 and 57 there was no other evidence or leaf objection. Only 19 seeds shared this objection. Those counts are diagnostic candidates and do not justify blanket recovery. The generator and checker disagree even before OCR. I tested all 86 weighted display forms, 18 compact forms and 56 distinct per-class prefix forms sampled over 100 fixed seeds per class. Twelve prefix forms failed their own verifier, including RE, PL, PC, BU and spaced 45 H5/H6 forms. Exact generated but unsupported forms 40 RE and 40 PL appeared on corresponding equipment pages of rejected C examples and 40 RE on D. The compact map also emits the same 40'HI for two insulated heights. Validate the intended convention before accepting ambiguous forms.

The reverse error is that the standard-height regex can match just the DRY prefix of DRY 9'6 or DRY HI-CUBE. Every successful downgrade on the single general-purpose high-cube subset showed one of these longer captions, 86/372 C and 81/379 D on base inputs. The full D count including top-up is 82/380. I checked the first 15 survivors per arm through raw-target alignment and the other gates.

A narrow in-memory test disallowed matches cutting a decimal comma and stopped standard-height DRY before high-cube or bulk continuations. All 2,976 untouched examples passed. The narrowed checks caught all 730 C and 736 D gross challenges and all 372 C and 380 D downgraded single-box controls including D's top-up. This is a bounded regression experiment. It does not settle every ambiguous thousands separator or justify changing production silently.

## Reproduction

Scripts and logs are in the private gates directory. Run from repository root with the training interpreter, repository root, src, scripts and synthesis site-packages on PYTHONPATH. Export A, C and E for `artifacts/flow_v8/stage3_phase4_r35_1488`, `artifacts/flow_v8/stage3_phase5_r35_1488` and `artifacts/flow_v8/stage3_v8_1_r35_1488`. Replay controls uses B set to each of A, C and E in turn. Use single-thread BLAS, CUDA disabled and bytecode off. Inputs were read locally. Outputs are aggregate counts only.

- `replaycontrols.py` mirrors the supplied control script with path and edit multiplicity instrumentation. `library.py` extends the prior Phase 4 probes.
- `challenge.py`, `natural.py`, `marks.py`, `marklength.py` and `markdelim.py` cover mutations, natural support, spatial streams and line packing.
- `sizing.py`, `fidelity.py`, `euro.py` and `narrow.py` cover source compatibility, negative controls and offline variations. Use `narrow2.log` for the final paired comparison.
- C and D SHA-256 values match the reported `f2843f5482d64197e909271094b327fd6e529df039dda8d9c882787761a7652d` and `e8fcc08d31734ebd162322d144637e2dd3b2dfe65e4b0e41b371fc5f29e3b209`. Evidence gate SHA-256 `679733818e8d453ec0f6c895367eb49139b4c857f5a3c1868e1995c91b1d843f`. Clerk SHA-256 `1e9307719b4637ab9f603b8fcaa89c4371d9f157bc326afafb3b73116a69a581`.
