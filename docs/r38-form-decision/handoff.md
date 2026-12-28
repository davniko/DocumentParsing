# What space and instructions reach the consumer of a blank form?

28 December 2026 · [Measurements](handoff.json) · [Earlier blank comparison](../r38-blank-form-audit/panel.md) · [Source-table evidence](../r38-blank-form-audit/tables.md)

> **Version update.** [The later integration replay](replication.md#new-rider-path-is-connected) supersedes the wiring and exception status. This appendix preserves the earlier controlled comparison.

**Preserve the resolved print decisions and send those to the next layer.** The current adapter independently guesses where some rules and labels belong after typesetting. In 84 of 358 delivered monetary grids it reports effectively **zero** vertical space below the header. The printed grids all have space for at least two row heights at the tested small size. This is a deterministic interface failure. Correcting it requires no new layout training.

## Scope and reproducibility

I measured 797 delivered blank fronts. Current, Depth and Local are the matched 100-request comparison, with the original Local 097 failure retained in the denominator. The earlier Release, Depth and Local panels use a different matched 150 requests each. Step 1 is the new 48. The denominators describe system outputs, including paired observations. Pooling does not create 797 independent samples. Step 1 and Current share 48 case IDs but zero matching targets for those IDs. A bare case ID cannot identify a run.

The current [adapter](../../src/document_ocr/synthesis/flow_v8/clerk_v2/synthetic_adapter.py#L497) was pinned at SHA-256 prefix `87b24094b4`, executor `289327b397`, auditor `3f4e721b53`, empirical planner `b11ae5d293` and old writer `bd07a9ff06`. The current adapter accepts separate legal sheets. Only cover geometry and summaries are assessed here. The Step 1 diagnostic below passes the actual legal pages too.

I replayed the cover part of the existing writer in an isolated process, using the original selections and inputs. I instrumented [the title emitter](../../src/document_ocr/synthesis/flow_v8/renderer.py#L1888) at successful fit time to retain each final column's authoritative role, owner, band and line identity. I selected the final cover attempt and required object equality with the archived blank. **797/797 matched** including all text, rules and rectangles. The writer currently requires a shipment to reproduce those decisions. All table and space evaluations below inspect only static blank objects and the exported geometry. No shipment entries were used as evidence for field capacity.

I built an in-memory JSON representation from the final blank, related emission records and resolved plan. I serialized it, read it back, reconstructed each page, and compared the uncompressed PDF drawing command stream at the original scale. **797/797 streams matched byte for byte.** There were 37,330 static lines and 28,739 rules. Every static line belonged exactly once to an occurrence or explicit page-level group. All 5,460 column titles reconstructed from their recorded line IDs. I preserved every static word. The comparison tests faithful transport of existing decisions. It does not repair errors in what the page says or certify a standalone form generator.

## 1. Freight space disappears during export

| Delivered panel | Grids | No usable depth as exported | At least two row heights from true band | Row slots before → after |
|---|---:|---:|---:|---:|
| Current | 47 | 11 | 47 | 380 → 427 |
| Depth | 47 | 13 | 47 | 329 → 386 |
| Local | 46 | 17 | 46 | 333 → 398 |
| Step 1 | 23 | 6 | 23 | 237 → 265 |
| Earlier Release | 65 | 8 | 65 | 634 → 672 |
| Earlier Depth | 65 | 13 | 65 | 543 → 600 |
| Earlier Local | 65 | 16 | 65 | 533 → 610 |
| Total | 358 | 84 | 358 | 2,989 → 3,358 |

The [monetary layout](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5138) knows the exact owner and header cut. The [consumer](../../src/document_ocr/synthesis/flow_v8/clerk_v2/synthetic_adapter.py#L590) instead takes the lowest sufficiently wide horizontal rule from .004 to .08 page heights below the compartment top, even if it is the bottom edge or belongs to the next compartment. It then clamps the result to the box. Current 001 has a 52.04 pt box and a 13.53 pt header. Its 38.51 pt body is exposed as zero. Depth 001 includes a still later qualifying line about 54.59 pt below the top of a 30.30 pt box.

**Causal control.** Keeping the original owner fixed, I removed only candidate rules at or beyond the lower boundary from a temporary copy used by the adapter. I allowed .0025 for the resolver's documented snapping. All **83/83** affected correct-owner cases recovered positive depth. The other **274/274** correct-owner cases retained their original depth within .01 pt. This is an isolation experiment. Do not remove any actual border. Twelve positive cases also start too early relative to the emitted band, including unruled layouts where visible text alone does not define the intended cut.

**Local 092 has another problem.** The adapter picks the first freight occurrence, R22. The actual grid is R25. Five exported titles differ and six column right edges differ by over .01 pt on Local. Forty-five secondary freight compartments occur across all panels. Carry the delivered grid owner and retain other payment panels as separate occurrences. Do not infer the owner from ordering.

The table uses less than .01 pt gross remaining depth for the zero test. For row slots I subtracted 2.2 pt above and 2 below, used 6.2 pt type, 1.04 times the type size for the first line and 1.15 for the pitch, following [the small ledger setting](../../src/document_ocr/synthesis/flow_v8/clerk_v2/executor.py#L835). There were no losses at two-row support. Row slots do not certify horizontal fit, reconciliation or an arbitrary ledger length. In particular a total plus one detail row can fit vertically without all detailed charges fitting. Require an explicit overflow or regrouping outcome before printing.

## 2. Headings, divider status and functions

* 155/797 cargo rows expose a different title. Of those, 150 contain a spanning notice and five have only length loss. Step 1 has 11/48 affected. The [earlier banner ablation](../r38-blank-form-audit/tables.md) localized the mechanism. Exact emission records recover every title without touching the notice. Six monetary titles differ across all panels, including the five on Local 092 and one earlier truncation.
* The 3,592 cargo columns include 627 marks/container, 170 marks/packages/description and 57 weight/measurement tracks. The current [role conversion](../../src/document_ocr/synthesis/flow_v8/clerk_v2/synthetic_adapter.py#L40) projects each to one hint. The [empirical planner](../../src/document_ocr/synthesis/flow_v8/clerk_v2/empirical_clerk.py#L540) fills in positions such as the last track for missing measurement. This can happen to place a value correctly. Retain the source function and its allowed set, then bind each printed cue and permitted unit to its actual subfunction. The diagnostic set expands those three named combinations. It cannot certify which additional functions a vague heading permits.
* The cargo summary reports 2,089 planned body cuts that are absent from static ink. Those are conditional rules [drawn later around spans](../../src/document_ocr/synthesis/flow_v8/clerk_v2/executor.py#L1260). They have value as obligations. They must be distinct from physical barriers. The freight geometry also asserts 97 interior cuts without a matching static body stroke.
* Among 15,316 ordinary summary fields the consumer disagrees with visible side presence on 959 and with even the binary “any border” on 249. There are 488 partially covered sides counted once per affected field. I reconstructed the exact snapped boundaries, then intersected final rule spans with each side. All page rectangle borders were off in this panel. For other printers include their sides too. The [resolver](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L1137) can act on a neighbor's request. The adapter maps an isolated proposal's flags to borders instead.

## 3. Ordinary fields need more than one line count

| Panel | Ordinary fields excluding pagination | No nominal line | No minimum line | Nominally possible only beside caption, omitted as option |
|---|---:|---:|---:|---:|
| Current | 1,864 | 32 | 8 | 85 |
| Depth | 1,861 | 25 | 8 | 92 |
| Local | 1,841 | 32 | 11 | 107 |
| Step 1 | 926 | 16 | 8 | 68 |
| All seven panels | 14,995 | 276 | 88 | 862 |

The [summary](../../src/document_ocr/synthesis/flow_v8/clerk_v2/schema.py#L81) always reports at least one line. The adapter also uses allocated caption width, which can extend far beyond the type. I measured advances, ascents and descents with the [actual PDF positioning routine](../../src/document_ocr/synthesis/vector_pdf/schema.py#L136), including alignment and quantized scale. I tested two mutually exclusive blank intervals. The first is below all caption ink with 3 pt side padding and 1.8 pt top and bottom padding. The second requires left-aligned text and begins 4 pt beyond the printed advance with 3 pt right padding. It requires the [executor's](../../src/document_ocr/synthesis/flow_v8/clerk_v2/executor.py#L316) 38 pt nominal or 28 pt compact clearance. I used 7.8 pt, 1.18 pitch and 5.6 pt, 1.04 pitch respectively. The full first line takes 1.02 times the font. I required room for at least one Courier cell and checked the full proposed rectangle against all static text extents and stroke thicknesses. Neither the 26,578 nominal nor 27,750 small-size candidate rectangles intersected an obstacle. These geometric options still need content-specific checks. Ink advances are typographic estimates and side bearings still need raster checks.

Current 000 R03 has just 5.63 pt below its SCAC caption but 39.75 pt to the right after padding. The latter supports eight nominal monospaced glyphs. The adapter does not offer that choice. None of the 862 similar opportunities met the executor's existing automatic inline rescue as encoded. In contrast, Depth 022 R05 has just 4.54 pt below the bill number caption and 13.13 pt beside it. Local 022 is tighter still. A one-point vertical clearance sensitivity test opens one small slot in 68/88 constrained fields without a rectangle collision. This leaves 20 constrained and does not establish that reducing clearance is visually desirable. Resolve required shortfalls by fitting a verified compact caption, reallocating space, or declining that use. Never invent capacity from a minimum bound. Actual entry width and required line count remain payload-specific.

The adapter omits 43/22,147 source compartments by size. None contained static text. The omitted roles include seven declared values, four totals, a document title and a place of issue. Of the retained ordinary fields, 350 lack caption text, including 91 delivery agents. Unlabelled space may be deliberate. Preserve its status and verify any permissible use independently. Exact ordinary caption text matched where exported. Of 321 page-number fields, 39 are additional occurrences on already represented covers. The [executor](../../src/document_ocr/synthesis/flow_v8/clerk_v2/executor.py#L805) remembers only the last. Store every intended placement and its repetition policy, with numbering deferred to final pagination.

## 4. Step 1 case 009 failed after the blank was built

Both 47-case caches lack 009. A separate local empirical planning and pre-audit replay reproduced every cached plan and verdict. The missing case alone raised a TypeError. The [verified gross mass check](../../src/document_ocr/synthesis/flow_v8/clerk_v2/auditor.py#L925) omitted required argument `header_unit_witnessed`. The [existing downstream check](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L1793) explicitly supplies false and requires an inline unit. The [experiment loop](../../scripts/clerk_v2_stage23_certify.py#L292) turns an exception into an unrendered case with no saved plan.

In a temporary copy I supplied that same false argument. All 48 empirical audits ran, 009 passed with zero errors and reported recall 1.0, and all 47 prior decisions remained unchanged. This establishes the empirical cause. I did not rerun paid inference or recover the missing model response. Both arms share the same vulnerable check.

A further control showed that an unrelated next line can falsely prove a unit. The helper correctly handled an exact kilogram example, an absent unit, wrong unit and wrong value in isolation. It also accepted a value explicitly in pounds followed by a different net weight in kilograms as evidence for the original value in kilograms. Require the exact measure and unit on the same owned entry. For OCR splits allow a compatible standalone unit in the same track when no conflicting unit is present. The [goods audit](../../src/document_ocr/synthesis/flow_v8/clerk_v2/auditor.py#L1027) also pools header units across all columns. Bind unit evidence to the exact heading and quantity instead.

## Contract and safeguards

Freeze one edition ID from the actual serialized print content and its versioned semantic manifest. Keep proposal and final edition IDs separate. Use page, occurrence and line IDs throughout. Record table owner, track boundaries, full titles, spanning qualifications, combined functions, units, actual strokes and conditional rules. Include per-mode free rectangles in physical units, margins, typography, obstacles and deferred obligations. Keep explicitly unavailable cells in the inventory. Send those same facts to the planner, renderer and evaluator. Reject unresolved ownership, missing mandatory bands or changed static content with a typed case record. Keep the unmodified paper when declining a particular use. Cache by edition, target and execution settings and persist failures before continuing.

The private reproduction folder is `~/.local/share/documentparsing/checkpoints/r38-form-decision/handoff`. Run instrument, analysis, support, solve, repaired and export in order with the shared base module. The private environment variables H, C, R and X point to that folder, the earlier blank-audit tables folder, the qualification archive and the flow_v8 artifacts root respectively. The 749-case instrumented replay took 7.37 seconds plus a separate 48-case pass. Serialization and analysis on 797 took 6.75 seconds with 723,760 KiB peak RSS. The obstacle test took 4.98 seconds with 723,596 KiB peak RSS. These are offline checks on one CPU thread. No production edits, new OCR, model training or paid calls were made. The JSON reports explicit counts per arm, plus pooled results. Missing counter entries are zero. Width and line estimates apply only to the declared test faces and settings.
