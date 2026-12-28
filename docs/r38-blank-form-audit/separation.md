# Does the same form stay the same when the shipment changes?

28 December 2026 · [Intervention counts](separation.json) · [Units and ledger tests](terms.json) · [Direct evidence from the current panel](current.json) · [Blank comparisons](../../artifacts/flow_v8/r38_blank_form_audit_20261228/index.html#036-agent)

**The same paper can lose a caption and change its signature when a party is omitted.** I could eliminate all observed delivery-agent changes with two controlled interventions, without moving any compartment or changing any learned weights. The intervention is an explanation. It is intentionally absent from the product. A production generator should have no reason to access the removed party or the original RNG state.

## What must remain fixed

It is reasonable for a shipment to influence **selection** among editions. A designer can request a container schedule, a monetary grid or a metric edition. It is also reasonable for a dynamically composed bill to add a heading during completion. The issue here is the definition of the particular product under test. Once a blank has been selected, the unfilled version, its column meanings and its available writing area should be independently recoverable. An entry-specific heading belongs on a separate overlay if it can appear or disappear at that point. A different edition should have a different identity.

The [polished path](../../scripts/clerk_v2_stage23_certify.py#L500) creates a written packet with v5 and takes its blank. The [wiring study](wiring.md) established that the two newer writers preserve those cover objects. I tested **how they got there**.

* On the [150-request panel](../r38-layer1-qualification/panel.md), I used all 450 selected packets, with three generators per request. On the [current 100](../../artifacts/flow_v8/clerk_v2/cert_l1c_combined_100/synthetic/stage23_generate_summary.json), I used the exact recovered polished v5 bundles. These are separate panels. The first 450 have only 150 independent input scenarios.
* Run the existing [cover path](../../src/document_ocr/synthesis/flow_v8/clerk.py#L2835) through the last cover rerender. Capture the static spec on each pass. Compare the full page dataclass against the archived or reproduced blank, including coordinates, text, typography, rectangles, rules and metadata. **550/550 original controls matched exactly.** Compare per-region strings after joining lines and normalizing whitespace separately. A difference in words includes case changes.
* Change one target input, retaining the packet, carrier, edition, seed, scenario options and print configuration. Rebuild the packet request and require exact equality, including layout conditions and requested sheets. Run task canonicalization and the normal validation in the cover path. There were no schema or rendering failures for the listed comparisons. These are dependency probes. They do not claim new coherent manifests, freight transactions or variants suitable for training. In particular a measurement conversion changes just the first declaration and leaves any distributed equipment measurements alone.
* Intercept the prefix before processing later sheets. This isolates what the pure front depends on. No behavior of a proposed new writer is being estimated. Rejected or revised downstream entries are irrelevant to this test.

## Interventions

Counts are covers where **any** static object changed, then the subset with changed text, divided by applicable covers. The cargo description was extended by four sentences. The short and long identifiers also test assigning an identifier if there was none.

| Input intervention | Prior three arms, any / wording / eligible | Current 100, any / wording / eligible |
|---|---:|---:|
| First pass versus last pass on covers rerendered for the same target | 0 / 0 / 116 | 0 / 0 / 23 |
| Long shipper name | 0 / 0 / 450 | 0 / 0 / 100 |
| Replace named vessel | 0 / 0 / 441 | 0 / 0 / 96 |
| Extend goods description | 0 / 0 / 447 | 0 / 0 / 100 |
| Short bill identifier | 0 / 0 / 450 | 0 / 0 / 100 |
| Long bill identifier | 2 / 0 / 450 | 0 / 0 / 100 |
| Remove booking reference | 11 / 2 / 252 | 0 / 0 / 61 |
| Remove transshipment port | 19 / 19 / 45 | 4 / 4 / 11 |
| Remove delivery agent | 156 / 152 / 234 | 27 / 27 / 48 |
| Convert first declared gross weight and its unit | 120 / 120 / 432 | 34 / 34 / 99 |
| Switch prepaid and collect on applicable monetary grids | 0 / 0 / 174 | 0 / 0 / 42 |

The long goods intervention switched the equipment disclosure mode 151 and 26 times. Even then the blanks were identical. The existing [fixed cover print seed across retries](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4636) is useful. A fixed seed alone cannot isolate conditional use of that stream. No contact deletion changed a rule or rectangle.

## Controlled isolation of the contact effect

The [party formatter](../../src/document_ocr/synthesis/flow_v8/clerk.py#L3217) and other entry decisions use a shared stream before the [signature choice](../../src/document_ocr/synthesis/flow_v8/clerk.py#L3658). Without an agent that stream was in a different state at this boundary on every applicable example. The chosen carrier-specific signature can replace stationery. Separately, when there is no payload for a delivery compartment, the [caption branch](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5229) suppresses its heading with nominal probability .86. I preserved each original decision in isolation and together. Rewinding restores the original random state immediately before signature generation, including its effect on later consumers. Holding occupancy restores only the truth value used for the empty delivery caption.

| Trial after omission | Any changed, prior / current | Signature wording changed | Delivery heading changed |
|---|---:|---:|---:|
| Existing path | 156 / 27 | 106 / 22 | 76 / 9 |
| Restore stream at signature | 86 / 9 | 0 / 0 | 76 / 9 |
| Hold empty-caption decision | 111 / 22 | 106 / 22 | 0 / 0 |
| Both | **0 / 0** | **0 / 0** | **0 / 0** |

One cover can have both symptoms. The signature counts in the table are per cover. The initial prior-panel count of 125 changed signature **regions** includes covers with multiple signatures. Among the 150 covers with a delivery compartment in the original 450, assigned slots had visible prompts on 88/88 qualifying covers versus 9/62 without assignment. On the new 100 these figures are 9/9 versus 1/13. The latter panel has ten with a target agent and a cover slot. One lacks the assignment. A classifier could use disappearance of a prompt as evidence of absence. This experiment establishes availability of the cue, without attributing an extractor error to it.

[Case 036](../../artifacts/flow_v8/r38_blank_form_audit_20261228/index.html#036-agent) loses the upper-right agent prompt and changes the lower-right signature wording. [Case 039](../../artifacts/flow_v8/r38_blank_form_audit_20261228/index.html#039-agent) loses just a heading. An outline is a viewer annotation. Both PNGs are the original renderer output for that intervention.

## Other dependencies need explicit decisions

* All 23 wording changes on removing a port were in [other route boxes](../../src/document_ocr/synthesis/flow_v8/clerk.py#L3490). The [booking override](../../src/document_ocr/synthesis/flow_v8/clerk.py#L3323) can use a reference or route box. Promote an intended transshipment slot to a form purpose, or keep the printed prompt with the variable mention. Do not have a supposedly permanent heading toggle because an entry is missing.
* All 154 weight changes were in the [cargo heading](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4297). [Case 000](../../artifacts/flow_v8/r38_blank_form_audit_20261228/index.html#000-unit) illustrates a meaningful compatibility decision. The form may fix a unit, leave it for the value, or provide an explicit alternate edition. Preserve the existing supported unit and ownership checks. Simply dropping units would create an ambiguity wherever numbers depend on the heading.
* The payment flip provided no evidence of a cover change in that trial. [Differences between proposed and delivered grid plans](tables.md) are measured separately. The two facts can coexist.
* The small identifier geometry effect is consistent with the [inline fit decision](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5361). I did not isolate every instruction responsible for those two examples. Test long identifiers separately before declaring that path independent.

## Acceptance test for the boundary

Construct one edition and render it before a target is available. Serialize the static page and an ownership record of its printed lines, table tracks, reservations and surface rules. Reload, validate, and hash the ordered objects. Apply every applicable counterfactual and vary the writer, retries and worker schedule. The same chosen edition must retain identical objects. Allow differences only in an explicit overlay or a recorded new edition. Compare actual rasterized blank images under a pinned renderer and a common capture configuration. Also require correct scaling of real units and no loss of full captions in the structured export. Deliberately test real blank slots with prompts, open write-in areas, legitimate duplicate roles and sheets with no delivery provision. Preserve those distinctions.

Private reproduction files are under `~/.local/share/documentparsing/checkpoints/r38-blank-form-audit`. `replay.py` with `150 4` and `replay_recent.py` with `100 4` run the paired probes. `tally.py`, `causal.py` and `aggregate.py` produce the contact table. `tmore.py` and `legal.py` add the units and payment cases. The causal check took 5.05 seconds wall time and 729,620 KiB peak reported RSS with four CPU workers. These are diagnostic timings. No modified source was installed.
