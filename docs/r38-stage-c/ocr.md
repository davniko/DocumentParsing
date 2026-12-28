# Stage C · What survives rendering and OCR?

[Open the paired synthetic cover gallery](../../artifacts/flow_v8/r38_stage_c_20261227/index.html) · [Aggregate measurements](ocr.json) · [Placement procedure](placement.md)

The gallery contains synthetic material only. Open either image to see the original resolution. Selection uses the first common ID of each scan profile and paired outcome. That makes rare failures easy to compare and deliberately changes the mix. A packet can fail on a continuation sheet even if its cover looks fine.

## Recovered layouts tested independently

The original 255 Mode A requests produced two raw attempts each. I took the first newly eligible attempt for every ID for which the old notify/route objection was the only physical reason for rejection and shipment conservation succeeded. There were 48 draws on 43 distinct requests. I used the original scenario, issuer, planned secondary pages, scan profile, DPI and seed. All 43 shipment digests agreed with the original selected packets and all 43 cover image hashes differed. Both arms include all pages in the decision.

* The 43 recovered packets contained 94 pages. Eight used an extra sheet. **30 passed** the ordinary OCR, post-alignment and evidence checks. Two valid readings resumed from the earlier GPU process. All other pages were processed with the same pinned Paddle GPU environment. An interrupted CPU attempt was discarded and contributed no readings.
* Among the prior selected packets for these same requests, 32 passed. Both alternatives passed on 25 requests, only the newly allowed layout passed on five, only the earlier selection passed on seven and neither passed on six. Median cover region counts were 99 for the earlier selection and 96 for the recovered layouts.
* This is a **candidate utility** test. One arm is the archived selection after the original proposal budget. The other is an early recovered draw. Counting the five new successes on top of the original total would assume an OCR-aware search policy with extra attempts. Replacing the earlier selection indiscriminately would have lost seven successes. The genuine fix is to allow a valid adjacent column to compete.

## Paired first-attempt challenge

Before evaluating the rendered outcomes, sort the 255 Mode A IDs by the SHA-256 digest of the UTF-8 bytes of `topology-ocr-20261227|` followed by the packet ID and take the first 85. This gives 15 sparse, 54 medium and 16 dense requests. Use attempt one only, with the original release topology or the seed 41, 1,200-update count-and-depth model under the three-prose policy. Add the owner-state intervention on exactly the same requests. Use the same Flow v8.3 model for all three. Check the original style, freight state, requested density, geometry noise seed and attempt number for equality. Hold the same shipment, issuer, scan, DPI and ordinary 24-step placement procedure. On common rendered IDs, verify the normalized target intent digests and rendering controls directly. Failure before rendering stays in the denominator.

The ordinary [dataset builder](../../scripts/build_flow_v8_stage3_dataset.py) records a pre-OCR carrier flag. Its diagnostic count and the stricter placement metric differ slightly. Here we render every first draw that can be printed and conserves its facts, then run the ordinary full packet evidence checks. The release and owner-state arms each have one flagged case, the same request. Neither passed downstream. Subtracting the flagged packets earlier leaves all final counts unchanged. A direct trace of the [carrier check](../../src/document_ocr/synthesis/flow_v8/clerk.py) on those examples showed that the pattern starts at a generic “Signed for the Carrier at the place and date of issue” clause, scans across text and can match later shipping terminology. Treat this signal as a prompt to inspect the actual name and ownership. It cannot itself prove the presence of a carrier name.

| Of 85 requests | Release | Count and depth | Also outstanding owners |
|---|---:|---:|---:|
| Rendered | 64 | 52 | 60 |
| Pages processed | 146 | 117 | 148 |
| Rendered with a matching requested density | 48 | 52 | 60 |
| Rendered with extra sheets | 19 | 16 | 24 |
| Passed after OCR | 52 | 45 | 47 |
| Passed after OCR with requested density | 37 | 45 | 47 |
| Passed, matching density, only planned sheets | 26 | 32 | 27 |
| Sparse matched and passed out of 15 | 3 | 7 | 7 |
| Medium matched and passed out of 54 | 32 | 35 | 33 |
| Dense matched and passed out of 16 | 2 | 3 | 7 |

**What caused the apparent reversal?** The release produces more renderable candidates on this seed and more acceptable packets regardless of requested density. Many miss the intended regime. The controlled models produce fewer candidates and fulfill the density request much more consistently. On the 40 requests where both release and depth reached rendering, 33 passed both, three passed only depth, two passed only release and two failed both. The corresponding 45 requests common to release and owner gave 34, four, three and four. The difference in survival of *shared* printable cases is small. The larger differences arise before OCR and from which forms enter that comparison.

Including all original requests, the depth arm wins 16 and loses eight against release on the combined outcome. The owner arm wins 19 and loses nine. A descriptive two-sided exact sign test on discordant pairs gives .152 and .087 respectively. Without the density requirement the wins and losses are 12 versus 19 and 13 versus 18. These are exploratory tests on a single fitted seed, nested within a reused development panel. The paired evidence does not establish a superior training population. The absolute yields are also different from a full production campaign with multiple attempts, issuer selection after generation and resampling.

## A defect visible in a nominally valid design

[Inspect this generated cover](../../artifacts/flow_v8/r38_stage_c_20261227/Depth_fv8_990001_00014.png) alongside [its owner-state counterpart](../../artifacts/flow_v8/r38_stage_c_20261227/Owners_fv8_990001_00014.png). In the depth example three blank areas beside the notify and routing block say **ONWARD INLAND ROUTING**. The pre-print record confirms three separate `other_route_box` regions with the same caption and no added content. The issue is already present in the blank design. The date near the bottom reads **SHIPPED ON BOARD ON BOARD** before its value. This latter problem combines a static prompt with an independently generated entry that includes its own cue.

There are two mechanisms here.

* The model may emit several broad regions with the same generic type. In [stationery lookup](../../src/document_ocr/synthesis/flow_v8/stationery.py) a region-specific caption takes precedence, then an optional compact variant and the role-level text. The [caption chooser](../../src/document_ocr/synthesis/flow_v8/clerk.py) intentionally preserves the issuer's name for a given field. Multiple generic areas can thus inherit the same name even if the historical form used distinct labels. Renaming them independently with synonyms would not recover the missing functions. The alternatives need evidence for different subtypes, occurrence identity and content, or a single shared grouping with subregions.
* The entry for a shipped-on-board stamp can include an on-board phrase even where the form supplies the same cue. That decision needs the actual visible prompt. The entry may still require an explicit cue when the date occurs in cargo prose or a genuinely unlabeled stamp. This diagnostic leaves the parallel Clerk work untouched.

I checked all conserved first draws before the independent carrier flag, across the releases and three seeds of the fixed capped arms. For each blank region, join its lines in order, normalize case and whitespace and compare the tuple of role and text. Count a page once if a nonempty string repeats across at least two distinct `other_ref_box`, `other_route_box` or `other_static_box` regions of the **same** type, and its filled lines equal its blank lines. Only names present in the source contribute. Count the on-board cue per stamp slot with that phrase in both the blank text and the remaining entry after removing the matching blank prefix. These are structural diagnostics, with legitimate repeated clauses possible.

| Generator | Printed first draws | At least two identical unchanged generic regions | At least three | Doubled on-board cue / stamp slots |
|---|---:|---:|---:|---:|
| Release | 190 | 25 | 8 | 35/100 |
| Direct | 570 | 96 | 35 | 68/235 |
| Count | 529 | 108 | 35 | 82/305 |
| Count and depth | 551 | 99 | 45 | 86/354 |
| Also outstanding owners | 593 | 98 | 37 | 86/358 |

The corresponding repeated-blank signal survives on four of the 52 release OCR passes, eight of 45 depth passes and seven of 47 owner passes. Blanket prohibition of repeated types would be a poor rule. Among 1,564 training fronts, 286 have at least two structural `other_static_box` fields, 232 multiple `other_ref_box` fields, 80 multiple `other_route_box` fields and 270 multiple signatures. Structural label uncertainty is substantial, including at least one explicitly unknown occupied field on 1,308 fronts. These counts establish repetition of the **type**, without establishing repeated use of the exact **same words**.

## Evidence integrity and reproduction

Private run root `~/.local/share/documentparsing/checkpoints/r38-stage-c`. The placement archives contain trusted local objects. Keep them private. The scripts `render.py`, `render_panel.py` and `render_owner.py` read the captures. They retain the normalized pre-print intent, visible locations, conservation and table receipts, write the vector PDF bytes in memory and invoke the same rasterizer. The [placement CLI](../../scripts/flow_v8_stage_c_placement.py) provides a reproducible check of the selection. The original Stage B campaign is documented [here](../r38-ab-20261227/replay.md). The trial manifests are under `ocr/{release,one-release,one-depth,one-owner}`. The [immutable content checks](../../scripts/audit_flow_v8_evidence.py) and the builder use the same unaltered profiles. Each OCR cache row must match document, page, image digest and dimensions. In the 85-request panel, 25 of the release pages reused exact image matches from the recovered arm, and neither new model reused OCR.

The four OCR and audit runs took 166, 256, 214 and 251 seconds respectively, with process peaks of 3,749,088, 3,772,876, 3,905,592 and 3,860,160 KiB. These timings include other GPU use and program startup. The recovered run resumed two completed pages. The [aggregate file](ocr.json) includes individual rejection categories and all mutation families. No diagnostic rows are added to extractor training.

| Accepted population | Valid answer mutations | Detected by relevant observation checks | Detected with the immutable intent |
|---|---:|---:|---:|
| Newly allowed | 250 | 221 | 250 |
| Release panel | 413 | 353 | 413 |
| Count and depth | 360 | 310 | 360 |
| Also outstanding owners | 374 | 324 | 374 |

The two rightmost columns are parallel checks of the **same** mutations. The receipt gives a strong guarantee against drift from the saved intent under these challenges. It cannot guarantee that the starting shipment or a localized visual association is realistic. OCR evidence alone missed some altered answers. Neither column measures extractor F1.
