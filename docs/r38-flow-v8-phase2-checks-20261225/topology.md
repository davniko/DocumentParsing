# Flow V8 topology and packet audit after Phase 2

[Back to the independent review](../r38-flow-v8-phase2-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

## What the comparison measures

I replayed the 168 scenario seeds and joined the two generated manifests and accepted OCR streams by pair index. Shipment targets, rendering options, typography, DPI, scan profiles and planned rider and legal flags matched. All 82 freight-grid requests persisted in both arms. Arm A mixed 144 learned and 24 compositional covers.

Arm B used 93 distinct effective covers in 52 isolation groups. The bank included 91 staged covers and two staged riders promoted to effective covers, each used twice. Seventy-five skeletons occurred twice. Only 26/168 uses had exact cargo counts and 6/82 grid uses had exact freight counts. The renderer also consumes proposals and substitutes missing structure. See run_phase2_benchmark.py lines 188–279 and renderer.py lines 900–938 and 986–1028.

Final styles differed in 79 pairs, recorded four-decimal aspect ratios in all 168 and page counts in 57. Replacement also affects rider style and aspect. The clerk can omit planned riders or create additional ones. Extra riders appeared in 15 versus 41 documents, yielding 273 versus 309 total pages. See packets.py lines 101–116 and clerk.py lines 3250–3310.

Both arms retained 151 pairs. Nine survived only in A, five only in B and three in neither. The descriptive exact paired test gives p = 0.424 under independent exchangeable discordances. Repeated groups limit this interpretation. This comparison cannot isolate the topology effect.

The benchmark legal-page regex agreed with final packet positions throughout accepted OCR. The middle-occupancy test counts any OCR region centered at 40–80% page height. It scored 21/61 and 39/94 rider pages. Among 151 common survivors the rates were 20/58 and 35/90. Only 48 pairs actually had riders on both sides. Comparing their first riders gives 17/48 and 19/48, with six A-only and eight B-only hits. A shipment-content metric and a controlled rider layout would answer a different and more specific question. See run_phase2_benchmark.py lines 923–951.

## Behavioral checks

Replaying the generation masks and complete validator on cached serializations admitted 603/3,299 pages, including 184/1,504 training covers and 8/91 validation covers. These are exact token sequences including unresolved labels. They do not measure feasibility of the underlying geometry. EOS closure and freight ownership checks worked. A fault injection exposed a remaining exhaustion branch. A valid decoded cover with both ports, both main parties, cargo and freight but no notify passes the topology validator. Supplying it on every attempt returns the rejected cover after 16 tries. This establishes reachability only. See grammar.py lines 453–633 and packets.py lines 233–249 and 290–337.

An independent one-thread CPU draw for each learned condition produced all 144 notify and required freight owners, 101 requested densities, 137 distinct tree signatures and nine training hits. Of 232 large subtree occurrences, 87 matched training. GPU draws may differ. The deterministic compositional replay met all 24 ownership checks and 17 densities, including zero of six sparse requests. All 24 trees were unseen and all 62 large motifs had training matches.

Replaying the 751 earlier retained compositional requests with current code took 36,110 candidate draws. All whole trees were distinct, all 1,691 large motifs matched training and seven cargo signatures occurred. Only 59/170 sparse requests succeeded. Density becomes optional after 150 tries, reached by 126 cases. Enumerating role-compatible cross-group tuples with attached cargo headers and weighting by the actual signature and donor sampling probabilities estimates a 60–75% risk of exhausting the sparse phase. One of the two six-column donors lacks attachment. Six columns account for about 0.31% of eligible candidate mass before density conditioning. Zero of 751 outputs had six columns. Sampling signature buckets alone gives no count guarantee. See compositional.py lines 242–247 and 273–317.

Require explicit exhaustion outcomes, report requested and effective density separately, and test feasible joint counts and densities before sampling. Separate packet-level retention from conditional rider quality and report group-aware uncertainty.

## Reproduction

From the repository root run bash /tmp/dec25v8new/topology/reproduce.sh with the original local benchmark scratch directory and artifacts/flow_v8 present. The private scripts replay the frozen model and existing records without rendering or OCR. Seven targeted tests passed, covering Stage 1 and Stage 3 EOS, freight, page counters and overflow. Code references are under src/document_ocr/synthesis/flow_v8 except the benchmark driver.
