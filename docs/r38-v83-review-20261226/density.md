# Why the cover still looks different

## The location gap is robust, its exact size depends on the panel

I independently recovered the corrected 4 × 4 residual in the [second external review](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/flow_v8_3_deep_realism_and_clerk_readiness_audit.md). The [companion JSON](../../artifacts/flow_v8/v8_3_clerk_v5_screen184/deep_realism_and_clerk_audit.json) contains an earlier axis interpretation in `cover_4x4_tv`. For example, the historical arm there says 24.61% upper right versus 22.54% using the corrected axes. In the stored descriptor the center index is `8 × x_bin + y_bin`. Square the first 64 entries, multiply by two and transpose before displaying y as rows. Total variation alone cannot expose a common transpose.

Real page/equipment weighting excluded the one unsupported 3+ page bill without equipment. The resulting synthetic minus real differences in percentage points are as follows.

| Page height | Left 25% | 25–50% | 50–75% | Right 25% |
|---|---:|---:|---:|---:|
| 0–25% | +0.25 | −0.18 | +1.72 | −0.46 |
| 25–50% | +1.59 | −0.43 | −2.88 | −1.89 |
| 50–75% | +2.64 | −1.82 | −1.77 | −0.43 |
| 75–100% | +2.81 | +1.67 | +0.29 | −1.11 |

The leftmost quarter carries 36.24% versus 28.96% real. The right half at 25–50% height carries 7.51% versus 12.28%. Full map TV is 10.97 points versus 5.64 for the donor arm and 2.25 for other historical real. But **46 of 148 real weights** land in the two one-page equipment strata where V8.3 has only seven and two bills. The effective count from the sum of squared normalized document weights is 69.4 out of 160. Using the [common 103 mix](inputs.md) gives 144.7 effective, 35.95% versus 28.83% left and a 3.66-point mid-right deficit. This alternative reverses the small V8.2→V8.3 change in TV from 10.70→10.97 to 11.15→10.30. The absolute gap is a better guide than the minor revision ranking. Even restricting each population to multipage cases, the left shares are 35.70% versus 29.21%.

## Is the solution longer descriptions?

The [earlier validation report](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/flow_v8_3_clerk_v5_validation_report.md) attributes low middle density to concise commodity descriptions. The actual median alphanumeric count of target goods descriptions is **52 synthetic versus 32 real**, with means 64.0 versus 50.5. Within each set the Pearson correlation with middle alphanumeric count is .060 and −.034. Real text can include more information than the schema captures. This check alone does not establish a cause.

I matched cover pairs without replacement by minimum-cost assignment. Both bills had to agree on single versus multipage, zero versus one versus multiple containers and have total alphanumeric target description length within ten. I maximized feasible pairs then minimized absolute length differences. For 98 pairs I measured whole OCR regions whose center was within 50–75% of cover height. These bands include adjacent static matter, charges and declarations. The resulting means were as follows.

| Per cover | Real | V8.3 | Real minus V8.3 |
|---|---:|---:|---:|
| Target description alphanumerics | 43.33 | 43.74 | −0.42 |
| Middle OCR regions | 24.10 | 24.68 | −0.58 |
| Middle alphanumerics | 675.36 | 401.66 | +273.69 |
| Digits | 69.86 | 68.00 | +1.86 |
| Lowercase letters | 347.88 | 139.39 | +208.49 |
| Uppercase letters | 257.61 | 194.28 | +63.34 |
| Sum of region widths in page widths | 4.50 | 3.34 | +1.16 |
| Alphanumerics in regions of 1–19 | 130.51 | 148.49 | −17.98 |
| In regions of 20–39 | 138.34 | 137.45 | +0.89 |
| In regions of 40–79 | 209.73 | 43.09 | +166.64 |
| In regions of 80+ | 196.78 | 72.63 | +124.14 |

A 5,000-draw paired bootstrap (seed 2026) gives +177 to +379 alphanumerics for the central 95%, versus −3.7 to +2.7 regions. It treats bills as independent and may understate uncertainty across carriers. Widening the matching allowance to 25 gives 101 pairs and +279. With that allowance the V8.2 gap is +157 in 100 pairs. The donor arm overshoots real by 197 in 147 pairs. Matched subsets vary. A push for universally longer declarations would repeat a different arm's error.

### Which text is sparse?

I uppercased and stripped nonalphanumerics, then marked positions covered by overlapping 12-character sequences inside the same OCR region. A sequence occurring in a string leaf of the bill's own target took precedence. Otherwise I counted recurrence on at least three covers in that source's 98 matched pages, searching all cover regions. I measured covered characters just in the middle band.

| Mean middle characters | Real | V8.3 |
|---|---:|---:|
| Overlaps a target literal | 35.29 | 52.08 |
| Recurrent and outside those literal hits | 389.65 | 203.84 |
| Remainder | 250.42 | 145.74 |

The recurrent deficit is 186 characters at length 12, 248 at length eight and 168 at length 16. Half the real covers (50/98) have an 80+ alphanumeric region here versus 22 synthetic. Among 173 long real regions, 127 include common transport terms such as carrier, shipper, goods, port or liability vocabulary under the exact dictionary in `decomp.py`. Repeated fragments involve shipper declarations, responsibility qualifications, unit references, discharge and receipt language. Repeated names, carrier concentration and OCR joins can also cause recurrence. Literal overlap misses transformations, short values and split readings. These are clues about long shared wording and line widths. They do not determine which clauses are legally required.

Inspect what is in and immediately below a cargo section on each form family. Measure preprinted area, required legends, optional shipment notices, description width, span across columns and OCR merging separately. Learn where long lines and short field fragments coexist. Avoid adding filler to the center of every page or extending descriptions beyond the actual disclosure.

## Is small cargo text the main reason for the dimensions gap?

I verified the low-height bin in the [encoder](../../src/document_ocr/training/spatial_alignment.py#L102). Zero-based bin two is normalized height approximately 0.00316 to 0.00562 of a page. At 2,500 pixels tall that is roughly 8–14 pixels. It measures **token mass in recognized regions**, with equal document weights. Counts of fonts or boxes would have different denominators. Of 160 V8.3 covers, 68 contain at least one such token.

| Percent of all cover region tokens in this height bin | Real | V8.2 | V8.3 |
|---|---:|---:|---:|
| Top quarter | .588 | .507 | 1.364 |
| Second quarter | .169 | .263 | .500 |
| Third quarter | .672 | .616 | .299 |
| Bottom quarter | .410 | 1.978 | 2.322 |
| Total | 1.84 | 3.36 | 4.49 |
| In regions at least a quarter page wide | 1.037 | 2.093 | 3.303 |
| Alphabetic tokens outside the uppercase-only class | .540 | 2.656 | 3.559 |
| Digit-only tokens | .098 | .057 | .050 |

The excess is concentrated in **long small-print header and footer material**. The third quarter has a deficit in the same bin. Individual over-shrunk equipment rows can be real defects while providing a poor explanation for the aggregate shift. Trace style selection, text fitting and OCR height separately. Measure physical font size before inferring it from a recognized box.

I repeated the 103-bill protocol after transforming the width-height histogram on both sides and recomputing each reference radius. The cells below are median **numbers reached out of 103**, over 300 draws. These changes test sensitivity of a metric. They are not prospective gains from enlarging fonts.

| Descriptor | C | V8.2 | V8.3 | Donor | Historical real |
|---|---:|---:|---:|---:|---:|
| Original | 66 | 53 | 52 | 52 | 78 |
| Drop height bin two, renormalize | 64 | 58 | 63 | 54 | 78 |
| Merge bin two with next taller bin | 65 | 56 | 58.5 | 54 | 78 |
| Width only | 52 | 50 | 55 | 49 | 77 |
| Height only | 73 | 71 | 62 | 66 | 83 |

This supports a localized type hierarchy and small-print fit experiment. It does not show that a single font scale will help. Reproduction scripts are `pos.py`, `middle.py`, `decomp.py`, `short.py` and `causes.py` in the [local review checkpoint](inputs.md).
