# Why vessel IMO labels disappeared

**The tenth build lost all 212 replayed examples carrying a vessel IMO number through decisions on other fields.** In the eleventh build I independently verified 103 eligible recoveries across three source forms. These include 28 native examples and 75 in reserve. The 103 are variants of three forms and should not be counted as independent evidence of broad layout coverage.

## Census and scope

I joined the 3,358 replay decisions to the historical targets and searched the final replay text separately. All 212 historical IMO values were printed literally and passed the seven-digit checksum. The ordinary heading pattern in the R35 gold agent found 144. A supplemental search for an IMO or Lloyds cue and a valid seven-digit value in that region or the following two found the same 144 and another 68. Those 68 had three recognizable caption variants with OCR damage or a nonstandard separator. No other checksum-valid number appeared in that search. This establishes textual support under the local convention. It does not authenticate a vessel registry record or rule out missed OCR evidence outside those cues.

| Reviewed form pattern | Historical variants | Eligible in build 11 | Native | Reserve |
|---|---:|---:|---:|---:|
| Two refrigerated containers on a rider | 45 | 28 | 9 | 19 |
| Five-container continuation | 45 | 42 | 9 | 33 |
| Eight-container continuation | 54 | 33 | 10 | 23 |
| Earlier holds across three other forms | 68 | 0 | 0 | 0 |
| Total | 212 | 103 | 28 | 75 |

## Independent evidence

- All 144 two-page examples shared the same bill number on both pages. The cover explicitly declared one rider. The second page identified itself as a rider, printed page 1 of 1 and supplied every expected equipment ID. A whole-document counter check had treated the rider as page 2 of 2. The printed numbering is internally consistent and needs no text change.
- All 99 examples in the five- and eight-container forms printed the fused FCL pair. On the refrigerated form, 33 examples had size findings, including the spelled-out 40-foot high-cube reefer description. The recovery uses the literal type attached to its own equipment row. I separately found 17 refrigerated examples with conspicuously unrounded mass strings extending into long decimal tails. Those remain held. The other 28 retain the form's two temperature readings.
- In the eight-container form, all 432 row net readings parsed with decimal commas. Their sums matched the proposed 54 aggregate nets exactly, but no dedicated aggregate net was printed. In six cases the sum happened to equal the printed gross. The cover explicitly labels gross and the rider total sits under gross cargo weight. Every row gross aligned closest in vertical position to its own equipment ID, including 419 readings appearing one OCR index **before** the ID. The eight gross rows summed to the stated gross on every bill. All 432 row nets were at most their respective gross. The reviewed projection omits the aggregate net.
- I verified 172 mixed-package placements on 42 bills against the ordered package entries and explicit additions on each equipment row. A sum of two or three different package counts had been emitted as a scalar without a corresponding printed total. The inherited R33 placement contract, lines 465–475, permits retaining the equipment link and omitting an unprinted sum. The eligible set includes 141 such omitted quantities on 36 bills. Printed parts and memberships remain available.
- I checked 288 loading and discharge values against the actual port columns. A differently cased copy elsewhere had hidden 79 local casing errors. The accepted subset contains 52 corrected values. No additional Egypt destination cue surfaced in the three recovered families, and the 54 tariff codes in the eight-container form appeared alongside an HS cue.

The remaining 41 in these three forms include the 17 mass precision defects, three single-unit conflicts on the five-container form and 21 other holds on the eight-container form. Of those 21, 17 involve contact grounding or verbatim disagreement together, two involve further text issues alone, one has a single-unit conflict and one has an unwitnessed package quantity. The exact decisions are retained in the private ledger.

## Earlier holds and limits

Of the other 68 examples, 27 retained an Egypt destination-agent mailbox on non-Egypt bills and nine retained Egypt registration references despite other destinations. The remaining 32 had unresolved marks or two unprinted single-container sums. All 32 also duplicated a temperature caption and retained a damaged service expression. A diagnostic replay suppressing the marks hold and omitting the two sums still found service evidence conflicts in all 32 and party-ownership flags in 31. This supports retaining these holds for further source review. It does not prove that all automated ownership flags are correct.

The private audit compared the historical, replayed and projected values, reconstructed row associations from OCR order and coordinates, then joined the reviewed changes back to the final candidates. The 103 eligible examples all retained the directly headed, checksum-valid IMO value. I checked the aggregate omissions, case changes, preserved links and omitted mixed quantities on the exported records. No model training, paid reading or source-document edits were involved in this audit.
