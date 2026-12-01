# MPCI / CUSCAR Semantic Schema & Labeling Policy Research

**Purpose:** Bridge our current reduced extraction contract ([`bill_of_lading_r33.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/label_schemas/bill_of_lading_r33.py)) against the full UAE **Maritime Pre-Load Cargo Information (MPCI)** / **UN/EDIFACT CUSCAR** submission contract ([`field-catalog.md`](file:///d:/Projects/DocumentParsing/artifacts/mpci-ai-schema/field-catalog.md), `129` primitive leaves), grounded in official international maritime standards and empirical corpus audits over our `600` reviewed real B/Ls (`R34`) and `332` historical `R7/R8` records.

---

## 1. Authoritative Standards Landscape

Our target platform submits advance maritime security filings to the UAE **National Advance Information Center (NAIC)** under the **Federal Authority for Identity, Citizenship, Customs and Ports Security (ICP)** (`naic.icp.gov.ae`), using a structured form schema compiled to **UN/EDIFACT CUSCAR** (Customs Cargo Report Message):

| Standard / Authority | Role in Our Labeling & Schema Policy |
|---|---|
| **UAE NAIC / ICP — MPCI Business Spec v1.0 & MIG v1.0** (`naic.icp.gov.ae`, MIG SHA-256 `78a099b8...94cacf`, local [`naic-mpci-business-specification-20261022.pdf`](file:///d:/Projects/DocumentParsing/artifacts/reference-sources/naic-mpci-business-specification-20261022.pdf)) | Directly verified verbatim (56-page Business Spec + 177-page CUSCAR D23A MIG). Mandates 24-hour pre-load filings for Direct/House B/Ls and 6-hour pre-load for Master/Master-Co-loader B/Ls on containerized inbound cargo (Import, Transshipment, Transit, FROB; excludes UAE exports, bulk/breakbulk, wooden vessels, empty containers). Enforces mandatory **6+ digit HS codes**, legal names + street + city + ISO-2 country, **3-char SMDG shipping line code** (`TDT C040 3127`), mandatory container `EQD 8169` full/empty indicator, **Shipper Tax ID / Consignee UAE TRN / Emirates ID / Passport** (`NAD C082 3039` + `1131` `1`/`2`), and **SG13 `00620 FTX` free-text Forwarding & Export References** (official example: `FTX++++BOOKING # OB-20060334'`). |
| **UN/EDIFACT `CUSCAR D23A`** | Exact wire version used by NAIC (`UNH+...+CUSCAR:D:23A:UN'`, MIG p. 9): `BGM` (`704/705/714/716`), `DTM` (`95`/`404`), `LOC` (`91`/`57`), `SG1 RFF` (`BM`/`BH`/`ACE`), `SG2 NAD` (`CA`/`DDS` MPCI Party IDs), `00150 FTX` (updates/RFI), `SG4 TDT/LOC/DTM` (voyage/SMDG/IMO/ETA), `GEI` (`NON`/`NEG`), `SG5 EQD/TSR/MEA/SEL/SG6 TMP` (containers), `SG8 MOA/LOC/GEI/CPI/SG11 NAD/SG12 CTA-COM/SG13 QTY-FTX/SG14 GID-HAN-FTX-MEA-SGP-DGS-PCI-CST-LOC` (consignment, parties, forwarding/export refs, goods). |
| **DCSA eBL 3.0 (Digital Container Shipping Association)** | Modern industry standard for Bills of Lading & Shipping Instructions. Defines clean, unambiguous reference typing (`references[].referenceType`: `FF` Forwarder Ref, `SI` Shipper Ref, `PO` Purchase Order, `CR` Customer Ref, `AAO` Consignee Ref, `EQ` Equipment Ref), shipping marks, carrier clauses, and party tax/legal identifiers. |
| **UN/CEFACT Recommendation No. 21** (*Codes for Types of Cargo, Packages & Packaging Materials*) | International standard behind the `405` MPCI `packageTypeDescriptionCode` values. Crucially, Annex I defines an explicit **compositional factorization**: `Cargo Type (1-digit)` + `Package Form (2-digit)` + `Packaging Material (1-digit)` (`1` Plastics, `2` Paper/Fibreboard, `3` Wood, `5` Metal), while Annex V/VI list the `400+` pre-composed 2-character codes (`DR`, `1A`, `QA`, `5M`, `XJ`, `BX`, `CT`, `PK`, `PX`, etc.). |
| **WCO Data Model & UNTDED (`1153`, `4451`, `8169`, `9303`)** | Defines the exact code qualifiers for `RFF` references (`BM`, `HWB`, `BN`, `FF`, `SI`, `EX`, `UCR`, `CT`, `ON`, `IV`, `AFM`), `FTX` text vs `HAN` handling boundaries, `EQD 8169` full/empty indicators, and `SEL 9303` sealing party roles (`CA` Carrier, `SH` Shipper, `CU` Customs, `TO` Terminal/Consolidator). |

---

## 2. Complete Gap Matrix: Full MPCI CUSCAR (`129` Leaves) vs. Current R33 Target

Before deciding what to add to extraction targets, every MPCI CUSCAR field must be partitioned into three strict ownership tiers:

1. **System / Operator / Backend-Owned (`S`/`U`/`L` — NEVER extract via KIE model):**
   - `beginningOfMessage.documentNameCode` (`704/705/714/716` — operator role + consolidation workflow), `messageFunction` (`1`/`9`), `testIndicator`, `delegatorIdentifier`, `shippingLineIdentifier`, `updateFiling.*`, `blIdentifiers.mpciPartyId` / `dedicatedDeliveryServiceId`, `consignmentDetails.processingInformation` (`23/24/28/165`), `locode` (resolved deterministically by backend UN/LOCODE lookup from `{name, country}`), and UI `*Toggle` / `*Errors` presentation helpers.
   - *Policy:* Hallucinating these from a paper B/L is unsafe; they must stay strictly outside KIE supervision.
2. **Already Covered in R33 Reduced Direct ([`bill_of_lading_r33.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/label_schemas/bill_of_lading_r33.py)):**
   - `billOfLadingNumber`, `originalBillOfLadingNumber`, `masterBillOfLadingNumber`, `negotiability`, `parties` (`shipper`, `consignee`, `notifyParties` w/ `sameAs`, `forwardingAgent`, `deliveryAgent`, `consolidator` + `name/addressLine/country/contactDetails`), `transport` (`vesselName`, `voyageNumber`, `vesselImoNumber`), `route` (all 6 locations), `containerInformation` (`equipmentIdentifier`, `sizeCategory`, `typeCategory`, `typeDescription`, `sealNumbers`, `verifiedGrossMass`, `temperatureSetpoint`), `goodsItemDetails` (single-goods `description`, `hsCodes`, `origin`, `numberAndTypeOfPackages` [48 flat categories], `grossWeight`, `netWeight`, `volume`, `dangerousGoods`, `handlingInstructions`, `splitGoodsPlacement`), `freight` (`paymentArrangement`, `paymentPlace`), `placeOfIssue`, `issueDate`, `shippedOnBoardDate`.
3. **Document-Extractable (`D` / `D+I`) Fields Currently Uncovered, Dropped in R8, or Policy-Ambiguous:**

| Priority | MPCI CUSCAR Path (EDI Segment) | Empirical Prevalence in Our Real B/Ls | Current R33 Status | Core Policy Ambiguity / Reason Deferred |
|---|---|---|---|---|
| **P0** | `partiesInformation[].partyIdentifier` & `codeListIdentificationCode` (`SG11 NAD C082 3039 / 1131`, MIG p. 72) | **`93.3%`** (`560 / 600` R34 OCR have VAT/TIN/EORI/TRN/Exporter/Importer IDs!) | **Missing** *(45% of old R7 `forwardingAndExportReferences` were wrongly dumped here!)* | MIG p. 72 explicitly resolves this: `3039` = Shipper Tax ID or Consignee 15-digit UAE TRN / Emirates ID / Passport; `1131` = `"1"` (establishment) or `"2"` (individual, required on `CN`). Distinct from system-only `mpciPartyId` (`SG2 NAD`). |
| **P0** | `goodsItemDetails[].numberAndTypeOfPackages[].packageTypeDescriptionCode` (`SG14 GID C213 7065`, MIG pp. 79–80) | **`100%`** (`47` distinct active tokens in R34; `405` in MPCI registry) | **Flat 48-code subset** | `405` flat codes is intractable for a 270M model; flat `48` loses compositional generalization (`family × material`). MIG pp. 79–80 also natively supports up to **5 `C213` levels** per `GID` for multi-level packaging! |
| **P0** | `consignmentDetails.forwardingAndExportReferences[]` (`SG13 00620 FTX`, **NOT `RFF`!**, MIG pp. 22–23, 77–78, 113, 115) | **`52.3%`** (`314 / 600` R34 OCR have ref box captions; `95.3%` of real-train are Egypt-corridor B/Ls inflating ACID) | **Dropped in R8** | **Resolved verbatim by MIG p. 78:** Optional free-text `FTX` (`4451` Not Used, `an..512`). NAIC's official example is literally **`FTX++++BOOKING # OB-20060334'`**. Egypt `ACID` does **not** belong here; party tax IDs go to `NAD C082`; commercial Invoice numbers are explicitly outside CUSCAR (MIG p. 44). |
| **P1** | `containerInformation[].equipmentSizeAndType.fullOrEmptyIndicatorCodes` (`SG5 EQD 8169`, **Mandatory `M 1`**, MIG p. 55) & `transportServiceRequirements[]` (`SG5 TSR`, **Conditional `C 1..9`**, MIG pp. 56–57) | **`48.8%`** (`293 / 600` print `FCL`/`LCL`); **`57.8%`** (`347 / 600` print `CY/CY`, etc.) | **Missing** | `EQD 8169` (`5` Full, `7` Mixed LCL, `8` Single FCL) is **mandatory** in NAIC CUSCAR. Note: `CY/CY` is a carriage/movement term, **not** an UN/EDIFACT `7273` service code; only emit `TSR` when an actual `7273` service + `7085` cargo class (`1,2,3,4,9,13,19,20,21`) are explicitly supported. |
| **P1** | `goodsItemDetails[].packageIdentification[].marksAndLabels` (`SG14 PCI C210 7102`, MIG p. 90) | **`42.8%`** (`142 / 332` R7 docs; **`82.9%`** substantive marks vs `15.7%` `"N/M"` / `"AS ADDRESSED"`) | **Dropped in R8** | Boundary between substantive shipping marks vs. `"N/M"` boilerplate vs. container numbers/goods descriptions repeated inside the Marks column. |
| **P1** | `goodsItemDetails[]` Multi-Goods Splitting + Multi-Level Packaging (`SG14 GID` supports up to `5 × C213`, MIG pp. 79–80) | `42` real B/Ls excluded in R6 for multi-goods; `~1.3%` multi-pkg-row | **Single-goods only** | MIG pp. 79–80 explicitly supports multi-level packaging via repeated `C213` composites on `GID`, while requiring non-double-counted outer vs. inner allocations in `SGP`. |
| **P2** | `voyageDetails.transportInformation.carrierIdentifier` (`SG4 TDT C040 3127`, **3-char SMDG code**, MIG p. 46) & Party roles `CG` / `COX` (MIG p. 71) | **`27.2%`** (`163 / 600` print explicit `SCAC` like `MAEU`/`MSCU`; ~`75%` print carrier name) | **Dropped from R33** | MIG p. 46 requires the **3-char SMDG Liner Code** (not 4-char SCAC — backend lookup resolves carrier name or SCAC → SMDG). Also note MIG p. 71: `CG` = **Shipping Line's Agent** (not Carrier) and `COX` = **Payer on behalf of importer / issuing bank** (not Consolidator)! |
| **P2** | `containerInformation[].sealNumbers[].sealingPartyNameCode` & `sealType` (`SG5 SEL 9303 / 4525`, MIG p. 59) | **`10.8%`** (`65 / 600` explicitly label `Shipper Seal`, `Carrier Seal`, `Customs Seal`, `Bolt Seal`) | **Missing** *(only bare seal string extracted)* | Clean low-ambiguity enum (`AA`/`CA`/`SH`/`CU`/`TO` + `1`/`2`/`3`), easy win when explicitly captioned. |
| **P2** | `goodsItemDetails[].handlingInstructions` (`SG14 HAN 4078`, MIG p. 81) & Multi-DG (`SG14 DGS`, MIG pp. 87–89) | `91 / 600` (`15.2%`) after R28 cleanup; `2.8%` DG (`17 / 600`) | **Published in R28!** | **Already resolved & published** in [`r28-handling-cleanup-20261030/REPORT.md`](file:///d:/Projects/DocumentParsing/docs/analysis/r28-handling-cleanup-20261030/REPORT.md). MIG pp. 87–89 also confirms **EmS (`8364`), MFAG (`8410`), and Proper Shipping Name are `Not Used`** in NAIC MPCI! |
| **P2** | `partiesInformation[].city` (`SG11 NAD 3164`, **Mandatory for `CZ` and `CN`**, MIG p. 74) | **`100%`** of named parties | **Merged into `addressLine`** | MIG p. 74 marks `3164 CITY NAME` mandatory for Shipper & Consignee; backend currently relies on Google Geocoding (`open-questions #6`) to split `city` out of `addressLine`. |
| **P3** | `consignmentDetails.monetaryAmount[]` (`SG8 MOA`, MIG p. 64) | **`23.3%`** (`140 / 600` print currency + amount; `8.2%` `"AS ARRANGED"`) | **Missing** | Optional (`C 9`), requires UN/EDIFACT `5025` qualifier; high noise risk from freight tariff tables unless explicitly required by product. |
| **P3** | `voyageDetails.timeOfArrivalAndDepartures` (`SG4 DTM 132/133/136`, MIG p. 51) | **`2.0%`** (`12 / 600` print explicit ETA/ETD/Sailing Date) | **Missing** | Mandatory (`132` ETA) on shipping-line `SG4`, but almost never printed on B/Ls (`2%`) — must come from carrier vessel schedule / AIS feeds, not B/L OCR. |
| **Drop** | `voyageDetails.transportMeansNationalityCode` (`SG4 TDT 8453`, MIG p. 47) | **`0.0%`** in R34 (`0 / 600`; `0.3%` in R7) | **Dropped in R8** | Almost never printed on container B/Ls; resolve via IMO-number vessel registry lookup, NOT KIE extraction. |

---

## 3. Deep-Dive Policy #1: `forwardingAndExportReferences` & `partyIdentifier`

### 3.1 Why `forwardingAndExportReferences` Was Ambiguous (Empirical Proof From R7/R8)

Auditing all **`1,563` entries** removed from `forwardingAndExportReferences` across `332` reviewed R7 real B/Ls ([`removed-fields.json`](file:///d:/Projects/DocumentParsing/data/curated/mpci-bl-real-v7-reviewed-r8-reduced-fields/removed-fields.json)) immediately explains why the old V7 definition caused massive labeler noise and confusion:

| Semantic Category Found Inside R7 `forwardingAndExportReferences` | Entries (`n=1,563`) | Share | Real Corpus Examples | True MPCI / CUSCAR / DCSA Home |
|---|---:|---:|---|---|
| **Party Tax / VAT / TIN / EORI / Exporter & Importer IDs** | **`704`** | **`45.0%`** | `Vat No: DE113524455`, `TAX ID 100057470`, `Foreign Exporter ID: GB243526418` | **`partiesInformation[].partyIdentifier`** (`NAD C082`) — **NOT** `forwardingAndExportReferences`! |
| **Customs Pre-Filing / Advance Declaration (`ACID`)** | `325` | `20.8%` | `ACID NO: 1005356072024040022` | Consignment customs reference (`RFF+UCR` / `RFF+AFM`) |
| **Booking Numbers** | `96` | `6.1%` | `BOOKING REF. EBKG05366692`, `Booking No. 261277493` | Consignment transport reference (`RFF+BN`) |
| **Commercial Invoices / Proforma / L/C / Credit No.** | `~140` | `~9.0%` | `PROFORMA INVOICE REF NO.: EGYIN240331S1`, `CREDIT NUMBER 07764825CA088484` | Commercial reference (`RFF+IV` / `RFF+LC`) — *optional commercial tier* |
| **Generic / Carrier / Forwarder / Export References** | `54` | `3.5%` | `REF #: S230024848`, `Carrier's Reference: 25398625` | Consignment forwarding/export ref (`RFF+FF` / `RFF+SI`) |
| **Service Contracts / Rate Agreements** | `46` | `2.9%` | `Service Contract No. GAB23406`, `SERVICE CONTRACT NUMBER 23-420WW` | Consignment contract ref (`RFF+CT`) |
| **Purchase Orders / Sales Orders** | `44` | `2.8%` | `PO 25100357 - X20230522992188` | Commercial order ref (`RFF+ON` / DCSA `PO`) |
| **Export Customs Declarations / Shipping Bills / Permits** | `26` | `1.7%` | `SHIPPING BILL NO: 9298719`, `AES ITN`, `MRN` | Consignment export licence/decl ref (`RFF+EX` / `RFF+ABT`) |
| **Other / Miscellaneous** | `~128` | `~8.2%` | `P/I No.: 114966`, customer codes, internal job numbers | Split into `PO`/`IV`/`FF` or exclude if uncaptioned |

**The root problem (plus the "Egypt ACID lore"):**
1. Almost **half (`45.0%`)** of what old V7 put into `forwardingAndExportReferences` were actually **party tax/registration identifiers** (`VAT`, `TIN`, `EORI`, `TRN`, `Foreign Exporter ID`, `Egyptian Importer Tax ID`).
2. Another **`20.8%` (`325/1,563`)** were **Egypt `ACID` numbers** — solely because **`95.3%` (`572 / 600`) of our historical `real-train` corpus are Egypt-bound shipments** (`Alexandria`, `Sokhna`, `Damietta`), and `98.3%` (`562 / 572`) of those carry Egypt's mandatory 19-digit import Advance Cargo Information Declaration (`ACID`), typically printed inside the **Goods Description** block! Egypt `ACID` is a *destination-country import customs ID*, not a UAE MPCI forwarding/export reference, and will not appear on UAE-bound shipments.

### 3.2 Verbatim Authority From Official UAE NAIC MPCI MIG v1.0 (`SHA-256: 78a099b8...94cacf`)

Reading the official 177-page NAIC CUSCAR D23A Message Implementation Guide directly removes **all** guesswork for both fields:

1. **Party Tax / TRN / Emirates ID / Passport → `SG11 - 00540 NAD / C082` (MIG Page 72):**
   - `3039 Party identifier`:
     - **Shippers (`CZ`):** *"Specify the shipper's tax ID."*
     - **Consignee (`CN`) establishment:** *"Provide the 15-digit TRN number issued by the UAE Federal Tax Authority."*
     - **Consignee (`CN`) UAE Resident:** *"Provide the individual's 15-digit Emirate ID number (e.g., 784197012345678)."*
     - **Consignee (`CN`) non-UAE Resident:** *"Specify individual's passport number, prefixed with issuing country code in ISO 3166-1 two alpha country code (e.g., AUA12345678)."*
   - `1131 Code list identification code` (mandatory for `CN`): **`"1"`** for establishments, **`"2"`** for individuals.
   - *Takeaway:* Party tax/VAT/TRN/IDs belong **strictly on `parties.<role>.partyIdentifiers[]`**, NEVER in `forwardingAndExportReferences` and NEVER in `blIdentifiers.mpciPartyId` (`SG2 NAD`).

2. **Forwarding & Export References → `SG13 - 00620 FTX` (NOT `RFF`! MIG Pages 22–23, 77–78, 113, 115):**
   - Wire structure: Optional (`C 1`) Segment Group 13 (`QTY+116:1'` fixed wrapper + `C 9` `FTX` free-text segments, `4451 = Not Used`, `C108/4440 = an..512`).
   - Segment Objective (p. 78): *"Specifies Forwarding and Export References, if any."*
   - **NAIC's ONE AND ONLY official example** (p. 78, Master B/L sample p. 113, Freight Forwarder B/L sample p. 115):
     ```text
     FTX++++BOOKING # OB-20060334'
     ```
   - **Commercial Invoices / Permits (MIG Page 44, `00150 FTX`):** NAIC explicitly cites *"Invoice number is 6758658"* and *"MOHAP precursor chemicals permit number 68976645"* as examples of ***"information that does not have a designated data element in the message structure"*** (supplied only in update `00150 FTX` upon RFI, or via the Attachment Service).

### 3.3 Recommended Robust Policy (Zero Ambiguity + Clean UAE Synthesis)

#### Part A — Party Tax & Registration IDs (`parties.<role>.partyIdentifiers[]`)
- **Rule:** Any tax, VAT, TRN, EORI, CR/Trade License, Emirates ID, Passport, Exporter ID, or Importer Tax ID explicitly attributed to a party belongs on **that party**, regardless of whether it appears inside the party box or in the cargo remarks (`Foreign Exporter ID` → `shipper`, `Importer Tax ID` → `consignee`).
- Emit `{"type": "TAX_ID" | "VAT" | "TRN" | "EORI" | "EMIRATES_ID" | "PASSPORT" | "TRADE_LICENSE" | "EXPORTER_REG_ID" | "IMPORTER_REG_ID" | "OTHER", "value": "..."}`; backend maps Shipper Tax ID / Consignee UAE TRN / Emirates ID / Passport into `SG11 NAD C082 3039` + `1131` (`"1"`/`"2"`).

#### Part B — Exact Semantic Rule for `forwardingAndExportReferences[]` (`SG13 00620 FTX`)
Because NAIC implements `SG13 / 00620 FTX` as an unqualified free-text mirror of the **UN Layout Key (UNECE Rec. 1) "Export References / Forwarding Agent References / Booking Reference"** box:

1. **Always Include (Layout-Independent Transport & Export References):**
   - **`BOOKING`** — Carrier/NVOCC booking number (`Booking #`, `Booking No.`, `BKG Ref` — literally NAIC's canonical example `BOOKING # OB-20060334`!). *(If identical to `billOfLadingNumber`, keep when separately captioned as Booking and let post-processing dedupe deterministically if desired.)*
   - **`FORWARDER_REF`** — Forwarder/agent shipment, job, or file reference (`Forwarding Agent's Ref`, `Forwarder Ref`, `FCR No.`, `Job No.`, `File No.`, `Our Ref`, `Agent Ref`).
   - **`SHIPPER_EXPORT_REF`** — Shipper/exporter shipment reference (`Export Reference`, `Shipper's Ref`, `Consignor's Ref`, `Customer Ref`, `Your Ref`, `Shipping Instruction Ref`).
   - **`SERVICE_CONTRACT`** — Carrier service contract / rate agreement (`Service Contract No.`, `S/C No.`, `Contract No.`).
   - **`EXPORT_DECLARATION`** — Origin-country export customs filing/licence (`Shipping Bill No.`, `AES / ITN`, `Export MRN`, `Export Licence`, `DUE / DUA`).
2. **Commercial `PO` / `Invoice` / `L/C` Numbers (Narrow Box-Only Boundary):**
   - **Exclude** when printed inside the Goods Description or general remarks (consistent with NAIC MIG p. 44 stating invoice numbers have no dedicated CUSCAR segment).
   - **Only include** if the shipper/forwarder explicitly placed a `PO #` / `INV #` / `L/C #` inside a headed **`Export References` / `Forwarding References`** box (matching UN Layout Key and [`BILL_OF_LADING_LABELING_REFERENCE_V2.md`](file:///d:/Projects/DocumentParsing/BILL_OF_LADING_LABELING_REFERENCE_V2.md#L392-L400) §11).
3. **Hard Exclusions (NEVER in `forwardingAndExportReferences`):**
   - **Egypt `ACID` numbers** (foreign destination import declaration; do NOT extract and do NOT synthesize for UAE-corridor B/Ls!).
   - **All Party Tax / VAT / TIN / TRN / EORI / Exporter-ID / Importer-ID numbers** (routed to `parties.<role>.partyIdentifiers`).
   - B/L numbers (`billOfLadingNumber`, `masterBillOfLadingNumber`, `originalBillOfLadingNumber` → `SG1 RFF`).
   - Vessel IMO / Voyage numbers (`SG4 TDT`), Container / Seal numbers (`SG5`), HS codes / UNDG numbers (`SG14`).
   - Carrier static FMC/SCAC boilerplate, empty placeholders (`N/A`, `NONE`, `NIL`, `NO REF`), and eBL portal hashes/audit logs.
4. **How to Synthesize Cleanly for UAE MPCI:**
   - Populate top-right UNLK reference boxes with realistic `BOOKING # <alnum>`, `EXPORT REF: <alnum>`, `FORWARDER REF: <alnum>`, `SHIPPER REF: <alnum>`, and `S/C NO: <alnum>` (zero Egypt ACIDs, zero tax IDs inside the reference box, plus negative-control distractions like `TAX ID` in party blocks and `INV NO` in goods descriptions!).

---

## 4. Deep-Dive Policy #2: Smart Factorization of the `405` UN/ECE Rec. 21 Package Types

### 4.1 The Problem & Empirical Proof From Our Corpus + Ontology

The saved MPCI CUSCAR schema allows **`405` UN/ECE Recommendation No. 21 package codes** (`package-category-registry.json`). Training a 270M KIE model directly on `405` flat opaque enum tokens fails because `> 350` codes have `0` real training examples, and near-synonym distinctions (`DR` Drum vs `1A` Steel Drum vs `QA` Steel Drum Non-Removable Head vs `QB` Steel Drum Removable Head) are treated as unrelated flat classes. Conversely, truncating to `48` flat categories prevents compositional generalization whenever a new real B/L combines a known form + known material (e.g., `ALUMINIUM JERRICAN` or `PLYWOOD CRATE`).

We audited both our maintained `407`-definition internal crosswalk ([`configs/ontology/package-properties-v1/`](file:///d:/Projects/DocumentParsing/configs/ontology/package-properties-v1/README.md)) and all **`602` package rows** in `R34 real-train` (`600` B/Ls):

| Representation Level | Coverage of All `407` UN/ECE Rec. 21 Definitions | Coverage of All `602` Real-Train B/L Package Rows |
|---|---:|---:|
| **Axis 1 alone (`packageFamily`)** — e.g. `PACKAGE`, `PALLET`, `CARTON`, `BAG`, `DRUM`, `BOX`, `IBC`, `CRATE`, `ROLL`, `BALE`, `COIL` | `111 / 407` (`27.3%`) | **`558 / 602` (`92.7%`!!)** *(only `29` distinct families used!)* |
| **Axis 1 + Axis 2 (`packageFamily` + `packageMaterial`)** — adding `WOOD`, `STEEL`, `PLASTIC`, `PAPER`, `CARDBOARD`, `FIBREBOARD`, `ALUMINIUM`, `TEXTILE`, etc. | `154 / 407` (`37.8%`) | **`570 / 602` (`94.7%`!!)** *(only `7` materials used in 600 real B/Ls!)* |
| **Axis 1 + Axis 2 + Axis 3 (`packageQualifiers[]`)** — adding physical form/construction qualifiers (`SINGLE_UNIT`, `GRANULAR`, `FINE_POWDER`, `LIQUID`, `JUMBO`, `FLEXIBLE`, `MULTI_WALL`, `REMOVABLE_HEAD`, `NON_REMOVABLE_HEAD`, `COMPRESSED`, `WATER_RESISTANT`, `ISO_PALLET`, etc.) | **`~326 / 407` (`80%+`)** *(remaining `~81` are exotic composite inner/outer `6HA1` or capacity-specific `GL`/`OX` codes handled cleanly by literal `typeOfPackages` fallback!)* | **`602 / 602` (`100.0%`!!)** |

### 4.2 Proposed 3-Axis Compositional Package Schema (Model Output → Deterministic Code Resolver)

Directly mirroring **UN/ECE Rec. 21 Annex I's own design** (`Form × Material × Construction/State`) and our already-built `package_ontology.py` crosswalk:

```json
"numberAndTypeOfPackages": [
  {
    "packageQuantity": 80,
    "packageFamily": "DRUM",
    "packageMaterial": "STEEL",
    "packageQualifiers": ["NON_REMOVABLE_HEAD"],
    "typeOfPackages": "STEEL DRUMS (CLOSED HEAD)"
  }
]
```

1. **Axis 1 — `packageFamily` (Closed Enum, ~`55` Core Maritime Handling Families):**
   - Covers **100%** of the `48` active task families + the `5` pilot families (`BARREL`, `JERRICAN`, `BUCKET`, `TUB`, `KIT`) + `CYLINDER`, `GAS_BOTTLE`, `TANK`, `CAN`, `TIN`, `PAIL`, `BOTTLE`, `SACK`, `POUCH`, `CRATE`, `CASE`, `TRAY`, `FRAME`, `SKID`, `SLAB`, `COIL`, `REEL`, `SPOOL`, `ROLL`, `BALE`, `BUNDLE`, `BIN`, `OCTABIN`, `IBC`, `FLEXIBAG`, `FLEXITANK`, `PARCEL`, `RACK`, `BLOCK`, `LOT`, `SET`, `PIECE`, `UNIT`, `VEHICLE`, `BULK`, `UNPACKED`, `PACKAGE`, `COMPOSITE_PACKAGING`, `OTHER`.
   - *Design rule:* Always required (1 clean choice per package row; `OTHER` only for genuine exotic forms like `AMPOULE`, `DEMIJOHN`, `HOGSHEAD`, where `typeOfPackages` carries the literal OCR string).
2. **Axis 2 — `packageMaterial` (Optional Closed Enum, `14` Canonical Materials; `null` when unprinted!):**
   - `WOOD`, `PLYWOOD`, `RECONSTITUTED_WOOD`, `STEEL`, `ALUMINIUM`, `METAL`, `PLASTIC`, `PAPER`, `CARDBOARD`, `FIBREBOARD`, `FIBRE`, `TEXTILE`, `GLASS`, `WOVEN_PLASTIC`.
   - **Critical Grounding Rule (matching [`r28-package-crosswalk`](file:///d:/Projects/DocumentParsing/docs/analysis/r28-package-crosswalk-20261025/REPORT.md)):** Unstated = `null`! Never infer `WOOD` for a bare `"PALLET"`, never infer `PLASTIC` for a bare `"JUMBO BAG"`, never copy cargo substance (e.g., `"100 BAGS OF PLASTIC RESIN"` → `packageMaterial: null`, because plastic is the *goods*, not the *bag*!).
3. **Axis 3 — `packageQualifiers` (Optional Small Set, `~18` Controlled Construction / State Qualifiers; `null` when unprinted!):**
   - **Bulk/Unpacked states:** `LIQUID`, `GAS`, `SOLID_POWDER`, `SOLID_GRANULAR`, `SOLID_NODULAR`, `SINGLE_UNIT`, `MULTIPLE_UNITS`.
   - **Bag/Drum/Box/IBC construction:** `JUMBO_SUPER_BULK`, `MULTI_WALL`, `WATER_RESISTANT`, `FLEXIBLE`, `RIGID`, `REMOVABLE_HEAD`, `NON_REMOVABLE_HEAD`, `COMPRESSED`, `NON_COMPRESSED`, `COLLAPSIBLE`, `OPEN_TOP`, `SHRINKWRAPPED`, `ISO_PALLET`.
4. **Axis 4 — `typeOfPackages` (Literal Grounded String Fallback):**
   - Always preserves exact printed package wording when `packageFamily == "OTHER"` or when an exotic composite/standard code appears (e.g., `"6HA1"`, `"EURO PALLET 80X120"`, `"SLIPSHEET"`).
5. **Deterministic Backend Resolver (`(family, material, qualifiers, literal) → UNECE Rec. 21 2-Char Code`):**
   - Uses our pinned, immutable `configs/ontology/package-properties-v1` table:
     - Exact match on `(family, material, qualifiers)` → returns exact UNECE 2-char code (e.g., `("DRUM", "STEEL", None) → "1A"`, `("DRUM", "STEEL", ["NON_REMOVABLE_HEAD"]) → "QA"`, `("BAG", "PAPER", ["MULTI_WALL"]) → "XJ"`).
     - Graceful broadest-valid fallback when an unseen combination has no dedicated UNECE code (e.g., `("JERRICAN", "ALUMINIUM", None)` → falls back to `"JR"` + sets `typeOfPackages = "ALUMINIUM JERRICANS"` without crashing or losing the material fact!).
     - Explicit collision policy (e.g., `44` Polybag vs `EC` Plastic Bag): resolve deterministically via literal witness (`"POLYBAG"` → `44`, `"PLASTIC BAG"` → `EC`).

**Ontology Injectivity Audit (`configs/ontology/package-properties-v1/`, `407` entries audited):**
- Across all `407` definitions (`405` official UN/ECE Rec. 21 codes + `2` semantic extensions), the full structured property tuple `(family, material, attributes, components, measurements, standards, materialAlternatives)` is **`406 / 407` unique (`99.75%` injective)**!
- **Literally ONE true collision across all 407 codes:** **`44` (`Bag, polybag`) vs. `EC` (`Bag, plastic`)** — both map to `(BAG, PLASTIC, {})` because UN/ECE Rec. 21 itself has two synonymous codes. Resolved deterministically via literal witness (`"POLYBAG"` → `44`, `"PLASTIC BAG"` → `EC`).
- All `17` remaining collisions on the simpler 3-axis `(family, material, attributes)` tuple are 100% disambiguated by the ontology's already-encoded `components` (`EE` case with pallet base wooden vs `7B` wooden case; `ED` vs `CS`; `YA..YG` composite inner+outer; `ZL..ZR` rigid vs flexible inner IBC), `measurements` (pallet dimensions `40×80`, `60×80`, `80×120`, `100×120`, IBC `10 kpa`), or `standards` (`OM` ISO 1 vs `ON` ISO 2).
- **Real-corpus cross-check (`603` R34 `real-train` + `61` `validation` rows):** `3` active non-1-to-1 tokens exist (`PACKAGE_BALE` [4 train, 2 val — UN/ECE splits `BL` compressed vs `BN` non-compressed], `PACKAGE_SET` [3 train — semantic extension], `PACKAGE_PALLET_PLASTIC` [1 train — UN/ECE has only pooled/dimensioned plastic pallets `O8`/`O9` or generic `PX`]). Retaining `typeOfPackages` literal fallback alongside the 3 axes handles all three cleanly without forcing ungrounded codes.

**Why this factorization beats flat 405 AND flat 48:**
- **Vocabulary size:** Drops from `405` opaque tokens → **`~87` compositional semantic tokens** (`55` families + `14` materials + `18` qualifiers).
- **Zero-shot composition:** A 270M model trained on `DRUM`, `BOX`, `CRATE`, `STEEL`, `WOOD`, `PLASTIC` generalizes immediately to `STEEL BOX (4A)` or `PLASTIC CRATE (CB)` without ever needing `4A` or `CB` as a separate memorized class!
- **Exact partial credit & zero hallucination:** Because `material` and `qualifiers` default to `null` (`92.7%` of real B/Ls!), the model learns a clean binary habit: *emit material/qualifier ONLY when explicitly witnessed in OCR*.

---

## 5. Semantic Policy Decisions for Every Other Uncovered / Ambiguous MPCI Field

### 5.1 Container Full/Empty (`SG5 EQD 8169`) & Service Requirements (`SG5 TSR`) — **P1 Addition**
- **Official MIG Status (pp. 54–57):** `EQD 8169` (`Full or Empty Indicator`) is **MANDATORY (`M 1`)** on every container (`5` Full, `7` Mixed LCL, `8` Single FCL). `TSR` (`00230`) is **CONDITIONAL (`C 1..9`)** — `7273` service requirement (`1..64`) paired with mandatory `7085` cargo classification (`1,2,3,4,9,13,19,20,21`).
- **Empirical Evidence:** `48.8%` (`293 / 600`) of real B/Ls explicitly print `FCL`/`LCL`/`PART LOAD`; `57.8%` (`347 / 600`) print `CY/CY`, `CFS/CY`, `DOOR/CY`, etc.
- **Policy:**
  - Extract `fullOrEmpty` (`FULL_FCL`, `PART_LOAD_LCL`, `EMPTY`) only when explicitly supported by `FCL`, `LCL`, `PART OF CONTAINER`, `PART LOAD`, or `EMPTY` wording — **never** guess `FCL` purely from seeing a container number!
  - Note: `CY/CY`, `CFS/CY`, `DOOR/DOOR` are carriage/movement terms, **not** UN/EDIFACT `7273` service requirement codes — keep `TSR` strictly scoped to actual `7273` + `7085` evidence (as already documented in [`MPCI_BILL_OF_LADING_LABELING_REFERENCE.md`](file:///d:/Projects/DocumentParsing/MPCI_BILL_OF_LADING_LABELING_REFERENCE.md#L305-L347)), or capture `movementTerms` separately if needed by operations.

### 5.2 Shipping Marks & Numbers (`goodsItemDetails[].marksAndNumbers` → `SG14 PCI`, MIG p. 90) — **Clean P1 Re-Inclusion Rule**
- **Empirical Evidence:** Present on `42.8%` of R7 real B/Ls (`280` entries), of which **`82.9%`** are real shipping marks (`"AVON EL BASHA"`, `"WEST MADE IN INDIA 01 TO 252"`) and **`15.7%`** are empty-meaning boilerplate (`"N/M"`, `"NO MARKS"`, `"AS ADDRESSED"`).
- **Policy (if re-enabled):**
  - **Include** explicit physical carton/pallet stencil marks printed in the `Marks & Numbers` column (order marks, port marks, serial ranges like `1-252`, brand stencils).
  - **Exclude:** Boilerplate placeholders (`N/M`, `NM`, `NO MARKS`, `NIL`, `NONE`, `AS ADDRESSED`, `AS PER INVOICE`), container/seal numbers that carriers happen to print inside the left `Marks & Nos` column, and customs/tax clauses (`ACID NO`, `VAT NO`, `HS CODE`) that overflowed left into the Marks column!

### 5.3 Carrier `SMDG` / `SCAC` Identity (`SG4 TDT C040 3127`, MIG p. 46) & Party Roles `CG`/`COX` (MIG p. 71)
- **Official MIG Correction:** MIG p. 46 requires the **Operating Shipping Line's 3-character SMDG Liner Code** (NOT 4-char SCAC!) in `TDT C040 3127`. Meanwhile, `27.2%` of real B/Ls print an explicit 4-char `SCAC` (`SCAC MAEU`, `SCAC MSCU`) and `~75%` print the carrier legal name — extracting optional `carrierScac` / `carrierName` lets the backend resolve deterministically to the 3-char SMDG code!
- **Party Function Role Alignment (MIG p. 71 & Business Spec p. 30):** Verify role mappings against MIG p. 71: `CG` = **Shipping Line's Agent** (not Carrier), and `COX` = **Payer on behalf of the importer (e.g., consignee's issuing bank for `To Order of Bank` negotiable B/Ls)** — not Consolidator.

### 5.4 Container Seal Issuer & Type (`SG5 SEL 9303 / 4525`, MIG p. 59) — **Clean P2 Addition**
- **Empirical Evidence:** `10.8%` (`65 / 600`) explicitly print issuer labels (`Shipper Seal: CN26468`, `Carrier Seal: ML-CN...`, `Customs Seal`).
- **Policy:** Upgrade `sealNumbers` from bare strings to `{"identifier": "CN26468", "sealingParty": "CARRIER" | "SHIPPER" | "CUSTOMS" | "CONSOLIDATOR" | "TERMINAL" | null, "sealType": "MECHANICAL" | "ELECTRONIC" | "AIR_FRESH_VENT" | null}` — emit `sealingParty`/`sealType` **strictly when explicitly labeled**; never infer from seal prefixes.

### 5.5 Multi-Goods Splitting & Multi-Level Packaging (`SG14 GID`, MIG pp. 79–80) — **Documented P1 Architectural Extension**
- **Multi-Goods (`42` real docs excluded in R6):** Keep our existing V7 semantic rule — split into multiple `goodsItemDetails[]` entries **only when distinct product groups have independent package counts, gross weights, or volumes** (multiple HS codes or product bullets sharing one weight/package count stay a single `goodsItemDetails` entry).
- **Outer Pallet vs. Inner Cartons (`10 PALLETS STC 400 CARTONS`):** MIG pp. 79–80 **natively supports up to 5 `C213` composites per `GID`** explicitly *"To be used only in case of multi-level packaging"*. Never sum `10 + 400 = 410`! Follow the established projection policy ([`mpci-bl-package-hierarchy-projection`](file:///d:/Projects/DocumentParsing/docs/mpci-bl-package-hierarchy-projection-2026-08-26.md)) and emit ordered outer/inner `numberAndTypeOfPackages[]` levels while linking only the declared container-level quantity in `splitGoodsPlacement` (`SGP`).

### 5.6 Handling Instructions (`SG14 HAN`, MIG p. 81) & Dangerous Goods (`SG14 DGS`, MIG pp. 87–89)
- **Handling Instructions (`HAN` — ALREADY RESOLVED & PUBLISHED IN R28!):** Fully audited against MIG p. 60 (`TMP`) vs. p. 81 (`HAN+11:::Refregiration required'`) and **published on 2026-10-30** in [`r28-handling-cleanup-20261030/REPORT.md`](file:///d:/Projects/DocumentParsing/docs/analysis/r28-handling-cleanup-20261030/REPORT.md) (`116` real600 docs + `1,294` synth + `14` val cleaned; `91 / 600` real docs retain genuine handling instructions):
  - **Retain (literal, uppercase, deduplicated):** Applied carriage, storage, stowage (`OCEAN CARRIAGE STOWAGE: 4P AND 10S`, applied on-deck clauses — excluding `Whereof Nil ... shipped on deck`), segregation, ventilation (`VENTILATION: 20 CBM/HR`), humidity, non-stackability, refrigeration when no numeric setpoint exists (or mixed clauses), bonded-warehouse transit instructions, and explicit payment-before-release conditions.
  - **Exclude (preserve in OCR only):** Detention/demurrage free periods (`79` entries removed from real600), pure carrying-temperature restatements already represented in `containerInformation.temperatureSetpoint` (`23` removed), bare `CFS-CFS` / `LINER IN-FREE OUT` service terms, cost-only clauses, completed packaging certifications, and generic carrier disclaimers.
- **Dangerous Goods (`DGS`):** MIG pp. 87–89 confirms NAIC uses **only** IMDG Class (`8351`), Sub-class (`8078`), 4-digit UNDG (`7124`), Flashpoint (`7088`/`7106`/`6411`), and Packing Group (`8339`). **EmS (`8364`), MFAG (`8410`), and Proper Shipping Name are `Not Used` in NAIC MPCI** — so multi-DG support + IMDG class/sub-class (fixing `open-questions #9`) covers 100% of NAIC's `DGS` wire contract!

### 5.7 Party `city` Extraction, Business-Logic Date Ordering, and Fields to Keep Excluded
- **Party `city` (`SG11 NAD 3164`, Mandatory for `CZ`/`CN`, MIG p. 74):** R33 merges `city` into `addressLine`, forcing Google Geocoding (`open-questions #6`). Re-introducing optional `city` (only when clearly separable) removes that external API dependency.
- **Date Ordering (`shippedOnBoardDate >= billOfLadingIssueDate`, [`field-catalog.md`](file:///d:/Projects/DocumentParsing/artifacts/mpci-ai-schema/field-catalog.md#L29)):** This constraint is an **explicit UAE NAIC customs business-logic requirement** (confirmed by product/customs), NOT an extraction target rule. KIE training and labeling remain **strictly literal** to the printed `issueDate` and `shippedOnBoardDate` on the B/L; downstream business validation handles submission compliance separately.
- **Fields Explicitly Recommended to Stay OUT of KIE Extraction:**
  - `vesselFlagCountry` (`0.0%` in R34 — derive from IMO number registry instead).
  - `voyageDetails.ETA / ETD / ATD` (`2.0%` on B/Ls — source from carrier AIS/schedule feeds instead).
  - `consignmentDetails.monetaryAmount` (`MOA` — optional `C 9`, high noise from tariff tables unless explicitly required by product).

---

## 6. Recommended Phased Roadmap for Labeling & Schema Expansion

*(Staged intentionally so R34/R35 architecture + synthetic-template ablations stay controlled and comparable before introducing wider target schema shifts!)*

| Phase | Scope | Target Benefit | Risk |
|---|---|---|---|
| **Phase 1 (Already Done / Housekeeping)** | R28 handling cleanup + multi-DG already published (`2026-10-30`). Keep R34/R35 schema stable during layout-synthesis + architecture experiments. | Clean apples-to-apples R34/R35 benchmarking with zero schema drift. | None |
| **Phase 2 (High-Impact MPCI Gaps)** | 1) Add `parties.<role>.partyIdentifiers[]` (`93.3%` real B/Ls → `NAD C082 3039` + `1131`).<br>2) Add `containerInformation[].fullOrEmpty` (`EQD 8169` mandatory `M 1`, `48.8%`) + `sealNumbers[].sealingParty` (`SEL 9303`, `10.8%`).<br>3) Re-introduce clean **`forwardingAndExportReferences[]`** (`SG13 00620 FTX`: Booking #, Forwarder/Export/Shipper Refs, Service Contracts — ZERO Egypt ACIDs, ZERO party tax IDs!).<br>4) Add `transport.carrierScac` / `carrierName` (for 3-char SMDG lookup). | Closes the highest-frequency UAE MPCI wire gaps with MIG-verified, zero-ambiguity labeling & synthesis rules. | Low–Medium |
| **Phase 3 (Compositional Packaging & Multi-Goods)** | 1) Migrate `numberAndTypeOfPackages` from flat `48`-code enum to **3-axis factorized `(packageFamily, packageMaterial, packageQualifiers, typeOfPackages)`** backed by our verified `406/407`-injective `package-properties-v1` resolver.<br>2) Re-admit `42` multi-goods real B/Ls + multi-level `GID C213` packaging + explicit `marksAndNumbers` (`PCI`) + optional `parties.<role>.city` (`NAD 3164`, eliminating Google Geocoding). | Full compositional coverage across all `405` UN/ECE Rec. 21 codes using `~87` tokens; unlocks multi-goods, shipping marks, and geocoder removal. | Medium |

---

## 7. Authoritative References & Local Evidence

- **Official UAE NAIC Primary Sources (Verified Verbatim):**
  - *UAE MPCI Message Implementation Guide (MIG) v1.0* (`15 Mar 2025`, 177 pp., `https://naic.icp.gov.ae/portal/assets/mpci-guidelines/UAE%20MPCI%20Message%20Implementation%20Guide%20V1.0.pdf`, verified SHA-256 `78a099b868d813bd86829199a8b47c7e96a6d295cfb220259e22f53df294cacf`).
  - *UAE MPCI Business Specification Document v1.0* (`15 Mar 2025`, 56 pp., local copy [`naic-mpci-business-specification-20261022.pdf`](file:///d:/Projects/DocumentParsing/artifacts/reference-sources/naic-mpci-business-specification-20261022.pdf)).
- **Local Schema, Labeling Authorities & Audits:** [`field-catalog.md`](file:///d:/Projects/DocumentParsing/artifacts/mpci-ai-schema/field-catalog.md), [`open-questions-and-conflicts.md`](file:///d:/Projects/DocumentParsing/artifacts/mpci-ai-schema/open-questions-and-conflicts.md), [`selects-and-code-lists.md`](file:///d:/Projects/DocumentParsing/artifacts/mpci-ai-schema/selects-and-code-lists.md), [`mpci-cuscar-canonical.schema.json`](file:///d:/Projects/DocumentParsing/artifacts/mpci-ai-schema/mpci-cuscar-canonical.schema.json), [`BILL_OF_LADING_LABELING_REFERENCE_V2.md`](file:///d:/Projects/DocumentParsing/BILL_OF_LADING_LABELING_REFERENCE_V2.md), [`MPCI_BILL_OF_LADING_LABELING_REFERENCE.md`](file:///d:/Projects/DocumentParsing/MPCI_BILL_OF_LADING_LABELING_REFERENCE.md), [`bill_of_lading_r33.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/label_schemas/bill_of_lading_r33.py), [`configs/ontology/package-properties-v1/README.md`](file:///d:/Projects/DocumentParsing/configs/ontology/package-properties-v1/README.md), [`r28-package-crosswalk-20261025/REPORT.md`](file:///d:/Projects/DocumentParsing/docs/analysis/r28-package-crosswalk-20261025/REPORT.md), [`r28-handling-boundary-followup-20261029/REPORT.md`](file:///d:/Projects/DocumentParsing/docs/analysis/r28-handling-boundary-followup-20261029/REPORT.md), [`r28-handling-cleanup-20261030/REPORT.md`](file:///d:/Projects/DocumentParsing/docs/analysis/r28-handling-cleanup-20261030/REPORT.md), [`removed-fields.json`](file:///d:/Projects/DocumentParsing/data/curated/mpci-bl-real-v7-reviewed-r8-reduced-fields/removed-fields.json).
- **International Trade Standards:** UN/CEFACT *UN/EDIFACT CUSCAR D23A*, *UN Layout Key (UNECE Rec. 1 / ISO 6422)*, *UN/CEFACT Recommendation No. 21* (Annexes I, V & VI), *SMDG Liner Code List*, and *DCSA eBL / Shipping Instructions 3.0*.
