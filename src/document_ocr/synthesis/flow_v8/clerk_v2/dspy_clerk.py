"""DSPy 3.5.1 + GEPA Reverse-KIE Clerk with Privacy-Guarded Reflective Instruction Evolution.

Implements:
  1. `ReverseKIEClerkSignature` & `ReverseKIEClerkModule` (strict closed-schema Pydantic output
     `ClerkExecutionPlan` via `dspy.JSONAdapter` + OpenRouter ZDR DeepSeek V4.1 Flash `high` reasoning).
  2. `PrivacyGuardedInstructionProposer`: wraps GEPA's instruction proposer with (a) anti-memorization
     reflection instructions, (b) pre-reflection private-string scrubbing, and (c) post-reflection
     deterministic Zero-Private-Leak Firewall scanning against real carrier brands & real train entities.
  3. `clerk_gepa_metric`: rich multi-objective scoring + actionable natural-language diagnostic
     feedback running BOTH our 2ms Pre-Render R35 Fact Auditor AND our 3ms Vector Executor live!
  4. `run_clerk_with_self_repair`: bounded inference-time self-repair loop feeding structured audit
     errors back to the Clerk (max 3 attempts; fails loudly on exhaustion - zero silent fallbacks).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import dspy
from gepa.strategies.instruction_proposal import InstructionProposalSignature

from document_ocr.synthesis.direct_layout.r35_llm_linguistics import _FORBIDDEN_BRAND_PATTERNS
from document_ocr.synthesis.flow_v8.clerk_v2.auditor import (
    audit_clerk_plan,
    collect_plan_rendered_lines,
)
from document_ocr.synthesis.flow_v8.clerk_v2.executor import execute_clerk_plan
from document_ocr.synthesis.flow_v8.clerk_v2.openrouter_engine import BudgetExceededError
from document_ocr.synthesis.flow_v8.clerk_v2.real_projector import BlankPageGeometry
from document_ocr.synthesis.flow_v8.clerk_v2.schema import (
    AuditReport,
    BlankFormSummary,
    ClerkExecutionPlan,
    ClerkPersona,
)

INITIAL_CLERK_INSTRUCTIONS = """You are an experienced maritime Bill of Lading shipping clerk executing a Reverse-KIE clerking task: given a blank B/L cover form layout (`blank_form`), a document style seed (`persona`), and authoritative shipment facts (`r35_target_json`), produce a complete, realistic, physically well-proportioned `ClerkExecutionPlan` that types every required fact into the blank form exactly as a real carrier or freight-forwarder ERP system would.

CRITICAL MARITIME CLERKING RULES (EMPIRICALLY CALIBRATED TO REAL B/Ls):
1. 100% FACT CONSERVATION & ZERO HALLUCINATED R35 ATTRIBUTES:
   - Every non-null leaf in `r35_target_json` MUST appear verbatim or in a valid standard format: `billOfLadingNumber`, `bookingNumber`, `originalBillOfLadingNumber`, `masterBillOfLadingNumber`, all `parties` (names, complete addresses, contacts, `sameAs`, and EVERY `partyIdentifier`), `transport` (`vesselName`, `voyageNumber`, `vesselImoNumber`, `carrierCode`), all `route` locations, `serviceMode`, EVERY container (`equipmentIdentifier`, size/type, EVERY `sealNumber`, `verifiedGrossMass`, `temperatureSetpoint`), EVERY goods item (`description`, `hsCodes`, `marksAndNumbers`, `numberAndTypeOfPackages`, `grossWeight`, `netWeight`, `volume`, `dangerousGoods` including `unNumber`/`flashPoint`, `handlingInstructions`, `splitGoodsPlacement`), `freight.paymentArrangement`, `numberOfOriginals`, `placeOfIssue`, `issueDate`, and `shippedOnBoardDate`.
   - NEVER invent R35 attributes that are null in `r35_target_json`:
     * NEVER add packaging material adjectives ("WOODEN PALLETS", "STEEL DRUMS", "PLASTIC BAGS", "CARDBOARD CARTONS") unless `packageMaterial` is explicitly set in `r35_target_json`!
     * NEVER add sealing party attributions ("CARRIER SEAL", "SHIPPER SEAL", "CUSTOMS SEAL") unless `sealingParty` is explicitly set!
     * NEVER add physical handling instructions ("FRAGILE", "KEEP DRY", "NON-STACKABLE", "HANDLE WITH CARE") unless `handlingInstructions` is explicitly set!
     * For `SEA_WAYBILL`, NEVER print "TO ORDER" or "SURRENDER ONE ORIGINAL". For `negotiability == "NEGOTIABLE"`, consignee MUST include "TO ORDER" wording.
     * NEVER contradict `freight.paymentArrangement` in `freight_plan` or `free_stamps`. If `freight_plan.mode == "ledger"`, ensure `rate * qty == amount`, `qty == 1` for `LUMP SUM`/`PER BL`, and container size basis matches actual containers.

2. REALISTIC REGION SELECTION & GENUINE EMPTY BOXES:
   - Every `region_id` in `cover_entries` MUST come from `blank_form.regions` (emit each `region_id` at most once).
   - Real clerks leave optional/unused boxes GENUINELY EMPTY (`lines: []`) — especially `declared_value`, `freight_charges` (when freight is text-only/omitted), unused `place_receipt`, `place_delivery`, `other_ref_box`, or `also_notify`. NEVER stuff placeholder filler like "DECLARED VALUE NOT STATED" or "N/A" into unused boxes!
   - Populate upper-right boxes naturally when available (`bl_number`, `booking_ref`, `export_refs`, `forwarding_agent`, `delivery_agent`, `service_contract`, `other_ref_box` with realistic non-target commercial/export reference numbers when appropriate) so upper-right visual density matches real B/Ls instead of leaving the upper-right half empty.
   - Use `anchor_mode: "inline_beside_caption"` on compact single-line header/ref boxes where `allows_inline_beside_caption` is true (e.g. `bl_number`, `num_originals`, `issue_place_date`, `port_loading`), and `align: "right"` or `"center"` where natural (`bl_number`, numeric weight/volume columns).

3. REALISTIC SURFACE CONVENTIONS & HYGIENE:
   - NEVER print raw JSON schema key or enum names verbatim! Real shipping clerks ALWAYS translate schema enums into authentic maritime abbreviations:
     * `FULL_CONTAINER_LOAD` -> `FCL`, `LESS_THAN_CONTAINER_LOAD` -> `LCL`, `CONTAINER_YARD` -> `CY`, `CONTAINER_FREIGHT_STATION` -> `CFS`, `RAIL_RAMP` -> `RAMP` (write `FCL CY/CY`, `FCL PORT/RAMP`, NEVER `ORIGIN HANDOVER: PORT` or `FULL CONTAINER LOAD`!).
     * `TWENTY_FOOT_STANDARD_HEIGHT` + `GENERAL_PURPOSE` -> `20'GP` or `20' DRY`; `FORTY_FOOT_HIGH_CUBE` -> `40'HC` or `40HQ` (NEVER `20FT STANDARD HEIGHT / GENERAL PURPOSE`!).
     * `IMPORTER_EXPORTER_REGISTRATION_NUMBER` -> `IEC:` or `EXPORTER ID:`; `VALUE_ADDED_TAX_NUMBER` -> `VAT:`; `TAX_IDENTIFICATION_NUMBER` -> `TIN:` or `TAX ID:`; `UNIFIED_SOCIAL_CREDIT_CODE` -> `USCI:` (NEVER `IMPORTER/EXPORTER REGISTRATION NO:`!).
     * `splitGoodsPlacement` -> print per-container counts naturally on the container line (`<CONTAINER_ID> / <SEAL_NO> / 20'GP / 15 PALLETS`), NEVER write `"SPLIT GOODS:"`!
     * `packingGroupCategory` -> `PG I` / `PG II` / `PG III` (NEVER `HIGH DANGER` / `MEDIUM DANGER`!).
   - Follow `persona` strictly for `clerk_convention`:
     * `vessel_prefix_style == "bare"` (~98% of real B/Ls!): print the vessel name BARE without "M/V" or "MV"!
     * Keep container size/type spellings, date format, weight/volume format, and seal prefix consistent across the entire document.
     * NEVER use the synthetic punctuation tell `"NO.:"` — use `"NO."`, `"NO:"`, `"SEAL:"`, `"SL:"`, or bare values.
     * Follow `persona.party_id_placement`: place party tax/VAT/TIN/USCI/EORI identifiers in cargo (`cargo_only`), inside the party box (`party_box_only`), or `both`.
     * Use strictly WinAnsi-encodable ASCII/Latin-1 text (no raw Unicode symbols that render as '?').

4. 2D CARGO CANVAS ARCHITECTURE & FIT-FIRST PAGINATION:
   - Structure `cargo_blocks` cleanly using the cover's actual `cargo_columns`:
     * Use `layout_mode: "columnar_row"` for primary `goods_item` lines (marks in marks col, package count+noun in packages col, description + HS/marks/tax-IDs + authentic commercial remarks in description col, gross weight right-aligned in weight col, volume right-aligned in measurement col).
     * Use `layout_mode: "span_band"` across adjacent columns (`span_col_start..span_col_end`, e.g. `0..last`) for wide clauses, container summary strips, freight terms, or delivery-agent remarks (the executor cleanly clips interior vertical dividers behind span bands!).
     * For multi-container lists (>= 3 containers) or dense equipment details, prefer `layout_mode: "equipment_table"` (referencing exact `container_indices`) so container IDs and seals are interpolated losslessly with ZERO transcription typos!
     * When `persona.cargo_bottom_pin_mode != "none"`, anchor the final totals/freight/release/agent summary block with `vertical_anchor: "bottom_pinned"` to reproduce authentic mid-canvas whitespace!
   - Include authentic, policy-safe operational remarks calibrated to `persona.operational_verbosity` (e.g. `"SHIPPER'S LOAD, STOW AND COUNT"`, `"SAID TO CONTAIN"`, `"TOTAL: N CONTAINERS / X PKGS"`, `"FREIGHT PREPAID"`, `"CLEAN ON BOARD"`, `"14 DAYS FREE DETENTION AT DESTINATION"` when detailed) WITHOUT leaking any real carrier brand names or unauthorized R35 facts.
   - Respect `blank_form.cargo_max_lines`: when `persona.prefer_single_page` is true and the shipment fits cleanly on the cover, keep cargo concise and well-packed so the bill stays 1 page (`rider_plan.disclosure_mode: "cover_only"`). Route containers to `rider_plan.rider_container_indices` ONLY when `persona.rider_disclosure_mode` specifies rider/split disclosure or container count genuinely overflows the cover.
"""

LAYER1C_RUNTIME_ADDENDUM = """
6. STRICT LAYER 1C STATIONERY & GATE-0 EVIDENCE RULES (MANDATORY):
- FREIGHT LEDGER: Whenever `persona.freight_ledger_mode == "ledger"` and `blank_form.freight_columns` has >= 3 columns and `freight.paymentArrangement` is PREPAID or COLLECT, you MUST emit `freight_plan.mode = "ledger"` with 2-4 realistic itemized maritime charge rows (`OCEAN FREIGHT`, `TERMINAL HANDLING CHARGE`, `DOCUMENTATION FEE`, etc.), all matching `pay_mode == paymentArrangement` and exact `rate * qty == amount`.
- NUMBER OF ORIGINALS: Print `numberOfOriginals` cleanly as `"THREE (3)"`, `"ZERO (0)"`, `"ONE (1)"`, or `"3"` inside a `num_originals` box, OR inline as `"NUMBER OF ORIGINALS: THREE (3)"` / `"NO. OF ORIGINALS: ZERO (0)"` if no box exists. NEVER write `"0/0"`, `"Zero (Sea Waybill)"`, `"Three(3))"`, `"ORIGINALS: 3/3"`, or bare `"THREE ORIGINALS"`.
- PARTY IDENTIFIERS: Put EACH party's `partyIdentifiers` on its OWN separate line (`"SHIPPER IEC: ..."` on one line, `"CONSIGNEE VAT: ..."` on the next line). NEVER combine two different parties' IDs with `"/"` on the same line!
- PACKAGE MATERIAL: When `packageMaterial` is non-null, print the material word IMMEDIATELY BEFORE the package noun (`"WOODEN CRATES"`, `"FIBREBOARD CARTONS"`, `"STEEL DRUMS"`).
- BOOKING NUMBER: Print `bookingNumber` inside `booking_ref` or on its own line prefixed with `"BOOKING NO: <val>"` (especially when nested inside `billOfLadingNumber`).
- CLEAN PAPER SEPARATION: Do NOT print `"CARRIER: <carrierName>"` inside `cargo_canvas` (the carrier letterhead/signature is already preprinted on the blank form!). For multi-column forms, start prose `span_band` remarks/clauses at the `description` column (not col 0) so the marks/container column stays clean.
- PARTY ADDRESSES & CONTACTS: Preserve the EXACT verbatim country spelling from `addressLine` (e.g. write `"UNITED ARAB EMIRATES"` verbatim — NEVER shorten to `"UAE"`), and include EVERY phone number and email address from `contactDetails`.
- CONTAINER SIZE/TYPE & SEALS: Always write atomic single-token size/type codes (`20'GP`, `40'GP`, `40'HC`, `20'RF`, `40'RF`, `40'RH`, `40'OT`, `40'FR`) so narrow columns never split them across lines. NEVER invent or alter a seal number not in `containerInformation[].seals`.
- DISTINCT ISSUE vs ON-BOARD DATES: When `issueDate` differs from `shippedOnBoardDate`, prefix `issueDate` with `"DATE OF ISSUE: "` whenever the cover box caption does not explicitly include `"DATE OF ISSUE"` (e.g. `"Place & Date Issue"`).
- CARGO COLUMN FIDELITY & ENRICHED DESCRIPTIONS: Always place narrative goods descriptions strictly in the `description` column (NEVER inside numeric `gross_weight`, `net_weight`, `tare_weight`, or `measurement` columns). Preserve every line of multi-line commercial goods descriptions, technical codes/dimensions, and native party addresses verbatim without dropping or paraphrasing required text.
"""

_PRIVACY_SAFE_REFLECTION_TEMPLATE = """I provided an assistant with the following instructions to perform a maritime Bill of Lading Reverse-KIE clerking task:
```
<curr_param>
```

Below are diagnostic execution traces and structured scoring feedback from training examples showing where the assistant's `ClerkExecutionPlan` succeeded or fell short compared to real human clerks and R35 policy rules:
```
<side_info>
```

Your task is to write an improved, generalizable instruction set for the assistant.

CRITICAL PRIVACY & GENERALIZATION CONSTRAINTS (MANDATORY):
1. NEVER copy, mention, or paraphrase any specific company name, carrier brand name, vessel name, person name, street address, email, phone number, B/L number, booking number, container number, seal number, or literal shipment string from any example.
2. Extract ONLY generalizable maritime clerking principles: region placement rules, genuine empty-box discipline, upper-right box utilization, 2D cargo layout (`columnar_row` vs `span_band` vs `equipment_table` vs `bottom_pinned`), formatting convention consistency (`bare` vessel names, avoiding `NO.:`, consistent dates/weights/sizes), fit-first 1-page packing vs rider routing, and strict R35 fact conservation without unauthorized attribute injection.
3. Preserve all exact field names from the `ClerkExecutionPlan` schema (`cover_entries`, `cargo_blocks`, `columnar_row`, `span_band`, `equipment_table`, `bottom_pinned`, `inline_beside_caption`, `freight_plan`, `rider_plan`, `free_stamps`).
4. Keep the instructions crisp, well-organized, actionable, and concise (under 1,200 words).

Provide the new instructions strictly within ``` blocks."""


class ReverseKIEClerkSignature(dspy.Signature):
    """Generate a realistic, policy-audited `ClerkExecutionPlan` filling a blank B/L cover form."""

    __doc__ = INITIAL_CLERK_INSTRUCTIONS

    blank_form: BlankFormSummary = dspy.InputField(
        desc="Compact geometry, captions, zones, line capacities, and cargo columns of the blank cover.",
    )
    persona: ClerkPersona = dspy.InputField(
        desc="Stratified document-wide formatting conventions, verbosity, bottom-pin, and pagination seed.",
    )
    r35_target_json: str = dspy.InputField(
        desc="Authoritative R35 shipment facts JSON; every non-null leaf must be faithfully conserved.",
    )
    plan: ClerkExecutionPlan = dspy.OutputField(
        desc="Complete symbolic ClerkExecutionPlan ready for Pre-Render Audit and Calibrated Vector Execution.",
    )


class RepairClerkSignature(dspy.Signature):
    """Repair specific Pre-Render Audit errors in a `ClerkExecutionPlan` while preserving realistic style."""

    blank_form: BlankFormSummary = dspy.InputField()
    persona: ClerkPersona = dspy.InputField()
    r35_target_json: str = dspy.InputField()
    previous_plan_json: str = dspy.InputField(desc="Previous ClerkExecutionPlan JSON that failed audit.")
    audit_errors: str = dspy.InputField(desc="Exact deterministic Pre-Render Audit errors to fix.")
    plan: ClerkExecutionPlan = dspy.OutputField(desc="Corrected, 100%-passing ClerkExecutionPlan.")


class ReverseKIEClerkModule(dspy.Module):
    """Single-call DSPy Reverse-KIE Clerk module optimized directly via `dspy.GEPA`."""

    def __init__(self, instructions: str | None = None) -> None:
        super().__init__()
        sig = ReverseKIEClerkSignature
        if instructions is not None:
            sig = ReverseKIEClerkSignature.with_instructions(instructions)
        self.generate_plan = dspy.Predict(sig)

    def forward(
        self,
        blank_form: BlankFormSummary,
        persona: ClerkPersona,
        r35_target_json: str,
    ) -> dspy.Prediction:
        return self.generate_plan(
            blank_form=blank_form,
            persona=persona,
            r35_target_json=r35_target_json,
        )


def run_clerk_with_self_repair(
    clerk_module: ReverseKIEClerkModule,
    *,
    blank_form: BlankFormSummary,
    persona: ClerkPersona,
    r35_target: Mapping[str, Any],
    max_attempts: int = 3,
    allow_real_brands: bool = False,
    private_terms: Sequence[str] | set[str] | None = None,
) -> tuple[ClerkExecutionPlan, AuditReport, int]:
    """Run `clerk_module` with bounded deterministic audit + targeted self-repair (zero silent fallbacks).

    Transient provider length-truncation or strict-schema parse errors are retried within
    `max_attempts` (with `BudgetExceededError` propagating immediately). If all attempts fail
    to produce a valid `ClerkExecutionPlan`, the last error is raised loudly.
    """
    r35_json = json.dumps(r35_target, separators=(",", ":"))
    repair_pred = dspy.Predict(RepairClerkSignature)

    last_plan: ClerkExecutionPlan | None = None
    last_report: AuditReport | None = None
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            if attempt == 1 or last_plan is None or last_report is None:
                # Bypass disk cache on retry attempts after a transient parse/length truncation!
                if attempt > 1 and dspy.settings.lm is not None:
                    with dspy.context(lm=dspy.settings.lm.copy(cache=False, temperature=min(0.65, 0.35 + 0.1 * attempt))):
                        out = clerk_module(
                            blank_form=blank_form,
                            persona=persona,
                            r35_target_json=r35_json,
                        )
                else:
                    out = clerk_module(
                        blank_form=blank_form,
                        persona=persona,
                        r35_target_json=r35_json,
                    )
            else:
                out = repair_pred(
                    blank_form=blank_form,
                    persona=persona,
                    r35_target_json=r35_json,
                    previous_plan_json=last_plan.model_dump_json(),
                    audit_errors=last_report.format_feedback(max_items=15),
                )
            plan = out.plan
            if not isinstance(plan, ClerkExecutionPlan):
                plan = ClerkExecutionPlan.model_validate(plan)
        except BudgetExceededError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts and last_plan is None:
                raise
            continue

        rep = audit_clerk_plan(
            plan,
            blank_form,
            r35_target,
            allow_real_brands=allow_real_brands,
            private_terms=private_terms,
            persona=persona,
        )
        last_plan, last_report = plan, rep
        if rep.passed:
            return plan, rep, attempt

    if last_plan is None or last_report is None:
        assert last_exc is not None
        raise last_exc
    return last_plan, last_report, max_attempts


def _scan_text_for_privacy_leaks(text: str, private_terms: set[str]) -> list[str]:
    """Return any real-carrier brand or real-document private term found in `text`."""
    leaks: list[str] = []
    upper = text.upper()
    for pat in _FORBIDDEN_BRAND_PATTERNS:
        m = pat.search(text)
        if m:
            leaks.append(f"brand:{m.group(0)}")
    for term in private_terms:
        if len(term) >= 8 and term.upper() in upper:
            leaks.append("private_entity")
            break
    if re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text):
        leaks.append("email_address")
    if re.search(r"\b[A-Z]{3}[UJZ]\d{7}\b", upper):
        leaks.append("iso_container_id")
    return leaks


def _scrub_reflective_trace(obj: Any, private_terms: set[str]) -> Any:
    """Scrub private strings from traces before sending them to the GEPA reflection LM."""
    if isinstance(obj, str):
        # Truncate verbose JSON dumps in inputs/outputs and scrub emails/ISO IDs
        s = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "<EMAIL>", obj)
        s = re.sub(r"\b[A-Z]{3}[UJZ]\d{7}\b", "<CONTAINER_ID>", s)
        # Keep inputs/outputs concise so reflection focuses on feedback & structure
        if len(s) > 2200:
            s = s[:2200] + " ...[truncated]"
        return s
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            # Keep structural summary & feedback; redact raw r35_target_json company text from reflection
            if k == "r35_target_json":
                out[k] = "<REDACTED_R35_FACTS_SEE_FEEDBACK>"
            elif k == "plan":
                out[k] = _summarize_plan_structurally(v)
            else:
                out[k] = _scrub_reflective_trace(v, private_terms)
        return out
    if isinstance(obj, list):
        return [_scrub_reflective_trace(x, private_terms) for x in obj]
    return obj


def _summarize_plan_structurally(plan_obj: Any) -> str:
    """Summarize a predicted plan's structure (regions, empty boxes, cargo modes) WITHOUT private strings."""
    try:
        plan = (
            plan_obj
            if isinstance(plan_obj, ClerkExecutionPlan)
            else ClerkExecutionPlan.model_validate(plan_obj)
        )
    except Exception:
        return "<UNPARSED_PLAN>"
    pop_rids = [f"{ce.region_id}({len(ce.lines)}L,{ce.anchor_mode[0]},{ce.align[0]})" for ce in plan.cover_entries if ce.lines]
    emp_rids = [ce.region_id for ce in plan.cover_entries if not ce.lines]
    cblks = [
        f"{b.record_type}:{b.layout_mode}:{b.vertical_anchor}"
        + (f"[{b.span_col_start}..{b.span_col_end}]" if b.layout_mode == "span_band" else "")
        for b in plan.cargo_blocks
    ]
    return (
        f"conv=({plan.clerk_convention.casing_style},{plan.clerk_convention.vessel_prefix_style},"
        f"{plan.clerk_convention.seal_label_style},{plan.clerk_convention.party_id_placement}) | "
        f"populated=[{','.join(pop_rids)}] | empty=[{','.join(emp_rids)}] | "
        f"cargo=[{'; '.join(cblks)}] | freight={plan.freight_plan.mode}({len(plan.freight_plan.rows)}rows) | "
        f"rider={plan.rider_plan.disclosure_mode} | stamps={len(plan.free_stamps)}"
    )


class PrivacyGuardedInstructionProposer:
    """GEPA `ProposalFn` wrapper enforcing zero private entity leakage into evolved instructions."""

    def __init__(self, private_terms: set[str], reflection_lm: dspy.LM | None = None) -> None:
        self.private_terms = private_terms
        self.reflection_lm = reflection_lm
        self.blocked_proposals = 0
        self.accepted_proposals = 0

    def __call__(
        self,
        candidate: dict[str, str],
        reflective_dataset: dict[str, list[dict[str, Any]]],
        components_to_update: list[str],
    ) -> dict[str, str]:
        lm = self.reflection_lm or dspy.settings.lm
        if lm is None:
            raise RuntimeError("No reflection LM configured for PrivacyGuardedInstructionProposer")

        def _call_lm(prompt: str | list[dict[str, Any]]) -> str:
            if isinstance(prompt, str):
                out = lm(prompt)
            else:
                txt = "\n".join(
                    p.get("text", "") for m in prompt for p in (m.get("content") or []) if isinstance(p, dict)
                )
                out = lm(txt)
            item = out[0] if isinstance(out, list) and out else out
            if isinstance(item, dict):
                return str(item.get("text") or item.get("content") or "")
            return str(item)

        updated: dict[str, str] = {}
        for comp in components_to_update:
            curr_instr = candidate[comp]
            raw_samples = reflective_dataset.get(comp) or []
            scrubbed_samples = [_scrub_reflective_trace(s, self.private_terms) for s in raw_samples]
            res = InstructionProposalSignature.run(
                lm=_call_lm,
                input_dict={
                    "current_instruction_doc": curr_instr,
                    "dataset_with_feedback": scrubbed_samples,
                    "prompt_template": _PRIVACY_SAFE_REFLECTION_TEMPLATE,
                },
            )
            proposed = str(res.get("new_instruction") or "").strip()
            leaks = _scan_text_for_privacy_leaks(proposed, self.private_terms)
            if not proposed or len(proposed) < 120 or leaks:
                self.blocked_proposals += 1
                print(
                    f"[GEPA PRIVACY GUARD] Blocked proposal for '{comp}' "
                    f"(len={len(proposed)}, leaks={leaks}; accepted={self.accepted_proposals}, blocked={self.blocked_proposals})",
                    flush=True,
                )
                updated[comp] = curr_instr
            else:
                self.accepted_proposals += 1
                print(
                    f"[GEPA PRIVACY GUARD] Accepted clean evolved instruction for '{comp}' "
                    f"(len={len(proposed)} chars; accepted={self.accepted_proposals}, blocked={self.blocked_proposals})",
                    flush=True,
                )
                updated[comp] = proposed
        return updated


_QUAD_NAMES: tuple[str, ...] = (
    "top-left", "top-mid-left", "top-mid-right", "top-right",
    "upper-mid-left", "upper-mid-center-L", "upper-mid-center-R", "upper-mid-right",
    "lower-mid-left", "lower-mid-center-L", "lower-mid-center-R", "lower-mid-right",
    "bottom-left", "bottom-mid-left", "bottom-mid-right", "bottom-right",
)
_SHAPE_NAMES: tuple[str, ...] = ("digits", "ALL_CAPS", "mixed_lower", "punct", "alnum_mix")


def _classify_token_shape(tok: str) -> int:
    if not tok:
        return 3
    if tok.isdigit() or re.fullmatch(r"[\d.,/:+-]+", tok):
        return 0  # digits
    has_alpha = any(c.isalpha() for c in tok)
    has_digit = any(c.isdigit() for c in tok)
    if not has_alpha and not has_digit:
        return 3  # punct
    if has_alpha and has_digit:
        return 4  # alnum_mix
    if tok.isupper():
        return 1  # ALL_CAPS
    return 2  # mixed_lower


def _spatial_shape_hist_4x4x5(exec_lines: Sequence[Any]) -> list[float]:
    """Fast 1ms analytical 4x4-quadrant x 5-token-shape density vector (direct view.py proxy!)."""
    vec = [0.0] * 80  # 16 cells * 5 token shapes
    total = 0.0
    for ln in exec_lines:
        txt = str(ln.text or "").strip()
        if not txt:
            continue
        toks = re.findall(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]", txt)
        if not toks:
            continue
        ly = max(0.0, min(0.999, 0.5 * (float(ln.y1) + float(ln.y2))))
        row = min(3, int(ly * 4.0))
        x0, x1 = float(ln.x1), float(ln.x2)
        span = max(0.01, x1 - x0)
        n_t = len(toks)
        for ti, tok in enumerate(toks):
            tx = max(0.0, min(0.999, x0 + span * ((ti + 0.5) / n_t)))
            col = min(3, int(tx * 4.0))
            sh = _classify_token_shape(tok)
            vec[(row * 4 + col) * 5 + sh] += 1.0
            total += 1.0
    if total > 0.0:
        inv = 1.0 / total
        vec = [v * inv for v in vec]
    return vec


def _cosine_and_top_residuals(pred_v: list[float], gold_v: list[float]) -> tuple[float, list[str]]:
    """Compute cosine similarity of 80D spatial-shape histograms + top 2 quadrant residual critiques."""
    dot = sum(a * b for a, b in zip(pred_v, gold_v, strict=True))
    np_v = math.sqrt(sum(a * a for a in pred_v))
    ng_v = math.sqrt(sum(b * b for b in gold_v))
    cos = (dot / (np_v * ng_v)) if (np_v > 1e-9 and ng_v > 1e-9) else 0.0

    # Group diffs by (quadrant, shape) to pinpoint exact spatial-token discrepancies
    diffs = []
    for qi in range(16):
        for si in range(5):
            idx = qi * 5 + si
            d = pred_v[idx] - gold_v[idx]
            if abs(d) >= 0.015:
                diffs.append((abs(d), d, qi, si))
    diffs.sort(reverse=True)
    notes: list[str] = []
    for _ad, d, qi, si in diffs[:2]:
        direction = "excess" if d > 0 else "deficit of"
        notes.append(
            f"{direction} {_SHAPE_NAMES[si]} in {_QUAD_NAMES[qi]} "
            f"(pred {pred_v[qi * 5 + si] * 100:.1f}% vs real {gold_v[qi * 5 + si] * 100:.1f}%)"
        )
    return max(0.0, min(1.0, cos)), notes


def _compute_upper_rl_and_bl_caps(exec_lines: Sequence[Any]) -> tuple[float, float]:
    """Compute (upper_right / upper_left char ratio, bottom-left ALL_CAPS fraction) from vector lines."""
    r_ch = 0
    l_ch = 0
    tot_ch = 0
    bl_caps_ch = 0
    for ln in exec_lines:
        txt = str(ln.text or "")
        n = len(txt)
        tot_ch += n
        cx = 0.5 * (ln.x1 + ln.x2)
        cy = 0.5 * (ln.y1 + ln.y2)
        if 0.12 <= cy <= 0.44:
            if cx >= 0.50:
                r_ch += n
            else:
                l_ch += n
        if 0.62 <= cy <= 0.88 and cx <= 0.28:
            alpha = [c for c in txt if c.isalpha()]
            if alpha and sum(1 for c in alpha if c.isupper()) / len(alpha) >= 0.85:
                bl_caps_ch += n
    rl = (r_ch / max(20, l_ch)) if l_ch > 0 else 0.0
    bl_frac = (bl_caps_ch / max(1, tot_ch))
    return rl, bl_frac


def build_clerk_gepa_metric(
    *,
    allow_real_brands: bool = True,
) -> Any:
    """Build the multi-objective GEPA feedback metric `(example, pred, ...) -> dspy.Prediction(score, feedback)`."""

    def clerk_gepa_metric(
        gold: dspy.Example,
        pred: dspy.Prediction,
        trace: Any = None,
        pred_name: str | None = None,
        pred_trace: Any = None,
    ) -> dspy.Prediction:
        _ = trace, pred_name, pred_trace
        blank: BlankFormSummary = gold.blank_form
        persona: ClerkPersona = gold.persona
        r35_target: dict[str, Any] = json.loads(gold.r35_target_json)
        gold_plan: ClerkExecutionPlan = gold.gold_plan
        cover_geom: BlankPageGeometry = gold.cover_geometry
        gold_n_pages: int = int(gold.gold_n_pages)

        try:
            plan = pred.plan if isinstance(pred.plan, ClerkExecutionPlan) else ClerkExecutionPlan.model_validate(pred.plan)
        except Exception as exc:
            return dspy.Prediction(
                score=0.0,
                feedback=f"SCHEMA PARSE FAILURE: Could not validate ClerkExecutionPlan: {str(exc)[:300]}",
            )

        fb_parts: list[str] = []

        # 1. Hard R35 Fact Conservation & Policy Audit (weight 0.35)
        rep = audit_clerk_plan(plan, blank, r35_target, allow_real_brands=allow_real_brands)
        audit_score = rep.fact_recall
        if rep.error_count > 0:
            audit_score = max(0.0, audit_score - 0.15 * min(5, rep.error_count))
        if rep.warning_count > 0:
            audit_score = max(0.0, audit_score - 0.05 * min(4, rep.warning_count))
        if not rep.passed or rep.warning_count > 0:
            fb_parts.append(f"R35 AUDIT: {rep.format_feedback(max_items=6)}")
        else:
            fb_parts.append(f"R35 AUDIT: PASS (fact_recall={rep.fact_recall:.2f}, 0 errors).")

        # 2. Cover Box Placement & Genuine Empty-Box Fidelity (weight 0.20)
        rid_to_role = {r.region_id: r.semantic_role for r in blank.regions}
        gold_pop = {ce.region_id for ce in gold_plan.cover_entries if ce.lines}
        pred_pop = {ce.region_id for ce in plan.cover_entries if ce.lines}
        gold_emp = {r.region_id for r in blank.regions} - gold_pop
        pred_emp = {r.region_id for r in blank.regions} - pred_pop

        tp = len(gold_pop & pred_pop)
        box_f1 = (2.0 * tp / max(1, len(gold_pop) + len(pred_pop))) if (gold_pop or pred_pop) else 1.0
        emp_acc = (len(gold_emp & pred_emp) / len(gold_emp)) if gold_emp else 1.0

        # Inline anchor agreement on common populated boxes
        gold_ce_map = {ce.region_id: ce for ce in gold_plan.cover_entries}
        pred_ce_map = {ce.region_id: ce for ce in plan.cover_entries}
        inline_gold = {rid for rid in (gold_pop & pred_pop) if gold_ce_map[rid].anchor_mode == "inline_beside_caption"}
        inline_hit = sum(1 for rid in inline_gold if pred_ce_map[rid].anchor_mode == "inline_beside_caption")
        inline_score = (inline_hit / len(inline_gold)) if inline_gold else 1.0

        box_score = 0.55 * box_f1 + 0.30 * emp_acc + 0.15 * inline_score
        overfilled_roles = [rid_to_role.get(rid, rid) for rid in sorted(pred_pop - gold_pop)][:4]
        missed_roles = [rid_to_role.get(rid, rid) for rid in sorted(gold_pop - pred_pop)][:4]
        if overfilled_roles or missed_roles:
            fb_parts.append(
                f"BOX PLACEMENT (F1={box_f1:.2f}, empty_acc={emp_acc:.2f}): "
                + (f"Real clerk left BLANK: {overfilled_roles} (do not stuff filler!). " if overfilled_roles else "")
                + (f"Real clerk POPULATED: {missed_roles}. " if missed_roles else "")
            )

        # 3. 2D Cargo Structure Fidelity (weight 0.15)
        gold_has_span = any(b.layout_mode == "span_band" for b in gold_plan.cargo_blocks)
        pred_has_span = any(b.layout_mode in ("span_band", "equipment_table") for b in plan.cargo_blocks)
        gold_has_col = any(b.layout_mode == "columnar_row" for b in gold_plan.cargo_blocks)
        pred_has_col = any(b.layout_mode == "columnar_row" for b in plan.cargo_blocks)
        gold_has_bot = any(b.vertical_anchor == "bottom_pinned" for b in gold_plan.cargo_blocks)
        pred_has_bot = any(b.vertical_anchor == "bottom_pinned" for b in plan.cargo_blocks)

        cargo_checks = [
            1.0 if gold_has_col == pred_has_col else 0.3,
            1.0 if gold_has_span == pred_has_span else 0.4,
            1.0 if gold_has_bot == pred_has_bot else 0.2,
            1.0 if abs(len(plan.cargo_blocks) - len(gold_plan.cargo_blocks)) <= 2 else 0.5,
        ]
        cargo_score = sum(cargo_checks) / len(cargo_checks)
        if gold_has_bot != pred_has_bot:
            if gold_has_bot:
                fb_parts.append("CARGO 2D: Real clerk used a `bottom_pinned` summary/clause block at bottom of cargo_canvas; you placed everything in top_flow.")
            else:
                fb_parts.append("CARGO 2D: Real clerk used top_flow only here (persona bottom_pin_mode='none'), avoid unnecessary bottom_pinned blocks.")
        if gold_has_span and not pred_has_span:
            fb_parts.append("CARGO 2D: Real clerk used multi-column `span_band` for wide clauses/container lines instead of cramming into one narrow column.")

        # 4. Live 3ms Vector Executor: 4x4x5 Spatial-Token Similarity + Pagination & Density
        spatial_shape_score = 0.0
        pagination_density_score = 0.0
        try:
            pred_exec = execute_clerk_plan(cover_geom, plan, r35_target, seed=17, sanitize_non_winansi=True)
            gold_exec = execute_clerk_plan(cover_geom, gold_plan, r35_target, seed=17, sanitize_non_winansi=True)

            # Direct 1ms view.py spatial-shape cosine similarity on CLERK-ONLY ink (exclude shared static chrome!)
            pred_clerk_lns = [ln for ln in pred_exec.doc_spec.pages[0].text_lines if ln.color_rgb != (0.14, 0.14, 0.16)]
            gold_clerk_lns = [ln for ln in gold_exec.doc_spec.pages[0].text_lines if ln.color_rgb != (0.14, 0.14, 0.16)]
            pred_h = _spatial_shape_hist_4x4x5(pred_clerk_lns)
            gold_h = _spatial_shape_hist_4x4x5(gold_clerk_lns)
            cos_sim, top_res = _cosine_and_top_residuals(pred_h, gold_h)
            spatial_shape_score = max(0.0, min(1.0, (cos_sim - 0.35) / 0.65))
            if top_res:
                fb_parts.append(f"CLERK SPATIAL-SHAPE (cos={cos_sim:.3f}): " + "; ".join(top_res) + ".")

            pred_1p = pred_exec.page_count == 1
            gold_1p = gold_n_pages == 1
            page_match = 1.0 if pred_1p == gold_1p else 0.15

            pred_rl, pred_bl_caps = _compute_upper_rl_and_bl_caps(pred_exec.doc_spec.pages[0].text_lines)
            gold_rl, gold_bl_caps = _compute_upper_rl_and_bl_caps(gold_exec.doc_spec.pages[0].text_lines)
            rl_err = abs(pred_rl - gold_rl)
            rl_score = max(0.0, 1.0 - rl_err / 0.50)

            pred_chars = sum(len(str(ln.text or "")) for ln in pred_exec.doc_spec.pages[0].text_lines)
            gold_chars = max(1, sum(len(str(ln.text or "")) for ln in gold_exec.doc_spec.pages[0].text_lines))
            char_ratio = pred_chars / gold_chars
            dens_score = max(0.0, 1.0 - abs(char_ratio - 1.0) / 0.55)
            bl_penalty = 0.0 if pred_bl_caps <= max(0.14, gold_bl_caps + 0.05) else 0.25

            pagination_density_score = max(0.0, 0.35 * page_match + 0.30 * rl_score + 0.35 * dens_score - bl_penalty)
            if pred_1p != gold_1p:
                fb_parts.append(
                    f"PAGINATION: Real bill was {gold_n_pages}p, your plan rendered {pred_exec.page_count}p "
                    f"(cover_chars={pred_chars} vs real {gold_chars})."
                )
            if rl_err > 0.20:
                fb_parts.append(
                    f"UPPER-RIGHT DENSITY: Your upper R/L char ratio={pred_rl:.2f} vs real={gold_rl:.2f}; "
                    f"balance upper-right ref/agent boxes naturally."
                )
            if abs(char_ratio - 1.0) > 0.25:
                fb_parts.append(
                    f"COVER DENSITY: Your cover has {pred_chars} chars vs real {gold_chars} ({char_ratio:.2f}x); "
                    + ("add realistic commercial refs/remarks." if char_ratio < 0.75 else "keep prose tighter and more concise.")
                )
            if bl_penalty > 0:
                fb_parts.append(
                    f"BOTTOM-LEFT FLOOD: Too many ALL_CAPS lines piled in bottom-left ({pred_bl_caps:.2f} vs real {gold_bl_caps:.2f})."
                )
        except Exception as exc:
            spatial_shape_score = 0.0
            pagination_density_score = 0.0
            fb_parts.append(f"EXECUTOR ERROR: {str(exc)[:200]}")

        # 5. Convention, Operational Realism & Hygiene Fidelity (weight 0.15)
        conv_hits = [
            1.0 if plan.clerk_convention.vessel_prefix_style == persona.vessel_prefix_style else 0.0,
            1.0 if plan.clerk_convention.casing_style == persona.casing_style else 0.4,
            1.0 if plan.clerk_convention.seal_label_style == persona.seal_label_style else 0.5,
            1.0 if plan.clerk_convention.party_id_placement == persona.party_id_placement else 0.5,
        ]
        rendered_all = "\n".join(collect_plan_rendered_lines(plan, r35_target)).upper()
        has_commercial_cue = any(
            cue in rendered_all
            for cue in ("SAID TO CONTAIN", "STC", "SLAC", "SHIPPER'S LOAD", "TOTAL", "FREIGHT", "ON BOARD", "CLEAN")
        )
        has_no_dot_colon = bool(re.search(r"\bNO\.:", rendered_all))
        richness_hygiene_score = (
            0.55 * (sum(conv_hits) / len(conv_hits))
            + 0.25 * (1.0 if has_commercial_cue else 0.25)
            + 0.20 * (0.0 if has_no_dot_colon else 1.0)
        )
        if plan.clerk_convention.vessel_prefix_style != persona.vessel_prefix_style:
            fb_parts.append(
                f"CONVENTION: persona requested vessel_prefix_style='{persona.vessel_prefix_style}', "
                f"but plan used '{plan.clerk_convention.vessel_prefix_style}'."
            )

        # Combine realism dimensions cleanly (audit acts as a hard multiplicative gate, NOT a free floor!)
        realism_score = (
            0.30 * spatial_shape_score
            + 0.22 * box_score
            + 0.18 * cargo_score
            + 0.15 * pagination_density_score
            + 0.15 * richness_hygiene_score
        )
        if rep.warning_count > 0:
            realism_score = max(0.0, realism_score - 0.04 * min(3, rep.warning_count))

        # Hard multiplicative gate when R35 audit fails (zero tolerance for trading away factual conservation!)
        if not rep.passed:
            total = min(realism_score * 0.45, 0.35 * rep.fact_recall + 0.08)
        else:
            total = realism_score

        return dspy.Prediction(
            score=round(max(0.0, min(1.0, total)), 4),
            feedback="\n".join(fb_parts),
        )

    return clerk_gepa_metric
