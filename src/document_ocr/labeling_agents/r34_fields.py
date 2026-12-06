"""PydanticAI + OpenRouter agent flow for labeling R34 extension fields on parent B/Ls.

Extracts the three R34 target additions (`bookingNumber`, `numberOfOriginals`, `serviceMode`) from
positioned Paddle OCR (`|| cx,cy` coordinates for exact column/box disambiguation) + existing R33
target context, using `google/gemini-4-hydrogen` via OpenRouter with strict `ModelRetry` OCR
grounding and anti-boilerplate validation.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_ai import Agent, ModelRetry, NativeOutput, RunContext
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai.usage import UsageLimits

from document_ocr.label_schemas.bill_of_lading_r34 import (
    DestinationHandoverCategory,
    LoadModeCategory,
    OriginalBillCount,
    OriginHandoverCategory,
    ServiceModeV7,
)

DEFAULT_R34_LABEL_MODEL = "google/gemini-4-hydrogen"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Official OpenRouter list pricing for google/gemini-4-hydrogen (USD / 1M tokens)
_HYDROGEN_INPUT_USD_PER_M = Decimal("1.50")
_HYDROGEN_CACHED_INPUT_USD_PER_M = Decimal("0.075")
_HYDROGEN_OUTPUT_USD_PER_M = Decimal("7.50")

_PLACEHOLDER_BOOKING_RE = re.compile(
    r"^(?:n/?a|none|nil|null|tba|tbd|no\s*ref\.?|unknown|x+|-+|\.+|\*+|or|\(or\))$",
    re.I,
)
_GENERIC_PORT_TITLE_RE = re.compile(
    r"(?i)(?:combined\s+transport|multimodal\s+transport|through\s+transport).{0,30}"
    r"\bor\b.{0,15}port\s+to\s+port",
)
_GENERIC_NON_CTR_CLAUSE_RE = re.compile(
    r"(?i)(?:for\s+non[- ]?containerized\s+cargo|"
    r"for\s+goods\s+received\s+break\s*bulk.{0,40}limitation)",
)
_EXPLICIT_COUNT_TOKEN_RE = re.compile(
    r"(?i)(?:\b[0-9]{1,2}\b|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|nil|none)\b)"
)
_RELEASE_ONLY_RE = re.compile(
    r"(?i)^\s*(?:express(?:\s+release)?|sea\s*waybill|swb|telex(?:\s+release)?|"
    r"waybill|non[- ]negotiable|surrender(?:ed)?)\s*$"
)


class R34ExtensionExtraction(BaseModel):
    """Structured extraction of the three R34 Bill of Lading fields with verbatim OCR evidence.

    Every populated field MUST be strictly supported by literal printed OCR text in this document.
    Never invent, guess, or infer values from form titles, legal liability boilerplate, container
    counts, or negotiability alone. Return null for any field that is absent or blank.
    """

    model_config = ConfigDict(extra="forbid")

    bookingNumber: str | None = Field(
        default=None,
        description=(
            "Exact booking number or booking reference printed under an explicit Booking caption "
            "(e.g., 'Booking No.', 'Booking Number', 'Booking Ref.', 'BKG No.', 'BKG #', 'B/N', "
            "'Carrier Booking No.'). Use the || x,y coordinates to match the caption's column/box "
            "accurately. Copy ONLY the identifier value verbatim in source OCR casing, preserving "
            "hyphens/slashes/prefixes without the caption text. If the Booking No. box prints the "
            "same code as billOfLadingNumber, STILL extract it into bookingNumber. Return null if "
            "the Booking box is blank, contains only a placeholder ('N/A', 'NONE', 'NIL', 'XXXXX', "
            "'(or)'), or if the document only has unrelated Service Contract / Export / Shipper "
            "references without a Booking heading."
        ),
    )
    bookingEvidence: str | None = Field(
        default=None,
        description=(
            "Short verbatim OCR excerpt (caption + value) proving bookingNumber, copied directly "
            "from the OCR text (without || coordinates). Must be null when bookingNumber is null."
        ),
    )

    numberOfOriginals: OriginalBillCount | None = Field(
        default=None,
        description=(
            "Non-negative integer count of original Bills of Lading or Waybills explicitly issued "
            "for this shipment. Extract from an explicit originals box ('No. of Original B(s)/L', "
            "'Number of Original Bills of Lading', 'No. of Originals', 'Number & Sequence of "
            "Original B(s)/L', 'Number of Original Waybills') or a concrete witness clause stating "
            "a numeric count ('IN WITNESS whereof TWO (2) original Bs/L have been signed'). Parse "
            "words/digits to an integer: 'THREE (3)' / '3 (THREE)' / '03' -> 3; 'ZERO (0)' / "
            "'0 / ZERO' / 'NIL' / 'NONE' inside an originals box -> 0; sequence notation '1 Of "
            "THREE' / '1/3' / 'ORIGINAL 1 OF 3' -> 3 (the TOTAL originals issued, not sequence 1). "
            "Return null if the box is blank, contains only non-numeric release wording such as "
            "'EXPRESS' / 'SEA WAYBILL' / 'SWB' / 'TELEX RELEASE', or if only generic witness "
            "boilerplate ('the number of original Bills of Lading stated above/below') appears "
            "with no printed number. NEVER infer 0 solely from SEA WAYBILL title or negotiability."
        ),
    )
    originalsEvidence: str | None = Field(
        default=None,
        description=(
            "Short verbatim OCR excerpt proving numberOfOriginals (caption and/or printed count), "
            "copied directly from the OCR text without || coordinates. Null if numberOfOriginals "
            "is null."
        ),
    )

    loadMode: LoadModeCategory | None = Field(
        default=None,
        description=(
            "Semantic container load/consolidation mode ONLY when explicitly printed for this "
            "shipment: FULL_CONTAINER_LOAD for 'FCL', 'FCL/FCL', 'FCL-FCL', 'FCL CARGO', or "
            "'FULL CONTAINER LOAD'; LESS_THAN_CONTAINER_LOAD for 'LCL', 'LCL/LCL', 'LCL-LCL', or "
            "'LCL CARGO'; FCL_TO_LCL for 'FCL/LCL' or 'FCL-LCL'; LCL_TO_FCL for 'LCL/FCL' or "
            "'LCL-FCL'; BREAKBULK for explicit shipment-level 'BREAKBULK' / 'BREAK BULK' / "
            "'BB/BB'. NEVER infer FULL_CONTAINER_LOAD merely because containers are listed, and "
            "NEVER extract BREAKBULK from generic legal liability boilerplate like '(for "
            "non-containerized cargo)' or 'For goods received break bulk, Carrier limitation...'."
        ),
    )
    originHandover: OriginHandoverCategory | None = Field(
        default=None,
        description=(
            "Semantic origin/receipt handover point (left side of an explicit shipment movement "
            "pair X/Y, X-Y, or X TO Y such as 'CY/CY', 'CY-FO', 'CFS/CFS', 'SD/CY', 'DOOR/CFS', "
            "'DOOR TO PORT', 'RAMP/PIER', 'FI/FO', or a Movement box stating 'PORT TO PORT'): "
            "CONTAINER_YARD (CY), CONTAINER_FREIGHT_STATION (CFS), DOOR (DOOR/DR/SD=Store Door/"
            "HOUSE/HSE), PORT (PORT), PIER (PIER), RAIL_RAMP (RAMP/RAIL), FREE_IN (FI/Free In). "
            "Must ALWAYS be paired with destinationHandover. NEVER extract PORT/PORT from generic "
            "document title boilerplate like 'BILL OF LADING FOR COMBINED TRANSPORT OR PORT TO "
            "PORT SHIPMENT' or 'MULTIMODAL TRANSPORT OR PORT TO PORT'."
        ),
    )
    destinationHandover: DestinationHandoverCategory | None = Field(
        default=None,
        description=(
            "Semantic destination/delivery handover point (right side of an explicit shipment "
            "movement pair X/Y, X-Y, or X TO Y): CONTAINER_YARD (CY), CONTAINER_FREIGHT_STATION "
            "(CFS), DOOR (DOOR/DR/SD/HOUSE/HSE), PORT (PORT), PIER (PIER), RAIL_RAMP (RAMP/RAIL), "
            "FREE_OUT (FO/Free Out). Must ALWAYS be paired with originHandover. NEVER extract from "
            "generic B/L form titles ('FOR COMBINED TRANSPORT OR PORT TO PORT')."
        ),
    )
    serviceModeEvidence: str | None = Field(
        default=None,
        description=(
            "Short verbatim OCR excerpt(s) proving loadMode and/or origin/destination handover, "
            "copied directly from OCR without || coordinates. Null when all three service-mode "
            "fields are null."
        ),
    )
    notes: str | None = Field(
        default=None,
        description=(
            "Optional concise note ONLY when an edge case or excluded boilerplate/blank box was "
            "encountered (e.g., 'Booking box blank', 'PORT TO PORT only in form title')."
        ),
    )

    @model_validator(mode="after")
    def validate_internal_consistency(self) -> R34ExtensionExtraction:
        if (self.originHandover is None) != (self.destinationHandover is None):
            raise ValueError(
                "originHandover and destinationHandover must both be set or both be null"
            )
        if self.bookingNumber is not None:
            cleaned = " ".join(self.bookingNumber.split()).strip()
            if not cleaned:
                raise ValueError("bookingNumber cannot be empty whitespace; use null instead")
            if _PLACEHOLDER_BOOKING_RE.fullmatch(cleaned):
                raise ValueError(
                    f"bookingNumber {cleaned!r} is a placeholder, not a real booking ID; use null"
                )
            self.bookingNumber = cleaned
        if self.bookingNumber is not None and not (self.bookingEvidence or "").strip():
            raise ValueError("bookingEvidence is required whenever bookingNumber is populated")
        if self.bookingNumber is None and self.bookingEvidence is not None:
            self.bookingEvidence = None
        if self.numberOfOriginals is not None and not (self.originalsEvidence or "").strip():
            raise ValueError(
                "originalsEvidence is required whenever numberOfOriginals is populated"
            )
        if self.numberOfOriginals is None and self.originalsEvidence is not None:
            self.originalsEvidence = None
        has_service = self.loadMode is not None or self.originHandover is not None
        if has_service and not (self.serviceModeEvidence or "").strip():
            raise ValueError(
                "serviceModeEvidence is required whenever loadMode or handover is populated"
            )
        if not has_service and self.serviceModeEvidence is not None:
            self.serviceModeEvidence = None
        return self

    def to_service_mode_dict(self) -> dict[str, str] | None:
        if self.loadMode is None and self.originHandover is None:
            return None
        model = ServiceModeV7(
            loadMode=self.loadMode,
            originHandover=self.originHandover,
            destinationHandover=self.destinationHandover,
        )
        return model.model_dump(mode="json", exclude_none=True)


@dataclass(frozen=True, slots=True)
class _LabelRunDeps:
    document_id: str
    raw_text: str
    raw_compact_lower: str
    raw_alnum_lower: str
    existing_bl_number: str | None


def _norm_ws_lower(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _norm_alnum_lower(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _is_grounded_in_ocr(
    value: str, raw_compact_lower: str, raw_alnum_lower: str
) -> bool:
    """Verify a value or short evidence quote is literally grounded in the raw OCR text."""
    norm = _norm_ws_lower(value)
    if not norm:
        return False
    if norm in raw_compact_lower:
        return True
    alnum = _norm_alnum_lower(value)
    return bool(len(alnum) >= 3 and alnum in raw_alnum_lower)


_SYSTEM_INSTRUCTIONS = """\
You are an expert maritime Bill of Lading / Sea Waybill KIE labeling specialist auditing real \
OCR documents to populate THREE exact structured target fields for our R34 extraction dataset:
  1. `bookingNumber` (verbatim booking identifier under an explicit Booking caption)
  2. `numberOfOriginals` (explicit non-negative integer count of original B/Ls or Waybills issued)
  3. `loadMode` + `originHandover` / `destinationHandover` (semantic shipment movement/service mode)

CRITICAL LAYOUT RULE (use the `|| cx,cy` coordinates!):
Each line ends with `|| x,y` (normalized 0..1000 horizontal center x and vertical center y).
Because OCR reads top-to-bottom across columns, a caption on the right side (e.g., `Booking No. \
|| 650,70`) may be followed on the next line by a Shipper name on the left (`ACME CORP || 120,75`),
and the actual booking value appears one or two lines later at matching x-coordinate (`650,85`)!
ALWAYS check `|| x,y` coordinates when pairing captions (`Booking No.`, `No. of Original B(s)/L`,
`Movement`, `Service Type/Mode`) with their box values!

STRICT GROUNDING & ANTI-HALLUCINATION RULES:
- Copy `bookingNumber` verbatim from OCR (preserve casing, prefixes, hyphens, slashes; exclude \
  the caption). A Booking No. that equals `billOfLadingNumber` under its own Booking heading is \
  VALID and MUST be extracted. If the Booking box is blank or holds only a placeholder \
  (`N/A`, `NONE`, `NIL`, `XXXXX`, `(or)`), return `null`. Never grab a Shipper Ref, Export Ref, \
  Service Contract No., or uncaptioned B/L No. as `bookingNumber`.
- For `numberOfOriginals`, extract ONLY an explicitly printed numeric/word count (`THREE (3)` -> \
  `3`, `ZERO (0)` / `0 / ZERO` / `NIL` under originals caption -> `0`, `1 Of THREE` / `1/3` -> `3` \
  total originals, concrete witness clause `TWO (2) original Bs/L have been signed` -> `2`). \
  If the originals box is blank, contains only non-numeric release wording (`EXPRESS`, `SWB`, \
  `SEA WAYBILL`), or only generic witness boilerplate referencing another empty box, return `null`.
- For `loadMode` / `originHandover` / `destinationHandover`:
  * `FCL` or `FCL/FCL` -> `loadMode: "FULL_CONTAINER_LOAD"`.
  * `LCL` or `LCL/LCL` -> `loadMode: "LESS_THAN_CONTAINER_LOAD"`.
  * `FCL/LCL` -> `"FCL_TO_LCL"`; `LCL/FCL` -> `"LCL_TO_FCL"`.
  * Explicit shipment `BREAKBULK` -> `"BREAKBULK"`. NEVER extract `BREAKBULK` from legal clauses \
    like `(for non-containerized cargo)` or `For goods received break bulk, Carrier's limitation`.
  * Handover pairs (`CY/CY`, `CY-FO`, `CFS/CFS`, `SD/CY` [Store Door -> CY], `DOOR/CFS`, \
    `DOOR/DOOR`, `DOOR TO PORT`, `RAMP/PIER`, `FI/FO`, or an explicit selected `PORT TO PORT` \
    movement field): populate BOTH `originHandover` and `destinationHandover`.
  * NEVER extract `PORT`/`PORT` from generic form titles like `BILL OF LADING FOR COMBINED \
    TRANSPORT OR PORT TO PORT SHIPMENT` or `MULTIMODAL TRANSPORT OR PORT TO PORT`.
  * If a document prints BOTH `FCL/FCL` and `CY/CY` (or `CY-FO`), populate BOTH `loadMode` AND \
    `originHandover`/`destinationHandover`.
"""


def build_r34_labeling_agent(
    *,
    project_root: Path,
    model_id: str = DEFAULT_R34_LABEL_MODEL,
    env_file: str = ".env",
    timeout_seconds: float = 60.0,
    max_retries: int = 2,
) -> Agent[_LabelRunDeps, R34ExtensionExtraction]:
    """Construct the PydanticAI + OpenRouter agent with strict OCR-grounding output validation."""
    env_path = project_root / env_file
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key and env_path.exists():
        loaded = dotenv_values(env_path)
        api_key = loaded.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            f"OPENROUTER_API_KEY is missing from environment and {env_path}; cannot call OpenRouter"
        )

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        max_retries=2,
        timeout=timeout_seconds,
        default_headers={"X-Title": "DocumentParsing-R34-Labeling"},
    )
    model = OpenRouterModel(
        model_id,
        provider=OpenRouterProvider(openai_client=client),
        profile=ModelProfile(supports_json_schema_output=True),
    )
    settings: OpenRouterModelSettings = {
        "max_tokens": 4096,
        "temperature": 0.0,
        "timeout": timeout_seconds,
        "openrouter_reasoning": {"effort": "low"},
    }
    agent: Agent[_LabelRunDeps, R34ExtensionExtraction] = Agent(
        model=model,
        deps_type=_LabelRunDeps,
        output_type=NativeOutput(R34ExtensionExtraction),
        instructions=_SYSTEM_INSTRUCTIONS,
        model_settings=settings,
        retries=max_retries,
    )

    @agent.output_validator
    def _validate_ocr_grounding(
        ctx: RunContext[_LabelRunDeps],
        result: R34ExtensionExtraction,
    ) -> R34ExtensionExtraction:
        deps = ctx.deps
        errors: list[str] = []

        if result.bookingNumber is not None:
            if not _is_grounded_in_ocr(
                result.bookingNumber, deps.raw_compact_lower, deps.raw_alnum_lower
            ):
                errors.append(
                    f"bookingNumber {result.bookingNumber!r} does not appear verbatim in raw OCR. "
                    "Copy the exact printed identifier or return null."
                )
            if re.search(r"(?i)\bbooking\s*(?:no|num|ref)\b", result.bookingNumber):
                errors.append(
                    f"bookingNumber {result.bookingNumber!r} still includes the caption text; "
                    "return only the identifier value."
                )

        if result.numberOfOriginals is not None:
            ev = (result.originalsEvidence or "").strip()
            if _RELEASE_ONLY_RE.fullmatch(ev):
                errors.append(
                    f"originalsEvidence {ev!r} is non-numeric release wording, not an explicit "
                    "count; set numberOfOriginals=null."
                )
            elif not _EXPLICIT_COUNT_TOKEN_RE.search(ev):
                errors.append(
                    f"originalsEvidence {ev!r} contains no explicit printed digit/word count; "
                    "provide the verbatim count excerpt or set numberOfOriginals=null."
                )

        if result.loadMode == "BREAKBULK":
            ev = (result.serviceModeEvidence or "").strip()
            if _GENERIC_NON_CTR_CLAUSE_RE.search(ev):
                errors.append(
                    f"serviceModeEvidence {ev!r} is generic legal liability boilerplate, not an "
                    "explicit shipment BREAKBULK declaration; set loadMode=null."
                )

        if result.originHandover == "PORT" and result.destinationHandover == "PORT":
            ev = (result.serviceModeEvidence or "").strip()
            if _GENERIC_PORT_TITLE_RE.search(ev):
                errors.append(
                    f"serviceModeEvidence {ev!r} is generic 'COMBINED TRANSPORT OR PORT TO PORT' "
                    "form title boilerplate, not a selected movement mode; set originHandover and "
                    "destinationHandover to null."
                )

        if errors:
            raise ModelRetry("Validation failed:\n- " + "\n- ".join(errors))
        return result

    return agent


def format_r34_user_prompt(
    *,
    document_id: str,
    positioned_text: str,
    existing_target: Mapping[str, Any] | None = None,
) -> str:
    """Build compact prompt passing existing R33 context + positioned OCR (`|| cx,cy`)."""
    ctx: dict[str, Any] = {"documentId": document_id}
    if existing_target:
        ctx["existingR33Context"] = {
            "billOfLadingNumber": existing_target.get("billOfLadingNumber"),
            "originalBillOfLadingNumber": existing_target.get("originalBillOfLadingNumber"),
            "masterBillOfLadingNumber": existing_target.get("masterBillOfLadingNumber"),
            "negotiability": existing_target.get("negotiability"),
            "containerCount": len(existing_target.get("containerInformation") or ()),
        }
    return (
        "Extract ONLY `bookingNumber`, `numberOfOriginals`, and `serviceMode` (`loadMode`, "
        "`originHandover`, `destinationHandover`) from the Bill of Lading OCR below.\n\n"
        f"EXISTING CONTEXT:\n{json.dumps(ctx, ensure_ascii=False)}\n\n"
        f"POSITIONED OCR (lines include `|| x,y` normalized 0..1000 center coordinates):\n"
        f"{positioned_text}"
    )


def estimate_hydrogen_cost_usd(
    *,
    input_tokens: int,
    cache_read_tokens: int,
    output_tokens: int,
) -> Decimal:
    non_cached_input = max(0, input_tokens - cache_read_tokens)
    cost = (
        Decimal(non_cached_input) * _HYDROGEN_INPUT_USD_PER_M
        + Decimal(cache_read_tokens) * _HYDROGEN_CACHED_INPUT_USD_PER_M
        + Decimal(output_tokens) * _HYDROGEN_OUTPUT_USD_PER_M
    ) / Decimal(1_000_000)
    return cost.quantize(Decimal("0.000001"))


def _load_and_compact_existing_labels(out_jsonl: Path) -> dict[str, dict[str, Any]]:
    """Load verified `status == 'ok'` rows and compact away prior error rows on resume."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("status") == "ok" and row.get("documentId"):
                    existing[str(row["documentId"])] = row
        with out_jsonl.open("w", encoding="utf-8") as fh:
            for row in existing.values():
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return existing


async def label_documents_batch(
    records: Sequence[Mapping[str, Any]],
    *,
    project_root: Path,
    out_jsonl: Path,
    model_id: str = DEFAULT_R34_LABEL_MODEL,
    concurrency: int = 12,
    env_file: str = ".env",
) -> dict[str, Any]:
    """Run resumable async PydanticAI R34 labeling over a sequence of OCR records."""
    existing = _load_and_compact_existing_labels(out_jsonl)

    pending = [rec for rec in records if str(rec["documentId"]) not in existing]
    if not pending:
        return {
            "total": len(records),
            "cached": len(existing),
            "newly_labeled": 0,
            "failed": 0,
            "estimated_cost_usd": "0.000000",
        }

    agent = build_r34_labeling_agent(
        project_root=project_root,
        model_id=model_id,
        env_file=env_file,
    )
    sem = asyncio.Semaphore(max(1, concurrency))
    write_lock = asyncio.Lock()
    abort_event = asyncio.Event()
    fatal_error: list[str] = []

    total_in = 0
    total_cache_read = 0
    total_out = 0
    succeeded = 0
    failed = 0

    async def _run_one(rec: Mapping[str, Any]) -> None:
        nonlocal total_in, total_cache_read, total_out, succeeded, failed
        if abort_event.is_set():
            return
        doc_id = str(rec["documentId"])
        raw_text = str(rec.get("joinedRawText") or "")
        pos_text = str(rec.get("positionedText") or rec.get("positionedText6144") or raw_text)
        target = rec.get("target") if isinstance(rec.get("target"), Mapping) else None
        deps = _LabelRunDeps(
            document_id=doc_id,
            raw_text=raw_text,
            raw_compact_lower=_norm_ws_lower(raw_text),
            raw_alnum_lower=_norm_alnum_lower(raw_text),
            existing_bl_number=(
                str(target["billOfLadingNumber"])
                if target and target.get("billOfLadingNumber")
                else None
            ),
        )
        prompt = format_r34_user_prompt(
            document_id=doc_id,
            positioned_text=pos_text,
            existing_target=target,
        )
        async with sem:
            if abort_event.is_set():
                return
            try:
                run_res = await agent.run(
                    prompt,
                    deps=deps,
                    usage_limits=UsageLimits(request_limit=4),
                )
                usage = run_res.usage() if callable(run_res.usage) else run_res.usage
                in_tok = int(getattr(usage, "input_tokens", 0) or 0)
                cr_tok = int(getattr(usage, "cache_read_tokens", 0) or 0)
                out_tok = int(getattr(usage, "output_tokens", 0) or 0)
                ext = run_res.output
                row = {
                    "documentId": doc_id,
                    "status": "ok",
                    "model": model_id,
                    "bookingNumber": ext.bookingNumber,
                    "bookingEvidence": ext.bookingEvidence,
                    "numberOfOriginals": ext.numberOfOriginals,
                    "originalsEvidence": ext.originalsEvidence,
                    "serviceMode": ext.to_service_mode_dict(),
                    "serviceModeEvidence": ext.serviceModeEvidence,
                    "notes": ext.notes,
                    "usage": {
                        "inputTokens": in_tok,
                        "cacheReadTokens": cr_tok,
                        "outputTokens": out_tok,
                    },
                }
                async with write_lock:
                    with out_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    total_in += in_tok
                    total_cache_read += cr_tok
                    total_out += out_tok
                    succeeded += 1
                    if succeeded % 50 == 0 or succeeded == len(pending):
                        cost = estimate_hydrogen_cost_usd(
                            input_tokens=total_in,
                            cache_read_tokens=total_cache_read,
                            output_tokens=total_out,
                        )
                        print(
                            f"  [R34 Labeler] {succeeded}/{len(pending)} done "
                            f"(failed={failed}) | in={total_in:,} cr={total_cache_read:,} "
                            f"out={total_out:,} | est=${cost}",
                            flush=True,
                        )
            except Exception as exc:
                err_str = str(exc)
                if "status_code: 402" in err_str or "Insufficient credits" in err_str:
                    abort_event.set()
                    if not fatal_error:
                        fatal_error.append(err_str[:400])
                        print(
                            f"  [R34 Labeler FATAL 402] Stopping batch early: {err_str[:180]}",
                            flush=True,
                        )
                    return
                err_row = {
                    "documentId": doc_id,
                    "status": "error",
                    "model": model_id,
                    "errorType": type(exc).__name__,
                    "error": err_str[:400],
                }
                async with write_lock:
                    with out_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(err_row, ensure_ascii=False) + "\n")
                    failed += 1
                    print(
                        f"  [R34 Labeler ERROR] {doc_id}: {type(exc).__name__}: {err_str[:180]}",
                        flush=True,
                    )

    await asyncio.gather(*(_run_one(rec) for rec in pending))
    if fatal_error:
        raise RuntimeError(f"OpenRouter billing/credit failure: {fatal_error[0]}")
    cost = estimate_hydrogen_cost_usd(
        input_tokens=total_in,
        cache_read_tokens=total_cache_read,
        output_tokens=total_out,
    )
    return {
        "total": len(records),
        "cached": len(existing),
        "newly_labeled": succeeded,
        "failed": failed,
        "input_tokens": total_in,
        "cache_read_tokens": total_cache_read,
        "output_tokens": total_out,
        "estimated_cost_usd": str(cost),
    }
