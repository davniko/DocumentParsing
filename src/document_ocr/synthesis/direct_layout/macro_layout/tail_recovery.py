"""Layout-only tail recovery for R33-rejected Bill of Lading blueprints.

Recovers high-precision Page-0 layout anchor targets (parties, B/L number, vessel/voyage,
ports, issue place/date, negotiability, container count) for Flow Matching without full KIE
adjudication or anonymization:

  1. Relaxed partial-JSON recovery (`extract_partial_json_object` +
     `sanitize_relaxed_layout_target`): extracts intact layout anchor fields from R33 outputs
     that failed strict cargo/container Pydantic rules or truncated mid-container list ($0 cost).
  2. Lightweight OpenRouter text-only layout-anchor tagging (`LayoutAnchorExtract` +
     `tag_layout_anchors_openrouter`): tags only the tiny remaining non-JSON tail with a
     minimal 14-field layout anchor schema (no PDF vision, no cargo table extraction).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "google/gemini-2.5-flash"

_LAYOUT_TAG_SYSTEM_PROMPT = (
    "You extract ONLY high-level Page-0 layout anchor text from Bill of Lading / Sea Waybill OCR "
    "so a downstream layout model can locate form boxes. Copy text values verbatim from the OCR "
    "(do not invent or paraphrase). Return a single strict JSON object matching this exact schema "
    "(use null when absent, never omit keys):\n"
    "{\n"
    '  "bill_of_lading_number": string | null,\n'
    '  "shipper_name": string | null,\n'
    '  "consignee_name": string | null,\n'
    '  "notify_party_name": string | null,\n'
    '  "delivery_agent_name": string | null,\n'
    '  "vessel_name": string | null,\n'
    '  "voyage_number": string | null,\n'
    '  "place_of_receipt": string | null,\n'
    '  "port_of_loading": string | null,\n'
    '  "port_of_discharge": string | null,\n'
    '  "place_of_delivery": string | null,\n'
    '  "place_of_issue": string | null,\n'
    '  "issue_or_sob_date": string | null,\n'
    '  "negotiability": "negotiable" | "non_negotiable" | "unknown",\n'
    '  "container_count": integer (>= 0; distinct shipping containers, 0 if breakbulk)\n'
    "}"
)


class LayoutAnchorExtract(BaseModel):
    """Minimal Page-0 layout anchor schema for lightweight LLM tail tagging."""

    model_config = ConfigDict(extra="ignore")

    bill_of_lading_number: str | None = None
    shipper_name: str | None = None
    consignee_name: str | None = None
    notify_party_name: str | None = None
    delivery_agent_name: str | None = None
    vessel_name: str | None = None
    voyage_number: str | None = None
    place_of_receipt: str | None = None
    port_of_loading: str | None = None
    port_of_discharge: str | None = None
    place_of_delivery: str | None = None
    place_of_issue: str | None = None
    issue_or_sob_date: str | None = None
    negotiability: Literal["negotiable", "non_negotiable", "unknown"] = "unknown"
    container_count: int = Field(default=0, ge=0)


def _clean_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _sanitize_party(raw: Any) -> dict[str, str] | None:
    if isinstance(raw, str):
        cleaned = _clean_str(raw)
        return {"name": cleaned} if cleaned else None
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, str] = {}
    for key in ("name", "address", "taxId", "vatNumber"):
        cleaned = _clean_str(raw.get(key))
        if cleaned:
            out[key] = cleaned
    return out or None


def _sanitize_location(raw: Any) -> dict[str, str] | None:
    if isinstance(raw, str):
        cleaned = _clean_str(raw)
        return {"name": cleaned} if cleaned else None
    if not isinstance(raw, Mapping):
        return None
    name = _clean_str(raw.get("name")) or _clean_str(raw.get("city"))
    if not name:
        return None
    out: dict[str, str] = {"name": name}
    country = _clean_str(raw.get("country"))
    if country:
        out["country"] = country
    return out


def extract_partial_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse a full JSON object or recover all complete top-level fields from a truncated one.

    Uses `json.JSONDecoder().raw_decode()` in a deterministic linear scan so truncated
    multi-container predictions still yield verbatim top-level party/route/vessel/B/L fields
    without regex heuristics.
    """
    text = raw_text.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    brace_idx = text.find("{")
    if brace_idx < 0:
        return None

    decoder = json.JSONDecoder()
    pos = brace_idx + 1
    length = len(text)
    recovered: dict[str, Any] = {}

    while pos < length:
        while pos < length and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= length or text[pos] == "}":
            break
        if text[pos] != '"':
            break
        try:
            key, next_pos = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            break
        if not isinstance(key, str):
            break
        pos = next_pos
        while pos < length and text[pos] in " \t\r\n":
            pos += 1
        if pos >= length or text[pos] != ":":
            break
        pos += 1
        while pos < length and text[pos] in " \t\r\n":
            pos += 1
        if pos >= length:
            break
        try:
            value, next_pos = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            break
        recovered[key] = value
        pos = next_pos

    return recovered or None


def count_core_layout_anchors(target: Mapping[str, Any]) -> int:
    """Count how many of the 6 core Page-0 macro anchors are populated in `target`."""
    count = 0
    if _clean_str(target.get("billOfLadingNumber")):
        count += 1
    parties = target.get("parties")
    if isinstance(parties, Mapping):
        if _sanitize_party(parties.get("shipper")):
            count += 1
        if _sanitize_party(parties.get("consignee")):
            count += 1
    transport = target.get("transport")
    if isinstance(transport, Mapping) and (
        _clean_str(transport.get("vesselName")) or _clean_str(transport.get("voyageNumber"))
    ):
        count += 1
    route = target.get("route")
    if isinstance(route, Mapping):
        if _sanitize_location(route.get("portOfLoading")):
            count += 1
        if _sanitize_location(route.get("portOfDischarge")):
            count += 1
    return count


def sanitize_relaxed_layout_target(
    raw_obj: Mapping[str, Any],
    *,
    min_core_anchors: int = 3,
) -> dict[str, Any] | None:
    """Keep only well-typed Page-0 layout anchor fields from a relaxed or truncated JSON dict.

    Returns `None` if fewer than `min_core_anchors` of the 6 core Page-0 anchors are present
    or if none of `{billOfLadingNumber, shipper, consignee}` were recovered.
    """
    out: dict[str, Any] = {}

    bl_num = _clean_str(raw_obj.get("billOfLadingNumber"))
    if bl_num:
        out["billOfLadingNumber"] = bl_num

    neg_raw = str(raw_obj.get("negotiability") or "").strip().lower()
    if neg_raw == "negotiable":
        out["negotiability"] = "negotiable"
    elif neg_raw in ("non_negotiable", "non-negotiable", "waybill"):
        out["negotiability"] = "non_negotiable"

    raw_parties = raw_obj.get("parties")
    if isinstance(raw_parties, Mapping):
        parties_out: dict[str, Any] = {}
        for pkey in ("shipper", "consignee", "deliveryAgent", "forwardingAgent"):
            sanitized = _sanitize_party(raw_parties.get(pkey))
            if sanitized:
                parties_out[pkey] = sanitized
        raw_notify = raw_parties.get("notifyParties")
        if isinstance(raw_notify, list):
            clean_notifies = [p for item in raw_notify if (p := _sanitize_party(item)) is not None]
            if clean_notifies:
                parties_out["notifyParties"] = clean_notifies
        if parties_out:
            out["parties"] = parties_out

    raw_transport = raw_obj.get("transport")
    if isinstance(raw_transport, Mapping):
        transport_out: dict[str, str] = {}
        for tkey in ("vesselName", "voyageNumber"):
            cleaned = _clean_str(raw_transport.get(tkey))
            if cleaned:
                transport_out[tkey] = cleaned
        if transport_out:
            out["transport"] = transport_out

    raw_route = raw_obj.get("route")
    if isinstance(raw_route, Mapping):
        route_out: dict[str, dict[str, str]] = {}
        for rkey in ("placeOfReceipt", "portOfLoading", "portOfDischarge", "placeOfDelivery"):
            loc = _sanitize_location(raw_route.get(rkey))
            if loc:
                route_out[rkey] = loc
        if route_out:
            out["route"] = route_out

    raw_freight = raw_obj.get("freight")
    if isinstance(raw_freight, Mapping):
        fp = _sanitize_location(raw_freight.get("paymentPlace"))
        if fp:
            out["freight"] = {"paymentPlace": fp}

    raw_issue = raw_obj.get("issueDetails")
    if isinstance(raw_issue, Mapping):
        issue_out: dict[str, str] = {}
        for ikey in ("placeOfIssue", "dateOfIssue"):
            cleaned = _clean_str(raw_issue.get(ikey))
            if cleaned:
                issue_out[ikey] = cleaned
        if issue_out:
            out["issueDetails"] = issue_out

    poi_top = _sanitize_location(raw_obj.get("placeOfIssue"))
    if poi_top:
        out["placeOfIssue"] = poi_top
    for dkey in ("issueDate", "dateOfIssue", "shippedOnBoardDate"):
        cleaned = _clean_str(raw_obj.get(dkey))
        if cleaned:
            out[dkey] = cleaned

    # Preserve containerInformation only when it was a complete list in the JSON object;
    # when absent (truncated JSON), omit it so extractor.py infers count via OCR ISO-6346 regex.
    raw_ctrs = raw_obj.get("containerInformation")
    if isinstance(raw_ctrs, list):
        clean_ctrs: list[dict[str, Any]] = []
        for item in raw_ctrs:
            if not isinstance(item, Mapping):
                continue
            ctr_out: dict[str, Any] = {}
            eq = _clean_str(item.get("equipmentIdentifier"))
            if eq:
                ctr_out["equipmentIdentifier"] = eq
            raw_seals = item.get("sealNumbers")
            if isinstance(raw_seals, list):
                seals = [s for v in raw_seals if (s := _clean_str(v)) is not None]
                if seals:
                    ctr_out["sealNumbers"] = seals
            if ctr_out:
                clean_ctrs.append(ctr_out)
        if clean_ctrs or len(raw_ctrs) == 0:
            out["containerInformation"] = clean_ctrs

    raw_goods = raw_obj.get("goodsItemDetails")
    if isinstance(raw_goods, list):
        clean_goods: list[dict[str, str]] = []
        for item in raw_goods:
            if isinstance(item, Mapping):
                desc = _clean_str(item.get("description"))
                if desc:
                    clean_goods.append({"description": desc[:200]})
        if clean_goods:
            out["goodsItemDetails"] = clean_goods

    has_identity = bool(
        out.get("billOfLadingNumber")
        or (isinstance(out.get("parties"), Mapping) and (
            out["parties"].get("shipper") or out["parties"].get("consignee")
        ))
    )
    if not has_identity or count_core_layout_anchors(out) < min_core_anchors:
        return None
    return out


def anchor_extract_to_target(anchor: LayoutAnchorExtract) -> dict[str, Any]:
    """Convert a validated `LayoutAnchorExtract` into the `target` dict `extractor.py` expects."""
    out: dict[str, Any] = {"containerCount": int(anchor.container_count)}
    if anchor.bill_of_lading_number:
        out["billOfLadingNumber"] = anchor.bill_of_lading_number.strip()
    if anchor.negotiability in ("negotiable", "non_negotiable"):
        out["negotiability"] = anchor.negotiability

    parties: dict[str, Any] = {}
    if anchor.shipper_name and anchor.shipper_name.strip():
        parties["shipper"] = {"name": anchor.shipper_name.strip()}
    if anchor.consignee_name and anchor.consignee_name.strip():
        parties["consignee"] = {"name": anchor.consignee_name.strip()}
    if anchor.notify_party_name and anchor.notify_party_name.strip():
        parties["notifyParties"] = [{"name": anchor.notify_party_name.strip()}]
    if anchor.delivery_agent_name and anchor.delivery_agent_name.strip():
        parties["deliveryAgent"] = {"name": anchor.delivery_agent_name.strip()}
    if parties:
        out["parties"] = parties

    transport: dict[str, str] = {}
    if anchor.vessel_name and anchor.vessel_name.strip():
        transport["vesselName"] = anchor.vessel_name.strip()
    if anchor.voyage_number and anchor.voyage_number.strip():
        transport["voyageNumber"] = anchor.voyage_number.strip()
    if transport:
        out["transport"] = transport

    route: dict[str, dict[str, str]] = {}
    for attr, key in (
        ("place_of_receipt", "placeOfReceipt"),
        ("port_of_loading", "portOfLoading"),
        ("port_of_discharge", "portOfDischarge"),
        ("place_of_delivery", "placeOfDelivery"),
    ):
        val = getattr(anchor, attr)
        if val and val.strip():
            route[key] = {"name": val.strip()}
    if route:
        out["route"] = route

    if anchor.place_of_issue and anchor.place_of_issue.strip():
        out["placeOfIssue"] = {"name": anchor.place_of_issue.strip()}
    if anchor.issue_or_sob_date and anchor.issue_or_sob_date.strip():
        out["issueDate"] = anchor.issue_or_sob_date.strip()
    return out


def load_openrouter_api_key(env_path: Path | None = None) -> str:
    """Load `OPENROUTER_API_KEY` from process env or `.env` without printing it."""
    env_val = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_val:
        return env_val
    path = env_path or Path(".env")
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, val = stripped.split("=", 1)
            if key.strip() == "OPENROUTER_API_KEY":
                cleaned = val.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    raise RuntimeError(
        "OPENROUTER_API_KEY is required for lightweight OpenRouter tail layout tagging"
    )


def tag_single_doc_openrouter(
    *,
    ocr_text: str,
    api_key: str,
    model: str = DEFAULT_OPENROUTER_MODEL,
    max_ocr_chars: int = 12_000,
    timeout_seconds: float = 45.0,
) -> tuple[LayoutAnchorExtract, dict[str, Any]]:
    """Run one lightweight text-only OpenRouter layout-anchor extraction call.

    Returns `(validated_anchor, usage_dict)`. Raises loudly on HTTP, parse, or validation errors.
    """
    clipped = ocr_text[:max_ocr_chars]
    payload = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _LAYOUT_TAG_SYSTEM_PROMPT},
            {"role": "user", "content": f"OCR TEXT:\n{clipped}"},
        ],
    }
    req = urllib.request.Request(
        OPENROUTER_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": "DocumentParsing-LayoutAnchorTailRecovery",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"OpenRouter HTTP {err.code}: {detail}") from err

    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenRouter response missing choices: {body}")
    content = str((choices[0].get("message") or {}).get("content") or "").strip()
    if content.startswith("```"):
        lines = [ln for ln in content.splitlines() if not ln.strip().startswith("```")]
        content = "\n".join(lines).strip()
    parsed = extract_partial_json_object(content)
    if parsed is None:
        raise ValueError(f"OpenRouter returned non-JSON layout anchor content: {content[:200]!r}")
    anchor = LayoutAnchorExtract.model_validate(parsed)
    usage = dict(body.get("usage") or {})
    return anchor, usage
