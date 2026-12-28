"""Zero-Data-Retention OpenRouter Engine for DSPy 3.5.1 with exact cost tracking and budget caps.

Implements `dspy.clients.engines.base.Engine` directly against OpenRouter's `/chat/completions`
endpoint using `httpx`, guaranteeing:
  1. `"provider": {"data_collection": "deny", "zdr": True}` is injected on EVERY HTTP request.
  2. `"reasoning": {"effort": ...}` (default `"high"`) and ample `max_tokens` (default `24576`)
     are preserved cleanly without LiteLLM parameter stripping.
  3. `"usage": {"include": True}` captures exact OpenRouter dollar spend (`usage.cost`) under a
     thread-safe ledger with a hard `budget_usd` circuit-breaker (fails loudly if exceeded).
  4. Full compatibility with `dspy.LM`, `dspy.JSONAdapter`, `dspy.ChatAdapter`, `dspy.GEPA`,
     `dspy.Refine`, and DSPy's response disk cache.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from dspy._vendor.lm15.errors import (
    AuthError,
    BillingError,
    InvalidRequestError,
    ProviderError,
    RateLimitError,
    ServerError,
    TransportError,
)
from dspy._vendor.lm15.types import (
    Message,
    ProviderData,
    Request,
    Response,
    TextPart,
    ThinkingPart,
    Usage,
)
from dspy.clients.engines.base import validate_request

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_CLERK_MODEL = "deepseek/deepseek-v4.1-flash-1214"
ZERO_RETENTION_PROVIDER: dict[str, Any] = {"data_collection": "deny", "zdr": True}

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class BudgetExceededError(RuntimeError):
    """Raised loudly when cumulative OpenRouter spend reaches or exceeds the configured cap."""


def load_openrouter_api_key(env_path: Path | None = None) -> str:
    """Resolve `OPENROUTER_API_KEY` from environment or workspace `.env` (fails loudly if absent)."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    candidate = env_path or (Path(__file__).resolve().parents[5] / ".env")
    if candidate.is_file():
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line.startswith("OPENROUTER_API_KEY="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError(
        f"OPENROUTER_API_KEY not found in environment or {candidate}; cannot call OpenRouter."
    )


@dataclass(slots=True)
class SpendLedger:
    """Thread-safe exact OpenRouter usage and spend accumulator with hard dollar ceiling."""

    budget_usd: float
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    _lock: threading.Lock = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    def check_budget(self) -> None:
        with self._lock:
            if self.cost_usd >= self.budget_usd:
                raise BudgetExceededError(
                    f"OpenRouter spend ledger hit cap: ${self.cost_usd:.4f} >= ${self.budget_usd:.4f} "
                    f"across {self.calls} calls."
                )

    def record(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int,
        cost_usd: float,
    ) -> None:
        with self._lock:
            self.calls += 1
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.reasoning_tokens += reasoning_tokens
            self.cost_usd += cost_usd

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "cost_usd": round(self.cost_usd, 6),
                "budget_usd": self.budget_usd,
            }


def _strip_provider_prefix(model: str) -> str:
    """Convert `openrouter/deepseek/...` to OpenRouter's wire model id `deepseek/...`."""
    if model.startswith("openrouter/"):
        return model.split("/", 1)[1]
    return model


def _request_to_openai_messages(request: Request) -> list[dict[str, Any]]:
    """Serialize a canonical `dspy.lm15.Request` into OpenAI-compatible chat messages."""
    out: list[dict[str, Any]] = []
    if request.system:
        if isinstance(request.system, str):
            sys_txt = request.system
        else:
            sys_txt = "".join(getattr(p, "text", str(p)) for p in request.system)
        if sys_txt:
            out.append({"role": "system", "content": sys_txt})
    for msg in request.messages:
        role = "system" if msg.role == "developer" else msg.role
        text_chunks: list[str] = []
        for part in msg.parts:
            if isinstance(part, TextPart):
                text_chunks.append(part.text)
            elif hasattr(part, "text"):
                text_chunks.append(str(part.text))
        out.append({"role": role, "content": "\n".join(text_chunks)})
    return out


def _map_finish_reason(raw: str | None) -> Literal["stop", "length", "tool_call", "content_filter", "error"]:
    if raw == "length":
        return "length"
    if raw in {"tool_calls", "function_call"}:
        return "tool_call"
    if raw == "content_filter":
        return "content_filter"
    if raw in {None, "stop"}:
        return "stop"
    return "error"


class OpenRouterZeroRetentionEngine:
    """Sync DSPy 3.5.1 `Engine` enforcing OpenRouter ZDR, reasoning effort, and exact budget caps."""

    supports_function_calling: bool = False
    supports_reasoning: bool = True
    supported_params: frozenset[str] = frozenset(
        {"response_format", "temperature", "top_p", "max_tokens", "seed", "stop"}
    )

    def __init__(
        self,
        *,
        api_key: str | None = None,
        reasoning_effort: ReasoningEffort = "high",
        reasoning_max_tokens: int | None = None,
        default_max_tokens: int = 24576,
        force_json_object_mode: bool = False,
        timeout_sec: float = 180.0,
        ledger: SpendLedger | None = None,
        budget_usd: float = 2.0,
        capture_last_payload: bool = False,
    ) -> None:
        self._api_key = api_key or load_openrouter_api_key()
        self.reasoning_effort = reasoning_effort
        self.reasoning_max_tokens = reasoning_max_tokens
        self.default_max_tokens = default_max_tokens
        self.force_json_object_mode = force_json_object_mode
        self.supports_response_schema = not force_json_object_mode
        self.ledger = ledger or SpendLedger(budget_usd=budget_usd)
        self.capture_last_payload = capture_last_payload
        self.last_request_payload: dict[str, Any] | None = None
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=20.0, read=timeout_sec, write=30.0, pool=20.0),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://documentparsing.local",
                "X-Title": "DocumentParsing-Layer2-Clerk-DSPy",
            },
        )

    def close(self) -> None:
        self._client.close()

    def build_wire_payload(self, request: Request) -> dict[str, Any]:
        """Build the exact OpenRouter JSON request payload (deterministic & auditable)."""
        validate_request(request)
        cfg = request.config
        max_tok = cfg.max_tokens if cfg.max_tokens is not None else self.default_max_tokens
        # Guard against DSPy's small default max_tokens starving high-reasoning models.
        if self.reasoning_effort != "none" and max_tok < self.default_max_tokens:
            max_tok = self.default_max_tokens

        if self.reasoning_effort == "none":
            reasoning_cfg: dict[str, Any] = {"enabled": False}
        elif self.reasoning_max_tokens is not None:
            reasoning_cfg = {"max_tokens": int(self.reasoning_max_tokens)}
        else:
            reasoning_cfg = {"effort": self.reasoning_effort}
        payload: dict[str, Any] = {
            "model": _strip_provider_prefix(request.model),
            "messages": _request_to_openai_messages(request),
            "max_tokens": max_tok,
            "reasoning": reasoning_cfg,
            "provider": dict(ZERO_RETENTION_PROVIDER),
            "usage": {"include": True},
        }
        if cfg.temperature is not None:
            payload["temperature"] = float(cfg.temperature)
        if cfg.top_p is not None:
            payload["top_p"] = float(cfg.top_p)
        if cfg.seed is not None:
            payload["seed"] = int(cfg.seed)
        if cfg.stop:
            payload["stop"] = list(cfg.stop)
        if cfg.response_format is not None:
            if self.force_json_object_mode:
                payload["response_format"] = {"type": "json_object"}
            else:
                rf = dict(cfg.response_format)
                if rf.get("type") == "json_schema" and "json_schema" not in rf:
                    # Normalize lm15 flat json_schema dict to OpenAI/OpenRouter wire format.
                    schema_block: dict[str, Any] = {
                        "name": str(rf.get("name") or "response_schema"),
                        "schema": rf.get("schema") or {},
                    }
                    if "strict" in rf:
                        schema_block["strict"] = bool(rf["strict"])
                    if rf.get("description"):
                        schema_block["description"] = str(rf["description"])
                    payload["response_format"] = {
                        "type": "json_schema",
                        "json_schema": schema_block,
                    }
                elif "type" not in rf and "properties" in rf:
                    # Raw JSON schema object from lm15 -> wrap as OpenRouter json_schema.
                    payload["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": str(rf.get("title") or "dspy_structured_output"),
                            "strict": True,
                            "schema": rf,
                        },
                    }
                else:
                    payload["response_format"] = rf
        return payload

    def complete(self, request: Request) -> Response:
        """Execute one ZDR OpenRouter chat completion and return canonical `dspy.lm15.Response`."""
        self.ledger.check_budget()
        payload = self.build_wire_payload(request)
        if self.capture_last_payload:
            self.last_request_payload = json.loads(json.dumps(payload))

        t0 = time.monotonic()
        try:
            http_resp = self._client.post(OPENROUTER_CHAT_URL, json=payload)
        except httpx.HTTPError as exc:
            raise TransportError(
                f"OpenRouter transport error after {time.monotonic() - t0:.1f}s: {exc}",
                provider="openrouter",
            ) from exc

        if http_resp.status_code in (401, 403):
            raise AuthError(
                f"OpenRouter auth error HTTP {http_resp.status_code}: {http_resp.text[:300]}",
                provider="openrouter",
            )
        if http_resp.status_code == 402:
            raise BillingError(
                f"OpenRouter billing error HTTP 402: {http_resp.text[:300]}",
                provider="openrouter",
            )
        if http_resp.status_code == 429:
            raise RateLimitError(
                f"OpenRouter rate limit HTTP 429: {http_resp.text[:300]}",
                provider="openrouter",
            )
        if 400 <= http_resp.status_code < 500:
            raise InvalidRequestError(
                f"OpenRouter client error HTTP {http_resp.status_code}: {http_resp.text[:400]}",
                provider="openrouter",
            )
        if http_resp.status_code >= 500:
            raise ServerError(
                f"OpenRouter server error HTTP {http_resp.status_code}: {http_resp.text[:400]}",
                provider="openrouter",
            )

        body = http_resp.json()
        if body.get("error"):
            raise ProviderError(
                f"OpenRouter error payload: {json.dumps(body['error'])[:400]}",
                provider="openrouter",
            )

        choices = body.get("choices") or []
        if not choices:
            raise ProviderError("OpenRouter returned empty choices list", provider="openrouter")
        choice = choices[0]
        msg_obj = choice.get("message") or {}
        content = str(msg_obj.get("content") or "")
        reasoning_txt = str(msg_obj.get("reasoning") or "")
        finish_reason = _map_finish_reason(choice.get("finish_reason"))

        usage_raw = body.get("usage") or {}
        prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
        completion_tokens = int(usage_raw.get("completion_tokens") or 0)
        comp_details = usage_raw.get("completion_tokens_details") or {}
        reasoning_tokens = int(
            comp_details.get("reasoning_tokens") or usage_raw.get("reasoning_tokens") or 0
        )
        cost_usd = float(usage_raw.get("cost") or 0.0)
        self.ledger.record(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            cost_usd=cost_usd,
        )

        if not content.strip():
            raise ProviderError(
                f"OpenRouter returned empty content (finish_reason={finish_reason}, "
                f"reasoning_tokens={reasoning_tokens}, max_tokens={payload['max_tokens']})",
                provider="openrouter",
            )

        parts: list[Any] = []
        if reasoning_txt:
            parts.append(ThinkingPart(text=reasoning_txt))
        parts.append(TextPart(text=content))

        return Response(
            id=str(body.get("id") or ""),
            model=str(body.get("model") or request.model),
            message=Message(role="assistant", parts=tuple(parts)),
            finish_reason=finish_reason,
            usage=Usage(
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                reasoning_tokens=reasoning_tokens,
            ),
            provider_data=ProviderData(provider="openrouter", data={"cost_usd": cost_usd}),
        )
