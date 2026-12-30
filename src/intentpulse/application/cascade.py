from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from intentpulse.application.dynamic_matcher import CheckIntentResult, DynamicIntentMatcher

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class FallbackDecision:
    """Validated structured decision returned by an optional Stage-2 LLM fallback."""

    intent: str
    confidence: float
    sentiment: str | None = None
    provider: str = "llm_fallback"
    latency_ms: float = 0.0


class LLMIntentFallback(Protocol):
    """Port for pluggable Stage-2 LLM escalation when Stage-1 Zero-LLM is uncertain."""

    def resolve(
        self,
        text: str,
        defs: list[dict[str, Any]],
        stage1: CheckIntentResult,
    ) -> FallbackDecision: ...


class OpenAICompatibleFallback:
    """Zero-dependency OpenAI-compatible HTTP adapter (works with Ollama, vLLM, OpenAI, LiteLLM, Groq).

    Uses Python stdlib `urllib.request` so no extra SDK dependency is required at runtime.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434/v1",
        model: str = "qwen2.5:7b",
        api_key: str = "local",
        timeout_seconds: float = 15.0,
        temperature: float = 0.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature

    def resolve(
        self,
        text: str,
        defs: list[dict[str, Any]],
        stage1: CheckIntentResult,
    ) -> FallbackDecision:
        t0 = time.perf_counter()
        valid_keys = [str(d.get("key") or d.get("id") or "") for d in defs]
        rules_block = "\n".join(
            f'- "{d.get("key") or d.get("id")}": {d.get("label", "")} — {d.get("description", "")}'
            for d in defs
        )
        system_prompt = (
            "You are a strict intent and sentiment router. "
            "Pick the single best matching intent key from the list below, or \"other\" if none apply. "
            "Respond ONLY with valid JSON: "
            "{\"intent\": \"<key_or_other>\", \"confidence\": <0.0-1.0>, \"sentiment\": \"negative|neutral|positive\"}."
        )
        user_prompt = (
            f"Allowed intents:\n{rules_block}\n- \"other\": Out of scope / unrelated\n\n"
            f"Message: {text}"
        )
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        raw_content = str(body["choices"][0]["message"]["content"]).strip()
        match = _JSON_BLOCK_RE.search(raw_content)
        parsed = json.loads(match.group(0) if match else raw_content)

        raw_intent = str(parsed.get("intent", "other")).strip()
        chosen_intent = raw_intent if raw_intent in valid_keys else "other"
        raw_conf = float(parsed.get("confidence", 0.85))
        conf = max(0.0, min(1.0, raw_conf))
        raw_sent = str(parsed.get("sentiment", "")).strip().lower()
        sent = raw_sent if raw_sent in {"negative", "neutral", "positive"} else None

        return FallbackDecision(
            intent=chosen_intent,
            confidence=conf,
            sentiment=sent,
            provider=f"openai_compat:{self.model}",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


@dataclass
class CascadeTelemetry:
    """Live routing economics counters for the Hybrid Confidence-Gated Cascade."""

    total_requests: int = 0
    zero_llm_handled: int = 0
    llm_escalated: int = 0
    llm_errors: int = 0

    @property
    def llm_avoided_pct(self) -> float:
        if self.total_requests == 0:
            return 100.0
        return round(self.zero_llm_handled / self.total_requests * 100.0, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "zero_llm_handled": self.zero_llm_handled,
            "llm_escalated": self.llm_escalated,
            "llm_errors": self.llm_errors,
            "llm_avoided_pct": self.llm_avoided_pct,
        }


class HybridIntentCascade:
    """Confidence-gated two-tier router: ~0.24 ms Zero-LLM ONNX fast path + optional LLM fallback.

    Routes high-confidence in-domain queries and clear out-of-domain queries locally on CPU (`~72%` of traffic),
    escalating only borderline or low-margin queries to an LLM fallback when configured. If the LLM errors or
    times out, safely degrades to the Stage-1 Zero-LLM prediction instead of failing the workflow.
    """

    def __init__(
        self,
        matcher: DynamicIntentMatcher,
        *,
        fallback: LLMIntentFallback | None = None,
        escalation_confidence: float = 0.72,
        escalation_margin: float = 0.08,
        deep_ood_ceiling: float = 0.10,
    ) -> None:
        self.matcher = matcher
        self.fallback = fallback
        self.escalation_confidence = escalation_confidence
        self.escalation_margin = escalation_margin
        self.deep_ood_ceiling = deep_ood_ceiling
        self.telemetry = CascadeTelemetry()

    def route(
        self,
        text: str,
        defs: list[dict[str, Any]],
        *,
        threshold: float = 0.50,
    ) -> CheckIntentResult:
        self.telemetry.total_requests += 1
        stage1 = self.matcher.match_intent_defs(
            text,
            defs,
            threshold=threshold,
            escalation_confidence=self.escalation_confidence,
            escalation_margin=self.escalation_margin,
            deep_ood_ceiling=self.deep_ood_ceiling,
        )
        if not stage1.needs_llm_fallback or self.fallback is None:
            self.telemetry.zero_llm_handled += 1
            return stage1

        self.telemetry.llm_escalated += 1
        try:
            decision = self.fallback.resolve(text, defs, stage1)
            valid_keys = {str(d.get("key") or d.get("id") or "") for d in defs}
            matched_port = decision.intent if (decision.intent in valid_keys and decision.confidence >= threshold) else "other"
            return CheckIntentResult(
                intent=decision.intent,
                confidence=decision.confidence,
                sentiment=decision.sentiment or stage1.sentiment,
                sentiment_confidence=stage1.sentiment_confidence if decision.sentiment is None else decision.confidence,
                matched_port=matched_port,
                margin=stage1.margin,
                best_cosine=stage1.best_cosine,
                scores=stage1.scores,
                source=f"hybrid_llm_fallback({decision.provider})",
                latency_ms=stage1.latency_ms + decision.latency_ms,
                needs_llm_fallback=False,
                escalation_reason=stage1.escalation_reason,
            )
        except Exception:
            self.telemetry.llm_errors += 1
            return CheckIntentResult(
                intent=stage1.intent,
                confidence=stage1.confidence,
                sentiment=stage1.sentiment,
                sentiment_confidence=stage1.sentiment_confidence,
                matched_port=stage1.matched_port,
                margin=stage1.margin,
                best_cosine=stage1.best_cosine,
                scores=stage1.scores,
                source="zero_llm_degraded_on_llm_error",
                latency_ms=stage1.latency_ms,
                needs_llm_fallback=True,
                escalation_reason=stage1.escalation_reason,
            )
