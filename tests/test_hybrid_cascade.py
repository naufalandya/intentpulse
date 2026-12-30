from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from intentpulse import (
    CheckIntentResult,
    DynamicIntentMatcher,
    FallbackDecision,
    HybridIntentCascade,
)

ROOT = Path(__file__).resolve().parents[1]
DYN_ARTIFACTS = ROOT / "artifacts" / "dynamic"


class _StubLLM:
    def __init__(self, intent: str = "billing_invoice", confidence: float = 0.94, sentiment: str = "neutral", fail: bool = False) -> None:
        self.intent = intent
        self.confidence = confidence
        self.sentiment = sentiment
        self.fail = fail
        self.calls = 0

    def resolve(self, text: str, defs: list[dict[str, Any]], stage1: CheckIntentResult) -> FallbackDecision:
        self.calls += 1
        if self.fail:
            raise TimeoutError("simulated upstream LLM timeout")
        return FallbackDecision(
            intent=self.intent,
            confidence=self.confidence,
            sentiment=self.sentiment,
            provider="stub_llm",
            latency_ms=12.5,
        )


@pytest.fixture(scope="module")
def matcher() -> DynamicIntentMatcher:
    return DynamicIntentMatcher(DYN_ARTIFACTS)


def test_high_confidence_query_avoids_llm_completely(matcher: DynamicIntentMatcher) -> None:
    stub = _StubLLM()
    cascade = HybridIntentCascade(matcher, fallback=stub)
    defs = [
        {"key": "reservasi", "label": "Reservasi Meja", "description": "Pelanggan ingin booking atau memesan meja makan di restoran"},
        {"key": "lokasi_jam", "label": "Lokasi & Jam Buka", "description": "Pelanggan menanyakan alamat cabang atau jam buka restoran"},
    ]
    res = cascade.route("Halo kak, mau booking meja untuk 6 orang besok malam jam 7", defs)
    assert res.matched_port == "reservasi"
    assert res.source == "zero_llm_onnx"
    assert res.needs_llm_fallback is False
    assert stub.calls == 0
    assert cascade.telemetry.llm_avoided_pct == 100.0


def test_deep_ood_query_avoids_llm_and_returns_other(matcher: DynamicIntentMatcher) -> None:
    stub = _StubLLM(intent="reservasi")
    cascade = HybridIntentCascade(matcher, fallback=stub)
    defs = [
        {"key": "reservasi", "label": "Reservasi Meja", "description": "Pelanggan ingin booking meja makan"},
        {"key": "menu_harga", "label": "Menu & Harga", "description": "Pelanggan menanyakan daftar menu makanan dan harga"},
    ]
    res = cascade.route("Siapa pemenang Piala Dunia FIFA 2022 dan berapa skornya?", defs)
    assert res.matched_port == "other"
    assert res.source == "zero_llm_onnx"
    assert stub.calls == 0


def test_borderline_query_escalates_to_llm_fallback(matcher: DynamicIntentMatcher) -> None:
    stub = _StubLLM(intent="order_complaint", confidence=0.95, sentiment="negative")
    cascade = HybridIntentCascade(matcher, fallback=stub, escalation_confidence=0.92, escalation_margin=0.25)
    defs = [
        {"key": "order_status", "label": "Order Status", "description": "Customer checks shipping or order delivery status"},
        {"key": "order_complaint", "label": "Order Complaint", "description": "Customer complains about missing, wrong, or damaged items in an order"},
    ]
    res = cascade.route("Saya pesan 3 porsi bakmi tapi yang datang cuma 2, kecewa banget!", defs)
    assert stub.calls == 1
    assert res.matched_port == "order_complaint"
    assert res.source == "hybrid_llm_fallback(stub_llm)"
    assert res.escalation_reason is not None
    assert cascade.telemetry.llm_escalated == 1


def test_llm_timeout_gracefully_degrades_to_stage1(matcher: DynamicIntentMatcher) -> None:
    stub = _StubLLM(fail=True)
    cascade = HybridIntentCascade(matcher, fallback=stub, escalation_confidence=0.99)
    defs = [
        {"key": "order_status", "label": "Order Status", "description": "Customer checks shipping or order delivery status"},
        {"key": "order_complaint", "label": "Order Complaint", "description": "Customer complains about missing, wrong, or damaged items in an order"},
    ]
    res = cascade.route("Saya pesan 3 porsi bakmi tapi yang datang cuma 2, kecewa banget!", defs)
    assert stub.calls == 1
    assert res.source == "zero_llm_degraded_on_llm_error"
    assert res.needs_llm_fallback is True
    assert cascade.telemetry.llm_errors == 1


def test_llm_hallucinated_intent_key_sanitized_to_other(matcher: DynamicIntentMatcher) -> None:
    stub = _StubLLM(intent="nonexistent_hallucinated_key", confidence=0.99)
    cascade = HybridIntentCascade(matcher, fallback=stub, escalation_confidence=0.99)
    defs = [
        {"key": "order_status", "label": "Order Status", "description": "Customer checks shipping or order delivery status"},
        {"key": "order_complaint", "label": "Order Complaint", "description": "Customer complains about missing, wrong, or damaged items in an order"},
    ]
    res = cascade.route("Saya pesan 3 porsi bakmi tapi yang datang cuma 2, kecewa banget!", defs)
    assert stub.calls == 1
    assert res.matched_port == "other"
