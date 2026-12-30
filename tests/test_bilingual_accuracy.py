from __future__ import annotations

import json
from pathlib import Path

import pytest

from intentpulse import IntentRouter

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
TEST_DATA = ROOT / "data" / "test.jsonl"


@pytest.fixture(scope="module")
def router() -> IntentRouter:
    return IntentRouter(ARTIFACTS, runtime="onnx")


def test_held_out_bilingual_test_accuracy_above_85_percent(router: IntentRouter) -> None:
    rows = [json.loads(line) for line in TEST_DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    correct = sum(1 for r in rows if router.predict(r["text"]).intent == r["intent"])
    acc = correct / len(rows)
    assert acc >= 0.85, f"Held-out accuracy too low: {acc:.2%} ({correct}/{len(rows)})"


@pytest.mark.parametrize(
    ("query", "expected_intent", "expect_abstain"),
    [
        ("brp total omzet cabang Jakarta bulan lalu di database?", "sql_analytics", False),
        ("show top 10 accounts by revenue in Q4 from warehouse", "sql_analytics", False),
        ("apa syarat cuti tahunan di SOP HR perusahaan?", "doc_rag_lookup", False),
        ("what is our enterprise data retention policy in the MSA?", "doc_rag_lookup", False),
        ("kurs dolar USD ke rupiah hari ini berapa ya?", "web_search", False),
        ("latest release notes for PostgreSQL 17 online", "web_search", False),
        ("hitungin PPN 11% dari 25 juta dong", "math_calculation", False),
        ("convert 300 kilometers to miles", "math_calculation", False),
        ("tagihan bulan ini kok double charge, minta refund dong", "billing_invoice", False),
        ("download PDF invoice for November billing", "billing_invoice", False),
        ("API kita kena 504 gateway timeout terus abis deploy", "tech_support", False),
        ("Kubernetes pod stuck in CrashLoopBackOff OOMKilled", "tech_support", False),
        ("buatin tiket Jira buat bug login SSO sekarang", "workflow_action", False),
        ("send the weekly summary to Slack channel #ops", "workflow_action", False),
        ("halo pagi, makasih banyak ya bantuannya!", "chitchat", False),
        ("thanks a lot, have a great weekend!", "chitchat", False),
        ("resep soto betawi daging sapi santan yang enak gimana?", "out_of_scope", True),
        ("recommend the best sci-fi anime movies for tonight", "out_of_scope", True),
    ],
)
def test_unseen_bilingual_slang_queries(
    router: IntentRouter, query: str, expected_intent: str, expect_abstain: bool
) -> None:
    pred = router.predict(query)
    assert pred.intent == expected_intent, f"Query {query!r} -> got {pred.intent} ({pred.confidence:.3f})"
    assert pred.abstain is expect_abstain
