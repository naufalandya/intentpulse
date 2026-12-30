from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from intentpulse import IntentRouter
from intentpulse.interfaces.cli import main as cli_main
from intentpulse.interfaces.http_api import create_app

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


@pytest.fixture(scope="module")
def onnx_router() -> IntentRouter:
    return IntentRouter(ARTIFACTS, runtime="onnx")


@pytest.fixture(scope="module")
def numpy_router(onnx_router: IntentRouter) -> IntentRouter:
    return IntentRouter(ARTIFACTS, runtime="numpy", backbone=onnx_router.backbone)


def test_onnx_and_numpy_runtimes_match_numerically(
    onnx_router: IntentRouter, numpy_router: IntentRouter
) -> None:
    queries = [
        "Show total revenue by region for Q4",
        "Hitung PPN 11% dari 15 juta",
        "API kita kena 504 timeout terus",
        "Resep nasi goreng kampung enak",
    ]
    for q in queries:
        p_onnx = onnx_router.predict(q)
        p_np = numpy_router.predict(q)
        assert p_onnx.intent == p_np.intent
        assert abs(p_onnx.confidence - p_np.confidence) < 1e-3
        assert p_onnx.abstain == p_np.abstain


def test_empty_input_abstains_safely(onnx_router: IntentRouter) -> None:
    pred = onnx_router.predict("   ")
    assert pred.abstain is True
    assert pred.abstain_reason == "empty_input"
    assert pred.confidence == 0.0


def test_batch_prediction_matches_single_predictions(onnx_router: IntentRouter) -> None:
    texts = [
        "Download PDF invoice #INV-991",
        "Jadwalkan meeting tim infra besok jam 10",
        "Halo selamat pagi!",
    ]
    batch = onnx_router.predict_batch(texts, top_k=3)
    assert len(batch) == len(texts)
    for t, bp in zip(texts, batch):
        sp = onnx_router.predict(t, top_k=3)
        assert bp.intent == sp.intent
        assert abs(bp.confidence - sp.confidence) < 1e-4


def test_fastapi_http_endpoints(onnx_router: IntentRouter) -> None:
    app = create_app(ARTIFACTS, router=onnx_router)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_one = client.post("/v1/intent", json={"text": "Hitung 11% PPN dari 20 juta", "top_k": 3})
    assert r_one.status_code == 200
    body = r_one.json()
    assert body["intent"] == "math_calculation"
    assert body["abstain"] is False
    assert body["latency_ms"] < 25.0
    assert len(body["top_k"]) == 3

    r_batch = client.post(
        "/v1/intent/batch",
        json={"texts": ["API return 504 timeout", "Halo pagi!"], "top_k": 2},
    )
    assert r_batch.status_code == 200
    assert r_batch.json()["count"] == 2


def test_cli_predict_returns_strict_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["predict", "Berapa kurs USD ke IDR hari ini?", "--model-dir", str(ARTIFACTS)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["intent"] == "web_search"
    assert "scores" in out and "latency_ms" in out


def test_single_query_cpu_p95_under_5ms(onnx_router: IntentRouter) -> None:
    queries = [
        "berapa total transaksi bulan lalu per cabang?",
        "hitung PPN 11% dari 12.500.000",
        "API kita kena 504 gateway timeout",
        "buatin tiket Jira buat bug login",
        "apa syarat cuti tahunan di SOP HR?",
    ]
    # Warmup
    for q in queries:
        onnx_router.predict(q)
    lats = [onnx_router.predict(queries[i % len(queries)]).latency_ms for i in range(200)]
    p95 = float(np.percentile(lats, 95))
    assert p95 < 5.0, f"Expected p95 < 5.0 ms, got {p95:.3f} ms"
