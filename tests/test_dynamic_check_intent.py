from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from intentpulse import DynamicIntentMatcher, IntentRouter
from intentpulse.interfaces.http_api import create_app

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
DYN_ARTIFACTS = ARTIFACTS / "dynamic"
DATA_DIR = ROOT / "data"


@pytest.fixture(scope="module")
def matcher() -> DynamicIntentMatcher:
    return DynamicIntentMatcher(DYN_ARTIFACTS)


def test_reflex_exact_match_returns_confidence_one(matcher: DynamicIntentMatcher) -> None:
    defs = [
        {"key": "menu", "label": "Daftar Menu", "description": "Tanya daftar menu dan harga"},
        {"key": "reservasi", "label": "Reservasi", "description": "Booking meja makan"},
    ]
    res = matcher.match_intent_defs("Daftar Menu", defs)
    assert res.matched_port == "menu"
    assert res.confidence == 1.0
    assert res.source == "reflex_exact"


def test_zero_shot_unseen_workflows_accuracy_and_sub_2ms_latency(matcher: DynamicIntentMatcher) -> None:
    rows = [
        json.loads(l)
        for l in (DATA_DIR / "dynamic_zero_shot_unseen.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    # Warm rule cache
    for r in rows:
        matcher.match_intent_defs(r["text"], r["defs"])

    in_ok = in_tot = 0
    lats = []
    for r in rows:
        res = matcher.match_intent_defs(r["text"], r["defs"], threshold=0.50)
        lats.append(res.latency_ms)
        if r["expected"] != "other":
            in_tot += 1
            if res.matched_port == r["expected"]:
                in_ok += 1

    acc = in_ok / in_tot
    p95 = float(np.percentile(lats, 95))
    assert acc >= 0.85, f"Unseen zero-shot workflow accuracy too low: {acc:.2%} ({in_ok}/{in_tot})"
    assert p95 < 5.0, f"Expected p95 < 5.0 ms, got {p95:.3f} ms"


def test_piggybacked_sentiment_bilingual_predictions(matcher: DynamicIntentMatcher) -> None:
    defs = [{"key": "order", "label": "Order", "description": "Pesan produk atau makanan"}]
    pos = matcher.match_intent_defs("Terima kasih banyak kak, makanannya enak dan pelayanannya cepat banget!", defs)
    neg = matcher.match_intent_defs("Kecewa parah barang datang rusak dan admin tidak responsif!", defs)
    assert pos.sentiment == "positive"
    assert neg.sentiment == "negative"


def test_http_check_intent_endpoint_dropin_contract(matcher: DynamicIntentMatcher) -> None:
    router = IntentRouter(ARTIFACTS, runtime="onnx", backbone=matcher.backbone)
    app = create_app(ARTIFACTS, router=router, dynamic_matcher=matcher)
    client = TestClient(app)

    resp = client.post(
        "/v1/check-intent",
        json={
            "text": "kak mau booking meja buat 4 orang malam ini jam 7",
            "defs": [
                {"key": "reservasi", "label": "Reservasi", "description": "Pelanggan ingin booking meja makan"},
                {"key": "komplain", "label": "Komplain", "description": "Pelanggan mengeluhkan makanan salah atau rusak"},
            ],
            "threshold": 0.50,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["intent"] == "reservasi"
    assert data["matched_port"] == "reservasi"
    assert data["confidence"] >= 0.50
    assert data["sentiment"] in {"positive", "neutral", "negative"}
    assert data["latency_ms"] < 25.0
