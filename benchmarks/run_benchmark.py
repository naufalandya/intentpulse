from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from intentpulse import IntentRouter


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    artifact_dir = root / "artifacts"
    test_path = root / "data" / "test.jsonl"

    rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [r["text"] for r in rows]
    labels = [r["intent"] for r in rows]

    print("=== IntentPulse Live Zero-LLM CPU Benchmark ===")
    for rt in ("onnx", "numpy"):
        router = IntentRouter(artifact_dir, runtime=rt)
        # Warmup
        for t in texts[:20]:
            router.predict(t)

        # Single-query latency benchmark (1,000 sequential calls)
        latencies: list[float] = []
        t0 = time.perf_counter()
        iters = 1000
        for i in range(iters):
            pred = router.predict(texts[i % len(texts)])
            latencies.append(pred.latency_ms)
        elapsed = time.perf_counter() - t0
        arr = np.array(latencies)

        # Held-out test accuracy
        correct = 0
        for t, y in zip(texts, labels):
            p = router.predict(t)
            if p.intent == y:
                correct += 1
        acc = correct / len(texts)

        print(
            f"  [{rt:5s}] held-out acc={acc*100:.2f}% ({correct}/{len(texts)}) | "
            f"p50={np.percentile(arr, 50):.3f} ms | p95={np.percentile(arr, 95):.3f} ms | "
            f"p99={np.percentile(arr, 99):.3f} ms | throughput={iters/elapsed:,.0f} req/s"
        )

    # Sample live unseen bilingual + slang JSON predictions
    router = IntentRouter(artifact_dir, runtime="onnx")
    unseen_queries = [
        "brp total omzet cabang Jakarta bulan lalu di database?",
        "hitungin PPN 11% dari 25 juta dong",
        "API kita kena 504 gateway timeout terus abis deploy",
        "buatin tiket Jira buat bug login SSO sekarang",
        "tagihan bulan ini kok double charge, minta refund dong",
        "apa syarat cuti tahunan di SOP HR perusahaan?",
        "kurs dolar USD ke rupiah hari ini berapa ya?",
        "halo pagi, makasih banyak ya bantuannya!",
        "resep soto betawi daging sapi santan yang enak gimana?",
    ]
    print("\n=== Unseen Bilingual + Slang Live JSON Predictions ===")
    for q in unseen_queries:
        res = router.predict(q, top_k=2).to_dict()
        print(
            f"  Q: {q}\n"
            f"     -> intent={res['intent']} | conf={res['confidence']:.4f} | "
            f"abstain={res['abstain']} | latency={res['latency_ms']:.3f} ms"
        )


if __name__ == "__main__":
    main()
