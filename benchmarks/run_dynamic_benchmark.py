from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from intentpulse import DynamicIntentMatcher


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    dyn_dir = root / "artifacts" / "dynamic"
    data_dir = root / "data"

    matcher = DynamicIntentMatcher(dyn_dir)

    for split_name, fname in (
        ("Seen Verticals (Held-out Utterances)", "dynamic_eval.jsonl"),
        ("COMPLETELY UNSEEN Zero-Shot Verticals (Property + Automotive)", "dynamic_zero_shot_unseen.jsonl"),
    ):
        rows = [json.loads(l) for l in (data_dir / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
        # Warm rule cache
        for r in rows:
            matcher.match_intent_defs(r["text"], r["defs"])

        in_ok = in_tot = ood_ok = ood_tot = 0
        lats: list[float] = []
        for r in rows:
            res = matcher.match_intent_defs(r["text"], r["defs"], threshold=0.50)
            lats.append(res.latency_ms)
            if r["expected"] == "other":
                ood_tot += 1
                if res.matched_port == "other":
                    ood_ok += 1
            else:
                in_tot += 1
                if res.matched_port == r["expected"]:
                    in_ok += 1

        arr = np.array(lats)
        print(f"=== {split_name} ===")
        print(
            f"  In-Domain Routing Acc : {in_ok}/{in_tot} ({in_ok/max(1,in_tot)*100:.1f}%) | "
            f"OOD -> `other` Recall : {ood_ok}/{ood_tot} ({ood_ok/max(1,ood_tot)*100:.1f}%)"
        )
        print(
            f"  Cached-Rule CPU Lat   : p50={np.percentile(arr, 50):.3f} ms | "
            f"p95={np.percentile(arr, 95):.3f} ms | p99={np.percentile(arr, 99):.3f} ms"
        )

    # Sustained throughput test (1,000 live dynamic check_intent + sentiment calls)
    sample_rows = [json.loads(l) for l in (data_dir / "dynamic_zero_shot_unseen.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    iters = 1000
    t0 = time.perf_counter()
    for i in range(iters):
        r = sample_rows[i % len(sample_rows)]
        matcher.match_intent_defs(r["text"], r["defs"])
    elapsed = time.perf_counter() - t0
    print(f"\nSustained Dynamic check_intent + Sentiment Throughput: {iters/elapsed:,.0f} req/s ({(elapsed/iters)*1000:.3f} ms/req)")

    # Print sample JSON matching workflow check_intent contract
    demo = sample_rows[0]
    print("\n=== Sample Zero-Shot Unseen Workflow JSON Response ===")
    print(f"Workflow: {demo['workflow']} | Text: {demo['text']!r}")
    print(json.dumps(matcher.match_intent_defs(demo["text"], demo["defs"]).to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
