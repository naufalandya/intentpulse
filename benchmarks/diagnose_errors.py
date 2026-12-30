from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from intentpulse import DynamicIntentMatcher

ROOT = Path(__file__).resolve().parents[1]
EXAM = json.loads((ROOT / "benchmarks" / "exam_100_questions.json").read_text(encoding="utf-8"))
RESULTS = json.loads((ROOT / "benchmarks" / "exam_100_results.json").read_text(encoding="utf-8"))

matcher = DynamicIntentMatcher(ROOT / "artifacts" / "dynamic")

print("=== ALL 11 INTENTPULSE ERRORS (WITH FULL DIAGNOSTICS) ===")
for q, r in zip(EXAM, RESULTS["per_question"]):
    res = matcher.match_intent_defs(q["text"], q["defs"], threshold=0.50)
    if res.matched_port != q["expected_intent"]:
        print(
            f"Q{q['id']:03d} [{q['workflow']:15s}] KEY={q['expected_intent']:17s} "
            f"PORT={res.matched_port:17s} ARGMAX={res.intent:17s} "
            f"cos={res.best_cosine:.3f} margin={res.margin:.3f} conf={res.confidence:.3f} | {q['text']}"
        )

print("\n=== SENTIMENT CONFUSION MATRIX (true -> pred) ===")
cm: Counter[tuple[str, str]] = Counter()
for q in EXAM:
    res = matcher.match_intent_defs(q["text"], q["defs"], threshold=0.50)
    cm[(q["expected_sentiment"], res.sentiment)] += 1
for (t, p), c in sorted(cm.items()):
    print(f"  true={t:8s} -> pred={p:8s} : {c}")
