from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

from intentpulse import DynamicIntentMatcher
from intentpulse.domain.calibration import calibrated_softmax, l2_normalize

ROOT = Path(__file__).resolve().parents[1]
EXAM = json.loads((ROOT / "benchmarks" / "exam_100_questions.json").read_text(encoding="utf-8"))
VAL_LINES = [json.loads(line) for line in (ROOT / "data" / "dynamic_eval.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

CLAUSE_SPLIT_RE = re.compile(r"[.!?;]+|\b(?:btw|tapi|tapikan|namun|cuma|terus|trus|nah|oh ya|oia|however|but|also|anyway)\b", re.IGNORECASE)


def split_clauses(text: str) -> list[str]:
    parts = [p.strip() for p in CLAUSE_SPLIT_RE.split(text) if len(p.strip().split()) >= 3]
    if len(parts) <= 1:
        return [text]
    return [text, *parts]


def eval_clause_pooling(matcher: DynamicIntentMatcher, clause_weight: float, rows: list[dict], is_val: bool) -> dict:
    ok = in_ok = in_tot = ood_ok = ood_tot = 0
    lats = []
    for row in rows:
        t0 = time.perf_counter()
        defs = row["defs"]
        text = row["text"]
        chunks = split_clauses(text)
        embs = l2_normalize(matcher.backbone.encode(chunks)).astype(np.float32)
        keys, rule_proj, rule_raw, rule_tokens = matcher._get_or_encode_rules(defs)
        q_projs = matcher._q_sess.run(["projected"], {"embedding": np.ascontiguousarray(embs)})[0]
        # Shape: (n_chunks, n_rules)
        cos_mat = 0.55 * (q_projs @ rule_proj.T) + 0.45 * (embs @ rule_raw.T)
        full_cos = cos_mat[0]
        if len(chunks) > 1 and clause_weight > 0:
            max_clause_cos = cos_mat[1:].max(axis=0)
            cos_scores = np.maximum(full_cos, clause_weight * max_clause_cos + (1.0 - clause_weight) * full_cos)
        else:
            cos_scores = full_cos

        q_words = set(re.findall(r"[a-z0-9]+", text.lower()))
        lex_boost = np.array([0.06 * (len(q_words & rset) / max(1, min(len(q_words), 6))) for rset in rule_tokens], dtype=np.float64) if q_words else 0.0
        fused = cos_scores.astype(np.float64) + lex_boost

        probs = calibrated_softmax((fused * matcher.logit_scale).astype(np.float32), temperature=1.0)
        order = np.argsort(-fused)
        best_i = int(order[0])
        second_i = int(order[1]) if len(order) > 1 else best_i
        best_cos = float(cos_scores[best_i])
        margin = float(fused[best_i] - fused[second_i]) if len(order) > 1 else 1.0
        raw_prob = float(probs[best_i])
        cos_floor = matcher.min_cosine_floor

        if best_cos < cos_floor and margin < 0.14:
            port = "other"
        else:
            rel_cert = float(1.0 / (1.0 + np.exp(-14.0 * (best_cos - cos_floor))))
            final_conf = max(raw_prob, 0.65 * rel_cert + 0.35 * raw_prob)
            port = keys[best_i] if final_conf >= 0.50 else "other"

        lats.append((time.perf_counter() - t0) * 1000.0)
        expected = row.get("expected_intent") or row["expected"]
        hit = port == expected
        if hit:
            ok += 1
        if expected == "other":
            ood_tot += 1
            if hit:
                ood_ok += 1
        else:
            in_tot += 1
            if hit:
                in_ok += 1

    return {
        "split": "val_dev" if is_val else "sealed_exam",
        "clause_w": clause_weight,
        "acc": f"{ok}/{len(rows)} ({ok/len(rows)*100:.1f}%)",
        "in_domain": f"{in_ok}/{in_tot}",
        "ood": f"{ood_ok}/{ood_tot}",
        "p50_ms": round(float(np.percentile(lats, 50)), 3),
    }


def probe_id_sentiment_datasets() -> None:
    url = "https://huggingface.co/api/datasets?search=smsa&limit=10"
    req = urllib.request.Request(url, headers={"User-Agent": "intentpulse-rd/1.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    print("\n=== HF SMSA DATASETS ===")
    for it in items:
        did = it["id"]
        try:
            pq = urllib.request.urlopen(
                urllib.request.Request(f"https://huggingface.co/api/datasets/{did}/parquet", headers={"User-Agent": "intentpulse-rd/1.0"}),
                timeout=8,
            )
            pjson = json.loads(pq.read().decode("utf-8"))
            print("  PARQUET OK:", did, "->", list(pjson.keys())[:3])
        except Exception:
            pass

    # Inspect sepidmnorozy/Indonesian_sentiment parquet urls
    pq = json.loads(urllib.request.urlopen("https://huggingface.co/api/datasets/sepidmnorozy/Indonesian_sentiment/parquet", timeout=10).read().decode("utf-8"))
    print("  sepidmnorozy/Indonesian_sentiment splits:", {k: len(v) for k, v in pq.get("default", {}).items()})


def main() -> None:
    matcher = DynamicIntentMatcher(ROOT / "artifacts" / "dynamic")
    print("=== CLAUSE-AWARE POOLING ABLATION (TUNED ON VAL_DEV, VERIFIED ON EXAM) ===")
    for w in [0.0, 0.5, 0.75, 0.90, 1.0]:
        print(" ", eval_clause_pooling(matcher, w, VAL_LINES, True))
    print("--- Check on sealed exam (report-only) ---")
    for w in [0.0, 0.75, 0.90]:
        print(" ", eval_clause_pooling(matcher, w, EXAM, False))
    probe_id_sentiment_datasets()


if __name__ == "__main__":
    main()
