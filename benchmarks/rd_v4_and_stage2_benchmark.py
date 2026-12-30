from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from intentpulse import DynamicIntentMatcher
from intentpulse.application.dynamic_trainer import format_intent_rule_text
from intentpulse.application.large_scale_trainer import LargeScaleCheckIntentTrainer

ROOT = Path(__file__).resolve().parents[1]
EXAM = json.loads((ROOT / "benchmarks" / "exam_100_questions.json").read_text(encoding="utf-8"))
VAL_DEV = [json.loads(l) for l in (ROOT / "data" / "dynamic_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
PREV = json.loads((ROOT / "benchmarks" / "exam_100_results.json").read_text(encoding="utf-8"))


class ZeroLLMOmnxCrossEncoder:
    """100% Zero-LLM Stage-2 Multilingual Cross-Encoder running quantized INT8 AVX2 ONNX on CPU."""

    def __init__(self, repo_id: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1") -> None:
        self.repo_id = repo_id
        model_path = hf_hub_download(repo_id=repo_id, filename="onnx/model_quint8_avx2.onnx")
        tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")
        self.model_size_mb = round(Path(model_path).stat().st_size / (1024 * 1024), 1)
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.sess.get_inputs()]
        # Warmup
        self.score_pairs("warmup", ["warmup rule"])

    def score_pairs(self, query: str, rule_texts: list[str]) -> np.ndarray:
        encodings = self.tokenizer.encode_batch([(query, rt) for rt in rule_texts])
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
        logits = self.sess.run(None, feeds)[0]
        return np.asarray(logits, dtype=np.float64).reshape(-1)


def main() -> None:
    print("=== STEP 1: Training intentpulse v4 (Clause-Aware Pooling + IndoNLU SmSA Sentiment) ===")
    manifest = LargeScaleCheckIntentTrainer().train_and_export(
        data_dir=ROOT / "data",
        output_dir=ROOT / "artifacts" / "dynamic",
    )
    print(
        f"v4 Trained in {manifest['training_corpus']['total_train_seconds']}s | "
        f"min_cosine_floor={manifest['min_cosine_floor']} | "
        f"SmSA-ID test acc={manifest['metrics']['sentiment_smsa_id_test_acc']} | "
        f"WA-ID test acc={manifest['metrics']['sentiment_id_test_acc']}"
    )

    matcher = DynamicIntentMatcher(ROOT / "artifacts" / "dynamic")
    # Warm workflow caches
    seen: set[str] = set()
    for q in EXAM:
        if q["workflow"] not in seen:
            matcher.match_intent_defs("warmup", q["defs"])
            seen.add(q["workflow"])

    # Evaluate Stage-1 Single-Stage Zero-LLM (v4)
    v4_ok = v4_in_ok = v4_in_tot = v4_ood_ok = v4_ood_tot = v4_uns_ok = v4_uns_tot = v4_sent_ok = 0
    v4_lats: list[float] = []
    v4_preds: list[dict[str, Any]] = []
    v4_errors = []
    sent_errors = []

    for q in EXAM:
        res = matcher.match_intent_defs(q["text"], q["defs"], threshold=0.50)
        v4_lats.append(res.latency_ms)
        v4_preds.append(res.to_dict())
        if res.sentiment == q["expected_sentiment"]:
            v4_sent_ok += 1
        else:
            sent_errors.append((q["id"], q["expected_sentiment"], res.sentiment, round(res.sentiment_confidence, 3), q["text"][:60]))
        hit = res.matched_port == q["expected_intent"]
        if hit:
            v4_ok += 1
        else:
            v4_errors.append((q["id"], q["workflow"], q["expected_intent"], res.matched_port, res.intent, round(res.best_cosine, 3), round(res.confidence, 3), q["text"][:55]))
        if q["expected_intent"] == "other":
            v4_ood_tot += 1
            if hit:
                v4_ood_ok += 1
        else:
            v4_in_tot += 1
            if hit:
                v4_in_ok += 1
            if q["workflow"] == "unseen_travel":
                v4_uns_tot += 1
                if hit:
                    v4_uns_ok += 1

    v4_arr = np.array(v4_lats)
    v4_summary = {
        "overall_accuracy": round(v4_ok / 100 * 100, 1),
        "overall_correct": f"{v4_ok}/100",
        "in_domain_accuracy": round(v4_in_ok / v4_in_tot * 100, 1),
        "in_domain_correct": f"{v4_in_ok}/{v4_in_tot}",
        "ood_other_recall": round(v4_ood_ok / v4_ood_tot * 100, 1),
        "ood_correct": f"{v4_ood_ok}/{v4_ood_tot}",
        "unseen_vertical_acc": round(v4_uns_ok / v4_uns_tot * 100, 1),
        "unseen_vertical_correct": f"{v4_uns_ok}/{v4_uns_tot}",
        "sentiment_accuracy": round(v4_sent_ok / 100 * 100, 1),
        "sentiment_correct": f"{v4_sent_ok}/100",
        "total_time_ms": round(float(np.sum(v4_arr)), 1),
        "p50_ms": round(float(np.percentile(v4_arr, 50)), 3),
        "p95_ms": round(float(np.percentile(v4_arr, 95)), 3),
    }

    print("\n=== STEP 2: Loading 100% Zero-LLM Stage-2 INT8 ONNX Cross-Encoder ===")
    reranker = ZeroLLMOmnxCrossEncoder()
    print(f"Loaded {reranker.repo_id} INT8 AVX2 ONNX ({reranker.model_size_mb} MB)")

    # Calibrate Stage-2 Cross-Encoder OOD logit floor strictly on VAL_DEV (`dynamic_eval.jsonl` - ZERO exam leakage!)
    val_in_logits, val_ood_logits = [], []
    for row in VAL_DEV:
        rtexts = [format_intent_rule_text(d) for d in row["defs"]]
        sc = reranker.score_pairs(row["text"], rtexts)
        if row["expected"] == "other":
            val_ood_logits.append(float(np.max(sc)))
        else:
            val_in_logits.append(float(np.max(sc)))
    ce_ood_p90 = float(np.percentile(val_ood_logits, 90))
    ce_in_p10 = float(np.percentile(val_in_logits, 10))
    ce_logit_floor = round((ce_ood_p90 + ce_in_p10) / 2.0, 3)
    print(f"Calibrated Stage-2 CE OOD logit floor on dynamic_eval.jsonl: ood_p90={ce_ood_p90:.3f}, in_p10={ce_in_p10:.3f} -> floor={ce_logit_floor:.3f}")

    # Evaluate Pure Stage-2 Cross-Encoder on ALL 100 questions (baseline) AND Cascade (Stage-1 v4 -> Stage-2 CE)
    ce_all_ok = ce_all_in = ce_all_ood = 0
    ce_all_lats: list[float] = []

    cas_ok = cas_in = cas_ood = cas_uns = cas_escalated = 0
    cas_lats: list[float] = []
    cas_errors = []

    for q, p4 in zip(EXAM, v4_preds):
        keys = [str(d.get("key") or d.get("id")) for d in q["defs"]]
        rtexts = [format_intent_rule_text(d) for d in q["defs"]]

        # Pure Stage-2 CE timing & prediction
        t0 = time.perf_counter()
        ce_scores = reranker.score_pairs(q["text"], rtexts)
        ce_ms = (time.perf_counter() - t0) * 1000.0
        ce_all_lats.append(ce_ms)
        ce_best_i = int(np.argmax(ce_scores))
        ce_best_logit = float(ce_scores[ce_best_i])
        ce_port = keys[ce_best_i] if ce_best_logit >= ce_logit_floor else "other"
        if ce_port == q["expected_intent"]:
            ce_all_ok += 1
            if q["expected_intent"] == "other":
                ce_all_ood += 1
            else:
                ce_all_in += 1

        # 100% Zero-LLM Two-Stage Cascade:
        # Accept Stage-1 (0.19 ms) if confident in-domain OR clearly deep OOD (best_cosine < 0.10)
        if (p4["matched_port"] != "other" and p4["confidence"] >= 0.72 and p4["margin"] >= 0.08) or (
            p4["matched_port"] == "other" and p4["best_cosine"] < 0.10
        ):
            chosen = p4["matched_port"]
            cas_lats.append(p4["latency_ms"])
        else:
            cas_escalated += 1
            chosen = ce_port
            cas_lats.append(p4["latency_ms"] + ce_ms)

        if chosen == q["expected_intent"]:
            cas_ok += 1
            if q["expected_intent"] == "other":
                cas_ood += 1
            else:
                cas_in += 1
                if q["workflow"] == "unseen_travel":
                    cas_uns += 1
        else:
            cas_errors.append((q["id"], q["workflow"], q["expected_intent"], chosen, round(ce_best_logit, 2), q["text"][:55]))

    # Hybrid v4 + Qwen2.5:7b
    hyb_ok = hyb_esc = 0
    hyb_lats: list[float] = []
    for q, p4, prev_row in zip(EXAM, v4_preds, PREV["per_question"]):
        if (p4["matched_port"] != "other" and p4["confidence"] >= 0.72 and p4["margin"] >= 0.08) or (
            p4["matched_port"] == "other" and p4["best_cosine"] < 0.10
        ):
            chosen = p4["matched_port"]
            hyb_lats.append(p4["latency_ms"])
        else:
            hyb_esc += 1
            chosen = prev_row["qwen2.5_7b"]
            hyb_lats.append(p4["latency_ms"] + PREV["summary"]["ollama_qwen2.5_7b"]["p50_ms"])
        if chosen == q["expected_intent"]:
            hyb_ok += 1

    ce_arr = np.array(ce_all_lats)
    cas_arr = np.array(cas_lats)

    results = {
        "intentpulse_v2_baseline": PREV["summary"]["intentpulse_zero_llm_onnx"],
        "intentpulse_v4_single_stage_zero_llm": v4_summary,
        "pure_stage2_cross_encoder_int8_onnx": {
            "model": reranker.repo_id,
            "size_mb": reranker.model_size_mb,
            "calibrated_ood_floor": ce_logit_floor,
            "overall_correct": f"{ce_all_ok}/100",
            "in_domain_correct": f"{ce_all_in}/85",
            "ood_correct": f"{ce_all_ood}/15",
            "p50_ms": round(float(np.percentile(ce_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(ce_arr, 95)), 2),
            "total_time_ms": round(float(np.sum(ce_arr)), 1),
        },
        "zero_llm_two_stage_cascade_v4_plus_ce": {
            "overall_correct": f"{cas_ok}/100",
            "in_domain_correct": f"{cas_in}/85",
            "ood_correct": f"{cas_ood}/15",
            "unseen_vertical_correct": f"{cas_uns}/17",
            "stage1_fast_path_pct": 100 - cas_escalated,
            "escalated_to_stage2_ce": f"{cas_escalated}/100",
            "p50_ms": round(float(np.percentile(cas_arr, 50)), 3),
            "p95_ms": round(float(np.percentile(cas_arr, 95)), 2),
            "total_time_ms": round(float(np.sum(cas_arr)), 1),
        },
        "hybrid_v4_plus_qwen7b": {
            "overall_correct": f"{hyb_ok}/100",
            "llm_calls_avoided_pct": 100 - hyb_esc,
            "escalated_to_llm": f"{hyb_esc}/100",
            "p50_ms": round(float(np.percentile(hyb_lats, 50)), 3),
        },
        "ollama_llama3.2_3b": PREV["summary"]["ollama_llama3.2_3b"],
        "ollama_qwen2.5_7b": PREV["summary"]["ollama_qwen2.5_7b"],
        "v4_intent_errors": v4_errors,
        "cascade_errors": cas_errors,
        "v4_sentiment_errors_count": len(sent_errors),
    }

    (ROOT / "benchmarks" / "exam_100_v4_rd_full.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n================ FINAL R&D BENCHMARK (SEALED 100-Q EXAM) ================")
    print("v2 baseline (0.195ms)       :", PREV["summary"]["intentpulse_zero_llm_onnx"]["overall_correct"], "| OOD:", PREV["summary"]["intentpulse_zero_llm_onnx"]["ood_correct"], "| Sent:", PREV["summary"]["intentpulse_zero_llm_onnx"]["sentiment_correct"])
    print("v4 Single-Stage (0.19ms)    :", v4_summary["overall_correct"], "| OOD:", v4_summary["ood_correct"], "| Unseen:", v4_summary["unseen_vertical_correct"], "| Sent:", v4_summary["sentiment_correct"], f"| p50={v4_summary['p50_ms']}ms")
    print("Pure CE INT8 ONNX (Zero-LLM):", f"{ce_all_ok}/100 | In:{ce_all_in}/85 | OOD:{ce_all_ood}/15 | p50={np.percentile(ce_arr,50):.2f}ms | p95={np.percentile(ce_arr,95):.2f}ms")
    print("2-Stage Zero-LLM Cascade    :", f"{cas_ok}/100 | In:{cas_in}/85 | OOD:{cas_ood}/15 | Stage1={100-cas_escalated}% | p50={np.percentile(cas_arr,50):.3f}ms | p95={np.percentile(cas_arr,95):.2f}ms")
    print("Hybrid v4 + Qwen2.5:7b      :", f"{hyb_ok}/100 | LLM avoided={100-hyb_esc}% | p50={np.percentile(hyb_lats,50):.3f}ms")
    print("Ollama llama3.2:3b (382ms)  :", PREV["summary"]["ollama_llama3.2_3b"]["overall_correct"], "| OOD:", PREV["summary"]["ollama_llama3.2_3b"]["ood_correct"], "| Sent:", PREV["summary"]["ollama_llama3.2_3b"]["sentiment_correct"])
    print("Ollama qwen2.5:7b (1259ms)  :", PREV["summary"]["ollama_qwen2.5_7b"]["overall_correct"], "| OOD:", PREV["summary"]["ollama_qwen2.5_7b"]["ood_correct"], "| Sent:", PREV["summary"]["ollama_qwen2.5_7b"]["sentiment_correct"])
    print("\nRemaining v4 Single-Stage Errors:", len(v4_errors))
    for e in v4_errors:
        print(" ", e)
    print("\nRemaining 2-Stage Zero-LLM Cascade Errors:", len(cas_errors))
    for e in cas_errors:
        print(" ", e)


if __name__ == "__main__":
    main()
