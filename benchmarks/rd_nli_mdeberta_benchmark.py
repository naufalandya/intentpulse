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

ROOT = Path(__file__).resolve().parents[1]
EXAM = json.loads((ROOT / "benchmarks" / "exam_100_questions.json").read_text(encoding="utf-8"))
VAL_DEV = [json.loads(l) for l in (ROOT / "data" / "dynamic_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
V4_RES = json.loads((ROOT / "benchmarks" / "exam_100_v4_rd_full.json").read_text(encoding="utf-8"))


class ZeroShotNLIONNX:
    """Zero-LLM Multilingual NLI Cross-Encoder (mDeBERTa-v3-base-mnli-xnli INT8 ONNX, CPU)."""

    def __init__(self, repo_id: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli") -> None:
        self.repo_id = repo_id
        model_path = hf_hub_download(repo_id=repo_id, filename="onnx/model_quantized.onnx")
        tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")
        cfg_path = hf_hub_download(repo_id=repo_id, filename="config.json")
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        # Determine entailment & contradiction indices from model config
        id2label = {int(k): v.lower() for k, v in cfg.get("id2label", {}).items()}
        self.entail_idx = next((i for i, v in id2label.items() if "entail" in v), 0)
        self.contra_idx = next((i for i, v in id2label.items() if "contra" in v), 2)
        self.model_size_mb = round(Path(model_path).stat().st_size / (1024 * 1024), 1)

        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_truncation(max_length=160)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.sess.get_inputs()]
        self.score_hypotheses("warmup", ["This message is about warmup."])

    def score_hypotheses(self, premise: str, hypotheses: list[str]) -> np.ndarray:
        encodings = self.tokenizer.encode_batch([(premise, h) for h in hypotheses])
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
        logits = np.asarray(self.sess.run(None, feeds)[0], dtype=np.float64)
        # Standard Zero-Shot NLI probability: softmax over [entailment, contradiction]
        pair_logits = logits[:, [self.entail_idx, self.contra_idx]]
        shifted = pair_logits - np.max(pair_logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        entail_probs = exps[:, 0] / np.sum(exps, axis=1)
        return entail_probs


def _make_hypotheses(defs: list[dict[str, Any]]) -> list[str]:
    return [f"Maksud pesan ini adalah {format_intent_rule_text(d)}." for d in defs]


def main() -> None:
    print("=== Loading Zero-Shot NLI INT8 ONNX (MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) ===")
    nli = ZeroShotNLIONNX()
    print(f"Loaded {nli.repo_id} ({nli.model_size_mb} MB, entail_idx={nli.entail_idx}, contra_idx={nli.contra_idx})")

    # Calibrate NLI OOD threshold strictly on VAL_DEV (`dynamic_eval.jsonl` - ZERO exam leakage!)
    in_scores, ood_scores = [], []
    for row in VAL_DEV:
        probs = nli.score_hypotheses(row["text"], _make_hypotheses(row["defs"]))
        if row["expected"] == "other":
            ood_scores.append(float(np.max(probs)))
        else:
            in_scores.append(float(np.max(probs)))
    ood_p90 = float(np.percentile(ood_scores, 90))
    in_p10 = float(np.percentile(in_scores, 10))
    nli_floor = round(max(0.25, min(0.85, (ood_p90 + in_p10) / 2.0)), 4)
    print(f"Calibrated NLI OOD floor on dynamic_eval.jsonl: ood_p90={ood_p90:.4f}, in_p10={in_p10:.4f} -> floor={nli_floor:.4f}")

    # Evaluate Pure Zero-Shot NLI on all 100 sealed questions AND 100% Zero-LLM Cascade (v4 -> NLI)
    matcher = DynamicIntentMatcher(ROOT / "artifacts" / "dynamic")
    seen: set[str] = set()
    for q in EXAM:
        if q["workflow"] not in seen:
            matcher.match_intent_defs("warmup", q["defs"])
            seen.add(q["workflow"])

    nli_ok = nli_in = nli_ood = nli_uns = 0
    nli_lats: list[float] = []
    nli_errors = []

    cas_ok = cas_in = cas_ood = cas_uns = cas_esc = 0
    cas_lats: list[float] = []
    cas_errors = []

    for q in EXAM:
        keys = [str(d.get("key") or d.get("id")) for d in q["defs"]]
        p4 = matcher.match_intent_defs(q["text"], q["defs"], threshold=0.50)

        t0 = time.perf_counter()
        probs = nli.score_hypotheses(q["text"], _make_hypotheses(q["defs"]))
        nli_ms = (time.perf_counter() - t0) * 1000.0
        nli_lats.append(nli_ms)

        best_i = int(np.argmax(probs))
        best_p = float(probs[best_i])
        nli_port = keys[best_i] if best_p >= nli_floor else "other"

        if nli_port == q["expected_intent"]:
            nli_ok += 1
            if q["expected_intent"] == "other":
                nli_ood += 1
            else:
                nli_in += 1
                if q["workflow"] == "unseen_travel":
                    nli_uns += 1
        else:
            nli_errors.append((q["id"], q["workflow"], q["expected_intent"], nli_port, round(best_p, 3), q["text"][:55]))

        # 100% Zero-LLM Cascade: Stage-1 v4 (0.24ms) -> Stage-2 NLI ONLY when uncertain
        if (p4.matched_port != "other" and p4.confidence >= 0.72 and p4.margin >= 0.08) or (
            p4.matched_port == "other" and p4.best_cosine < 0.10
        ):
            chosen = p4.matched_port
            cas_lats.append(p4.latency_ms)
        else:
            cas_esc += 1
            chosen = nli_port
            cas_lats.append(p4.latency_ms + nli_ms)

        if chosen == q["expected_intent"]:
            cas_ok += 1
            if q["expected_intent"] == "other":
                cas_ood += 1
            else:
                cas_in += 1
                if q["workflow"] == "unseen_travel":
                    cas_uns += 1
        else:
            cas_errors.append((q["id"], q["workflow"], q["expected_intent"], chosen, round(best_p, 3), q["text"][:55]))

    nli_arr = np.array(nli_lats)
    cas_arr = np.array(cas_lats)

    out = {
        "pure_zero_shot_nli_mdeberta_int8_onnx": {
            "model": nli.repo_id,
            "size_mb": nli.model_size_mb,
            "calibrated_ood_floor": nli_floor,
            "overall_correct": f"{nli_ok}/100",
            "in_domain_correct": f"{nli_in}/85",
            "ood_correct": f"{nli_ood}/15",
            "unseen_vertical_correct": f"{nli_uns}/17",
            "p50_ms": round(float(np.percentile(nli_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(nli_arr, 95)), 2),
            "total_time_ms": round(float(np.sum(nli_arr)), 1),
        },
        "zero_llm_cascade_v4_plus_mdeberta_nli": {
            "overall_correct": f"{cas_ok}/100",
            "in_domain_correct": f"{cas_in}/85",
            "ood_correct": f"{cas_ood}/15",
            "unseen_vertical_correct": f"{cas_uns}/17",
            "stage1_fast_path_pct": 100 - cas_esc,
            "escalated_to_nli": f"{cas_esc}/100",
            "p50_ms": round(float(np.percentile(cas_arr, 50)), 3),
            "p95_ms": round(float(np.percentile(cas_arr, 95)), 2),
            "total_time_ms": round(float(np.sum(cas_arr)), 1),
        },
        "nli_errors": nli_errors,
        "cascade_errors": cas_errors,
    }
    (ROOT / "benchmarks" / "exam_100_nli_mdeberta.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n=== ZERO-SHOT NLI mDeBERTa-v3-mnli-xnli (INT8 ONNX) RESULTS ===")
    print("Pure mDeBERTa NLI :", json.dumps(out["pure_zero_shot_nli_mdeberta_int8_onnx"]))
    print("v4 + mDeBERTa NLI :", json.dumps(out["zero_llm_cascade_v4_plus_mdeberta_nli"]))
    print(f"\nCascade Remaining Errors ({len(cas_errors)}):")
    for e in cas_errors:
        print(" ", e)


if __name__ == "__main__":
    main()
