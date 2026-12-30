from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from model2vec import StaticModel
from safetensors.numpy import load_file as load_safetensors

from intentpulse.domain.calibration import calibrated_softmax, l2_normalize, max_class_cosine
from intentpulse.domain.models import IntentPrediction, ModelManifest, ScoredIntent


class IntentRouter:
    """Sub-2ms CPU zero-LLM intent classifier using Model2Vec + ONNX Runtime (or pure-NumPy SafeTensors)."""

    def __init__(
        self,
        artifact_dir: Path | str,
        *,
        runtime: str = "onnx",
        backbone: StaticModel | None = None,
    ) -> None:
        if runtime not in {"onnx", "numpy"}:
            raise ValueError(f"Unsupported runtime: {runtime!r}; expected 'onnx' or 'numpy'")
        self.artifact_dir = Path(artifact_dir)
        self.runtime = runtime
        self.manifest = ModelManifest.from_dict(
            json.loads((self.artifact_dir / "manifest.json").read_text(encoding="utf-8"))
        )
        self.backbone = backbone or StaticModel.from_pretrained(self.manifest.backbone_id)

        st = load_safetensors(str(self.artifact_dir / "weights.safetensors"))
        self._centroids = st["in_domain_centroids"].astype(np.float32)
        self._weights = st

        self._ort_session: ort.InferenceSession | None = None
        if runtime == "onnx":
            opts = ort.SessionOptions()
            # Single-threaded execution avoids threadpool wake-up jitter on tiny 256->128->9 matrices
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._ort_session = ort.InferenceSession(
                str(self.artifact_dir / "intent_head.onnx"),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )

        # Warm up Rust tokenizer, Model2Vec lookup, and ORT session so request #1 hits sub-ms latency
        _w = l2_normalize(self.backbone.encode("warmup")).astype(np.float32)
        self._forward_logits(_w[np.newaxis, :])

    def _forward_logits(self, embeddings: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(embeddings, dtype=np.float32)
        if self._ort_session is not None:
            return self._ort_session.run(["logits"], {"embedding": x})[0]
        return self._numpy_forward(x)

    def _numpy_forward(self, x: np.ndarray) -> np.ndarray:
        w = self._weights
        skip = x @ w["skip.weight"].T + w["skip.bias"]
        h = x @ w["fc1.weight"].T + w["fc1.bias"]
        mean = h.mean(axis=-1, keepdims=True)
        var = ((h - mean) ** 2).mean(axis=-1, keepdims=True)
        h = (h - mean) / np.sqrt(var + 1e-5) * w["norm1.weight"] + w["norm1.bias"]
        # Exact GELU approximation matching PyTorch
        h = 0.5 * h * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (h + 0.044715 * (h ** 3))))
        return skip + (h @ w["fc2.weight"].T + w["fc2.bias"])

    def predict(self, text: str, *, top_k: int = 3) -> IntentPrediction:
        t0 = time.perf_counter()
        if not text or not text.strip():
            elapsed = (time.perf_counter() - t0) * 1000.0
            zeros = {lbl: 0.0 for lbl in self.manifest.labels}
            return IntentPrediction(
                intent=self.manifest.out_of_scope_label,
                confidence=0.0,
                abstain=True,
                abstain_reason="empty_input",
                ood_cosine=0.0,
                top_k=(),
                scores=zeros,
                latency_ms=elapsed,
            )

        emb_raw = self.backbone.encode(text)
        emb_norm = l2_normalize(emb_raw).astype(np.float32)
        logits = self._forward_logits(emb_norm[np.newaxis, :])[0]
        probs = calibrated_softmax(logits, temperature=self.manifest.temperature)

        best_idx = int(np.argmax(probs))
        best_label = self.manifest.labels[best_idx]
        best_conf = float(probs[best_idx])
        cos_sim = max_class_cosine(emb_norm, self._centroids)

        abstain = False
        abstain_reason: str | None = None
        if best_label == self.manifest.out_of_scope_label:
            abstain = True
            abstain_reason = "predicted_out_of_scope"
        elif best_conf < self.manifest.abstain_confidence_threshold:
            abstain = True
            abstain_reason = f"low_confidence({best_conf:.3f}<{self.manifest.abstain_confidence_threshold})"
        elif cos_sim < self.manifest.abstain_cosine_threshold:
            abstain = True
            abstain_reason = f"ood_embedding_distance(cos={cos_sim:.3f}<{self.manifest.abstain_cosine_threshold})"

        order = np.argsort(-probs)[: max(1, min(top_k, len(self.manifest.labels)))]
        top_scored = tuple(ScoredIntent(self.manifest.labels[int(i)], float(probs[int(i)])) for i in order)
        scores_map = {lbl: float(probs[i]) for i, lbl in enumerate(self.manifest.labels)}
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return IntentPrediction(
            intent=best_label,
            confidence=best_conf,
            abstain=abstain,
            abstain_reason=abstain_reason,
            ood_cosine=cos_sim,
            top_k=top_scored,
            scores=scores_map,
            latency_ms=elapsed_ms,
        )

    def predict_batch(self, texts: list[str], *, top_k: int = 3) -> list[IntentPrediction]:
        if not texts:
            return []
        t0 = time.perf_counter()
        embs = l2_normalize(self.backbone.encode(texts)).astype(np.float32)
        logits_batch = self._forward_logits(embs)
        probs_batch = calibrated_softmax(logits_batch, temperature=self.manifest.temperature)
        per_item_ms = ((time.perf_counter() - t0) * 1000.0) / len(texts)

        results: list[IntentPrediction] = []
        for idx, text in enumerate(texts):
            if not text or not text.strip():
                results.append(self.predict(text, top_k=top_k))
                continue
            probs = probs_batch[idx]
            best_idx = int(np.argmax(probs))
            best_label = self.manifest.labels[best_idx]
            best_conf = float(probs[best_idx])
            cos_sim = max_class_cosine(embs[idx], self._centroids)

            abstain = False
            reason: str | None = None
            if best_label == self.manifest.out_of_scope_label:
                abstain, reason = True, "predicted_out_of_scope"
            elif best_conf < self.manifest.abstain_confidence_threshold:
                abstain, reason = True, f"low_confidence({best_conf:.3f}<{self.manifest.abstain_confidence_threshold})"
            elif cos_sim < self.manifest.abstain_cosine_threshold:
                abstain, reason = True, f"ood_embedding_distance(cos={cos_sim:.3f}<{self.manifest.abstain_cosine_threshold})"

            order = np.argsort(-probs)[: max(1, min(top_k, len(self.manifest.labels)))]
            results.append(
                IntentPrediction(
                    intent=best_label,
                    confidence=best_conf,
                    abstain=abstain,
                    abstain_reason=reason,
                    ood_cosine=cos_sim,
                    top_k=tuple(ScoredIntent(self.manifest.labels[int(i)], float(probs[int(i)])) for i in order),
                    scores={lbl: float(probs[i]) for i, lbl in enumerate(self.manifest.labels)},
                    latency_ms=per_item_ms,
                )
            )
        return results
