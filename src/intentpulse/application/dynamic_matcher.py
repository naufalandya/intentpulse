from __future__ import annotations

import hashlib
import json
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from model2vec import StaticModel

from intentpulse.application.dynamic_trainer import format_intent_rule_text
from intentpulse.domain.calibration import calibrated_softmax, l2_normalize

_WORD_RE = re.compile(r"[a-z0-9]+")
_CLAUSE_SPLIT_RE = re.compile(
    r"[.!?;]+|\b(?:btw|tapi|tapikan|namun|cuma|terus|trus|nah|oh ya|oia|however|but|also|anyway)\b",
    re.IGNORECASE,
)


def _norm_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _extract_clauses(text: str) -> list[str]:
    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(text) if len(p.strip().split()) >= 3]
    if len(parts) <= 1:
        return [text]
    return [text, *parts]


@dataclass(frozen=True)
class CheckIntentResult:
    """Zero-LLM dynamic intent & sentiment response with confidence-gated LLM escalation signals."""

    intent: str
    confidence: float
    sentiment: str
    sentiment_confidence: float
    matched_port: str
    margin: float
    best_cosine: float
    scores: dict[str, float]
    source: str
    latency_ms: float
    needs_llm_fallback: bool = False
    escalation_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "confidence": round(self.confidence, 4),
            "sentiment": self.sentiment,
            "sentiment_confidence": round(self.sentiment_confidence, 4),
            "matched_port": self.matched_port,
            "margin": round(self.margin, 4),
            "best_cosine": round(self.best_cosine, 4),
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
            "source": self.source,
            "latency_ms": round(self.latency_ms, 3),
            "needs_llm_fallback": self.needs_llm_fallback,
            "escalation_reason": self.escalation_reason,
        }


class DynamicIntentMatcher:
    """Sub-millisecond Zero-LLM dynamic `check_intent` + sentiment matcher for arbitrary workflow definitions.

    Accepts ANY runtime list of `defs = [{"key": ..., "label": ..., "description": ...}]` without retraining:
    - L0 Exact Reflex match (id/label) -> 0.01 ms
    - L1 Dual-Tower ONNX Projection (`query_proj.onnx` + cached `rule_proj.onnx`) + lexical tie-break -> ~0.25 ms
    - Piggybacked 3-class Sentiment (`sentiment_head.onnx`) reusing the same Model2Vec vector -> +0.02 ms
    """

    def __init__(
        self,
        artifact_dir: Path | str,
        *,
        backbone: StaticModel | None = None,
        rule_cache_size: int = 512,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.manifest: dict[str, Any] = json.loads(
            (self.artifact_dir / "dynamic_manifest.json").read_text(encoding="utf-8")
        )
        self.backbone = backbone or StaticModel.from_pretrained(self.manifest["backbone_id"])
        self.logit_scale = float(self.manifest["logit_scale"])
        self.min_cosine_floor = float(self.manifest["min_cosine_floor"])
        self.sentiment_labels: tuple[str, ...] = tuple(self.manifest["sentiment_labels"])
        self.sentiment_temperature = float(self.manifest["sentiment_temperature"])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._q_sess = ort.InferenceSession(str(self.artifact_dir / "query_proj.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        self._r_sess = ort.InferenceSession(str(self.artifact_dir / "rule_proj.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        self._s_sess = ort.InferenceSession(str(self.artifact_dir / "sentiment_head.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

        self._rule_cache_size = rule_cache_size
        self._rule_cache: OrderedDict[str, tuple[list[str], np.ndarray, np.ndarray, list[set[str]]]] = OrderedDict()

        # Full warmup so request #1 runs in sub-millisecond latency
        w = l2_normalize(self.backbone.encode("warmup")).astype(np.float32)[np.newaxis, :]
        self._q_sess.run(["projected"], {"embedding": w})
        self._r_sess.run(["projected"], {"embedding": w})
        self._s_sess.run(["logits"], {"embedding": w})

    def _get_or_encode_rules(self, defs: list[dict[str, Any]]) -> tuple[list[str], np.ndarray, np.ndarray, list[set[str]]]:
        sig_payload = json.dumps(
            [(d.get("key") or d.get("id") or "", d.get("label") or "", d.get("description") or "") for d in defs],
            ensure_ascii=False,
        )
        cache_key = hashlib.blake2b(sig_payload.encode("utf-8"), digest_size=12).hexdigest()
        hit = self._rule_cache.get(cache_key)
        if hit is not None:
            self._rule_cache.move_to_end(cache_key)
            return hit

        keys = [str(d.get("key") or d.get("id") or f"intent_{i}") for i, d in enumerate(defs)]
        rule_texts = [format_intent_rule_text(d) for d in defs]
        embs = l2_normalize(self.backbone.encode(rule_texts)).astype(np.float32)
        projected = self._r_sess.run(["projected"], {"embedding": np.ascontiguousarray(embs)})[0]
        token_sets = [set(_norm_words(rt)) for rt in rule_texts]

        val = (keys, projected, embs, token_sets)
        self._rule_cache[cache_key] = val
        if len(self._rule_cache) > self._rule_cache_size:
            self._rule_cache.popitem(last=False)
        return val

    def _predict_sentiment(self, emb_2d: np.ndarray) -> tuple[str, float]:
        logits = self._s_sess.run(["logits"], {"embedding": emb_2d})[0][0]
        probs = calibrated_softmax(logits, temperature=self.sentiment_temperature)
        idx = int(np.argmax(probs))
        return self.sentiment_labels[idx], float(probs[idx])

    def match_intent_defs(
        self,
        text: str,
        defs: list[dict[str, Any]],
        *,
        threshold: float = 0.50,
        min_cosine: float | None = None,
        escalation_confidence: float = 0.72,
        escalation_margin: float = 0.08,
        deep_ood_ceiling: float = 0.10,
    ) -> CheckIntentResult:
        t0 = time.perf_counter()
        if not defs or not text or not text.strip():
            return CheckIntentResult(
                intent="other",
                confidence=0.0,
                sentiment="neutral",
                sentiment_confidence=1.0,
                matched_port="other",
                margin=0.0,
                best_cosine=0.0,
                scores={},
                source="empty_fallback",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Single Model2Vec encode reused for BOTH intent matching AND sentiment!
        emb_1d = l2_normalize(self.backbone.encode(text)).astype(np.float32)
        emb_2d = np.ascontiguousarray(emb_1d[np.newaxis, :])
        sentiment, sent_conf = self._predict_sentiment(emb_2d)

        # L0 Reflex exact match on normalized key or label
        q_words = _norm_words(text)
        q_norm = " ".join(q_words)
        exact_hits: list[str] = []
        for d in defs:
            k = str(d.get("key") or d.get("id") or "")
            lbl = str(d.get("label") or "")
            if q_norm and (q_norm == " ".join(_norm_words(k)) or (lbl and q_norm == " ".join(_norm_words(lbl)))):
                exact_hits.append(k)
        if len(exact_hits) == 1:
            hit_key = exact_hits[0]
            scores_map = {str(d.get("key") or d.get("id") or ""): (1.0 if str(d.get("key") or d.get("id") or "") == hit_key else 0.0) for d in defs}
            return CheckIntentResult(
                intent=hit_key,
                confidence=1.0,
                sentiment=sentiment,
                sentiment_confidence=sent_conf,
                matched_port=hit_key,
                margin=1.0,
                best_cosine=1.0,
                scores=scores_map,
                source="reflex_exact",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # L1 Dual-Space Semantic Similarity with Clause-Aware Sub-Sentence Pooling + lexical boost.
        # Multi-clause messages (e.g., praise + actual question) suffer mean-pooling dilution in static
        # embeddings; encoding clauses in one vectorized pass recovers the dominant intent clause at ~0.2 ms.
        keys, rule_proj, rule_raw, rule_tokens = self._get_or_encode_rules(defs)
        clauses = _extract_clauses(text)
        if len(clauses) > 1:
            clause_embs = l2_normalize(self.backbone.encode(clauses)).astype(np.float32)
            clause_projs = self._q_sess.run(["projected"], {"embedding": np.ascontiguousarray(clause_embs)})[0]
            cos_mat = (0.55 * (clause_projs @ rule_proj.T) + 0.45 * (clause_embs @ rule_raw.T)).astype(np.float64)
            full_cos = cos_mat[0]
            max_clause_cos = cos_mat[1:].max(axis=0)
            cos_scores = np.maximum(full_cos, 0.75 * max_clause_cos + 0.25 * full_cos)
        else:
            q_proj = self._q_sess.run(["projected"], {"embedding": emb_2d})[0][0]
            cos_scores = (0.55 * np.dot(rule_proj, q_proj) + 0.45 * np.dot(rule_raw, emb_1d)).astype(np.float64)

        q_set = set(q_words)
        if q_set:
            lex_boost = np.array(
                [0.06 * (len(q_set & rset) / max(1, min(len(q_set), 6))) for rset in rule_tokens],
                dtype=np.float64,
            )
            fused = cos_scores + lex_boost
        else:
            fused = cos_scores

        # Convert fused similarities to calibrated probabilities via learned logit_scale
        probs = calibrated_softmax((fused * self.logit_scale).astype(np.float32), temperature=1.0)
        order = np.argsort(-fused)
        best_i = int(order[0])
        second_i = int(order[1]) if len(order) > 1 else best_i

        best_key = keys[best_i]
        best_cos = float(cos_scores[best_i])
        margin = float(fused[best_i] - fused[second_i]) if len(order) > 1 else 1.0
        raw_prob = float(probs[best_i])

        # Gate absolute semantic relevance decoupled from inter-class softmax dilution:
        # If best_cos is clearly in-domain (>= cos_floor), compute calibrated confidence from BOTH
        # absolute semantic relevance and relative class probability so close in-domain intents aren't dropped to `other`.
        cos_floor = self.min_cosine_floor if min_cosine is None else min_cosine
        if best_cos < cos_floor and margin < 0.14:
            damped_conf = round(raw_prob * max(0.0, best_cos / max(cos_floor, 1e-6)) * 0.45, 4)
            matched_port = "other"
            final_conf = damped_conf
        else:
            # Sigmoid relevance certainty calibrated around cos_floor
            rel_cert = float(1.0 / (1.0 + np.exp(-14.0 * (best_cos - cos_floor))))
            # Blend relevance certainty with class softmax probability (never penalize strong in-domain hits below 0.50)
            final_conf = round(max(raw_prob, 0.65 * rel_cert + 0.35 * raw_prob), 4)
            matched_port = best_key if final_conf >= threshold else "other"

        # Confidence-gated escalation policy for optional Hybrid LLM Cascade:
        # - High-confidence in-domain hit with clear margin -> resolved in ~0.2 ms (no LLM)
        # - Clearly deep out-of-domain (best_cos < deep_ood_ceiling) -> resolved as `other` (no LLM)
        # - Borderline confidence, close top-2 margin, or near-boundary OOD -> flag for optional LLM fallback
        needs_fallback = False
        esc_reason: str | None = None
        if matched_port == "other":
            if best_cos >= deep_ood_ceiling:
                needs_fallback = True
                esc_reason = f"borderline_ood(cos={best_cos:.3f}>={deep_ood_ceiling:.2f})"
        else:
            if final_conf < escalation_confidence:
                needs_fallback = True
                esc_reason = f"low_confidence({final_conf:.3f}<{escalation_confidence:.2f})"
            elif len(keys) > 1 and margin < escalation_margin:
                needs_fallback = True
                esc_reason = f"ambiguous_margin({margin:.3f}<{escalation_margin:.2f})"

        scores_map = {k: float(probs[i]) for i, k in enumerate(keys)}
        return CheckIntentResult(
            intent=best_key,
            confidence=final_conf,
            sentiment=sentiment,
            sentiment_confidence=sent_conf,
            matched_port=matched_port,
            margin=margin,
            best_cosine=best_cos,
            scores=scores_map,
            source="zero_llm_onnx",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            needs_llm_fallback=needs_fallback,
            escalation_reason=esc_reason,
        )
