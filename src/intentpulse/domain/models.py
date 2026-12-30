from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ScoredIntent:
    intent: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {"intent": self.intent, "score": round(self.score, 4)}


@dataclass(frozen=True)
class IntentPrediction:
    """Strict structured JSON intent prediction with calibrated confidence and abstain flag."""

    intent: str
    confidence: float
    abstain: bool
    abstain_reason: str | None
    ood_cosine: float
    top_k: tuple[ScoredIntent, ...]
    scores: dict[str, float]
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "confidence": round(self.confidence, 4),
            "abstain": self.abstain,
            "abstain_reason": self.abstain_reason,
            "ood_cosine": round(self.ood_cosine, 4),
            "top_k": [s.to_dict() for s in self.top_k],
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
            "latency_ms": round(self.latency_ms, 3),
        }


@dataclass(frozen=True)
class ModelManifest:
    """Metadata saved alongside ONNX / SafeTensors weights for deterministic reproducible inference."""

    model_name: str
    backbone_id: str
    embedding_dim: int
    hidden_dim: int
    labels: tuple[str, ...]
    temperature: float
    abstain_confidence_threshold: float
    abstain_cosine_threshold: float
    out_of_scope_label: str = "out_of_scope"
    version: str = "0.1.0"
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "version": self.version,
            "backbone_id": self.backbone_id,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "labels": list(self.labels),
            "temperature": round(self.temperature, 6),
            "abstain_confidence_threshold": round(self.abstain_confidence_threshold, 4),
            "abstain_cosine_threshold": round(self.abstain_cosine_threshold, 4),
            "out_of_scope_label": self.out_of_scope_label,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelManifest:
        return cls(
            model_name=str(data["model_name"]),
            backbone_id=str(data["backbone_id"]),
            embedding_dim=int(data["embedding_dim"]),
            hidden_dim=int(data["hidden_dim"]),
            labels=tuple(str(x) for x in data["labels"]),
            temperature=float(data["temperature"]),
            abstain_confidence_threshold=float(data["abstain_confidence_threshold"]),
            abstain_cosine_threshold=float(data["abstain_cosine_threshold"]),
            out_of_scope_label=str(data.get("out_of_scope_label", "out_of_scope")),
            version=str(data.get("version", "0.1.0")),
            metrics=dict(data.get("metrics", {})),
        )
