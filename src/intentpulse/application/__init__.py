from __future__ import annotations

from typing import Any

from intentpulse.application.cascade import (
    CascadeTelemetry,
    FallbackDecision,
    HybridIntentCascade,
    LLMIntentFallback,
    OpenAICompatibleFallback,
)
from intentpulse.application.dynamic_matcher import CheckIntentResult, DynamicIntentMatcher
from intentpulse.application.predictor import IntentRouter
from intentpulse.domain.rules import DEFAULT_BACKBONE

__all__ = [
    "CascadeTelemetry",
    "CheckIntentResult",
    "DEFAULT_BACKBONE",
    "DynamicCheckIntentTrainer",
    "DynamicIntentMatcher",
    "FallbackDecision",
    "HybridIntentCascade",
    "IntentRouter",
    "IntentTrainer",
    "LLMIntentFallback",
    "OpenAICompatibleFallback",
    "ResidualIntentHead",
    "TrainConfig",
]


def __getattr__(name: str) -> Any:
    if name in {"IntentTrainer", "ResidualIntentHead", "TrainConfig"}:
        from intentpulse.application import trainer

        return getattr(trainer, name)
    if name == "DynamicCheckIntentTrainer":
        from intentpulse.application.dynamic_trainer import DynamicCheckIntentTrainer

        return DynamicCheckIntentTrainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
