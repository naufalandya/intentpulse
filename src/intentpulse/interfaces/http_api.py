from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from intentpulse.application.cascade import HybridIntentCascade
from intentpulse.application.dynamic_matcher import DynamicIntentMatcher
from intentpulse.application.predictor import IntentRouter


class IntentRequest(BaseModel):
    text: str = Field(..., description="Utterance to classify")
    top_k: int = Field(3, ge=1, le=20)


class BatchIntentRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=256)
    top_k: int = Field(3, ge=1, le=20)


class IntentDefInput(BaseModel):
    key: str = Field(..., description="Port/intent key")
    label: str = Field("", description="Human-readable label")
    description: str = Field("", description="Decision rule describing when this intent applies")


class CheckIntentRequest(BaseModel):
    text: str = Field(..., description="Customer message to route")
    defs: list[IntentDefInput] = Field(..., min_length=1, max_length=64)
    threshold: float = Field(0.50, ge=0.0, le=1.0)


def create_app(
    model_dir: Path | str,
    *,
    runtime: str = "onnx",
    router: IntentRouter | None = None,
    dynamic_dir: Path | str | None = None,
    dynamic_matcher: DynamicIntentMatcher | None = None,
    cascade: HybridIntentCascade | None = None,
) -> FastAPI:
    active_router = router or IntentRouter(model_dir, runtime=runtime)
    dyn_path = Path(dynamic_dir) if dynamic_dir else (Path(model_dir) / "dynamic")
    active_dynamic = dynamic_matcher
    if active_dynamic is None and (dyn_path / "dynamic_manifest.json").exists():
        active_dynamic = DynamicIntentMatcher(dyn_path, backbone=active_router.backbone)
    active_cascade = cascade or (HybridIntentCascade(active_dynamic) if active_dynamic is not None else None)
    app = FastAPI(title="IntentPulse Zero-LLM Intent Router", version="0.4.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_name": active_router.manifest.model_name,
            "backbone": active_router.manifest.backbone_id,
            "runtime": active_router.runtime,
            "labels": list(active_router.manifest.labels),
            "dynamic_check_intent_ready": active_dynamic is not None,
            "llm_fallback_configured": active_cascade is not None and active_cascade.fallback is not None,
        }

    @app.get("/v1/telemetry")
    def telemetry() -> dict[str, Any]:
        if active_cascade is None:
            return {"error": "dynamic check_intent not loaded"}
        return active_cascade.telemetry.to_dict()

    @app.post("/v1/intent")
    def predict_intent(req: IntentRequest) -> dict[str, Any]:
        return active_router.predict(req.text, top_k=req.top_k).to_dict()

    @app.post("/v1/intent/batch")
    def predict_batch(req: BatchIntentRequest) -> dict[str, Any]:
        preds = active_router.predict_batch(req.texts, top_k=req.top_k)
        return {"count": len(preds), "results": [p.to_dict() for p in preds]}

    @app.post("/v1/check-intent")
    def check_intent(req: CheckIntentRequest) -> dict[str, Any]:
        if active_cascade is None:
            return {"error": "dynamic check_intent artifacts not loaded"}
        res = active_cascade.route(
            req.text,
            [d.model_dump() for d in req.defs],
            threshold=req.threshold,
        )
        return res.to_dict()

    return app
