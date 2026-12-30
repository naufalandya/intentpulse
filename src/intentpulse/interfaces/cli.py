from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from intentpulse.application.predictor import IntentRouter
from intentpulse.domain.rules import DEFAULT_BACKBONE


def _cmd_train(args: argparse.Namespace) -> int:
    from intentpulse.application.trainer import IntentTrainer, TrainConfig

    cfg = TrainConfig(
        backbone_id=args.backbone,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        model_name=args.model_name,
    )
    trainer = IntentTrainer(config=cfg)
    result = trainer.train_and_export(
        train_path=Path(args.train),
        val_path=Path(args.val),
        test_path=Path(args.test),
        output_dir=Path(args.output_dir),
    )
    sys.stdout.write(json.dumps(result["manifest"], indent=2, ensure_ascii=False) + "\n")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    router = IntentRouter(Path(args.model_dir), runtime=args.runtime)
    pred = router.predict(args.text, top_k=args.top_k)
    sys.stdout.write(json.dumps(pred.to_dict(), indent=2, ensure_ascii=False) + "\n")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from intentpulse.interfaces.http_api import create_app

    app = create_app(Path(args.model_dir), runtime=args.runtime)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="intentpulse",
        description="Sub-2ms Zero-LLM Bilingual (ID+EN) Intent Classifier & Workflow Router.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("train", help="Train calibrated Model2Vec+MLP intent head and export ONNX + SafeTensors.")
    p_tr.add_argument("--train", required=True)
    p_tr.add_argument("--val", required=True)
    p_tr.add_argument("--test", required=True)
    p_tr.add_argument("--output-dir", "-o", default="artifacts")
    p_tr.add_argument("--backbone", default=DEFAULT_BACKBONE)
    p_tr.add_argument("--hidden-dim", type=int, default=128)
    p_tr.add_argument("--epochs", type=int, default=160)
    p_tr.add_argument("--lr", type=float, default=3e-3)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--model-name", default="intentpulse-bilingual-router-v1")
    p_tr.set_defaults(func=_cmd_train)

    p_pr = sub.add_parser("predict", help="Predict intent & calibrated scores as strict JSON.")
    p_pr.add_argument("text", help="Input utterance to classify.")
    p_pr.add_argument("--model-dir", "-m", default="artifacts")
    p_pr.add_argument("--runtime", choices=("onnx", "numpy"), default="onnx")
    p_pr.add_argument("--top-k", type=int, default=3)
    p_pr.set_defaults(func=_cmd_predict)

    p_sv = sub.add_parser("serve", help="Run low-latency FastAPI JSON intent server.")
    p_sv.add_argument("--model-dir", "-m", default="artifacts")
    p_sv.add_argument("--runtime", choices=("onnx", "numpy"), default="onnx")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8090)
    p_sv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
