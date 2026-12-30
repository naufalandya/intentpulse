from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from model2vec import StaticModel
from safetensors.numpy import save_file as save_safetensors
from sklearn.metrics import accuracy_score, classification_report, f1_score

from intentpulse.domain.calibration import (
    calibrated_softmax,
    compute_ece,
    fit_temperature,
    l2_normalize,
    max_class_cosine,
)
from intentpulse.domain.models import ModelManifest

DEFAULT_BACKBONE = "minishlab/potion-multilingual-128M"


class ResidualIntentHead(nn.Module):
    """Lightweight calibrated residual MLP head (~150 KB) exported directly to ONNX."""

    def __init__(self, embedding_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.skip = nn.Linear(embedding_dim, num_classes)
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.norm1(self.fc1(x))))
        return self.skip(x) + self.fc2(h)


@dataclass(frozen=True)
class TrainConfig:
    backbone_id: str = DEFAULT_BACKBONE
    hidden_dim: int = 64
    epochs: int = 200
    lr: float = 4e-3
    weight_decay: float = 6e-2
    label_smoothing: float = 0.05
    dropout: float = 0.35
    emb_noise_std: float = 0.03
    seed: int = 42
    out_of_scope_label: str = "out_of_scope"
    abstain_confidence_threshold: float = 0.55
    model_name: str = "intentpulse-bilingual-router-v1"


def load_jsonl(path: Path) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        texts.append(str(obj["text"]))
        labels.append(str(obj["intent"]))
    return texts, labels


class IntentTrainer:
    """Trains a calibrated Model2Vec + Residual MLP intent classifier and exports ONNX + SafeTensors."""

    def __init__(self, config: TrainConfig | None = None) -> None:
        self.config = config or TrainConfig()

    def train_and_export(
        self,
        *,
        train_path: Path,
        val_path: Path,
        test_path: Path,
        output_dir: Path,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        cfg = self.config
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        tr_texts, tr_labels = load_jsonl(train_path)
        va_texts, va_labels = load_jsonl(val_path)
        te_texts, te_labels = load_jsonl(test_path)

        labels = tuple(sorted(set(tr_labels)))
        label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}

        y_tr = np.array([label_to_id[l] for l in tr_labels], dtype=np.int64)
        y_va = np.array([label_to_id[l] for l in va_labels], dtype=np.int64)
        y_te = np.array([label_to_id[l] for l in te_labels], dtype=np.int64)

        backbone = StaticModel.from_pretrained(cfg.backbone_id)
        x_tr = l2_normalize(backbone.encode(tr_texts)).astype(np.float32)
        x_va = l2_normalize(backbone.encode(va_texts)).astype(np.float32)
        x_te = l2_normalize(backbone.encode(te_texts)).astype(np.float32)
        emb_dim = int(x_tr.shape[1])

        model = ResidualIntentHead(emb_dim, cfg.hidden_dim, len(labels), dropout=cfg.dropout)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
        criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

        tx_tr = torch.from_numpy(x_tr)
        ty_tr = torch.from_numpy(y_tr)
        tx_va = torch.from_numpy(x_va)

        best_val_f1 = -1.0
        best_state: dict[str, torch.Tensor] | None = None

        for _epoch in range(cfg.epochs):
            model.train()
            optimizer.zero_grad()
            if cfg.emb_noise_std > 0:
                noisy = tx_tr + torch.randn_like(tx_tr) * cfg.emb_noise_std
                noisy = noisy / torch.clamp(noisy.norm(dim=1, keepdim=True), min=1e-8)
                logits = model(noisy)
            else:
                logits = model(tx_tr)
            loss = criterion(logits, ty_tr)
            loss.backward()
            optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                va_logits = model(tx_va).numpy()
                va_preds = np.argmax(va_logits, axis=1)
                va_f1 = float(f1_score(y_va, va_preds, average="macro"))
                if va_f1 >= best_val_f1:
                    best_val_f1 = va_f1
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()

        # Fit post-hoc temperature scaling on validation set
        with torch.no_grad():
            va_logits = model(tx_va).numpy()
            te_logits = model(torch.from_numpy(x_te)).numpy()

        temp = fit_temperature(va_logits, y_va)
        va_probs = calibrated_softmax(va_logits, temperature=temp)
        te_probs_raw = calibrated_softmax(te_logits, temperature=1.0)
        te_probs = calibrated_softmax(te_logits, temperature=temp)

        # Compute normalized centroids for in-domain classes (excluding out_of_scope)
        in_domain_centroids: list[np.ndarray] = []
        in_domain_val_cos: list[float] = []
        for idx, lbl in enumerate(labels):
            if lbl == cfg.out_of_scope_label:
                continue
            mask = y_tr == idx
            centroid = l2_normalize(np.mean(x_tr[mask], axis=0))
            in_domain_centroids.append(centroid)
        centroids_mat = np.stack(in_domain_centroids, axis=0).astype(np.float32)

        for emb, yi in zip(x_va, y_va):
            if labels[int(yi)] != cfg.out_of_scope_label:
                in_domain_val_cos.append(max_class_cosine(emb, centroids_mat))
        # Set OOD cosine floor at 2nd percentile of in-domain validation similarities (conservative, low FP)
        ood_cos_threshold = float(np.percentile(in_domain_val_cos, 2)) - 0.05 if in_domain_val_cos else 0.25
        ood_cos_threshold = max(0.15, min(0.45, round(ood_cos_threshold, 4)))

        te_preds = np.argmax(te_probs, axis=1)
        te_acc = float(accuracy_score(y_te, te_preds))
        te_macro_f1 = float(f1_score(y_te, te_preds, average="macro"))
        te_ece_before = compute_ece(te_probs_raw, y_te)
        te_ece_after = compute_ece(te_probs, y_te)
        report_dict = classification_report(y_te, te_preds, target_names=list(labels), output_dict=True, zero_division=0)

        # Export ONNX + SafeTensors + manifest.json
        output_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = output_dir / "intent_head.onnx"
        dummy = torch.zeros((1, emb_dim), dtype=torch.float32)
        torch.onnx.export(
            model,
            (dummy,),
            str(onnx_path),
            input_names=["embedding"],
            output_names=["logits"],
            dynamic_axes={"embedding": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=18,
            dynamo=False,
        )

        # Save pure-NumPy SafeTensors weights + centroids (zero pickle!)
        st_tensors: dict[str, np.ndarray] = {
            k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()
        }
        st_tensors["in_domain_centroids"] = centroids_mat
        save_safetensors(st_tensors, str(output_dir / "weights.safetensors"))

        train_sec = round(time.perf_counter() - t0, 2)
        metrics = {
            "train_samples": len(tr_texts),
            "val_samples": len(va_texts),
            "test_samples": len(te_texts),
            "val_macro_f1": round(best_val_f1, 4),
            "test_accuracy": round(te_acc, 4),
            "test_macro_f1": round(te_macro_f1, 4),
            "test_ece_uncalibrated": round(te_ece_before, 4),
            "test_ece_calibrated": round(te_ece_after, 4),
            "train_seconds": train_sec,
            "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 1),
        }

        manifest = ModelManifest(
            model_name=cfg.model_name,
            backbone_id=cfg.backbone_id,
            embedding_dim=emb_dim,
            hidden_dim=cfg.hidden_dim,
            labels=labels,
            temperature=temp,
            abstain_confidence_threshold=cfg.abstain_confidence_threshold,
            abstain_cosine_threshold=ood_cos_threshold,
            out_of_scope_label=cfg.out_of_scope_label,
            metrics=metrics,
        )
        (output_dir / "manifest.json").write_text(
            json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (output_dir / "eval_report.json").write_text(
            json.dumps({"summary": metrics, "per_class": report_dict}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return {"manifest": manifest.to_dict(), "per_class": report_dict}
