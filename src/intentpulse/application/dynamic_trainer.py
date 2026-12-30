from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from model2vec import StaticModel
from safetensors.numpy import save_file as save_safetensors
from sklearn.metrics import accuracy_score, f1_score

from intentpulse.application.trainer import DEFAULT_BACKBONE, ResidualIntentHead
from intentpulse.domain.calibration import calibrated_softmax, fit_temperature, l2_normalize


class ResidualProjectionTower(nn.Module):
    """Identity-initialized residual projection aligning informal WA chats to formal workflow intent rules."""

    def __init__(self, dim: int = 256, hidden: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)
        # Small init on residual output so training starts smoothly from pretrained bge-m3/Model2Vec geometry
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.fc2(self.drop(self.act(self.norm(self.fc1(x)))))
        return F.normalize(x + 0.5 * delta, p=2, dim=-1)


def format_intent_rule_text(defn: dict[str, Any]) -> str:
    key = str(defn.get("key") or defn.get("id") or "").replace("_", " ").strip()
    label = str(defn.get("label") or "").strip()
    desc = str(defn.get("description") or "").strip()
    parts = [p for p in (label, desc) if p]
    if not parts:
        return key
    if key and key.lower() not in " ".join(parts).lower():
        parts.insert(0, key)
    return ": ".join(parts)


class DynamicCheckIntentTrainer:
    """Trains the Zero-LLM Dynamic check_intent dual-tower ONNX matcher + piggybacked 3-class sentiment ONNX head."""

    def __init__(self, backbone_id: str = DEFAULT_BACKBONE, seed: int = 42) -> None:
        self.backbone_id = backbone_id
        self.seed = seed

    def train_and_export(self, *, data_dir: Path, output_dir: Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        backbone = StaticModel.from_pretrained(self.backbone_id)

        # ── 1. Train Asymmetric Dual-Tower Projection for Dynamic `check_intent` ──
        tr_rows = [json.loads(l) for l in (data_dir / "dynamic_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        ev_rows = [json.loads(l) for l in (data_dir / "dynamic_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        zs_rows = [json.loads(l) for l in (data_dir / "dynamic_zero_shot_unseen.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

        # Pre-encode all unique texts & rule descriptions once
        unique_texts: dict[str, np.ndarray] = {}

        def _enc(text: str) -> np.ndarray:
            v = unique_texts.get(text)
            if v is None:
                v = l2_normalize(backbone.encode(text)).astype(np.float32)
                unique_texts[text] = v
            return v

        # Pack training episodes: (query_vec, rule_vecs_matrix, positive_idx)
        episodes: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        for row in tr_rows:
            q_vec = torch.from_numpy(_enc(row["text"]))
            rule_vecs = torch.from_numpy(np.stack([_enc(format_intent_rule_text(d)) for d in row["defs"]], axis=0))
            pos_idx = next(i for i, d in enumerate(row["defs"]) if d["key"] == row["expected"])
            episodes.append((q_vec, rule_vecs, pos_idx))

        emb_dim = int(next(iter(unique_texts.values())).shape[0])
        q_tower = ResidualProjectionTower(dim=emb_dim, hidden=128, dropout=0.30)
        r_tower = ResidualProjectionTower(dim=emb_dim, hidden=128, dropout=0.30)
        logit_scale = nn.Parameter(torch.tensor(10.0))

        opt = torch.optim.AdamW(
            list(q_tower.parameters()) + list(r_tower.parameters()) + [logit_scale],
            lr=2e-3,
            weight_decay=5e-2,
        )
        epochs = 45
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        for _ in range(epochs):
            q_tower.train()
            r_tower.train()
            opt.zero_grad()
            total_loss = torch.tensor(0.0)
            scale = torch.clamp(logit_scale, 4.0, 25.0)
            for q_vec, rule_vecs, pos_idx in episodes:
                qn = q_vec + torch.randn_like(q_vec) * 0.025
                qn = F.normalize(qn, p=2, dim=-1)
                qp = q_tower(qn.unsqueeze(0))  # (1, D)
                rp = r_tower(rule_vecs)        # (K, D)
                sims = (qp @ rp.T) * scale     # (1, K)
                target = torch.tensor([pos_idx], dtype=torch.long)
                total_loss = total_loss + F.cross_entropy(sims, target, label_smoothing=0.04)
            (total_loss / len(episodes)).backward()
            opt.step()
            sched.step()

        q_tower.eval()
        r_tower.eval()
        final_scale = float(torch.clamp(logit_scale.detach(), 4.0, 25.0).item())

        # Calibrate OOD similarity floor on in-domain vs OOD eval rows
        in_sims, ood_sims = [], []
        eval_in_correct, eval_in_total = 0, 0
        with torch.no_grad():
            for row in ev_rows:
                qp = q_tower(torch.from_numpy(_enc(row["text"])).unsqueeze(0))
                rp = r_tower(torch.from_numpy(np.stack([_enc(format_intent_rule_text(d)) for d in row["defs"]], axis=0)))
                cos_vec = (qp @ rp.T)[0].numpy()
                best_i = int(np.argmax(cos_vec))
                best_cos = float(cos_vec[best_i])
                if row["expected"] == "other":
                    ood_sims.append(best_cos)
                else:
                    in_sims.append(best_cos)
                    eval_in_total += 1
                    if row["defs"][best_i]["key"] == row["expected"]:
                        eval_in_correct += 1

            zs_in_correct, zs_in_total = 0, 0
            for row in zs_rows:
                if row["expected"] == "other":
                    continue
                qp = q_tower(torch.from_numpy(_enc(row["text"])).unsqueeze(0))
                rp = r_tower(torch.from_numpy(np.stack([_enc(format_intent_rule_text(d)) for d in row["defs"]], axis=0)))
                cos_vec = (qp @ rp.T)[0].numpy()
                zs_in_total += 1
                if row["defs"][int(np.argmax(cos_vec))]["key"] == row["expected"]:
                    zs_in_correct += 1

        # Calibrate OOD cosine floor empirically between OOD 90th-pct and in-domain 5th-pct (no arbitrary 0.22 clamp)
        in_p05 = float(np.percentile(in_sims, 5)) if in_sims else 0.18
        ood_p90 = float(np.percentile(ood_sims, 90)) if ood_sims else 0.08
        min_cosine_floor = round(max(0.06, min(0.35, (in_p05 + ood_p90) / 2.0)), 4)

        # ── 2. Train Piggybacked 3-Class Bilingual Sentiment Head ──
        s_tr = [json.loads(l) for l in (data_dir / "sentiment_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        s_va = [json.loads(l) for l in (data_dir / "sentiment_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        s_te = [json.loads(l) for l in (data_dir / "sentiment_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        sent_labels = ("negative", "neutral", "positive")
        s_map = {k: i for i, k in enumerate(sent_labels)}

        sx_tr = torch.from_numpy(l2_normalize(backbone.encode([r["text"] for r in s_tr])).astype(np.float32))
        sy_tr = torch.tensor([s_map[r["sentiment"]] for r in s_tr], dtype=torch.long)
        sx_va = torch.from_numpy(l2_normalize(backbone.encode([r["text"] for r in s_va])).astype(np.float32))
        sy_va = np.array([s_map[r["sentiment"]] for r in s_va], dtype=np.int64)
        sx_te = torch.from_numpy(l2_normalize(backbone.encode([r["text"] for r in s_te])).astype(np.float32))
        sy_te = np.array([s_map[r["sentiment"]] for r in s_te], dtype=np.int64)

        sent_head = ResidualIntentHead(emb_dim, hidden_dim=48, num_classes=3, dropout=0.35)
        s_opt = torch.optim.AdamW(sent_head.parameters(), lr=4e-3, weight_decay=6e-2)
        s_crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        best_s_f1 = -1.0
        best_s_state = None
        for _ in range(160):
            sent_head.train()
            s_opt.zero_grad()
            noisy = F.normalize(sx_tr + torch.randn_like(sx_tr) * 0.03, p=2, dim=-1)
            loss = s_crit(sent_head(noisy), sy_tr)
            loss.backward()
            s_opt.step()
            sent_head.eval()
            with torch.no_grad():
                vp = np.argmax(sent_head(sx_va).numpy(), axis=1)
                vf1 = float(f1_score(sy_va, vp, average="macro"))
                if vf1 >= best_s_f1:
                    best_s_f1 = vf1
                    best_s_state = {k: v.detach().cpu().clone() for k, v in sent_head.state_dict().items()}
        assert best_s_state is not None
        sent_head.load_state_dict(best_s_state)
        sent_head.eval()

        with torch.no_grad():
            s_va_logits = sent_head(sx_va).numpy()
            s_te_logits = sent_head(sx_te).numpy()
        sent_temp = fit_temperature(s_va_logits, sy_va)
        s_te_probs = calibrated_softmax(s_te_logits, temperature=sent_temp)
        s_te_acc = float(accuracy_score(sy_te, np.argmax(s_te_probs, axis=1)))
        s_te_f1 = float(f1_score(sy_te, np.argmax(s_te_probs, axis=1), average="macro"))

        # ── 3. Export 3 Tiny ONNX Graphs + SafeTensors + Manifest ──
        output_dir.mkdir(parents=True, exist_ok=True)
        dummy = torch.zeros((1, emb_dim), dtype=torch.float32)

        for mod, fname, out_name in (
            (q_tower, "query_proj.onnx", "projected"),
            (r_tower, "rule_proj.onnx", "projected"),
            (sent_head, "sentiment_head.onnx", "logits"),
        ):
            torch.onnx.export(
                mod,
                (dummy,),
                str(output_dir / fname),
                input_names=["embedding"],
                output_names=[out_name],
                dynamic_axes={"embedding": {0: "batch"}, out_name: {0: "batch"}},
                opset_version=18,
                dynamo=False,
            )

        tensors: dict[str, np.ndarray] = {}
        for prefix, mod in (("q.", q_tower), ("r.", r_tower), ("s.", sent_head)):
            for k, v in mod.state_dict().items():
                tensors[prefix + k] = v.detach().cpu().numpy().astype(np.float32)
        save_safetensors(tensors, str(output_dir / "dynamic_weights.safetensors"))

        manifest = {
            "model_name": "intentpulse-dynamic-check-intent-v1",
            "version": "0.1.0",
            "backbone_id": self.backbone_id,
            "embedding_dim": emb_dim,
            "logit_scale": round(final_scale, 4),
            "min_cosine_floor": min_cosine_floor,
            "sentiment_labels": list(sent_labels),
            "sentiment_temperature": sent_temp,
            "metrics": {
                "seen_verticals_heldout_acc": round(eval_in_correct / max(1, eval_in_total), 4),
                "unseen_zero_shot_verticals_acc": round(zs_in_correct / max(1, zs_in_total), 4),
                "sentiment_test_acc": round(s_te_acc, 4),
                "sentiment_test_macro_f1": round(s_te_f1, 4),
                "train_seconds": round(time.perf_counter() - t0, 2),
                "query_proj_kb": round((output_dir / "query_proj.onnx").stat().st_size / 1024.0, 1),
                "rule_proj_kb": round((output_dir / "rule_proj.onnx").stat().st_size / 1024.0, 1),
                "sentiment_head_kb": round((output_dir / "sentiment_head.onnx").stat().st_size / 1024.0, 1),
            },
        }
        (output_dir / "dynamic_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return manifest
