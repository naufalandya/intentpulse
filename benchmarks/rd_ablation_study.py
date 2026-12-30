from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from intentpulse import DynamicIntentMatcher
from intentpulse.application.dynamic_trainer import format_intent_rule_text
from intentpulse.domain.calibration import calibrated_softmax, l2_normalize

ROOT = Path(__file__).resolve().parents[1]
EXAM = json.loads((ROOT / "benchmarks" / "exam_100_questions.json").read_text(encoding="utf-8"))

_STOPWORDS = frozenset({
    # Indonesian stopwords & WA fillers
    "yang", "dan", "di", "ke", "dari", "untuk", "buat", "dengan", "pada", "atau", "ini", "itu",
    "saya", "aku", "kami", "kita", "anda", "kamu", "kak", "min", "admin", "pak", "bu", "mas", "mbak",
    "ya", "yaa", "dong", "nih", "sih", "deh", "banget", "bgt", "ada", "bisa", "mau", "ingin", "apa",
    "aja", "saja", "gak", "ga", "nggak", "tidak", "udah", "sudah", "belum", "lagi", "kalau", "kalo",
    "apakah", "berapa", "gimana", "gmn", "bagaimana", "kapan", "dimana", "mana", "tolong", "halo",
    "hi", "hai", "pelanggan", "pasien", "pengguna", "calon", "pembeli", "menanyakan", "ingin", "melaporkan",
    "meminta", "mengeluhkan", "tentang", "soal", "nya", "di", "atau", "secara", "dalam", "seperti",
    # English stopwords
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in", "on", "for", "with", "at",
    "by", "from", "as", "it", "this", "that", "my", "your", "our", "we", "you", "i", "me", "can",
    "could", "would", "do", "does", "did", "have", "has", "had", "if", "or", "and", "but", "not",
    "what", "where", "when", "how", "who", "which", "please", "hi", "hello", "just", "very", "too",
})
_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def _content_tokens(text: str) -> list[str]:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    filtered = [w for w in words if len(w) >= 2 and w not in _STOPWORDS]
    return filtered if filtered else words


def _extract_last_clause(text: str) -> str:
    """For multi-clause WA messages ('Makasih admin, proses refund cepat, mau tanya stok?'), focus on final request."""
    parts = [p.strip() for p in re.split(r"[!?.]+|\bbtw\b|,+\s*(?:mau|bisa|tanya|kapan|berapa|cara|gimana)", text, flags=re.IGNORECASE) if p.strip()]
    if len(parts) >= 2 and len(parts[-1].split()) >= 3:
        return parts[-1]
    return text


def _encode_tokens_static(backbone: Any, tokens: list[str]) -> np.ndarray:
    """O(k) static token matrix directly from Model2Vec lookup (40 microseconds on CPU)."""
    if not tokens:
        return np.zeros((1, 256), dtype=np.float32)
    vecs = backbone.encode(tokens)
    return l2_normalize(vecs).astype(np.float32)


def _maxsim_bidirectional(q_toks: np.ndarray, r_toks: np.ndarray) -> float:
    """ColBERT-style late-interaction MaxSim over static 256-D Model2Vec token vectors."""
    sim_mat = q_toks @ r_toks.T  # (|Q|, |R|)
    # Top-k mean of query-to-rule max similarities (focuses on top-3 most relevant query terms!)
    q_max = np.max(sim_mat, axis=1)
    k = min(3, len(q_max))
    top_q = float(np.mean(np.sort(q_max)[-k:]))
    # Also average over all content query tokens to penalize unrelated long queries
    all_q = float(np.mean(q_max))
    return 0.65 * top_q + 0.35 * all_q


def _ollama_embed(texts: list[str], model: str = "bge-m3:latest") -> np.ndarray:
    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return l2_normalize(np.array(data["embeddings"], dtype=np.float32))


def _score_engine(name: str, preds: list[tuple[str, float, float]]) -> dict[str, Any]:
    tot = len(EXAM)
    ok = in_ok = in_tot = ood_ok = ood_tot = uns_ok = uns_tot = 0
    lats = []
    errors = []
    for q, (port, conf, lat) in zip(EXAM, preds):
        lats.append(lat)
        hit = port == q["expected_intent"]
        if hit:
            ok += 1
        else:
            errors.append((q["id"], q["workflow"], q["expected_intent"], port, round(conf, 3), q["text"][:55]))
        if q["expected_intent"] == "other":
            ood_tot += 1
            if hit:
                ood_ok += 1
        else:
            in_tot += 1
            if hit:
                in_ok += 1
            if q["workflow"] == "unseen_travel":
                uns_tot += 1
                if hit:
                    uns_ok += 1
    arr = np.array(lats)
    res = {
        "engine": name,
        "overall": f"{ok}/{tot} ({ok/tot*100:.1f}%)",
        "in_domain": f"{in_ok}/{in_tot} ({in_ok/in_tot*100:.1f}%)",
        "ood_other": f"{ood_ok}/{ood_tot} ({ood_ok/ood_tot*100:.1f}%)",
        "unseen_travel": f"{uns_ok}/{uns_tot} ({uns_ok/uns_tot*100:.1f}%)",
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "total_ms": round(float(np.sum(arr)), 1),
    }
    print(f"\n[{name}]")
    print(" ", json.dumps(res))
    if errors:
        print(f"  Errors ({len(errors)}):")
        for e in errors:
            print(f"    Q{e[0]:03d} [{e[1]:15s}] KEY={e[2]:17s} PRED={e[3]:17s} conf={e[4]:.3f} | {e[5]}")
    return res


def main() -> None:
    matcher = DynamicIntentMatcher(ROOT / "artifacts" / "dynamic")
    bb = matcher.backbone

    # Pre-cache workflow rule representations for Engine 2 (ColBERT-on-Model2Vec MaxSim)
    wf_cache: dict[str, dict[str, Any]] = {}
    for q in EXAM:
        wf = q["workflow"]
        if wf in wf_cache:
            continue
        defs = q["defs"]
        keys, r_proj, r_raw, r_tok_sets = matcher._get_or_encode_rules(defs)
        r_tok_mats = [_encode_tokens_static(bb, _content_tokens(format_intent_rule_text(d))) for d in defs]
        wf_cache[wf] = {
            "keys": keys,
            "r_proj": r_proj,
            "r_raw": r_raw,
            "r_tok_sets": r_tok_sets,
            "r_tok_mats": r_tok_mats,
        }

    # ── Engine 1: Baseline intentpulse v2 (current) ──
    p1 = []
    for q in EXAM:
        r = matcher.match_intent_defs(q["text"], q["defs"], threshold=0.50)
        p1.append((r.matched_port, r.confidence, r.latency_ms))
    _score_engine("1. intentpulse v2 (Baseline ONNX)", p1)

    # ── Engine 2: intentpulse v3 R&D (Dual-Space + Static Token MaxSim + Clause Focus + Decoupled OOD Gate) ──
    p2 = []
    for q in EXAM:
        t0 = time.perf_counter()
        c = wf_cache[q["workflow"]]
        text = q["text"]
        clause = _extract_last_clause(text)

        # Full + final-clause blend handles "Makasih refund cepat, mau tanya stok?"
        e_full = l2_normalize(bb.encode(text)).astype(np.float32)
        if clause != text:
            e_cl = l2_normalize(bb.encode(clause)).astype(np.float32)
            emb_1d = l2_normalize(0.55 * e_full + 0.45 * e_cl).astype(np.float32)
        else:
            emb_1d = e_full

        emb_2d = np.ascontiguousarray(emb_1d[np.newaxis, :])
        q_proj = matcher._q_sess.run(["projected"], {"embedding": emb_2d})[0][0]

        # Dual-space dense cosine
        cos_dense = 0.50 * (c["r_proj"] @ q_proj) + 0.50 * (c["r_raw"] @ emb_1d)

        # Static Token MaxSim (ColBERT-Lite on Model2Vec tokens)
        q_tok_mat = _encode_tokens_static(bb, _content_tokens(text))
        maxsim_scores = np.array([_maxsim_bidirectional(q_tok_mat, rm) for rm in c["r_tok_mats"]], dtype=np.float64)

        # Exact content-word lexical overlap
        q_set = set(_content_tokens(text))
        lex = np.array(
            [len(q_set & rset) / max(1, min(len(q_set), 5)) for rset in c["r_tok_sets"]],
            dtype=np.float64,
        )

        # Unified relevance score (captures sentence semantics + cross-lingual token alignment + exact lexical cues)
        relevance = 0.45 * cos_dense + 0.45 * maxsim_scores + 0.10 * lex

        order = np.argsort(-relevance)
        bi = int(order[0])
        si = int(order[1]) if len(order) > 1 else bi
        best_rel = float(relevance[bi])
        best_cos = float(cos_dense[bi])
        best_ms = float(maxsim_scores[bi])
        margin = float(relevance[bi] - relevance[si])

        # Decoupled confidence: combine relative separation AND absolute relevance
        # (so two close in-domain intents with high relevance do NOT get dropped to `other`!)
        is_in_domain = (best_rel >= 0.305) or (best_cos >= 0.215 and best_ms >= 0.34)
        if not is_in_domain:
            port = "other"
            conf = round(max(0.0, min(0.45, best_rel)), 4)
        else:
            port = c["keys"][bi]
            # Calibrated probability from margin + relevance
            conf = float(1.0 / (1.0 + np.exp(-10.0 * (best_rel - 0.28 + 0.5 * margin))))

        lat = (time.perf_counter() - t0) * 1000.0
        p2.append((port, conf, lat))
    _score_engine("2. intentpulse v3 R&D (Model2Vec + Token MaxSim + Clause + Decoupled OOD, Pure CPU)", p2)

    # ── Engine 3: Dense Transformer `bge-m3:latest` (567M params via Ollama /api/embed, Zero-LLM) ──
    bge_rule_cache: dict[str, tuple[list[str], np.ndarray]] = {}
    for q in EXAM:
        wf = q["workflow"]
        if wf not in bge_rule_cache:
            defs = q["defs"]
            bge_rule_cache[wf] = (
                [d["key"] for d in defs],
                _ollama_embed([format_intent_rule_text(d) for d in defs]),
            )

    p3 = []
    bge_scores_per_q: list[np.ndarray] = []
    for q in EXAM:
        t0 = time.perf_counter()
        keys, r_bge = bge_rule_cache[q["workflow"]]
        q_bge = _ollama_embed([q["text"]])[0]
        sims = r_bge @ q_bge
        bge_scores_per_q.append(sims)
        bi = int(np.argmax(sims))
        best_s = float(sims[bi])
        port = keys[bi] if best_s >= 0.46 else "other"
        lat = (time.perf_counter() - t0) * 1000.0
        p3.append((port, best_s, lat))
    _score_engine("3. Ollama bge-m3 Dense 567M Embedder (Zero-LLM)", p3)

    # ── Engine 4: Zero-LLM Ensemble (`bge-m3` Dense + `intentpulse v3` Token MaxSim) ──
    p4 = []
    for i, q in enumerate(EXAM):
        keys = wf_cache[q["workflow"]]["keys"]
        sims_bge = bge_scores_per_q[i]
        # Reuse Engine 2's relevance quickly
        t0 = time.perf_counter()
        c = wf_cache[q["workflow"]]
        q_tok_mat = _encode_tokens_static(bb, _content_tokens(q["text"]))
        ms = np.array([_maxsim_bidirectional(q_tok_mat, rm) for rm in c["r_tok_mats"]], dtype=np.float64)
        blend = 0.70 * sims_bge + 0.30 * ms
        bi = int(np.argmax(blend))
        best_b = float(blend[bi])
        port = keys[bi] if best_b >= 0.445 else "other"
        lat = p3[i][2] + (time.perf_counter() - t0) * 1000.0
        p4.append((port, best_b, lat))
    _score_engine("4. Zero-LLM Ensemble (bge-m3 567M + Model2Vec Token MaxSim)", p4)


if __name__ == "__main__":
    main()
