# intentpulse

**Sub-millisecond (`0.24 ms` p50 CPU) zero-LLM bilingual (Bahasa Indonesia + English) dynamic intent router, sentiment classifier, and confidence-gated Hybrid LLM Cascade.**

`intentpulse` replaces or gates expensive LLM intent-routing calls (`check_intent` workflow nodes) with compact ONNX dual-tower projections (`656.5 KB` total heads) built on static distilled multilingual embeddings (`minishlab/potion-multilingual-128M`, 101 languages). It routes **arbitrary runtime intent schemas (`[{key, label, description}]`) with zero retraining**, returns calibrated probabilities + OOD (`other`) abstention + 3-class sentiment in one pass, and optionally escalates only uncertain/low-margin queries (`~28%`) to an OpenAI-compatible LLM (`Ollama`, `vLLM`, `OpenAI`, `LiteLLM`).

---

## Architecture

```mermaid
flowchart LR
    Q["Incoming User Message"] --> L0{"L0 Reflex Match\nExact key/label"}
    L0 -- "hit (0.01 ms)" --> OUT["Strict JSON Response\nintent + sentiment + scores"]
    L0 -- "miss" --> M2V["Model2Vec Static Encoder\n256-D Multilingual (single pass)"]
    M2V --> SENT["sentiment_head.onnx\n3-class calibrated (135 KB)"]
    M2V --> CLAUSE["Clause-Aware Pooling +\nquery_proj.onnx (260 KB)"]
    DEFS["Dynamic Workflow Intents\n(LRU-cached rule_proj.onnx)"] --> SIM["Dual-Space Cosine Blend\n55% projected + 45% raw + lexical"]
    CLAUSE --> SIM
    SIM --> GATE{"Confidence & Margin Gate\nconf >= 0.72 & margin >= 0.08\nor deep OOD cos < 0.10"}
    GATE -- "72% traffic (~0.24 ms)" --> OUT
    GATE -- "28% borderline tail" --> LLM["Optional Stage-2 LLM Fallback\nOllama / vLLM / OpenAI"]
    LLM --> OUT
    SENT --> OUT
```

---

## Benchmark Summary: Zero-LLM ONNX vs. NLI, Rerankers & Local LLMs

Evaluated on a **100% sealed bilingual exam** ([exam_100_questions.json](benchmarks/exam_100_questions.json)): 100 unseen Bahasa Indonesia, English, and code-switched queries across 5 workflows (`restaurant`, `ecommerce`, `clinic_pharmacy`, `saas_helpdesk`, and an unseen 5th vertical `unseen_travel`), comprising **85 in-domain queries + 15 Out-Of-Domain (`other`) traps**. Zero exam items were used for training or threshold calibration.

Full ablation methodology and failure analysis: [docs/RD_REPORT.md](docs/RD_REPORT.md).

| Engine / Architecture | Paradigm | Artifact Size | Overall Intent | In-Domain (85) | OOD `other` (15) | Unseen Vertical (17) | Sentiment | Latency `p50` | 100-Q Total |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MoritzLaurer/mDeBERTa-v3-mnli-xnli` | Zero-Shot NLI (INT8 ONNX) | `323.0 MB` | `43/100` (`43%`) | `34/85` | `9/15` (`60.0%`) | `5/17` (`29.4%`) | — | `121.76 ms` | `12,267 ms` |
| `cross-encoder/mmarco-mMiniLMv2` | Cross-Encoder (INT8 ONNX) | `113.1 MB` | `51/100` (`51%`) | `37/85` | `14/15` (`93.3%`) | — | — | `39.05 ms` | `3,881 ms` |
| `Ollama bge-m3` (`567M`) | Dense Bi-Encoder | `1.2 GB` | `73/100` (`73%`) | `64/85` | `9/15` (`60.0%`) | — | — | `60.96 ms` | `6,096 ms` |
| `bge-m3` + Token MaxSim | Bi-Encoder + MaxSim | `1.2 GB` | `84/100` (`84%`) | `72/85` | `12/15` (`80.0%`) | — | — | `61.30 ms` | `6,130 ms` |
| `Ollama llama3.2:3b` (`Q4_K_M`) | Local 3B LLM | `2.0 GB` | `89/100` (`89%`) | `81/85` | `8/15` (`53.3%`) | `16/17` (`94.1%`) | `78/100` | `382.15 ms` | `38,016 ms` |
| `intentpulse v2` (baseline) | Zero-LLM ONNX | `591 KB` heads | `89/100` (`89%`) | `76/85` | `13/15` (`86.7%`) | `17/17` (`100%`) | `60/100` | `0.195 ms` | `20.3 ms` |
| `intentpulse v3` (decoupled gate) | Zero-LLM ONNX | `591 KB` heads | `94/100` (`94%`) | `79/85` | `15/15` (`100%`) | `17/17` (`100%`) | `84/100` | `0.200 ms` | `21.1 ms` |
| **`intentpulse v4` (Zero-LLM ONNX)** | **Zero-LLM Dual-Space ONNX** | **`656.5 KB` heads** | **`95/100` (`95%`)** | **`80/85` (`94.1%`)** | **`15/15` (`100%`)** | **`17/17` (`100%`)** | **`82/100`** | **`0.240 ms`** | **`29.2 ms`** |
| **`HybridIntentCascade` (`v4 -> qwen2.5:7b`)** | **Zero-LLM Fast Path + 28% LLM** | `656.5 KB` + fallback | **`100/100` (`100%`)** | **`85/85` (`100%`)** | **`15/15` (`100%`)** | **`17/17` (`100%`)** | `82–91/100` | **`0.258 ms`** | **72% LLM calls avoided** |
| `Ollama qwen2.5:7b` (`Q4_K_M`) | Local 7B LLM | `4.7 GB` | `100/100` (`100%`) | `85/85` | `15/15` (`100%`) | `17/17` (`100%`) | `91/100` | `1,258.61 ms` | `125,900 ms` |

### Official Public Intent Suites (`17,567` Held-Out Utterances)

Trained on `71,149` public utterances across `329` intent rules (`Amazon MASSIVE id-ID/en-US`, `Banking77`, `CLINC-150 + OOS`, `Bitext CS`, `IndoNLU SmSA`, `SST-5`):

| Public Benchmark | Test Samples | Classes | Top-1 Accuracy | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| `Bitext Customer Support` | `4,039` | `27` | **99.50%** | `0.9951` |
| `CLINC-150` | `4,500` | `150` | **89.36%** | `0.8906` |
| `Banking77` | `3,080` | `77` | **86.98%** | `0.8696` |
| `Amazon MASSIVE (en-US)` | `2,974` | `59` | **80.53%** | `0.7574` |
| `Amazon MASSIVE (id-ID)` | `2,974` | `59` | **79.86%** | `0.7525` |

### Fixed-Taxonomy Mode (`artifacts/intent_head.onnx`, `77.6 KB`)

| Metric | ONNX Runtime CPU | Pure NumPy (`SafeTensors`) |
| :--- | :---: | :---: |
| Held-Out Accuracy (9 bilingual classes) | **92.47% (86 / 93)** | **92.47% (86 / 93)** |
| Latency `p50` / `p95` / `p99` | **0.098 ms / 0.181 ms / 0.363 ms** | `0.142 ms / 0.278 ms / 0.451 ms` |
| Sustained Throughput | **8,738 req/s** | `5,666 req/s` |

---

## Installation

```bash
pip install -e ".[server,dev]"
```

For retraining the ONNX heads from scratch (CUDA GPU or CPU):

```bash
pip install -e ".[train,server,dev]"
```

---

## Usage

### 1. Pure Zero-LLM Dynamic Workflow Routing (`0.24 ms` CPU)

```python
from intentpulse import DynamicIntentMatcher

matcher = DynamicIntentMatcher("artifacts/dynamic")
result = matcher.match_intent_defs(
    "Mantap tim supportnya gercep banget! Btw cara ganti metode pembayaran gimana ya?",
    defs=[
        {"key": "bug_report", "label": "Laporan Error", "description": "Pengguna melaporkan bug, crash, atau error aplikasi"},
        {"key": "billing_invoice", "label": "Tagihan & Pembayaran", "description": "Pertanyaan invoice, upgrade paket, atau ganti metode pembayaran"},
        {"key": "cara_pakai", "label": "Panduan Fitur", "description": "Cara konfigurasi API, webhook, atau panduan penggunaan"},
    ],
    threshold=0.50,
)
print(result.to_dict())
```

```json
{
  "intent": "billing_invoice",
  "confidence": 0.8124,
  "sentiment": "positive",
  "sentiment_confidence": 0.7812,
  "matched_port": "billing_invoice",
  "margin": 0.1821,
  "best_cosine": 0.3125,
  "scores": { "billing_invoice": 0.8124, "cara_pakai": 0.1291, "bug_report": 0.0585 },
  "source": "zero_llm_onnx",
  "latency_ms": 0.221,
  "needs_llm_fallback": false,
  "escalation_reason": null
}
```

### 2. Confidence-Gated Hybrid LLM Cascade (100/100 Accuracy, ~72% LLM Calls Avoided)

High-confidence in-domain queries and deep out-of-domain queries resolve locally in `~0.24 ms`. Only ambiguous or borderline queries escalate to any OpenAI-compatible endpoint (`Ollama`, `vLLM`, `OpenAI`, `LiteLLM`), with automatic degradation to Stage-1 on upstream timeout or hallucinated keys:

```python
from intentpulse import DynamicIntentMatcher, HybridIntentCascade, OpenAICompatibleFallback

matcher = DynamicIntentMatcher("artifacts/dynamic")
llm = OpenAICompatibleFallback(
    base_url="http://127.0.0.1:11434/v1",
    model="qwen2.5:7b",
    api_key="local",
)
cascade = HybridIntentCascade(matcher, fallback=llm)

res = cascade.route(
    "Saya pesan 3 porsi bakmi tapi yang datang cuma 2, kecewa banget!",
    defs=[
        {"key": "cek_pesanan", "label": "Status Pesanan", "description": "Cek status pengiriman atau pesanan"},
        {"key": "komplain", "label": "Komplain", "description": "Keluhan makanan kurang, salah, atau rusak"},
    ],
)
print(res.to_dict())
print(cascade.telemetry.to_dict())
```

### 3. HTTP Sidecar Microservice

```bash
intentpulse serve --model-dir artifacts --host 127.0.0.1 --port 8090
```

Endpoints:
- `GET /health` — runtime, backbone, and cascade readiness
- `GET /v1/telemetry` — live `zero_llm_handled`, `llm_escalated`, `llm_avoided_pct`, `llm_errors`
- `POST /v1/check-intent` — dynamic workflow intent + sentiment routing + `needs_llm_fallback` signal
- `POST /v1/intent` & `POST /v1/intent/batch` — fixed-taxonomy sub-millisecond routing

### 4. CLI

```bash
intentpulse predict "hitungin PPN 11% dari 25 juta dong" --model-dir artifacts
```

---

## Reproducing Benchmarks & Tests

```bash
# Run full test suite (37 tests, warnings treated as errors)
pytest -v

# Reproduce public dataset download & universal v4 ONNX training (~30s on CUDA GPU)
python data/fetch_large_intent_corpus.py
python benchmarks/fetch_smsa_and_check_rerankers.py
python benchmarks/rd_v4_and_stage2_benchmark.py

# Reproduce Zero-Shot NLI (mDeBERTa-v3-mnli-xnli) comparison
python benchmarks/rd_nli_mdeberta_benchmark.py
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
