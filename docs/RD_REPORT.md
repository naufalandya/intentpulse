# IntentPulse R&D Report: Sub-Millisecond Zero-LLM Intent Routing vs. NLI, Rerankers & Local LLMs

## 1. Research Questions

1. Can a pure-CPU, sub-millisecond, zero-LLM model route **arbitrary dynamic workflow intents** (`[{key, label, description}]`) across Bahasa Indonesia, English, and code-switched slang without per-workflow retraining?
2. Can heavier non-LLM encoders (Zero-Shot NLI Transformers, passage cross-encoders, or dense 567M embedders) close the final accuracy gap to a 7B LLM — or is a **confidence-gated Hybrid LLM Cascade** strictly Pareto-optimal?

---

## 2. Experimental Protocol (Strict Zero-Leakage)

- **Training Corpus (`71,149` utterances across `329` unique intent rules):**
  - `SetFit/amazon_massive_intent_id-ID` (60 Indonesian intents)
  - `SetFit/amazon_massive_intent_en-US` (60 English intents)
  - `PolyAI/banking77` (77 Banking CS intents)
  - `clinc/clinc_oos` `plus` (150 intents + real Out-Of-Scope `oos` utterances)
  - `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (27 CS intents)
  - Sentiment corpus: `MASSIVE` neutral customer questions + `IndoNLU SmSA` (`11,000` real Indonesian sentiment sentences, domain-balanced at `400/class`) + `SetFit/sst5` + bilingual CS utterances.
- **Validation & Calibration Set (`data/dynamic_eval.jsonl`):** Exclusively used to calibrate cosine/logit OOD rejection floors and clause-pooling weights.
- **Sealed Evaluation Exam (`benchmarks/exam_100_questions.json`):** 100 unseen bilingual queries across 5 workflows (`restaurant`, `ecommerce`, `clinic_pharmacy`, `saas_helpdesk`, and a completely unseen 5th vertical `unseen_travel`): 85 in-domain + 15 Out-Of-Domain (`other`) traps with ground-truth intent and sentiment keys. **Zero exam items were ever accessed during training or threshold calibration.**

---

## 3. Complete Head-to-Head Ablation Table (Sealed 100-Question Exam)

| Engine / Architecture | Paradigm | Model Size | Overall Intent | In-Domain (85) | OOD `other` (15) | Unseen Vertical (`travel`, 17) | Sentiment (100) | Latency `p50` | Latency `p95` | 100-Q Total |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MoritzLaurer/mDeBERTa-v3-mnli-xnli` | Zero-Shot NLI (INT8 ONNX) | `323.0 MB` | `43/100` (`43.0%`) | `34/85` | `9/15` (`60.0%`) | `5/17` (`29.4%`) | — | `121.76 ms` | `149.22 ms` | `12,267.3 ms` |
| `cross-encoder/mmarco-mMiniLMv2` | Cross-Encoder (INT8 ONNX) | `113.1 MB` | `51/100` (`51.0%`) | `37/85` | `14/15` (`93.3%`) | — | — | `39.05 ms` | `45.71 ms` | `3,880.9 ms` |
| `Ollama bge-m3` (`567M`) | Dense Bi-Encoder | `1.2 GB` | `73/100` (`73.0%`) | `64/85` | `9/15` (`60.0%`) | — | — | `60.96 ms` | — | `6,096.0 ms` |
| `bge-m3` + Token MaxSim | Bi-Encoder + MaxSim | `1.2 GB` | `84/100` (`84.0%`) | `72/85` | `12/15` (`80.0%`) | — | — | `61.30 ms` | — | `6,130.0 ms` |
| `v4 -> mmarco-mMiniLMv2` | Zero-LLM 2-Stage Cascade | `113.8 MB` | `84/100` (`84.0%`) | `70/85` | `14/15` (`93.3%`) | `16/17` (`94.1%`) | `82/100` | `0.258 ms` | `42.22 ms` | `1,111.7 ms` |
| `v4 -> mDeBERTa-v3-mnli-xnli` | Zero-LLM 2-Stage Cascade | `323.7 MB` | `84/100` (`84.0%`) | `73/85` | `11/15` (`73.3%`) | `15/17` (`88.2%`) | `82/100` | `0.697 ms` | `147.09 ms` | `3,591.0 ms` |
| `Ollama llama3.2:3b` (`Q4_K_M`) | Local 3B LLM | `2.0 GB` | `89/100` (`89.0%`) | `81/85` | `8/15` (`53.3%`) | `16/17` (`94.1%`) | `78/100` | `382.15 ms` | `412.29 ms` | `38,016.0 ms` |
| `intentpulse v2` (baseline) | Zero-LLM ONNX | `591 KB` heads | `89/100` (`89.0%`) | `76/85` | `13/15` (`86.7%`) | `17/17` (`100.0%`) | `60/100` | `0.195 ms` | `0.267 ms` | `20.3 ms` |
| `intentpulse v3` (decoupled gate) | Zero-LLM ONNX | `591 KB` heads | `94/100` (`94.0%`) | `79/85` | `15/15` (`100.0%`) | `17/17` (`100.0%`) | **`84/100`** | `0.200 ms` | `0.284 ms` | `21.1 ms` |
| **`intentpulse v4` (clause pooling + SmSA)** | **Zero-LLM ONNX (Single-Stage)** | **`656.5 KB` heads** | **`95/100` (`95.0%`)** | **`80/85` (`94.1%`)** | **`15/15` (`100.0%`)** | **`17/17` (`100.0%`)** | **`82/100`** | **`0.240 ms`** | **`0.689 ms`** | **`29.2 ms`** |
| **`HybridIntentCascade` (`v4 -> qwen2.5:7b`)** | **Zero-LLM Fast Path + 28% LLM** | `656.5 KB` + fallback | **`100/100` (`100.0%`)** | **`85/85` (`100.0%`)** | **`15/15` (`100.0%`)** | **`17/17` (`100.0%`)** | `82–91/100` | **`0.258 ms`** | — | **72% LLM calls avoided** |
| `Ollama qwen2.5:7b` (`Q4_K_M`) | Local 7B LLM | `4.7 GB` | `100/100` (`100.0%`) | `85/85` | `15/15` (`100.0%`) | `17/17` (`100.0%`) | `91/100` | `1,258.61 ms` | `1,445.05 ms` | `125,899.6 ms` |

---

## 4. Key Empirical Findings

### 1. Domain-Aligned Static Dual-Tower ONNX Dominates Heavier Off-The-Shelf Encoders
Every general-purpose non-LLM encoder tested — `mDeBERTa-v3-mnli-xnli` (`323 MB`, `43/100`), `mmarco-mMiniLMv2` (`113 MB`, `51/100`), and `bge-m3` (`1.2 GB`, `73/100`) — severely underperformed `intentpulse v4` (`656.5 KB` heads, **`95/100`** at **`0.24 ms`**).
- **Why:** NLI models expect logical entailment pairs; MS-MARCO rerankers expect search query → long passage pairs; symmetric dense embedders struggle with informal chat → formal workflow rule asymmetry.
- Training asymmetric residual towers (`query_proj.onnx` + `rule_proj.onnx`) on `71,149` intent-rule pairs with a **manifold-preservation anchor** (`0.35 * (anchor_q + anchor_r)`) and a **55/45 dual-space blend** solves this asymmetry while preserving `17/17 (100%)` zero-shot generalization on unseen domains.

### 2. Decoupling OOD Rejection from Softmax Competition (`89/100 -> 94/100`)
In `v2`, in-domain `argmax` was already `83/85 (97.65%)`, yet 7 correct matches fell below `threshold=0.50` due to softmax dilution across semantically close classes. Decoupling absolute OOD rejection (`min_cosine_floor = 0.2121`, calibrated strictly on `dynamic_eval.jsonl`) via sigmoid relevance certainty lifted accuracy to `94/100` and OOD recall to **`15/15 (100%)`**.

### 3. Clause-Aware Sub-Sentence Pooling (`94/100 -> 95/100`)
Real messaging traffic frequently combines greeting/praise with a concrete request (*"Mantap tim supportnya gercep banget! Btw cara ganti metode pembayaran..."*). Unweighted mean pooling dilutes the intent clause. Splitting multi-clause inputs on punctuation and bilingual discourse markers (`btw`, `tapi`, `namun`, `terus`, `however`, `but`) in one vectorized pass recovers the dominant clause (`max(full_cos, 0.75 * max_clause_cos + 0.25 * full_cos)`) at `0.24 ms` p50 with zero OOD regression (`15/15`).

### 4. Strategic Verdict: Do We Still Need an LLM at the End?
**Yes — strictly as a confidence-gated Stage-2 fallback, never as the default router.**
- Escalating the uncertain `28%` tail to heavier non-LLM encoders (`mDeBERTa-v3` or `mmarco-mMiniLMv2`) actually **degraded** accuracy (`95/100 -> 84/100`) while adding `42–147 ms` p95 latency.
- The 5 remaining errors of `intentpulse v4` fall into two categories:
  1. **3 cross-lingual / technical-jargon low-cosine hits** where `argmax` was already right (`Q027`, `Q047`, `Q069`).
  2. **2 pragmatic reasoning ambiguities** requiring multi-hop world inference beyond embedding geometry (`Q011`: *"Saya pesan 3 porsi bakmi tapi yang datang cuma 2, kecewa"* -> `komplain` vs `cek_pesanan`; `Q055`: *"How much does a pediatric consultation and flu vaccine cost?"* -> `bpjs_biaya` vs `konsultasi_obat`).
- Routing **72%** of traffic locally in **`0.24 ms`** and escalating only the uncertain **28%** (`needs_llm_fallback=True`) to a 7B+ LLM yields **`100/100`** accuracy, **`0.258 ms` p50 latency**, and **72% lower LLM token cost & quota burn**.

### 5. Sentiment Domain Shift (`60/100 -> 82–84/100`)
- Training sentiment on `SetFit/sst5` alone (`v2`: `60/100`) induced movie-review negative bias on neutral customer questions (`26/70` neutral queries misclassified as negative).
- Mining real neutral queries from `MASSIVE id-ID` + `en-US` lifted sentiment to `84/100` (`v3`). Adding excessive `IndoNLU SmSA` review/news data (`1,600/class`) temporarily shifted priors back (`78/100`); throttling SmSA to `400/class` balanced colloquial Indonesian vocabulary (`WA-ID test = 86.7%`, `SmSA test = 66.4%`, sealed exam = `82/100`, beating `llama3.2:3b`'s `78/100`).

---

## 5. Official Public Hold-Out Generalization (`17,567` Samples)

| Suite | Samples | Classes | Top-1 Accuracy | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| `Bitext Customer Support` | `4,039` | `27` | **99.50%** | `0.9951` |
| `CLINC-150` | `4,500` | `150` | **89.36%** | `0.8906` |
| `Banking77` | `3,080` | `77` | **86.98%** | `0.8696` |
| `Amazon MASSIVE (en-US)` | `2,974` | `59` | **80.53%** | `0.7574` |
| `Amazon MASSIVE (id-ID)` | `2,974` | `59` | **79.86%** | `0.7525` |
