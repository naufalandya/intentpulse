from __future__ import annotations

import urllib.request
import json

CANDIDATES = [
    "https://huggingface.co/api/datasets/tyqiangz/multilingual-sentiments/parquet",
    "https://huggingface.co/api/datasets/indonlp/indonlu/parquet",
    "https://huggingface.co/api/datasets/sepidmnorozy/Indonesian_sentiment/parquet",
    "https://huggingface.co/api/datasets/w11wo/indonesian_sentiment_twitter/parquet",
    "https://huggingface.co/api/datasets/mteb/indonlu-smsa/parquet",
    "https://huggingface.co/api/datasets/SetFit/amazon_massive_intent_id-ID/parquet",
    "https://huggingface.co/api/models/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "https://huggingface.co/api/models/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    "https://huggingface.co/api/models/amberoad/bert-multilingual-passage-reranking-msmarco",
    "https://huggingface.co/api/models/BAAI/bge-reranker-v2-m3",
]

for url in CANDIDATES:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "intentpulse-rd/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if "/datasets/" in url:
                keys = list(data.keys())[:5] if isinstance(data, dict) else type(data).__name__
                print("OK DATASET:", url.split("/datasets/")[1], "->", keys)
            else:
                sibs = [s.get("rfilename") for s in data.get("siblings", []) if any(x in s.get("rfilename", "") for x in ["onnx", "safetensors", "pytorch_model"])]
                print("OK MODEL  :", url.split("/models/")[1], "-> files:", sibs[:6])
    except Exception as exc:
        print("FAIL      :", url.split("huggingface.co/api/")[1], "->", exc)
