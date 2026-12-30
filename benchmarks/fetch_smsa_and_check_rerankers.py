from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "large" / "smsa_id"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_smsa() -> None:
    pq_meta = json.loads(
        urllib.request.urlopen(
            urllib.request.Request(
                "https://huggingface.co/api/datasets/kornwtp/smsa-ind-classification/parquet",
                headers={"User-Agent": "intentpulse-rd/1.0"},
            ),
            timeout=15,
        ).read().decode("utf-8")
    )
    print("SmSA parquet meta:", pq_meta)
    for split, urls in pq_meta.get("default", {}).items():
        dfs = []
        for idx, u in enumerate(urls):
            out = OUT_DIR / f"{split}_{idx}.parquet"
            if not out.exists():
                urllib.request.urlretrieve(u, out)
            dfs.append(pd.read_parquet(out))
        df = pd.concat(dfs, ignore_index=True)
        print(f"  split={split}: rows={len(df)}, cols={list(df.columns)}")
        if len(df) > 0:
            print("    sample:", df.iloc[0].to_dict())
            for c in df.columns:
                if "label" in c.lower() or "sent" in c.lower():
                    print("    value_counts:", df[c].value_counts().to_dict())


def check_reranker_sizes() -> None:
    models = [
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    ]
    for m in models:
        url = f"https://huggingface.co/api/models/{m}/tree/main/onnx"
        try:
            data = json.loads(
                urllib.request.urlopen(
                    urllib.request.Request(url, headers={"User-Agent": "intentpulse-rd/1.0"}),
                    timeout=10,
                ).read().decode("utf-8")
            )
            print(f"\nONNX files in {m}:")
            for item in data:
                if item.get("path", "").endswith(".onnx"):
                    sz = item.get("size", 0) / (1024 * 1024)
                    print(f"  {item['path']}: {sz:.1f} MB")
        except Exception as exc:
            print(f"  tree failed for {m}: {exc}")


if __name__ == "__main__":
    fetch_smsa()
    check_reranker_sizes()
