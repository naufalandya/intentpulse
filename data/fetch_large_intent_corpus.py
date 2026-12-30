from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def _download_parquet_split(dataset_id: str, config: str, split: str, cache_dir: Path) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{dataset_id.replace('/', '__')}__{config}__{split}.parquet"
    local_file = cache_dir / safe_name

    if not local_file.exists():
        meta_url = f"https://huggingface.co/api/datasets/{dataset_id}/parquet/{config}/{split}"
        req = urllib.request.Request(meta_url, headers={"User-Agent": "intentpulse-fetcher"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            urls = json.loads(resp.read().decode("utf-8"))
        if not urls:
            raise RuntimeError(f"No parquet URLs for {dataset_id}/{config}/{split}")
        # Download first shard (these datasets are single-shard 1-5 MB each)
        dl_req = urllib.request.Request(urls[0], headers={"User-Agent": "intentpulse-fetcher"})
        with urllib.request.urlopen(dl_req, timeout=60) as resp:
            local_file.write_bytes(resp.read())

    table = pq.read_table(local_file)
    return table.to_pylist()


def _clean_label_desc(label: str) -> str:
    return label.replace("_", " ").replace("-", " ").strip()


def fetch_and_normalize_all(out_dir: Path) -> dict[str, Any]:
    cache_dir = out_dir / "hf_cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    test_suites: dict[str, list[dict[str, Any]]] = {}
    oos_val: list[str] = []
    oos_test: list[str] = []
    counts: dict[str, int] = {}

    # 1. Amazon MASSIVE Indonesian (60 intents, ~16.5k real Indonesian utterances)
    for split, target in (("train", train_rows), ("validation", val_rows)):
        rows = _download_parquet_split("SetFit/amazon_massive_intent_id-ID", "default", split, cache_dir)
        for r in rows:
            lbl = str(r["label_text"])
            target.append({"dataset": "massive_id", "text": str(r["text"]), "label": lbl, "rule_text": _clean_label_desc(lbl)})
        counts[f"massive_id_{split}"] = len(rows)

    massive_id_test = _download_parquet_split("SetFit/amazon_massive_intent_id-ID", "default", "test", cache_dir)
    test_suites["massive_id_test"] = [
        {"text": str(r["text"]), "label": str(r["label_text"]), "rule_text": _clean_label_desc(str(r["label_text"]))}
        for r in massive_id_test
    ]
    counts["massive_id_test"] = len(massive_id_test)

    # 2. Amazon MASSIVE English (60 intents, ~16.5k real English utterances)
    for split, target in (("train", train_rows), ("validation", val_rows)):
        rows = _download_parquet_split("SetFit/amazon_massive_intent_en-US", "default", split, cache_dir)
        for r in rows:
            lbl = str(r["label_text"])
            target.append({"dataset": "massive_en", "text": str(r["text"]), "label": lbl, "rule_text": _clean_label_desc(lbl)})
        counts[f"massive_en_{split}"] = len(rows)

    massive_en_test = _download_parquet_split("SetFit/amazon_massive_intent_en-US", "default", "test", cache_dir)
    test_suites["massive_en_test"] = [
        {"text": str(r["text"]), "label": str(r["label_text"]), "rule_text": _clean_label_desc(str(r["label_text"]))}
        for r in massive_en_test
    ]
    counts["massive_en_test"] = len(massive_en_test)

    # 3. PolyAI/banking77 (77 fine-grained banking intents, 13,083 utterances)
    # Fetch label names from HF dataset info endpoint
    b77_meta = json.loads(
        urllib.request.urlopen("https://huggingface.co/api/datasets/PolyAI/banking77", timeout=20).read().decode("utf-8")
    )
    b77_names: list[str] = []
    try:
        for feat in b77_meta["cardData"]["dataset_info"]["features"]:
            if feat.get("name") == "label":
                b77_names = list(feat["dtype"]["class_label"]["names"].values())
    except Exception:
        b77_names = []
    if not b77_names:
        # Fallback: extract from parquet schema metadata
        p_b77 = cache_dir / "PolyAI__banking77__default__train.parquet"
        _download_parquet_split("PolyAI/banking77", "default", "train", cache_dir)
        hf_meta = json.loads(pq.read_schema(p_b77).metadata[b"huggingface"].decode("utf-8"))
        b77_names = hf_meta["info"]["features"]["label"]["names"]

    b77_train = _download_parquet_split("PolyAI/banking77", "default", "train", cache_dir)
    for r in b77_train:
        lbl = b77_names[int(r["label"])]
        train_rows.append({"dataset": "banking77", "text": str(r["text"]), "label": lbl, "rule_text": _clean_label_desc(lbl)})
    counts["banking77_train"] = len(b77_train)

    b77_test = _download_parquet_split("PolyAI/banking77", "default", "test", cache_dir)
    test_suites["banking77_test"] = [
        {"text": str(r["text"]), "label": b77_names[int(r["label"])], "rule_text": _clean_label_desc(b77_names[int(r["label"])])}
        for r in b77_test
    ]
    counts["banking77_test"] = len(b77_test)

    # 4. CLINC150 + Real Out-of-Scope (clinc/clinc_oos `plus`: 150 intents + 1,200 real OOS utterances!)
    _download_parquet_split("clinc/clinc_oos", "plus", "train", cache_dir)
    p_clinc = cache_dir / "clinc__clinc_oos__plus__train.parquet"
    clinc_meta = json.loads(pq.read_schema(p_clinc).metadata[b"huggingface"].decode("utf-8"))
    clinc_names: list[str] = clinc_meta["info"]["features"]["intent"]["names"]

    for split in ("train", "validation", "test"):
        rows = _download_parquet_split("clinc/clinc_oos", "plus", split, cache_dir)
        counts[f"clinc150_{split}"] = len(rows)
        suite_rows: list[dict[str, Any]] = []
        for r in rows:
            lbl = clinc_names[int(r["intent"])]
            txt = str(r["text"])
            if lbl == "oos":
                if split == "validation":
                    oos_val.append(txt)
                elif split == "test":
                    oos_test.append(txt)
                continue
            item = {"dataset": "clinc150", "text": txt, "label": lbl, "rule_text": _clean_label_desc(lbl)}
            if split == "train":
                train_rows.append(item)
            elif split == "validation":
                val_rows.append(item)
            else:
                suite_rows.append({"text": txt, "label": lbl, "rule_text": _clean_label_desc(lbl)})
        if split == "test":
            test_suites["clinc150_test"] = suite_rows

    # 5. Bitext Customer Support (27 enterprise CS intents, 26,872 utterances)
    bitext_all = _download_parquet_split(
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset", "default", "train", cache_dir
    )
    # Deterministic 85% train / 15% test split stratified by intent
    by_intent: dict[str, list[dict[str, Any]]] = {}
    for r in bitext_all:
        lbl = str(r["intent"])
        by_intent.setdefault(lbl, []).append(r)
    bitext_test: list[dict[str, Any]] = []
    bitext_tr_count = 0
    for lbl, items in sorted(by_intent.items()):
        cut = int(len(items) * 0.85)
        for r in items[:cut]:
            train_rows.append({"dataset": "bitext_cs", "text": str(r["instruction"]), "label": lbl, "rule_text": _clean_label_desc(lbl)})
            bitext_tr_count += 1
        for r in items[cut:]:
            bitext_test.append({"text": str(r["instruction"]), "label": lbl, "rule_text": _clean_label_desc(lbl)})
    test_suites["bitext_cs_test"] = bitext_test
    counts["bitext_cs_train"] = bitext_tr_count
    counts["bitext_cs_test"] = len(bitext_test)

    # 6. Also merge our Indonesian SME WhatsApp `dynamic_train.jsonl` (upsampled 3x for strong ID-slang grounding)
    local_dyn_train = out_dir / "dynamic_train.jsonl"
    if local_dyn_train.exists():
        sme_rows = [json.loads(l) for l in local_dyn_train.read_text(encoding="utf-8").splitlines() if l.strip()]
        for _ in range(3):
            for r in sme_rows:
                exp = r["expected"]
                d = next(x for x in r["defs"] if x["key"] == exp)
                rule_txt = f"{d.get('label', exp)}: {d.get('description', exp)}"
                train_rows.append({"dataset": f"sme_{r['workflow']}", "text": r["text"], "label": exp, "rule_text": rule_txt})
        counts["sme_wa_train_upsampled"] = len(sme_rows) * 3

    # 7. Real SST-5 Sentiment mapped cleanly to 3 classes (negative / neutral / positive)
    sent_rows: dict[str, list[dict[str, str]]] = {"train": [], "validation": [], "test": []}
    for split in ("train", "validation", "test"):
        rows = _download_parquet_split("SetFit/sst5", "default", split, cache_dir)
        for r in rows:
            lv = int(r["label"])
            s_lbl = "negative" if lv <= 1 else ("neutral" if lv == 2 else "positive")
            sent_rows[split].append({"text": str(r["text"]), "sentiment": s_lbl})
        counts[f"sst5_{split}"] = len(rows)

    # Save unified compact JSONLs
    large_dir = out_dir / "large"
    large_dir.mkdir(parents=True, exist_ok=True)
    (large_dir / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    (large_dir / "val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")
    (large_dir / "oos_val.json").write_text(json.dumps(oos_val, ensure_ascii=False), encoding="utf-8")
    (large_dir / "oos_test.json").write_text(json.dumps(oos_test, ensure_ascii=False), encoding="utf-8")
    for sname, srows in test_suites.items():
        (large_dir / f"{sname}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in srows) + "\n", encoding="utf-8")
    for split, srows in sent_rows.items():
        (large_dir / f"sst5_{split}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in srows) + "\n", encoding="utf-8")

    distinct_labels = len({(r["dataset"], r["label"]) for r in train_rows})
    summary = {
        "total_train_utterances": len(train_rows),
        "total_val_utterances": len(val_rows),
        "total_oos_val": len(oos_val),
        "total_oos_test": len(oos_test),
        "distinct_dataset_intents": distinct_labels,
        "per_source_counts": counts,
    }
    (large_dir / "corpus_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = fetch_and_normalize_all(Path(__file__).resolve().parent)
    print(json.dumps(res, indent=2))
