"""Download Wikitext and tokenize it into uint16 .bin files for language modeling."""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wikitext-103-raw-v1")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--tokenizer", default="gpt2")
    ap.add_argument("--cache_dir", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    import numpy as np

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, cache_dir=args.cache_dir)
    t0 = time.time()
    ds = load_dataset(
        "Salesforce/wikitext", args.dataset,
        cache_dir=args.cache_dir or os.path.join(args.out_dir, "hf_cache"),
    )
    print(f"loaded {args.dataset} in {time.time() - t0:.1f}s", flush=True)
    meta = {
        "dataset": args.dataset,
        "tokenizer": args.tokenizer,
        "vocab_size": tokenizer.vocab_size,
        "splits": {},
    }
    for split in ["train", "validation", "test"]:
        t = time.time()
        rows = ds[split]["text"]
        # Keep paragraph breaks: join all lines with newlines.
        text = "\n".join(rows)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        arr = np.asarray(ids, dtype=np.uint16)
        name = {"train": "train", "validation": "valid", "test": "test"}[split]
        path = os.path.join(args.out_dir, f"{name}.bin")
        arr.tofile(path)
        meta["splits"][name] = {"tokens": int(arr.size), "path": path}
        print(f"{split}: {arr.size:,} tokens in {time.time() - t:.1f}s -> {path}", flush=True)
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta["splits"], indent=2))


if __name__ == "__main__":
    main()
