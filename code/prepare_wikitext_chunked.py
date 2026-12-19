"""Memory-efficient wikitext tokenization: process rows in chunks and append to .bin."""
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
    ap.add_argument("--chunk_rows", type=int, default=4096)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    import numpy as np

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    tokenizer.model_max_length = 10**9
    t0 = time.time()
    ds = load_dataset("Salesforce/wikitext", args.dataset,
                      cache_dir=os.path.join(args.out_dir, "hf_cache"))
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)
    meta = {"dataset": args.dataset, "tokenizer": args.tokenizer,
            "vocab_size": tokenizer.vocab_size, "splits": {}}
    for split, name in [("train", "train"), ("validation", "valid"), ("test", "test")]:
        rows = ds[split]["text"]
        path = os.path.join(args.out_dir, f"{name}.bin")
        total = 0
        t = time.time()
        with open(path, "wb") as f:
            for start in range(0, len(rows), args.chunk_rows):
                chunk = rows[start:start + args.chunk_rows]
                text = "\n".join(chunk) + "\n"
                ids = tokenizer.encode(text, add_special_tokens=False)
                arr = np.asarray(ids, dtype=np.uint16)
                arr.tofile(f)
                total += arr.size
                if (start // args.chunk_rows) % 50 == 0:
                    print(f"{split}: {start}/{len(rows)} rows, {total:,} tokens, "
                          f"{time.time()-t:.1f}s", flush=True)
        meta["splits"][name] = {"tokens": int(total), "path": path}
        print(f"{split}: {total:,} tokens in {time.time()-t:.1f}s -> {path}", flush=True)
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta["splits"], indent=2))


if __name__ == "__main__":
    main()
