"""Export real attention maps from the retrieval models for the web playground."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig
from retrieval import (
    BOS, SEP, QUERY, KEY_START, VAL_START, VOCAB_SIZE,
    N_KEYS, N_VALUES, make_sequences,
)


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    fields = GPTConfig.__dataclass_fields__
    cfg = GPTConfig(**{k: v for k, v in ckpt["config"].items() if k in fields})
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def token_info(token_id, index, T, value_pos, key_pos):
    tid = int(token_id)
    if index == 0:
        return {"t": "⟨s⟩", "type": "sep"}
    if tid == QUERY:
        return {"t": "?", "type": "q"}
    if tid == SEP:
        return {"t": "|", "type": "sep"}
    if index == T - 1:
        return {"t": f"K{tid - KEY_START}", "type": "q"}
    if KEY_START <= tid < VAL_START:
        return {"t": f"K{tid - KEY_START}", "type": "key"}
    if VAL_START <= tid < VOCAB_SIZE:
        return {"t": f"V{tid - VAL_START}", "type": "value"}
    return {"t": str(tid), "type": "sep"}


def round_nested(x, nd=5):
    if isinstance(x, list):
        return [round_nested(v, nd) for v in x]
    if isinstance(x, float):
        return round(x, nd)
    return x


def last_logits(model, x):
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits, _, _ = model(x)
    return logits[:, -1, :].float()


@torch.no_grad()
def export_example(tf_model, diff_model, n_pairs, q_idx, device, label):
    # Search for an example both models answer correctly; fall back to Diff correct.
    chosen = None
    for attempt in range(400):
        seed = 700000 + n_pairs * 1000 + q_idx * 17 + attempt
        rng = np.random.default_rng(seed)
        seq, target, vpos, kpos = make_sequences(n_pairs, 1, rng, q_idx=q_idx)
        x = torch.from_numpy(seq).to(device)
        tgt = int(target[0])
        pred_tf = int(last_logits(tf_model, x).argmax(-1).item())
        pred_diff = int(last_logits(diff_model, x).argmax(-1).item())
        if pred_diff == tgt and pred_tf == tgt:
            chosen = (seed, seq, target, vpos, kpos, pred_tf, pred_diff)
            break
        if chosen is None and pred_diff == tgt:
            chosen = (seed, seq, target, vpos, kpos, pred_tf, pred_diff)
    if chosen is None:
        # deterministic fallback: first seed, even if not correct
        seed = 700000 + n_pairs * 1000 + q_idx * 17
        rng = np.random.default_rng(seed)
        seq, target, vpos, kpos = make_sequences(n_pairs, 1, rng, q_idx=q_idx)
        x = torch.from_numpy(seq).to(device)
        tgt = int(target[0])
        pred_tf = int(last_logits(tf_model, x).argmax(-1).item())
        pred_diff = int(last_logits(diff_model, x).argmax(-1).item())
        chosen = (seed, seq, target, vpos, kpos, pred_tf, pred_diff)
    seed, seq, target, vpos, kpos, pred_tf, pred_diff = chosen
    x = torch.from_numpy(seq).to(device)
    T = int(seq.shape[1])
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        _, _, aux_tf = tf_model(x, need_weights=True)
        _, _, aux_diff = diff_model(x, need_weights=True)
    tokens = [token_info(seq[0, i], i, T, int(vpos[0]), int(kpos[0])) for i in range(T)]
    # Transformer: only the last query row per head
    tf_layers = []
    for layer in aux_tf["layers"]:
        rows = layer["attn"][0, :, -1, :].float().cpu().tolist()  # H,T
        tf_layers.append({"heads": round_nested(rows)})
    diff_layers = []
    for layer in aux_diff["layers"]:
        a1 = layer["attn1"][0, :, -1, :].float().cpu().tolist()
        a2 = layer["attn2"][0, :, -1, :].float().cpu().tolist()
        heads = [{"a1": round_nested(a1[h]), "a2": round_nested(a2[h])} for h in range(len(a1))]
        diff_layers.append({"heads": heads})
    lam = [round(float(layer["lambda"]), 5) for layer in aux_diff["layers"]]
    target_value = int(target[0])
    return {
        "id": f"n{n_pairs}_q{q_idx}",
        "label": label,
        "n_pairs": n_pairs,
        "depth": round(q_idx / n_pairs, 3),
        "tokens": tokens,
        "answer_index": int(vpos[0]),
        "key_index": int(kpos[0]),
        "answer_token": tokens[int(vpos[0])]["t"],
        "query_key": tokens[int(kpos[0])]["t"],
        "correct": {
            "transformer": bool(pred_tf == target_value),
            "diff": bool(pred_diff == target_value),
        },
        "diff": {"lambda": lam, "layers": diff_layers},
        "transformer": {"layers": tf_layers},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf_ckpt", required=True)
    ap.add_argument("--diff_ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)
    tf_model, _ = load_model(args.tf_ckpt, device)
    diff_model, _ = load_model(args.diff_ckpt, device)
    conditions = [
        (8, 4, "8 pairs · query depth 50%"),
        (16, 8, "16 pairs · query depth 50%"),
        (32, 0, "32 pairs · query depth 0%"),
        (32, 8, "32 pairs · query depth 25%"),
        (32, 16, "32 pairs · query depth 50%"),
        (32, 24, "32 pairs · query depth 75%"),
        (32, 31, "32 pairs · query depth 100%"),
    ]
    examples = []
    for n, q, label in conditions:
        ex = export_example(tf_model, diff_model, n, q, device, label)
        print(ex["id"], ex["correct"], flush=True)
        examples.append(ex)
    meta = {
        "task": "synthetic key-value retrieval",
        "n_keys": N_KEYS,
        "n_values": N_VALUES,
        "vocab_size": VOCAB_SIZE,
        "note": "Attention from the final query position, stored per layer and head. Diff rows store A1 and A2; the page computes A1 - lambda * A2.",
    }
    out = {"meta": meta, "examples": examples}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print("wrote", args.out, "bytes", Path(args.out).stat().st_size)


if __name__ == "__main__":
    main()
