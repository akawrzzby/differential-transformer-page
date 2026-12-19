"""Synthetic key-value retrieval task (a small-scale analogue of the
needle-in-a-haystack / key information retrieval task in the paper).

Sequence format:
  [BOS] K1 V1 [SEP] K2 V2 [SEP] ... KN VN [SEP] [QUERY] Kq
Target: Vq at the last position.
Keys and values are disjoint random IDs, sampled without replacement per
example so that the answer is unambiguous.
"""
from __future__ import annotations

import numpy as np
import torch

PAD = 0
BOS = 1
SEP = 2
QUERY = 3
EOS = 4

KEY_START = 10
N_KEYS = 64
VAL_START = KEY_START + N_KEYS  # 74
N_VALUES = 64
VOCAB_SIZE = VAL_START + N_VALUES  # 138


def make_sequences(n_pairs: int, batch_size: int, rng: np.random.Generator,
                   n_keys: int = N_KEYS, n_values: int = N_VALUES, q_idx=None):
    """Return (seq, target, value_pos, key_pos).

    seq: (B, 3N+3) int64; target: (B,); value_pos/key_pos: (B,) positions in [0, T).
    """
    B = batch_size
    # sample unique keys and values per row
    if n_pairs == n_keys:
        keys = np.argsort(rng.random((B, n_keys)), axis=1)
    else:
        keys = np.argpartition(rng.random((B, n_keys)), n_pairs, axis=1)[:, :n_pairs]
    if n_pairs == n_values:
        vals = np.argsort(rng.random((B, n_values)), axis=1)
    else:
        vals = np.argpartition(rng.random((B, n_values)), n_pairs, axis=1)[:, :n_pairs]
    keys = keys + KEY_START
    vals = vals + VAL_START
    if q_idx is None:
        q_idx = rng.integers(0, n_pairs, size=B)
    else:
        q_idx = np.full(B, int(q_idx), dtype=np.int64)
    T = 3 * n_pairs + 3
    seq = np.empty((B, T), dtype=np.int64)
    seq[:, 0] = BOS
    seq[:, 1:T - 2:3] = keys
    seq[:, 2:T - 2:3] = vals
    seq[:, 3:T - 2:3] = SEP
    seq[:, -2] = QUERY
    seq[:, -1] = keys[np.arange(B), q_idx]
    target = vals[np.arange(B), q_idx]
    value_pos = 2 + 3 * q_idx
    key_pos = 1 + 3 * q_idx
    return seq, target, value_pos, key_pos


def make_eval_set(n_pairs: int, num_examples: int, seed: int = 12345):
    rng = np.random.default_rng(seed + n_pairs)
    seq, target, value_pos, key_pos = make_sequences(n_pairs, num_examples, rng)
    return {
        "seq": torch.from_numpy(seq),
        "target": torch.from_numpy(target),
        "value_pos": torch.from_numpy(value_pos),
        "key_pos": torch.from_numpy(key_pos),
        "n_pairs": n_pairs,
    }


def iterate_eval(model, data, device, batch_size=128, need_weights=False,
                 collect_attention=False, max_examples=None):
    """Yield batches, optionally with per-layer attention statistics."""
    seq = data["seq"]
    target = data["target"]
    vpos = data["value_pos"]
    kpos = data["key_pos"]
    n = seq.shape[0] if max_examples is None else min(seq.shape[0], max_examples)
    for i in range(0, n, batch_size):
        j = min(i + batch_size, n)
        x = seq[i:j].to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _, aux = model(x, need_weights=need_weights)
        yield {
            "x": x,
            "target": target[i:j].to(device),
            "value_pos": vpos[i:j].to(device),
            "key_pos": kpos[i:j].to(device),
            "logits": logits,
            "aux": aux,
        }


def attention_stats(aux, value_pos, key_pos, batch_size):
    """Compute attention mass on answer value / key / other tokens at the query position.

    Returns a list of dicts, one per layer.  Averages over batch and heads.
    For Diff Transformer, `attn` is the differential map (can contain negative
    values); `attn1`, `attn2` are the two softmax maps.
    """
    out = []
    B = batch_size
    ar = torch.arange(B)
    for layer in aux["layers"]:
        a = layer["attn"][:, :, -1, :].float()  # B,H,T
        H = a.shape[1]
        vpos = value_pos.view(B, 1, 1).expand(B, H, 1).to(a.device)
        kpos = key_pos.view(B, 1, 1).expand(B, H, 1).to(a.device)
        av = a.gather(2, vpos).squeeze(-1)
        ak = a.gather(2, kpos).squeeze(-1)
        total = a.sum(-1)
        other = total - av - ak
        d = {
            "answer": float(av.mean()),
            "key": float(ak.mean()),
            "other": float(other.mean()),
            "total": float(total.mean()),
            "positive_total": float(a.clamp(min=0).sum(-1).mean()),
            "negative_total": float(a.clamp(max=0).sum(-1).mean()),
        }
        if "attn1" in layer and layer["attn1"] is not None:
            a1 = layer["attn1"][:, :, -1, :].float()
            a2 = layer["attn2"][:, :, -1, :].float()
            d["answer_a1"] = float(a1.gather(2, vpos).squeeze(-1).mean())
            d["answer_a2"] = float(a2.gather(2, vpos).squeeze(-1).mean())
            if "lambda" in layer and layer["lambda"] is not None:
                d["lambda"] = float(layer["lambda"])
        out.append(d)
    return out
