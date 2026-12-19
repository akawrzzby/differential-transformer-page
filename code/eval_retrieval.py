"""Evaluate a retrieval checkpoint: accuracy by number of pairs / depth, and
attention mass on the answer, the matched key, and the rest of the context."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig
from retrieval import (VOCAB_SIZE, VAL_START, N_VALUES, make_eval_set, KEY_START)


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt["config"]
    fields = GPTConfig.__dataclass_fields__
    cfg = GPTConfig(**{k: v for k, v in cfg_dict.items() if k in fields})
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, ckpt


def depth_of(n_pairs, value_pos):
    # value_pos = 2 + 3 * q_idx  ->  q_idx = (value_pos - 2) / 3
    q = (value_pos - 2) / 3.0
    return q / float(n_pairs)


def eval_accuracy(model, ns, device, examples, batch_size=128):
    out = {"ns": list(ns), "overall": [], "value_restricted": [], "acc_by_depth": [], "counts_by_depth": []}
    bins = np.linspace(0.0, 1.0, 6)
    for n in ns:
        data = make_eval_set(n, examples, seed=12345)
        seq, target, vpos = data["seq"], data["target"], data["value_pos"]
        depth = depth_of(n, vpos.numpy())
        depth_bin = np.digitize(depth, bins[1:-1], right=False)
        total = len(seq)
        correct = 0
        correct_v = 0
        corr_bins = np.zeros(5, dtype=np.int64)
        cnt_bins = np.zeros(5, dtype=np.int64)
        for i in range(0, total, batch_size):
            j = min(i + batch_size, total)
            x = seq[i:j].to(device)
            tgt = target[i:j].to(device)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, _, _ = model(x)
            last = logits[:, -1, :].float()
            pred = last.argmax(-1)
            pred_v = last[:, VAL_START:VAL_START + N_VALUES].argmax(-1) + VAL_START
            ok = (pred == tgt).cpu().numpy()
            ok_v = (pred_v == tgt).cpu().numpy()
            correct += int(ok.sum())
            correct_v += int(ok_v.sum())
            db = depth_bin[i:j]
            for b in range(5):
                m = db == b
                corr_bins[b] += int(ok[m].sum())
                cnt_bins[b] += int(m.sum())
        acc_by_depth = [float(corr_bins[b]) / float(cnt_bins[b]) if cnt_bins[b] else None for b in range(5)]
        out["overall"].append(correct / total)
        out["value_restricted"].append(correct_v / total)
        out["acc_by_depth"].append(acc_by_depth)
        out["counts_by_depth"].append([int(c) for c in cnt_bins])
        print(f"n={n} acc={correct/total:.4f} depth={acc_by_depth}", flush=True)
    out["bins"] = bins.tolist()
    return out


def batch_attention_metrics(aux, value_pos, key_pos):
    """Return a list (per layer) of per-example metrics averaged over heads."""
    B = value_pos.shape[0]
    H = None
    per_layer = []
    ar = torch.arange(B)
    for li, layer in enumerate(aux["layers"]):
        a = layer["attn"][:, :, -1, :].float()  # B,H,T
        H = a.shape[1]
        vp = value_pos.view(B, 1, 1).expand(B, H, 1)
        kp = key_pos.view(B, 1, 1).expand(B, H, 1)
        av = a.gather(2, vp).squeeze(-1)  # B,H
        ak = a.gather(2, kp).squeeze(-1)
        total = a.sum(-1)
        other = total - av - ak
        d = {
            "answer": av.mean(1), "key": ak.mean(1), "other": other.mean(1),
            "total": total.mean(1),
        }
        if "attn1" in layer and layer["attn1"] is not None:
            a1 = layer["attn1"][:, :, -1, :].float()
            a2 = layer["attn2"][:, :, -1, :].float()
            d["answer_a1"] = a1.gather(2, vp).squeeze(-1).mean(1)
            d["answer_a2"] = a2.gather(2, vp).squeeze(-1).mean(1)
            d["lambda"] = float(layer["lambda"]) if layer.get("lambda") is not None else None
        per_layer.append(d)
    return per_layer


def eval_attention(model, n_pairs, device, examples, batch_size=16):
    data = make_eval_set(n_pairs, examples, seed=999)
    seq, vpos, kpos = data["seq"], data["value_pos"], data["key_pos"]
    depth = depth_of(n_pairs, vpos.numpy())
    bins = np.linspace(0.0, 1.0, 6)
    depth_bin = np.digitize(depth, bins[1:-1], right=False)
    total_n = len(seq)
    keys = ["answer", "key", "other", "total", "answer_a1", "answer_a2"]
    sums = None
    counts = None
    depth_sums = None
    depth_counts = np.zeros(5, dtype=np.int64)
    for i in range(0, total_n, batch_size):
        j = min(i + batch_size, total_n)
        x = seq[i:j].to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, _, aux = model(x, need_weights=True, return_logits=False)
        metrics = batch_attention_metrics(aux, vpos[i:j].to(device), kpos[i:j].to(device))
        db = depth_bin[i:j]
        if sums is None:
            n_layers = len(metrics)
            sums = [{k: 0.0 for k in keys} for _ in range(n_layers)]
            counts = [0] * n_layers
            depth_sums = [[{k: 0.0 for k in keys} for _ in range(5)] for _ in range(n_layers)]
        bsz = j - i
        for li, d in enumerate(metrics):
            for k in keys:
                if k in d:
                    vals = d[k] if isinstance(d[k], torch.Tensor) else None
                    if vals is not None:
                        sums[li][k] += float(vals.sum().item())
                        for b in range(5):
                            m = db == b
                            if m.any():
                                depth_sums[li][b][k] += float(vals[m].sum().item())
            counts[li] += bsz
        for b in range(5):
            m = db == b
            depth_counts[b] += int(m.sum())
    # Need layer/H info for lambda; we can't get it from sums; re-run one batch? store in aux last? 
    # We'll read lambda from the model externally; here keep only metrics.
    layers = []
    for li in range(len(sums)):
        d = {"layer": li}
        for k in keys:
            if counts[li]:
                d[k] = sums[li][k] / counts[li]
        d["by_depth"] = []
        for b in range(5):
            if depth_counts[b]:
                dd = {}
                for k in keys:
                    dd[k] = depth_sums[li][b][k] / depth_counts[b]
                d["by_depth"].append(dd)
            else:
                d["by_depth"].append(None)
        layers.append(d)
    return {"n_pairs": n_pairs, "examples": total_n, "layers": layers, "bins": bins.tolist(),
            "depth_counts": depth_counts.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--examples", type=int, default=1024)
    ap.add_argument("--ns", default="4,8,16,32,64")
    ap.add_argument("--attention_n", type=int, default=32)
    ap.add_argument("--attention_examples", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--skip_attention", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device)
    model, cfg, ckpt = load_model(args.ckpt, device)
    ns = [int(x) for x in args.ns.split(",")]
    out = {"ckpt": args.ckpt, "config": cfg.to_dict(), "model": cfg.attention}
    out["accuracy"] = eval_accuracy(model, ns, device, args.examples, args.batch_size)
    if not args.skip_attention:
        att = eval_attention(model, args.attention_n, device, args.attention_examples)
        # add learned lambda per layer
        lam = []
        for block in model.blocks:
            a = getattr(block, "attn", None)
            if hasattr(a, "lambda_q1"):
                v = (torch.exp((a.lambda_q1 * a.lambda_k1).sum())
                     - torch.exp((a.lambda_q2 * a.lambda_k2).sum())
                     + a.lambda_init)
                lam.append(float(v))
            else:
                lam.append(None)
        for i, layer in enumerate(att["layers"]):
            layer["lambda"] = lam[i]
        out["attention"] = att
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
