"""Analyze a trained language model: validation loss, position-wise NLL,
attention entropy/sparsity, activation outliers, and learned lambda values."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import GPT, GPTConfig


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--outlier_batches", type=int, default=64)
    ap.add_argument("--position_windows", type=int, default=32)
    ap.add_argument("--entropy_windows", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--topk", type=int, default=100)
    return ap.parse_args()


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt["config"]
    fields = GPTConfig.__dataclass_fields__
    cfg = GPTConfig(**{k: v for k, v in cfg_dict.items() if k in fields})
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, ckpt


def windows(data, T, n_windows, start=0):
    out = []
    for i in range(n_windows):
        s = start + i * T
        if s + T >= len(data):
            break
        out.append(np.asarray(data[s:s + T], dtype=np.int64))
    return np.stack(out)


@torch.no_grad()
def full_val_loss(model, data, T, B, device):
    starts = list(range(0, len(data) - T - 1, T))
    tot_loss, tot = 0.0, 0
    for i in range(0, len(starts), B):
        chunk = starts[i:i + B]
        x = np.stack([data[s:s + T] for s in chunk]).astype(np.int64)
        y = np.stack([data[s + 1:s + 1 + T] for s in chunk]).astype(np.int64)
        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y)
        tot_loss += loss.float().item() * x.numel()
        tot += x.numel()
    return tot_loss / max(1, tot)


@torch.no_grad()
def position_nll_v2(model, data, T, B, device, n_windows):
    starts = [i * T for i in range(n_windows)]
    nll_sum = np.zeros(T, dtype=np.float64)
    n = 0
    for i in range(0, len(starts), B):
        chunk = starts[i:i + B]
        x = np.stack([data[s:s + T] for s in chunk]).astype(np.int64)
        y = np.stack([data[s + 1:s + 1 + T] for s in chunk]).astype(np.int64)
        if x.shape[0] < B:
            # still fine
            pass
        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _, _ = model(x)
        logits = logits.float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
        loss = loss.reshape(x.shape[0], T).mean(0).cpu().numpy()
        nll_sum += loss * x.shape[0]
        n += x.shape[0]
    nll = nll_sum / max(1, n)
    return nll.tolist()


@torch.no_grad()
def attention_stats(model, cfg, data, T, B, device, n_windows):
    starts = [i * T for i in range(n_windows)]
    stats = []
    for i in range(0, len(starts), B):
        chunk = starts[i:i + B]
        x = np.stack([data[s:s + T] for s in chunk]).astype(np.int64)
        x = torch.from_numpy(x).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, _, aux = model(x, need_weights=True, return_logits=False)
        for li, layer in enumerate(aux["layers"]):
            attn = layer["attn"].float()  # B,H,T,T
            p = attn.clamp(min=1e-12)
            ent_raw = (-(p * p.log()).sum(-1)).mean().item()
            top1_raw = attn.max(-1).values.mean().item()
            d = {"layer": li, "entropy": ent_raw, "top1": top1_raw}
            if "attn1" in layer and layer["attn1"] is not None:
                a1 = layer["attn1"].float()
                a2 = layer["attn2"].float()
                p1 = a1.clamp(min=1e-12)
                p2 = a2.clamp(min=1e-12)
                d["entropy_a1"] = (-(p1 * p1.log()).sum(-1)).mean().item()
                d["entropy_a2"] = (-(p2 * p2.log()).sum(-1)).mean().item()
                pos = attn.clamp(min=0)
                ps = pos.sum(-1, keepdim=True) + 1e-12
                pe = pos / ps
                d["entropy_eff"] = (-(pe.clamp(min=1e-12) * pe.clamp(min=1e-12).log()).sum(-1)).mean().item()
                d["top1_eff"] = pe.max(-1).values.mean().item()
                d["positive_mass"] = pos.sum(-1).mean().item()
                d["total_mass"] = attn.sum(-1).mean().item()
                d["negative_mass"] = attn.clamp(max=0).sum(-1).mean().item()
            else:
                # for baseline the effective map is just the softmax map
                d["entropy_eff"] = ent_raw
                d["top1_eff"] = top1_raw
                d["positive_mass"] = attn.sum(-1).mean().item()
                d["total_mass"] = attn.sum(-1).mean().item()
                d["negative_mass"] = 0.0
            stats.append(d)
    # average over batches per layer
    out = []
    for li in range(cfg.n_layer):
        parts = [s for s in stats if s["layer"] == li]
        keys = set().union(*[p.keys() for p in parts]) - {"layer"}
        d = {"layer": li}
        for k in keys:
            vals = [p[k] for p in parts if k in p]
            d[k] = float(np.mean(vals)) if vals else None
        out.append(d)
    return out


@torch.no_grad()
def outlier_stats(model, cfg, data, T, B, device, n_batches, K=100):
    d = max(1, len(data) - T - 1)
    n_batches = min(n_batches, d // (B * T))
    per_layer = []
    # accumulate top-K abs values and median across batches
    top_att = {i: None for i in range(cfg.n_layer)}
    top_hid = {i: None for i in range(cfg.n_layer)}
    med_att = {i: 0.0 for i in range(cfg.n_layer)}
    med_hid = {i: 0.0 for i in range(cfg.n_layer)}
    cnt = 0
    for bi in range(n_batches):
        base = bi * B * T
        x = np.stack([data[base + j * T: base + (j + 1) * T] for j in range(B)]).astype(np.int64)
        x = torch.from_numpy(x).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, _, aux = model(x, need_weights=True, collect_hidden=True, return_logits=False)
        for li, layer in enumerate(aux["layers"]):
            sc = layer["logits"].float()
            sc = sc[torch.isfinite(sc)]
            if sc.numel() > 0:
                k = min(K, sc.numel())
                vals = torch.topk(sc.abs(), k).values.cpu()
                top_att[li] = vals if top_att[li] is None else torch.topk(torch.cat([top_att[li], vals]), K).values
                med_att[li] += float(sc.abs().median().item())
            h = aux["hidden"][li].float().reshape(-1)
            vals = torch.topk(h.abs(), K).values.cpu()
            top_hid[li] = vals if top_hid[li] is None else torch.topk(torch.cat([top_hid[li], vals]), K).values
            med_hid[li] += float(h.abs().median().item())
        cnt += 1
    for li in range(cfg.n_layer):
        per_layer.append({
            "layer": li,
            "attn_top": [float(v) for v in top_att[li].tolist()],
            "attn_median": med_att[li] / max(1, cnt),
            "hidden_top": [float(v) for v in top_hid[li].tolist()],
            "hidden_median": med_hid[li] / max(1, cnt),
        })
    # aggregate across layers
    agg_att = torch.cat([torch.tensor(p["attn_top"]) for p in per_layer])
    agg_att = torch.topk(agg_att, K).values.tolist()
    agg_hid = torch.cat([torch.tensor(p["hidden_top"]) for p in per_layer])
    agg_hid = torch.topk(agg_hid, K).values.tolist()
    return {
        "num_batches": cnt,
        "tokens": cnt * B * T,
        "per_layer": per_layer,
        "agg_attention_top": [float(v) for v in agg_att],
        "agg_hidden_top": [float(v) for v in agg_hid],
        "agg_attention_median": float(np.mean([p["attn_median"] for p in per_layer])),
        "agg_hidden_median": float(np.mean([p["hidden_median"] for p in per_layer])),
    }


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model, cfg, ckpt = load_model(args.ckpt, device)
    T = cfg.block_size
    data = np.memmap(os.path.join(args.data_dir, "valid.bin"), dtype=np.uint16, mode="r")
    out = {"ckpt": args.ckpt, "config": cfg.to_dict(), "params": model.num_params()}
    t0 = time.time()
    out["val_loss"] = full_val_loss(model, data, T, 16, device)
    out["val_ppl"] = math.exp(min(out["val_loss"], 20.0))
    print("val", out["val_loss"], out["val_ppl"], flush=True)
    out["position_nll"] = position_nll_v2(model, data, T, 4, device, args.position_windows)
    print("position nll done", time.time() - t0, flush=True)
    out["attention"] = attention_stats(model, cfg, data, T, 2, device, args.entropy_windows)
    print("attention stats done", time.time() - t0, flush=True)
    out["outliers"] = outlier_stats(model, cfg, data, T, args.batch_size, device, args.outlier_batches, args.topk)
    print("outliers done", time.time() - t0, flush=True)
    # learned lambdas
    lams = []
    for block in model.blocks:
        attn = getattr(block, "attn", None)
        if hasattr(attn, "lambda_q1"):
            lam = (torch.exp((attn.lambda_q1 * attn.lambda_k1).sum())
                   - torch.exp((attn.lambda_q2 * attn.lambda_k2).sum())
                   + attn.lambda_init)
            lams.append({"lambda_init": float(attn.lambda_init), "lambda": float(lam)})
    out["lambda"] = lams
    out["elapsed"] = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("wrote", args.out, "elapsed", out["elapsed"], flush=True)


if __name__ == "__main__":
    main()
