"""Train baseline / Diff Transformer on the synthetic key-value retrieval task."""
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
from retrieval import (VOCAB_SIZE, VAL_START, N_VALUES, make_sequences, make_eval_set)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--out_root", default="experiments/retrieval")
    ap.add_argument("--model", choices=["transformer", "diff"], default="transformer")
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--n_embd", type=int, default=256)
    ap.add_argument("--mlp_ratio", type=float, default=8.0 / 3.0)
    ap.add_argument("--block_size", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--max_steps", type=int, default=8000)
    ap.add_argument("--warmup_steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min_lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--eval_interval", type=int, default=1000)
    ap.add_argument("--log_interval", type=int, default=50)
    ap.add_argument("--save_interval", type=int, default=2000)
    ap.add_argument("--eval_examples", type=int, default=512)
    ap.add_argument("--eval_ns", default="8,16,32,64")
    ap.add_argument("--train_ns", default="4,8,12,16,24,32,48,64")
    ap.add_argument("--curriculum", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--lambda_init_mode", default="default")
    ap.add_argument("--lambda_init_const", type=float, default=0.8)
    ap.add_argument("--use_subln", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", type=int, default=0)
    return ap.parse_args()


def get_lr(step, warmup, max_steps, lr, min_lr):
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (lr - min_lr)


@torch.no_grad()
def eval_set(model, data, device, batch_size, name):
    model.eval()
    n = data["seq"].shape[0]
    tot_loss, tot_acc, tot_acc_v, tot = 0.0, 0, 0, 0
    for i in range(0, n, batch_size):
        j = min(i + batch_size, n)
        x = data["seq"][i:j].to(device)
        tgt = data["target"][i:j].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _, _ = model(x)
        last = logits[:, -1, :].float()
        loss = F.cross_entropy(last, tgt, reduction="sum")
        pred = last.argmax(-1)
        pred_v = last[:, VAL_START:VAL_START + N_VALUES].argmax(-1) + VAL_START
        tot_loss += loss.item()
        tot_acc += (pred == tgt).sum().item()
        tot_acc_v += (pred_v == tgt).sum().item()
        tot += x.shape[0]
    model.train()
    return {
        "name": f"n_pairs={name}",
        "examples": tot,
        "loss": tot_loss / tot,
        "acc": tot_acc / tot,
        "acc_value_restricted": tot_acc_v / tot,
    }


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(args.device)
    run_dir = Path(args.out_root) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    cfg = GPTConfig(
        vocab_size=VOCAB_SIZE, block_size=args.block_size, n_layer=args.n_layer,
        n_head=args.n_head, n_embd=args.n_embd, mlp_ratio=args.mlp_ratio,
        dropout=0.0, bias=False, attention=args.model,
        lambda_init_mode=args.lambda_init_mode, lambda_init_const=args.lambda_init_const,
        use_subln=bool(args.use_subln), tie_embeddings=True,
    )
    model = GPT(cfg).to(device)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    n_params = model.num_params()
    print(f"model={args.model} params={n_params:,}", flush=True)
    (run_dir / "params.json").write_text(json.dumps({"total": n_params}, indent=2))

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
    )

    start_step = 0
    ckpt_path = run_dir / "latest.pt"
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        print(f"resumed at step {start_step}", flush=True)

    train_ns = [int(x) for x in args.train_ns.split(",") if x.strip()]
    eval_ns = [int(x) for x in args.eval_ns.split(",") if x.strip()]
    eval_sets = {n: make_eval_set(n, args.eval_examples, seed=12345) for n in eval_ns}
    rng = np.random.default_rng(args.seed)

    log_path = run_dir / "log.jsonl"
    eval_path = run_dir / "eval.jsonl"
    if start_step == 0:
        log_path.write_text("")
        eval_path.write_text("")
    t0 = time.time()
    tokens_seen = start_step * args.batch_size * 80  # rough; logged tokens are counted below
    tokens_seen = 0
    running = {"loss": 0.0, "acc": 0.0, "n": 0}
    model.train()

    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr
        if args.curriculum:
            frac = step / max(1, args.max_steps)
            if frac < 0.25:
                choices = [2, 4, 8]
            elif frac < 0.5:
                choices = [2, 4, 8, 16]
            elif frac < 0.75:
                choices = [4, 8, 16, 32]
            else:
                choices = [4, 8, 16, 32, 64]
        else:
            choices = train_ns
        n_pairs = int(choices[int(rng.integers(0, len(choices)))])
        seq, target, _, _ = make_sequences(n_pairs, args.batch_size, rng)
        x = torch.from_numpy(seq).to(device)
        tgt = torch.from_numpy(target).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _, _ = model(x)
            last = logits[:, -1, :]
            loss = F.cross_entropy(last, tgt)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        acc = (last.argmax(-1) == tgt).float().mean().item()
        running["loss"] += loss.item()
        running["acc"] += acc
        running["n"] += 1
        tokens_seen += x.numel()

        if (step + 1) % args.log_interval == 0:
            rec = {
                "step": step + 1, "tokens": tokens_seen, "train_loss": running["loss"] / running["n"],
                "train_acc": running["acc"] / running["n"], "lr": lr,
                "elapsed": time.time() - t0,
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[train] step {step+1} loss {rec['train_loss']:.4f} acc {rec['train_acc']:.3f} "
                  f"lr {lr:.2e} tok {tokens_seen:,}", flush=True)
            running = {"loss": 0.0, "acc": 0.0, "n": 0}

        if (step + 1) % args.eval_interval == 0 or step + 1 == args.max_steps:
            recs = []
            for n in eval_ns:
                r = eval_set(model, eval_sets[n], device, 128, n)
                r["step"] = step + 1
                r["elapsed"] = time.time() - t0
                recs.append(r)
                print(f"[eval] step {step+1} {r['name']} acc {r['acc']:.3f} "
                      f"acc_value {r['acc_value_restricted']:.3f} loss {r['loss']:.3f}", flush=True)
            with open(eval_path, "a") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")

        if (step + 1) % args.save_interval == 0 or step + 1 == args.max_steps:
            ckpt = {
                "config": cfg.to_dict(), "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "step": step + 1,
                "args": vars(args), "params": {"total": n_params},
            }
            tmp = run_dir / "latest.pt.tmp"
            torch.save(ckpt, tmp)
            os.replace(tmp, run_dir / "latest.pt")
            if step + 1 == args.max_steps:
                torch.save(ckpt, run_dir / "final.pt")
            print(f"[save] step {step+1}", flush=True)

    print("training done", flush=True)


if __name__ == "__main__":
    main()
