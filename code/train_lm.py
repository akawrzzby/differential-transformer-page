"""Train a small GPT baseline or Diff Transformer on a tokenized Wikitext corpus."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--out_root", default="experiments/lm")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--model", choices=["transformer", "diff"], default="transformer")
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=12)  # baseline head count
    ap.add_argument("--n_embd", type=int, default=384)
    ap.add_argument("--mlp_ratio", type=float, default=8.0 / 3.0)
    ap.add_argument("--block_size", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_steps", type=int, default=6000)
    ap.add_argument("--warmup_steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min_lr", type=float, default=6e-5)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--eval_interval", type=int, default=500)
    ap.add_argument("--log_interval", type=int, default=20)
    ap.add_argument("--save_interval", type=int, default=1000)
    ap.add_argument("--eval_tokens", type=int, default=0, help="0 = use all non-overlapping val windows")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--lambda_init_mode", default="default")
    ap.add_argument("--lambda_init_const", type=float, default=0.8)
    ap.add_argument("--use_subln", type=int, default=1)
    ap.add_argument("--resume", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_tie_embeddings", action="store_true")
    return ap.parse_args()


def get_lr(step: int, warmup: int, max_steps: int, lr: float, min_lr: float) -> float:
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (lr - min_lr)


def make_batches(data, block_size, batch_size, rng=None, deterministic=False):
    """Yield (x, y) long tensors."""
    n = len(data)
    if deterministic:
        # non-overlapping windows covering the validation set
        starts = list(range(0, n - block_size - 1, block_size))
    else:
        starts = rng.integers(0, n - block_size - 1, size=batch_size).tolist()
    for i in range(0, len(starts), batch_size):
        chunk = starts[i:i + batch_size]
        if len(chunk) != batch_size and deterministic:
            # last partial batch is fine; evaluate with its actual size
            pass
        xs = np.stack([data[j:j + block_size] for j in chunk]).astype(np.int64)
        ys = np.stack([data[j + 1:j + 1 + block_size] for j in chunk]).astype(np.int64)
        yield torch.from_numpy(xs), torch.from_numpy(ys)


@torch.no_grad()
def evaluate(model, val_data, block_size, batch_size, device, max_tokens=0, max_batches=0):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for b, (x, y) in enumerate(make_batches(val_data, block_size, batch_size, deterministic=True)):
        if max_batches and b >= max_batches:
            break
        if max_tokens and total_tokens >= max_tokens:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        # skip windows that would exceed max_tokens (approximate, unused by default)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y)
        total_loss += loss.float().item() * x.numel()
        total_tokens += x.numel()
    model.train()
    if total_tokens == 0:
        return float("nan")
    return total_loss / total_tokens


def lambda_values(model):
    vals = []
    for block in model.blocks:
        attn = getattr(block, "attn", None)
        if hasattr(attn, "lambda_q1"):
            with torch.no_grad():
                lam = (
                    torch.exp((attn.lambda_q1 * attn.lambda_k1).sum())
                    - torch.exp((attn.lambda_q2 * attn.lambda_k2).sum())
                    + attn.lambda_init
                ).item()
            vals.append(float(lam))
    return vals


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)

    run_dir = Path(args.out_root) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    # data
    train_data = np.memmap(os.path.join(args.data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(args.data_dir, "valid.bin"), dtype=np.uint16, mode="r")
    print(f"train tokens {len(train_data):,}  val tokens {len(val_data):,}", flush=True)

    cfg = GPTConfig(
        vocab_size=50257,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        mlp_ratio=args.mlp_ratio,
        dropout=0.0,
        bias=False,
        attention=args.model,
        lambda_init_mode=args.lambda_init_mode,
        lambda_init_const=args.lambda_init_const,
        use_subln=bool(args.use_subln),
        tie_embeddings=not args.no_tie_embeddings,
    )
    model = GPT(cfg).to(device)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    n_params = model.num_params()
    n_params_ne = model.num_params(non_embedding=True)
    print(f"model={args.model} params={n_params:,} (non-embedding {n_params_ne:,})", flush=True)
    (run_dir / "params.json").write_text(json.dumps({"total": n_params, "non_embedding": n_params_ne}, indent=2))

    # optimizer with no weight decay on 1-D parameters (norms, biases, lambdas)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    param_groups = [
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    start_step = 0
    ckpt_path = run_dir / "latest.pt"
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        print(f"resumed from {ckpt_path} at step {start_step}", flush=True)

    log_path = run_dir / "log.jsonl"
    eval_path = run_dir / "eval.jsonl"
    if start_step == 0:
        # fresh logs
        log_path.write_text("")
        eval_path.write_text("")

    rng = np.random.default_rng(args.seed)

    def log_eval(step, val_loss):
        rec = {
            "step": step,
            "tokens": step * args.batch_size * args.block_size,
            "val_loss": val_loss,
            "val_ppl": math.exp(min(val_loss, 20.0)),
            "elapsed": time.time() - t_start,
        }
        with open(eval_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[eval] step {step} val_loss {val_loss:.4f} ppl {rec['val_ppl']:.1f}", flush=True)

    t_start = time.time()
    if start_step == 0:
        log_eval(0, evaluate(model, val_data, args.block_size, args.batch_size, device,
                             max_tokens=args.eval_tokens))

    model.train()
    running_loss = 0.0
    running_n = 0
    last_log_time = time.time()
    grad_norm = 0.0
    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr
        x, y = next(make_batches(train_data, args.block_size, args.batch_size, rng=rng))
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
        optimizer.step()
        running_loss += loss.float().item()
        running_n += 1

        if (step + 1) % args.log_interval == 0:
            now = time.time()
            rec = {
                "step": step + 1,
                "tokens": (step + 1) * args.batch_size * args.block_size,
                "train_loss": running_loss / max(1, running_n),
                "lr": lr,
                "grad_norm": grad_norm,
                "elapsed": now - t_start,
                "tokens_per_s": (step + 1 - (start_step if start_step else 0)) * args.batch_size * args.block_size / max(1e-9, now - t_start),
            }
            if args.model == "diff":
                rec["lambda"] = lambda_values(model)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[train] step {step + 1} loss {rec['train_loss']:.4f} lr {lr:.2e} "
                  f"tok/s {rec['tokens_per_s']:.0f}", flush=True)
            running_loss = 0.0
            running_n = 0
            last_log_time = now

        if (step + 1) % args.eval_interval == 0 or step + 1 == args.max_steps:
            log_eval(step + 1, evaluate(model, val_data, args.block_size, args.batch_size, device,
                                         max_tokens=args.eval_tokens))
            last_log_time = time.time()

        if (step + 1) % args.save_interval == 0 or step + 1 == args.max_steps:
            ckpt = {
                "config": cfg.to_dict(),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step + 1,
                "args": vars(args),
                "params": {"total": n_params, "non_embedding": n_params_ne},
            }
            tmp = run_dir / "latest.pt.tmp"
            torch.save(ckpt, tmp)
            os.replace(tmp, run_dir / "latest.pt")
            if step + 1 == args.max_steps:
                torch.save(ckpt, run_dir / "final.pt")
            print(f"[save] step {step + 1} -> {run_dir / 'latest.pt'}", flush=True)

    print("training done", flush=True)


if __name__ == "__main__":
    main()
