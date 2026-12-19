"""Create a short MP4 from real exported attention maps (attention_demo.json)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import imageio.v2 as imageio

BG = "#07101f"
AX = "#0b1220"
FG = "#e6edf7"
MUTED = "#94a3b8"
BLUE = "#60a5fa"
ORANGE = "#fdba74"
GREEN = "#34d399"
RED = "#fb7185"


def tok_label(tok):
    return tok.get("t", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="project_page/assets/data/attention_demo.json")
    ap.add_argument("--example", default="n8_q4")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--head", type=int, default=1)
    ap.add_argument("--out", default="project_page/assets/video/attention-demo.mp4")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()
    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    ex = next(e for e in data["examples"] if e["id"] == args.example)
    layers = ex["diff"]["layers"]
    layer = layers[args.layer]
    head = layer["heads"][args.head]
    lam_learned = ex["diff"]["lambda"][args.layer]
    a1 = np.asarray(head["a1"], dtype=float)
    a2 = np.asarray(head["a2"], dtype=float)
    labels = [tok_label(t) for t in ex["tokens"]]
    T = len(labels)
    x = np.arange(T)
    ans = ex["answer_index"]
    key = ex["key_index"]
    vmax = max(np.max(a1), np.max(a2), np.max(np.abs(a1 - a2)), 0.01) * 1.08
    eff_vmax = max(np.max(np.abs(a1 - a2)), 0.01) * 1.25

    frames = int(args.seconds * args.fps)
    hold = int(frames * 0.18)
    sweep = frames - hold

    def draw_frame(lam):
        fig = plt.figure(figsize=(12.8, 7.2), facecolor=BG)
        gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.15], hspace=0.18,
                              left=0.075, right=0.975, top=0.80, bottom=0.12)
        axes = [fig.add_subplot(gs[i]) for i in range(3)]
        fig.text(0.075, 0.92, "Differential attention cancels common-mode noise",
                 color=FG, fontsize=21, fontweight="bold")
        fig.text(0.075, 0.875,
                 f"Real attention · {ex['n_pairs']} key–value pairs · layer {args.layer + 1}, head {args.head + 1} · query depth {ex['depth'] * 100:.0f}%",
                 color=MUTED, fontsize=11)
        # learned lambda marker / progress bar
        fig.text(0.075, 0.835, f"λ = {lam:.3f}", color=GREEN, fontsize=14,
                 fontweight="bold", family="monospace")
        fig.text(0.22, 0.835, f"learned λ = {lam_learned:.3f}", color=MUTED, fontsize=10)
        prog = fig.add_axes([0.45, 0.838, 0.50, 0.012])
        prog.set_xlim(0, 1.15)
        prog.barh([0], [1.15], color="#1e293b", height=0.8)
        prog.barh([0], [lam], color=GREEN, height=0.8)
        prog.axvline(lam_learned, color=ORANGE, lw=1.2)
        prog.axis("off")

        rows = [
            (a1, "A₁  (softmax map 1)", BLUE),
            (a2, "A₂  (softmax map 2)", ORANGE),
            (a1 - lam * a2, "A₁ − λA₂", GREEN),
        ]
        for i, (vals, title, color) in enumerate(rows):
            ax = axes[i]
            ax.set_facecolor(AX)
            ax.axvspan(key - 0.5, key + 0.5, color=BLUE, alpha=0.10, lw=0)
            ax.axvspan(ans - 0.5, ans + 0.5, color=ORANGE, alpha=0.18, lw=0)
            if i < 2:
                ax.bar(x, vals, color=color, width=0.68)
                ax.set_ylim(0, vmax * 1.1)
            else:
                cols = [GREEN if v >= 0 else RED for v in vals]
                ax.bar(x, vals, color=cols, width=0.68)
                ax.axhline(0, color="#475569", lw=0.7)
                ax.set_ylim(-eff_vmax, eff_vmax)
            ax.set_xlim(-0.6, T - 0.4)
            ax.text(0.004, 0.93, title, transform=ax.transAxes, color=FG,
                    fontsize=10.5, va="top", ha="left")
            ax.tick_params(axis="y", colors=MUTED, labelsize=8)
            ax.tick_params(axis="x", colors=MUTED, labelsize=0)
            ax.grid(axis="y", color="#1e293b", lw=0.6, alpha=0.8)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(labels, rotation=55, ha="right", color="#cbd5e1", fontsize=7.2)
        # annotations
        fig.text(0.075, 0.045,
                 f"answer = {labels[ans]}    matched key = {labels[key]}    "
                 f"answer mass (this head, current λ) = {a1[ans] - lam * a2[ans]:.3f}",
                 color="#cbd5e1", fontsize=9)
        fig.text(0.975, 0.045, "attention from the final query position", color=MUTED,
                 fontsize=9, ha="right")
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        arr = buf[..., :3].copy()
        plt.close(fig)
        return arr

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out), fps=args.fps, codec="libx264", quality=8,
                                macro_block_size=1)
    for i in range(frames):
        if i < sweep:
            # ease-in-out from 0 to 1.0
            t = i / max(1, sweep - 1)
            lam = t * t * (3 - 2 * t)
        else:
            lam = 1.0
        frame = draw_frame(lam)
        writer.append_data(frame)
        if i % 30 == 0:
            print(f"frame {i}/{frames} λ={lam:.2f}", flush=True)
    writer.close()
    print("wrote", out, out.stat().st_size)


if __name__ == "__main__":
    main()
