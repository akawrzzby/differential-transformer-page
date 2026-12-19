"""Aggregate experiment outputs into the JSON consumed by the project page."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

RUN_TF = "experiments/lm/lm_tf_s1"
RUN_DIFF = "experiments/lm/lm_diff_s1"
AN_TF = "experiments/analysis/lm_tf_s1.json"
AN_DIFF = "experiments/analysis/lm_diff_s1.json"
ABLATIONS = {
    "transformer": RUN_TF,
    "diff": RUN_DIFF,
    "diff_no_subln": "experiments/lm/abl_diff_nosubln",
    "diff_const08": "experiments/lm/abl_diff_const08",
    "diff_const05": "experiments/lm/abl_diff_const05",
    "transformer_subln": "experiments/lm/abl_tf_subln",
}
ABLATION_STEP = 6000
RET_TRAIN = {"transformer": "ret_v2_tf_s{seed}", "diff": "ret_v2_diff_s{seed}"}
RET_EVAL = {"transformer": "eval_ret_v2_tf_s{seed}.json", "diff": "eval_ret_v2_diff_s{seed}.json"}


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def read_json(path):
    if not os.path.exists(path):
        return None
    return json.loads(Path(path).read_text())


def run_summary(run_dir, ablation_step=ABLATION_STEP):
    evals = read_jsonl(os.path.join(run_dir, "eval.jsonl"))
    logs = read_jsonl(os.path.join(run_dir, "log.jsonl"))
    final = evals[-1] if evals else None
    at_step = None
    for r in evals:
        if r.get("step") == ablation_step:
            at_step = r
            break
    if at_step is None and evals:
        # closest <= ablation_step
        cands = [r for r in evals if r.get("step", 0) <= ablation_step]
        at_step = cands[-1] if cands else evals[0]
    # median throughput after warmup
    tp = [r.get("tokens_per_s") for r in logs if r.get("step", 0) >= 1000 and r.get("tokens_per_s")]
    throughput = float(np.median(tp)) if tp else None
    params = read_json(os.path.join(run_dir, "params.json"))
    return {
        "evals": evals,
        "final": final,
        "at_ablation_step": at_step,
        "throughput": throughput,
        "params": params,
    }


def mean_std(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return mean, std


def aggregate_retrieval(base_dir, seeds):
    out = {"ns": None, "transformer": {"mean": [], "std": []}, "diff": {"mean": [], "std": []},
           "seeds": list(seeds), "by_depth": {}, "attention": {}}
    evals = {}
    for model in ["transformer", "diff"]:
        runs = []
        for seed in seeds:
            p = os.path.join(base_dir, "experiments", "retrieval", RET_EVAL[model].format(seed=seed))
            js = read_json(p)
            if js is not None:
                runs.append(js)
        evals[model] = runs
    if not evals["transformer"] or not evals["diff"]:
        return None
    ns = evals["transformer"][0]["accuracy"]["ns"]
    out["ns"] = ns
    for model in ["transformer", "diff"]:
        for i in range(len(ns)):
            vals = [r["accuracy"]["overall"][i] for r in evals[model]]
            m, s = mean_std(vals)
            out[model]["mean"].append(m)
            out[model]["std"].append(s)
    # by depth: mean over seeds of the per-seed depth accuracy
    out["by_depth"] = {"bins": evals["transformer"][0]["accuracy"]["bins"], "transformer": [], "diff": []}
    for model in ["transformer", "diff"]:
        for i in range(len(ns)):
            per_bin = []
            for b in range(5):
                vals = []
                for r in evals[model]:
                    d = r["accuracy"]["acc_by_depth"][i][b]
                    if d is not None:
                        vals.append(d)
                m, s = mean_std(vals)
                per_bin.append({"mean": m, "std": s})
            out["by_depth"][model].append(per_bin)
    # attention: last layer, mean across seeds
    att = {}
    for model in ["transformer", "diff"]:
        layers = []
        for r in evals[model]:
            if "attention" in r and r["attention"].get("layers"):
                layers.append(r["attention"]["layers"][-1])
        if layers:
            keys = ["answer", "key", "other", "total", "answer_a1", "answer_a2"]
            agg = {}
            for k in keys:
                vals = [l.get(k) for l in layers if l.get(k) is not None]
                if vals:
                    agg[k] = float(np.mean(vals))
            att[model] = agg
    out["attention"]["last_layer"] = att
    out["attention"]["n_pairs"] = evals["transformer"][0]["attention"]["n_pairs"] if "attention" in evals["transformer"][0] else None
    out["attention"]["examples"] = evals["transformer"][0]["attention"]["examples"] if "attention" in evals["transformer"][0] else None
    # also keep the per-layer curves (mean over seeds) for the report
    by_layer = {}
    for model in ["transformer", "diff"]:
        n_layers = None
        for r in evals[model]:
            if "attention" in r and r["attention"].get("layers"):
                n_layers = len(r["attention"]["layers"])
                break
        if not n_layers:
            continue
        layers = []
        for li in range(n_layers):
            d = {"layer": li}
            for k in ["answer", "key", "other", "total", "answer_a1", "answer_a2"]:
                vals = []
                for r in evals[model]:
                    ls = r.get("attention", {}).get("layers", [])
                    if li < len(ls) and ls[li].get(k) is not None:
                        vals.append(ls[li][k])
                if vals:
                    d[k] = float(np.mean(vals))
            layers.append(d)
        by_layer[model] = layers
    out["attention"]["by_layer"] = by_layer
    # accuracy by depth, last N only, for quick table use
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=".")
    ap.add_argument("--out", default="project_page/assets/data/results.json")
    ap.add_argument("--seeds", default="1,2,3")
    args = ap.parse_args()
    base = Path(args.base).resolve()
    os.chdir(base)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    tf_run = run_summary(RUN_TF)
    diff_run = run_summary(RUN_DIFF)
    tf_an = read_json(AN_TF)
    diff_an = read_json(AN_DIFF)

    def model_block(run, an):
        block = {
            "eval": run["evals"],
            "final": run["final"] or {},
            "throughput": run["throughput"],
            "params": (run["params"] or {}).get("total"),
        }
        if an:
            block["analysis"] = {
                "val_loss": an.get("val_loss"),
                "val_ppl": an.get("val_ppl"),
                "position_nll": an.get("position_nll"),
                "attention": an.get("attention"),
                "outliers": an.get("outliers"),
                "lambda": an.get("lambda"),
            }
        if run["final"]:
            block["final"] = dict(block["final"])
            if an:
                block["final"]["val_loss"] = an.get("val_loss", run["final"].get("val_loss"))
                block["final"]["val_ppl"] = an.get("val_ppl", run["final"].get("val_ppl"))
        return block

    lm = {"transformer": model_block(tf_run, tf_an), "diff": model_block(diff_run, diff_an)}
    abl = {}
    for key, run_dir in ABLATIONS.items():
        rs = run_summary(run_dir)
        if not rs["evals"]:
            continue
        last_step = max(r.get("step", 0) for r in rs["evals"])
        if last_step < ABLATION_STEP:
            # run is still in progress; do not export a misleading early checkpoint
            continue
        at = rs["at_ablation_step"]
        if at and at.get("val_loss") is not None:
            abl[key] = {"val_loss": at.get("val_loss"), "step": at.get("step")}
        elif rs["final"]:
            abl[key] = {"val_loss": rs["final"].get("val_loss"), "step": rs["final"].get("step")}
    lm["ablations"] = abl
    lm["ablation_step"] = ABLATION_STEP

    ret = aggregate_retrieval(str(base), seeds)
    params_tf = (tf_run["params"] or {}).get("total")
    params_diff = (diff_run["params"] or {}).get("total")
    final = tf_run["final"] or {}
    meta = {
        "params_transformer": params_tf,
        "params_diff": params_diff,
        "lm_steps": final.get("step"),
        "lm_tokens": final.get("tokens"),
        "lm_context": 512,
        "retrieval_max_n": 64,
        "gpu": "1× L40",
        "ablation_step": ABLATION_STEP,
        "seeds": seeds,
    }
    out = {"meta": meta, "lm": lm, "retrieval": ret or {}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
