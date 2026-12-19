# Differential Transformer — Project Page

An independent, interactive course-project page for the ICLR 2025 Oral paper
**Differential Transformer** (Ye et al., arXiv:2410.05258).

- Project page: <https://akawrzzby.github.io/differential-transformer-page/>
- Paper: <https://arxiv.org/abs/2410.05258>
- Official code: <https://github.com/microsoft/unilm/tree/master/Diff-Transformer>
- ICLR 2025 OpenReview: <https://openreview.net/forum?id=OvoCm1gGhN>

This is **not** an official project page. The paper has no official standalone
Project Page; the page was built by the project team as a supplementary
explanation and small-scale reproduction.

## Team

Group 54, Deep Learning course, Xi'an Jiaotong University (2026)

- Wei Renze (组长)
- Chen Yuquan

## What is on this page

- an original architecture diagram and a derivation of differential attention;
- a synthetic key–value retrieval study (3 seeds) exposing the difference between
  standard softmax attention and the differential map;
- small-scale language-model results on WikiText-103 (29.9M parameters);
- diagnostics of attention entropy, activation outliers, learned λ and ablations;
- real attention maps exported from the trained retrieval models, with a
  browser-side playground where λ can be changed;
- a 10-second attention animation generated from real exported attention data.

## Repository layout

- `index.html` and `assets/` — the static Project Page served by GitHub Pages;
- `code/` — model, training, retrieval, evaluation, analysis and export scripts;
- `assets/data/results.json` — aggregated numbers used by the page;
- `assets/data/attention_demo.json` — real attention maps for the playground.

The WikiText-103 tokenized files and model checkpoints are not committed
because they are large; the page's data files and all scripts are committed.
The `code/` scripts accept explicit `--data_dir` / checkpoint arguments for
regenerating the experiments.

## Reproducing the page data (high level)

```bash
# language-modelling pair (29.9M parameters)
python code/train_lm.py --run_name lm_tf_s1 --model transformer --use_subln 0
python code/train_lm.py --run_name lm_diff_s1 --model diff --use_subln 1

# synthetic retrieval (3.25M parameters, seeds 1,2,3)
python code/train_retrieval.py --run_name ret_v2_tf_s1 --model transformer --seed 1
python code/train_retrieval.py --run_name ret_v2_diff_s1 --model diff --seed 1

# analysis and page data
python code/analyze_lm.py --ckpt experiments/lm/lm_tf_s1/final.pt
python code/export_attention_demo.py --tf_ckpt ... --diff_ckpt ...
python code/export_results.py --seeds 1,2,3
```

See `code/` and the project report for the exact hyperparameters and commands.

## Notes

- The paper's headline results are at 3B parameters and up to 1T tokens; our
  reproduction is deliberately small (29.9M / 3.25M) and reports its limits.
- The original project page / repository links above are the official paper and
  code. Group 54's work is the additional page, diagnostics and reproduction.
