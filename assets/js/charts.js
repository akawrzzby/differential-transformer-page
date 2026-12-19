/* Chart rendering for the reproduction section.
 * Data contract: assets/data/results.json (see code/export_results.py).
 */
(function () {
  "use strict";

  const C = {
    ink: "#0b1220",
    muted: "#5a6478",
    grid: "rgba(15,23,42,0.08)",
    tf: "#94a3b8",
    tfStrong: "#64748b",
    diff: "#2563eb",
    orange: "#f97316",
    green: "#10b981",
    purple: "#7c3aed"
  };
  const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------- error bars plugin ----------
  const errorBars = {
    id: "errorBars",
    afterDatasetsDraw(chart) {
      const { ctx, data, chartArea } = chart;
      const xScale = chart.scales.x;
      const yScale = chart.scales.y;
      if (!xScale || !yScale) return;
      ctx.save();
      data.datasets.forEach((ds, di) => {
        if (!ds.errorBars) return;
        const meta = chart.getDatasetMeta(di);
        const color = ds.borderColor || C.diff;
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 1.4;
        ds.errorBars.forEach((err, j) => {
          if (err == null || !meta.data[j]) return;
          const val = typeof ds.data[j] === "object" && ds.data[j] !== null ? ds.data[j].y : ds.data[j];
          const px = meta.data[j].x;
          const yTop = yScale.getPixelForValue(Math.min(1, val + err));
          const yBot = yScale.getPixelForValue(Math.max(0, val - err));
          if (!isFinite(yTop) || !isFinite(yBot)) return;
          ctx.beginPath();
          ctx.moveTo(px, yTop);
          ctx.lineTo(px, yBot);
          ctx.stroke();
          const cap = 4;
          ctx.beginPath();
          ctx.moveTo(px - cap, yTop); ctx.lineTo(px + cap, yTop);
          ctx.moveTo(px - cap, yBot); ctx.lineTo(px + cap, yBot);
          ctx.stroke();
        });
      });
      ctx.restore();
    }
  };
  if (window.Chart) Chart.register(errorBars);

  const loaded = [];
  function mk(id, config) {
    const el = document.getElementById(id);
    if (!el || !window.Chart) return null;
    const chart = new Chart(el, config);
    loaded.push(chart);
    return chart;
  }
  function placeholder(id, text) {
    const el = document.getElementById(id);
    if (!el) return;
    const parent = el.parentElement;
    if (!parent) return;
    el.style.display = "none";
    const msg = document.createElement("div");
    msg.className = "pg-empty";
    msg.textContent = text;
    parent.appendChild(msg);
  }
  function baseOptions(extra) {
    return Object.assign({
      responsive: true,
      maintainAspectRatio: false,
      animation: reduceMotion ? false : { duration: 650 },
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "rgba(11,18,32,.92)",
          padding: 10,
          cornerRadius: 10,
          titleFont: { weight: "700" },
          bodyFont: { size: 12 }
        }
      },
      scales: {
        x: {
          grid: { display: false },
          border: { display: false },
          ticks: { color: C.muted, font: { size: 11 } },
          title: { color: C.muted, font: { size: 11 } }
        },
        y: {
          grid: { color: C.grid, drawBorder: false },
          border: { display: false },
          ticks: { color: C.muted, font: { size: 11 }, maxTicksLimit: 6 },
          title: { color: C.muted, font: { size: 11 } }
        }
      }
    }, extra || {});
  }
  function lineDataset(label, data, color, opts) {
    return Object.assign({
      label, data, borderColor: color, backgroundColor: color,
      borderWidth: 2.2, pointRadius: 0, pointHoverRadius: 4,
      tension: 0.32, fill: false, spanGaps: true
    }, opts || {});
  }

  function renderLambdaInit() {
    const layers = [1, 2, 3, 4, 5, 6];
    const vals = layers.map((l) => 0.8 - 0.6 * Math.exp(-0.3 * (l - 1)));
    mk("chart-lambda-init", {
      type: "line",
      data: {
        labels: layers.map((l) => String(l)),
        datasets: [
          lineDataset("λinit", vals, C.diff, { pointRadius: 3, pointBackgroundColor: C.diff, borderWidth: 2.4 })
        ]
      },
      options: baseOptions({
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } }, title: { display: true, text: "layer", color: C.muted, font: { size: 11 } } },
          y: { grid: { color: C.grid }, border: { display: false }, min: 0, max: 0.85, ticks: { color: C.muted, font: { size: 11 } }, title: { display: true, text: "λ", color: C.muted, font: { size: 11 } } }
        }
      })
    });
  }

  function renderLambdaLearned(diffAnalysis) {
    // init schedule (always draw) + learned values if present
    const lam = diffAnalysis && diffAnalysis.lambda ? diffAnalysis.lambda : [];
    const layers = lam.length ? lam.map((_, i) => i + 1) : [1, 2, 3, 4, 5, 6];
    const init = layers.map((l) => 0.8 - 0.6 * Math.exp(-0.3 * (l - 1)));
    const learned = lam.length ? lam.map((d) => typeof d === "object" ? d.lambda : d) : [];
    const note = document.getElementById("lambda-learned-note");
    if (!learned.length) {
      placeholder("chart-lambda-learned", "Learned λ values will appear after the analysis run.");
      if (note) note.textContent = "Learned λ values are exported from the Diff Transformer checkpoint.";
      return;
    }
    if (note) {
      const first = learned[0], last = learned[learned.length - 1];
      note.textContent =
        `Learned λ moved from ${first.toFixed(2)} at layer 1 to ${last.toFixed(2)} at layer ${learned.length}, ` +
        `compared with an initialisation of ${init[0].toFixed(2)} → ${init[init.length - 1].toFixed(2)}.`;
    }
    const config = {
      type: "line",
      data: {
        labels: layers.map(String),
        datasets: [
          lineDataset("initialisation", init, C.orange, { borderDash: [5, 5], borderWidth: 1.5, pointRadius: 0 }),
          Object.assign(lineDataset("learned", learned, C.diff, { pointRadius: 3, pointBackgroundColor: C.diff, borderWidth: 2.4 }), { spanGaps: true })
        ]
      },
      options: baseOptions({
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } }, title: { display: true, text: "layer", color: C.muted, font: { size: 11 } } },
          y: { grid: { color: C.grid }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } }, title: { display: true, text: "λ", color: C.muted, font: { size: 11 } } }
        }
      })
    };
    mk("chart-lambda-learned", config);
  }

  function renderLM(lm) {
    const tf = lm.transformer, diff = lm.diff;
    if (!tf || !diff) { placeholder("chart-lm-loss", "LM curves will appear after training."); return; }
    const toPoints = (evalRows) => (evalRows || []).map((r) => ({ x: r.tokens / 1e6, y: r.val_loss }));
    const tfPts = toPoints(tf.eval), diffPts = toPoints(diff.eval);
    mk("chart-lm-loss", {
      type: "line",
      data: {
        datasets: [
          lineDataset("Transformer", tfPts, C.tf, { borderWidth: 2.2 }),
          lineDataset("Diff Transformer", diffPts, C.diff, { borderWidth: 2.6 })
        ]
      },
      options: baseOptions({
        parsing: false,
        scales: {
          x: { type: "linear", grid: { display: false }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } }, title: { display: true, text: "training tokens (millions)", color: C.muted, font: { size: 11 } } },
          y: { grid: { color: C.grid }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } }, title: { display: true, text: "validation loss", color: C.muted, font: { size: 11 } } }
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "rgba(11,18,32,.92)", padding: 10, cornerRadius: 10,
            callbacks: {
              label: (ctx) => ` ${ctx.dataset.label}: ${ctx.parsed.y.toFixed(3)} (at ${ctx.parsed.x.toFixed(1)}M tokens)`
            }
          }
        }
      })
    });
  }

  function renderRetrieval(ret) {
    const acc = ret && (ret.accuracy || ret);
    if (!acc || !acc.ns) { placeholder("chart-retrieval-acc", "Retrieval accuracy will appear after the runs."); return; }
    const ns = acc.ns;
    const mkErr = (sets) => (sets && sets.std) || ns.map(() => 0);
    const config = {
      type: "line",
      data: {
        labels: ns.map(String),
        datasets: [
          Object.assign(lineDataset("Transformer", acc.transformer.mean, C.tf, { pointRadius: 3, pointBackgroundColor: C.tf }), { errorBars: mkErr(acc.transformer) }),
          Object.assign(lineDataset("Diff Transformer", acc.diff.mean, C.diff, { pointRadius: 3, pointBackgroundColor: C.diff }), { errorBars: mkErr(acc.diff) })
        ]
      },
      options: baseOptions({
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } }, title: { display: true, text: "number of key–value pairs", color: C.muted, font: { size: 11 } } },
          y: { min: 0, max: 1, grid: { color: C.grid }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 }, callback: (v) => `${Math.round(v * 100)}%` }, title: { display: true, text: "accuracy", color: C.muted, font: { size: 11 } } }
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "rgba(11,18,32,.92)", padding: 10, cornerRadius: 10,
            callbacks: { label: (ctx) => ` ${ctx.dataset.label}: ${(ctx.parsed.y * 100).toFixed(1)}%` }
          }
        }
      })
    };
    mk("chart-retrieval-acc", config);
  }

  function renderAttention(ret) {
    const att = ret && ret.attention;
    if (!att || !att.last_layer) { placeholder("chart-attention-mass", "Attention mass will appear after evaluation."); return; }
    const a = att.last_layer;
    const norm = (d) => {
      if (!d) return [0, 0, 0];
      const total = (d.answer + d.key + d.other) || 1;
      return [d.answer / total, d.key / total, d.other / total];
    };
    const t = norm(a.transformer), d = norm(a.diff);
    mk("chart-attention-mass", {
      type: "bar",
      data: {
        labels: ["answer value", "query key", "other tokens"],
        datasets: [
          { label: "Transformer", data: t, backgroundColor: "rgba(148,163,184,.75)", borderRadius: 7, maxBarThickness: 34 },
          { label: "Diff Transformer", data: d, backgroundColor: "rgba(37,99,235,.85)", borderRadius: 7, maxBarThickness: 34 }
        ]
      },
      options: baseOptions({
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } } },
          y: { min: 0, max: 1, grid: { color: C.grid }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 }, callback: (v) => `${Math.round(v * 100)}%` } }
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "rgba(11,18,32,.92)", padding: 10, cornerRadius: 10,
            callbacks: { label: (ctx) => ` ${ctx.dataset.label}: ${(ctx.parsed.y * 100).toFixed(1)}% of row mass` }
          }
        }
      })
    });
  }

  function renderRetrievalDepth(ret) {
    const bd = ret && ret.by_depth;
    const ns = ret && ret.ns;
    if (!bd || !ns) { placeholder("chart-retrieval-depth", "Depth breakdown will appear after the runs."); return; }
    let idx = ns.indexOf(16);
    if (idx < 0) idx = ns.length - 1;
    const t = (bd.transformer && bd.transformer[idx]) || [];
    const d = (bd.diff && bd.diff[idx]) || [];
    const labels = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"];
    const mean = (arr) => labels.map((_, i) => (arr[i] && arr[i].mean != null) ? arr[i].mean : null);
    const err = (arr) => labels.map((_, i) => (arr[i] && arr[i].std != null) ? arr[i].std : 0);
    mk("chart-retrieval-depth", {
      type: "bar",
      data: {
        labels,
        datasets: [
          { label: "Transformer", data: mean(t), backgroundColor: "rgba(148,163,184,.75)", borderColor: "rgba(100,116,139,.95)", errorBars: err(t), borderRadius: 7, maxBarThickness: 30 },
          { label: "Diff Transformer", data: mean(d), backgroundColor: "rgba(37,99,235,.85)", borderColor: "rgba(29,78,216,.95)", errorBars: err(d), borderRadius: 7, maxBarThickness: 30 }
        ]
      },
      options: baseOptions({
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } }, title: { display: true, text: "query depth in the context", color: C.muted, font: { size: 11 } } },
          y: { min: 0, max: 1, grid: { color: C.grid }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 }, callback: (v) => `${Math.round(v * 100)}%` }, title: { display: true, text: "accuracy", color: C.muted, font: { size: 11 } } }
        },
        plugins: {
          legend: { display: false },
          tooltip: { backgroundColor: "rgba(11,18,32,.92)", padding: 10, cornerRadius: 10, callbacks: { label: (ctx) => ` ${ctx.dataset.label}: ${(ctx.parsed.y * 100).toFixed(1)}%` } }
        }
      })
    });
  }

  function renderOutliers(lm) {
    const tf = lm.transformer && lm.transformer.analysis && lm.transformer.analysis.outliers;
    const diff = lm.diff && lm.diff.analysis && lm.diff.analysis.outliers;
    if (!tf || !diff || !tf.agg_attention_top) { placeholder("chart-outliers", "Outlier statistics will appear after the analysis run."); return; }
    const pick = (o) => {
      const t = o.agg_attention_top || [];
      return [t[0] || 0, t[Math.min(9, t.length - 1)] || 0, t[t.length - 1] || 0, o.agg_attention_median || 0];
    };
    const t = pick(tf), d = pick(diff);
    mk("chart-outliers", {
      type: "bar",
      data: {
        labels: ["top-1", "top-10", "top-100", "median"],
        datasets: [
          { label: "Transformer", data: t, backgroundColor: "rgba(148,163,184,.75)", borderRadius: 7, maxBarThickness: 32 },
          { label: "Diff Transformer", data: d, backgroundColor: "rgba(37,99,235,.85)", borderRadius: 7, maxBarThickness: 32 }
        ]
      },
      options: baseOptions({
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } } },
          y: { type: "logarithmic", grid: { color: C.grid }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 }, callback: (v) => Number(v).toLocaleString() }, title: { display: true, text: "|activation|", color: C.muted, font: { size: 11 } } }
        }
      })
    });
  }

  function renderEntropy(lm) {
    const tf = lm.transformer && lm.transformer.analysis && lm.transformer.analysis.attention;
    const diff = lm.diff && lm.diff.analysis && lm.diff.analysis.attention;
    if (!tf || !diff) { placeholder("chart-entropy", "Attention entropy will appear after the analysis run."); return; }
    const layers = tf.map((d) => d.layer + 1);
    const t = tf.map((d) => d.entropy_eff != null ? d.entropy_eff : d.entropy);
    const d = diff.map((x) => x.entropy_eff != null ? x.entropy_eff : x.entropy);
    mk("chart-entropy", {
      type: "line",
      data: {
        labels: layers.map(String),
        datasets: [
          lineDataset("Transformer", t, C.tf, { pointRadius: 3, pointBackgroundColor: C.tf }),
          lineDataset("Diff Transformer", d, C.diff, { pointRadius: 3, pointBackgroundColor: C.diff })
        ]
      },
      options: baseOptions({
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } }, title: { display: true, text: "layer", color: C.muted, font: { size: 11 } } },
          y: { grid: { color: C.grid }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } }, title: { display: true, text: "entropy (nats)", color: C.muted, font: { size: 11 } } }
        }
      })
    });
  }

  function renderPosition(lm) {
    const tf = lm.transformer && lm.transformer.analysis && lm.transformer.analysis.position_nll;
    const diff = lm.diff && lm.diff.analysis && lm.diff.analysis.position_nll;
    if (!tf || !diff) { placeholder("chart-position", "Position-wise NLL will appear after the analysis run."); return; }
    const cum = (arr) => {
      let s = 0;
      return arr.map((v, i) => { s += v; return { x: i + 1, y: s / (i + 1) }; });
    };
    const step = Math.max(1, Math.floor(tf.length / 180));
    const downsample = (arr) => arr.filter((_, i) => i % step === 0 || i === arr.length - 1);
    mk("chart-position", {
      type: "line",
      data: {
        datasets: [
          lineDataset("Transformer", downsample(cum(tf)), C.tf, { borderWidth: 2.1 }),
          lineDataset("Diff Transformer", downsample(cum(diff)), C.diff, { borderWidth: 2.5 })
        ]
      },
      options: baseOptions({
        parsing: false,
        scales: {
          x: { type: "linear", grid: { display: false }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } }, title: { display: true, text: "position in context", color: C.muted, font: { size: 11 } } },
          y: { grid: { color: C.grid }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } }, title: { display: true, text: "cumulative average NLL", color: C.muted, font: { size: 11 } } }
        }
      })
    });
  }

  function renderAblation(lm) {
    const abl = lm.ablations;
    if (!abl || !Object.keys(abl).length) { placeholder("chart-ablation", "Ablation runs will appear after training."); return; }
    const labels = [], values = [], colors = [];
    const base = abl.transformer && typeof abl.transformer.val_loss === "number" ? abl.transformer.val_loss : null;
    const pretty = {
      transformer: "Transformer",
      diff: "Diff",
      diff_no_subln: "Diff − head norm",
      diff_const08: "Diff λinit = 0.8",
      diff_const05: "Diff λinit = 0.5",
      transformer_subln: "Transformer + head norm"
    };
    Object.entries(abl).forEach(([key, v]) => {
      if (v && typeof v.val_loss === "number") {
        labels.push(pretty[key] || key);
        values.push(base === null ? v.val_loss : v.val_loss - base);
        colors.push(key === "diff" ? "rgba(37,99,235,.85)" : key === "transformer" ? "rgba(148,163,184,.85)" : "rgba(249,115,22,.75)");
      }
    });
    if (!labels.length) { placeholder("chart-ablation", "Ablation runs will appear after training."); return; }
    mk("chart-ablation", {
      type: "bar",
      data: { labels, datasets: [{ data: values, backgroundColor: colors, borderRadius: 7, maxBarThickness: 42 }] },
      options: baseOptions({
        indexAxis: "y",
        scales: {
          x: { grid: { color: C.grid }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } }, title: { display: true, text: "Δ validation loss vs Transformer (lower is better)", color: C.muted, font: { size: 11 } } },
          y: { grid: { display: false }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } } }
        }
      })
    });
  }

  function renderThroughput(lm) {
    const t = lm.transformer && lm.transformer.throughput;
    const d = lm.diff && lm.diff.throughput;
    if (!t || !d) { placeholder("chart-throughput", "Throughput will be measured after training."); return; }
    mk("chart-throughput", {
      type: "bar",
      data: {
        labels: ["Transformer", "Diff Transformer"],
        datasets: [{ data: [t, d], backgroundColor: ["rgba(148,163,184,.85)", "rgba(37,99,235,.85)"], borderRadius: 8, maxBarThickness: 48 }]
      },
      options: baseOptions({
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 } } },
          y: { grid: { color: C.grid }, border: { display: false }, ticks: { color: C.muted, font: { size: 11 }, callback: (v) => `${Math.round(v / 1000)}k` }, title: { display: true, text: "tokens / second", color: C.muted, font: { size: 11 } } }
        }
      })
    });
  }

  function fillStats(data) {
    const set = (id, text) => { const el = document.getElementById(id); if (el && text != null) el.textContent = text; };
    const lm = data.lm || {}, meta = data.meta || {};
    const tf = lm.transformer, diff = lm.diff;
    if (tf && tf.final) set("res-val-tf", Number(tf.final.val_loss).toFixed(3));
    if (diff && diff.final) set("res-val-diff", Number(diff.final.val_loss).toFixed(3));
    if (meta.params_transformer) set("stat-params", (meta.params_transformer / 1e6).toFixed(1) + "M");
    if (meta.lm_tokens) set("stat-tokens", Math.round(meta.lm_tokens / 1e6) + "M");
    if (meta.retrieval_max_n) set("stat-retrieval", String(meta.retrieval_max_n));
    if (meta.gpu) set("stat-gpu", meta.gpu);
    const acc = data.retrieval && (data.retrieval.accuracy || data.retrieval);
    if (acc && acc.ns && acc.transformer && acc.diff) {
      let idx = acc.ns.indexOf(16);
      if (idx < 0) idx = Math.floor(acc.ns.length / 2);
      set("res-acc-n", String(acc.ns[idx]));
      set("res-acc-tf", (acc.transformer.mean[idx] * 100).toFixed(1) + "%");
      set("res-acc-diff", (acc.diff.mean[idx] * 100).toFixed(1) + "%");
    }
  }

  async function main() {
    if (!window.Chart) return;
    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    Chart.defaults.color = C.muted;
    Chart.defaults.borderColor = C.grid;

    renderLambdaInit();
    let data = null;
    try {
      const res = await fetch("assets/data/results.json", { cache: "no-store" });
      if (res.ok) data = await res.json();
    } catch (e) {
      // file:// or missing data
    }
    if (!data) {
      ["chart-lambda-learned", "chart-lm-loss", "chart-retrieval-acc", "chart-retrieval-depth",
       "chart-outliers", "chart-entropy", "chart-position", "chart-ablation", "chart-throughput"]
        .forEach((id) => placeholder(id, "Data is not loaded. Serve this page over HTTP to view the reproduction charts."));
      return;
    }

    fillStats(data);
    const lm = data.lm || {};
    renderLambdaLearned(lm.diff && lm.diff.analysis);
    renderLM(lm);
    renderRetrieval(data.retrieval || {});
    renderRetrievalDepth(data.retrieval || {});
    renderOutliers(lm);
    renderEntropy(lm);
    renderPosition(lm);
    renderAblation(lm);
    renderThroughput(lm);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", main);
  else main();
})();
