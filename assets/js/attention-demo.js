/* Real-data attention playground.
 * Data: assets/data/attention_demo.json
 *   examples[i]:
 *     id, label, n_pairs, tokens[{t,type}], answer_index, key_index,
 *     diff: {lambda:[...], layers:[{heads:[{a1:[...], a2:[...]}]}]},
 *     transformer: {layers:[{heads:[[...]]}]}
 */
(function () {
  "use strict";

  const $ = (s) => document.querySelector(s);
  const state = {
    data: null,
    exIndex: 0,
    model: "diff",
    layer: 0,
    head: 0,
    lambda: 0.2,
    userLambda: false,
    series: null,
    bars: null
  };

  function fmt(v) {
    if (v == null || !isFinite(v)) return "—";
    return Number(v).toFixed(3);
  }

  function currentExample() {
    return state.data.examples[state.exIndex];
  }
  function currentModelData() {
    const ex = currentExample();
    return state.model === "diff" ? ex.diff : ex.transformer;
  }
  function currentLayerData() {
    const md = currentModelData();
    if (!md) return null;
    return md.layers[Math.min(state.layer, md.layers.length - 1)] || null;
  }
  function nHeads() {
    const ld = currentLayerData();
    return ld ? ld.heads.length : 0;
  }
  function autoSelectBest() {
    const ex = currentExample();
    const md = currentModelData();
    if (!ex || !md) return;
    const ans = ex.answer_index;
    let best = { v: -Infinity, layer: 0, head: 0 };
    md.layers.forEach((l, li) => {
      const lam = state.model === "diff"
        ? (ex.diff && ex.diff.lambda ? ex.diff.lambda[li] : 0.8)
        : 0;
      l.heads.forEach((h, hi) => {
        const v = state.model === "diff"
          ? h.a1[ans] - lam * h.a2[ans]
          : h[ans];
        if (v > best.v) best = { v, layer: li, head: hi };
      });
    });
    state.layer = best.layer;
    state.head = best.head;
  }
  function learnedLambda(layerIndex) {
    const ex = currentExample();
    if (state.model === "diff" && ex.diff && ex.diff.lambda) {
      const v = ex.diff.lambda[layerIndex];
      return typeof v === "number" ? v : null;
    }
    return null;
  }

  function fillExampleSelect() {
    const sel = $("#pg-example");
    if (!sel || !state.data) return;
    sel.innerHTML = "";
    state.data.examples.forEach((ex, i) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = ex.label || `Example ${i + 1}`;
      sel.appendChild(opt);
    });
    sel.value = String(state.exIndex);
  }
  function fillLayerSelect() {
    const sel = $("#pg-layer");
    if (!sel) return;
    const md = currentModelData();
    if (!md) return;
    sel.innerHTML = "";
    md.layers.forEach((_, i) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `Layer ${i + 1}`;
      sel.appendChild(opt);
    });
    state.layer = Math.min(state.layer, md.layers.length - 1);
    sel.value = String(state.layer);
  }
  function fillHeadSelect() {
    const sel = $("#pg-head");
    if (!sel) return;
    const n = nHeads();
    sel.innerHTML = "";
    for (let i = 0; i < n; i++) {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `Head ${i + 1}`;
      sel.appendChild(opt);
    }
    if (state.head >= n) state.head = 0;
    sel.value = String(state.head);
  }

  function updateTabs() {
    document.querySelectorAll("#pg-model-tabs .pg-tab").forEach((tab) => {
      const active = tab.dataset.model === state.model;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", String(active));
    });
    const grp = $("#pg-lambda-group");
    if (grp) grp.style.display = state.model === "diff" ? "" : "none";
  }

  function renderTokens(ex) {
    const shell = $("#pg-tokens");
    if (!shell) return;
    shell.innerHTML = "";
    ex.tokens.forEach((tok, i) => {
      const span = document.createElement("span");
      let cls = "token-chip " + (tok.type || "sep");
      if (i === ex.answer_index) cls += " answer";
      if (i === ex.key_index) cls += " matchkey";
      if (i === ex.tokens.length - 1) cls += " querykey";
      span.className = cls;
      span.textContent = tok.t || "";
      span.title = `#${i} · ${tok.t || ""}`;
      shell.appendChild(span);
    });
  }

  function makeBarRow(label, vals, kind) {
    const T = vals.length;
    const row = document.createElement("div");
    row.className = "attn-row";
    row.style.setProperty("--n", String(T));
    const lab = document.createElement("div");
    lab.className = "attn-row-label";
    lab.textContent = label;
    row.appendChild(lab);
    const bars = [];
    for (let i = 0; i < T; i++) {
      const col = document.createElement("div");
      col.className = "attn-col";
      if (i === state.series.answerIndex) col.classList.add("answer-col");
      if (i === state.series.keyIndex) col.classList.add("key-col");
      const bar = document.createElement("div");
      bar.className = "attn-bar " + kind;
      bar.title = `${state.series.tokens[i]} · ${kind} ${fmt(vals[i])}`;
      col.appendChild(bar);
      row.appendChild(col);
      bars.push(bar);
    }
    return { row, bars };
  }
  function makeLabelRow(tokens) {
    const row = document.createElement("div");
    row.className = "attn-row labels";
    row.style.setProperty("--n", String(tokens.length));
    const lab = document.createElement("div");
    lab.className = "attn-row-label";
    lab.textContent = "";
    row.appendChild(lab);
    tokens.forEach((tok) => {
      const c = document.createElement("div");
      c.className = "attn-axis";
      c.textContent = tok.t || "";
      c.title = tok.t || "";
      row.appendChild(c);
    });
    return row;
  }

  function updateMetrics() {
    if (!state.series) return;
    const { eff, answerIndex, keyIndex, total } = state.series;
    const a = eff[answerIndex] || 0;
    const k = eff[keyIndex] || 0;
    const other = eff.reduce((s, v) => s + v, 0) - a - k;
    const set = (id, text) => { const el = document.getElementById(id); if (el) el.textContent = text; };
    set("pg-metric-answer", fmt(a));
    set("pg-metric-key", fmt(k));
    set("pg-metric-other", fmt(other));
    set("pg-metric-total", fmt(eff.reduce((s, v) => s + v, 0)));
    // color hints for negative values
    const elA = document.getElementById("pg-metric-answer");
    if (elA) elA.style.color = a < 0 ? "#e11d48" : "";
    const elK = document.getElementById("pg-metric-key");
    if (elK) elK.style.color = k < 0 ? "#e11d48" : "";
    const elO = document.getElementById("pg-metric-other");
    if (elO) elO.style.color = other < 0 ? "#e11d48" : "";
  }

  function computeSeries() {
    const ex = currentExample();
    const ld = currentLayerData();
    if (!ld) return null;
    const head = ld.heads[Math.min(state.head, ld.heads.length - 1)];
    const tokens = ex.tokens.map((t) => t.t || "");
    let a1 = null, a2 = null, eff = null;
    if (state.model === "diff") {
      a1 = head.a1.slice();
      a2 = head.a2.slice();
      eff = a1.map((v, i) => v - state.lambda * a2[i]);
    } else {
      eff = head.slice();
      a1 = eff;
      a2 = null;
    }
    return {
      tokens, a1, a2, eff,
      answerIndex: ex.answer_index,
      keyIndex: ex.key_index
    };
  }

  function updateBars() {
    if (!state.bars || !state.series) return;
    const { a1, a2, eff } = state.series;
    const s = state.series;
    let maxV = 0.01;
    const scan = (arr) => { if (!arr) return; for (const v of arr) maxV = Math.max(maxV, Math.abs(v)); };
    scan(eff);
    if (a1) scan(a1);
    if (a2) scan(a2);
    const scale = Math.max(0.01, maxV);
    const setBars = (els, vals) => {
      if (!els) return;
      els.forEach((el, i) => {
        const v = vals[i] || 0;
        const h = Math.max(1, Math.round((Math.abs(v) / scale) * 100));
        el.style.height = h + "%";
        if (vals === eff) {
          el.style.background = v < 0
            ? "linear-gradient(180deg,#fb7185,#e11d48)"
            : "linear-gradient(180deg,#34d399,#059669)";
        }
        const isDiff = state.model === "diff";
        const label = vals === eff
          ? (isDiff ? "A₁−λA₂" : "A")
          : (vals === a1 ? "A₁" : "A₂");
        el.title = `${s.tokens[i]} · ${label} = ${fmt(v)}`;
      });
    };
    if (state.bars.a1) setBars(state.bars.a1, a1);
    if (state.bars.a2) setBars(state.bars.a2, a2);
    setBars(state.bars.eff, eff);
    updateMetrics();
  }

  function renderBoard() {
    const board = $("#pg-board");
    if (!board) return;
    const ex = currentExample();
    const s = computeSeries();
    if (!s) return;
    state.series = s;
    const ld = currentLayerData();
    const head = ld.heads[Math.min(state.head, ld.heads.length - 1)];
    board.innerHTML = "";
    const bars = { a1: null, a2: null, eff: null };
    if (state.model === "diff") {
      const r1 = makeBarRow("A₁", head.a1, "a1");
      const r2 = makeBarRow("A₂", head.a2, "a2");
      const re = makeBarRow("A₁ − λA₂", s.eff, "eff");
      board.appendChild(r1.row); board.appendChild(r2.row); board.appendChild(re.row);
      bars.a1 = r1.bars; bars.a2 = r2.bars; bars.eff = re.bars;
    } else {
      const re = makeBarRow("A", s.eff, "eff");
      board.appendChild(re.row);
      bars.eff = re.bars;
    }
    if (s.tokens.length <= 34) board.appendChild(makeLabelRow(ex.tokens));
    state.bars = bars;
    updateBars();

    // status line
    const status = $("#pg-status");
    if (status) {
      const qk = ex.tokens[ex.key_index] ? ex.tokens[ex.key_index].t : "?";
      const an = ex.tokens[ex.answer_index] ? ex.tokens[ex.answer_index].t : "?";
      status.innerHTML = `${ex.label || ""} · query key <strong>${qk}</strong> → answer <strong>${an}</strong> · bars share one scale.`;
    }
  }

  function updateLambdaUI(resetToLearned) {
    const lr = learnedLambda(state.layer);
    const slider = $("#pg-lambda");
    const val = $("#pg-lambda-val");
    const learned = $("#pg-lambda-learned");
    if (state.model !== "diff") return;
    if (resetToLearned || !state.userLambda) {
      state.lambda = lr != null ? lr : 0.8;
    }
    if (slider) slider.value = String(Math.min(1.2, Math.max(0, state.lambda)));
    if (val) val.textContent = Number(state.lambda).toFixed(2);
    if (learned) learned.textContent = lr != null ? Number(lr).toFixed(3) : "—";
  }

  function renderAll() {
    const ex = currentExample();
    renderTokens(ex);
    updateTabs();
    autoSelectBest();
    fillLayerSelect();
    fillHeadSelect();
    updateLambdaUI(true);
    renderBoard();
  }

  function bind() {
    const exSel = $("#pg-example");
    if (exSel) exSel.addEventListener("change", () => {
      state.exIndex = Number(exSel.value);
      state.userLambda = false;
      renderAll();
    });
    document.querySelectorAll("#pg-model-tabs .pg-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.model = tab.dataset.model;
        state.userLambda = false;
        renderAll();
      });
    });
    const layerSel = $("#pg-layer");
    if (layerSel) layerSel.addEventListener("change", () => {
      state.layer = Number(layerSel.value);
      state.userLambda = false;
      fillHeadSelect();
      updateLambdaUI(true);
      renderBoard();
    });
    const headSel = $("#pg-head");
    if (headSel) headSel.addEventListener("change", () => {
      state.head = Number(headSel.value);
      renderBoard();
    });
    const slider = $("#pg-lambda");
    if (slider) slider.addEventListener("input", () => {
      state.userLambda = true;
      state.lambda = Number(slider.value);
      const val = $("#pg-lambda-val");
      if (val) val.textContent = state.lambda.toFixed(2);
      // recompute effective row without rebuilding the DOM
      const s = state.series;
      if (s && s.a1 && s.a2) {
        s.eff = s.a1.map((v, i) => v - state.lambda * s.a2[i]);
        updateBars();
      }
    });
    const reset = $("#pg-lambda-reset");
    if (reset) reset.addEventListener("click", () => {
      state.userLambda = false;
      updateLambdaUI(true);
      const s = state.series;
      if (s && s.a1 && s.a2) {
        s.eff = s.a1.map((v, i) => v - state.lambda * s.a2[i]);
        updateBars();
      }
    });
  }

  async function init() {
    try {
      const res = await fetch("assets/data/attention_demo.json", { cache: "no-store" });
      if (!res.ok) throw new Error("HTTP " + res.status);
      state.data = await res.json();
      if (!state.data.examples || !state.data.examples.length) throw new Error("no examples");
      state.exIndex = 0;
      state.model = "diff";
      state.layer = 0;
      state.head = 0;
      state.userLambda = false;
      fillExampleSelect();
      bind();
      renderAll();
      // set default lambda text
      updateLambdaUI(true);
    } catch (e) {
      const status = $("#pg-status");
      const board = $("#pg-board");
      if (status) status.textContent = "Could not load attention demo data. Serve the page over HTTP and check assets/data/attention_demo.json.";
      if (board) board.innerHTML = '<div class="pg-empty">Attention demo data unavailable.</div>';
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
