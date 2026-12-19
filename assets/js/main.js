/* global renderMathInElement */
(function () {
  "use strict";

  // ---------- nav ----------
  const nav = document.getElementById("nav");
  const toggle = document.getElementById("nav-toggle");
  if (toggle) {
    toggle.addEventListener("click", () => {
      const open = nav.classList.toggle("open");
      toggle.setAttribute("aria-expanded", String(open));
    });
    nav.querySelectorAll(".nav-links a").forEach((a) => {
      a.addEventListener("click", () => {
        nav.classList.remove("open");
        toggle.setAttribute("aria-expanded", "false");
      });
    });
  }
  function onScroll() {
    if (!nav) return;
    nav.classList.toggle("scrolled", window.scrollY > 24);
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // ---------- reveal ----------
  const reveals = Array.from(document.querySelectorAll(".reveal"));
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((entries, obs) => {
      entries.forEach((e) => {
        if (e.isIntersecting) {
          e.target.classList.add("is-visible");
          obs.unobserve(e.target);
        }
      });
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.08 });
    reveals.forEach((el) => io.observe(el));
    // safety: reveal everything if something goes wrong (e.g. print)
    window.addEventListener("beforeprint", () => reveals.forEach((el) => el.classList.add("is-visible")));
  } else {
    reveals.forEach((el) => el.classList.add("is-visible"));
  }

  // ---------- KaTeX ----------
  function renderMath() {
    if (typeof renderMathInElement !== "function") return;
    renderMathInElement(document.body, {
      delimiters: [
        { left: "\\[", right: "\\]", display: true },
        { left: "\\(", right: "\\)", display: false }
      ],
      throwOnError: false,
      strict: "ignore",
      trust: false
    });
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", renderMath);
  } else {
    renderMath();
  }

  // ---------- hero illustration ----------
  // Three 12x12 "attention-like" maps: A1 = signal + common noise,
  // A2 = common noise, and the difference.  This is deliberately a toy
  // illustration (labelled as such in the page), not experimental data.
  const canvas = document.getElementById("hero-canvas");
  if (canvas && canvas.getContext) {
    const ctx = canvas.getContext("2d");
    const N = 12;
    const reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);
    let W = 0, H = 0;

    function resize() {
      const rect = canvas.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      W = Math.max(280, rect.width);
      H = Math.max(220, rect.height);
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    // smooth periodic field in [-1, 1]
    function field(x, y, t, seed) {
      return (
        Math.sin(x * 0.62 + t * 0.55 + seed) * Math.cos(y * 0.53 - t * 0.47 + seed * 0.7) +
        Math.sin((x + y) * 0.31 + t * 0.35 + seed * 1.3) * 0.6 +
        Math.cos((x - y) * 0.23 - t * 0.28 + seed * 0.4) * 0.4
      ) / 2;
    }

    function buildMaps(t) {
      const cx = 5.5 + 3.2 * Math.sin(t * 0.23);
      const cy = 5.5 + 2.7 * Math.cos(t * 0.29);
      const A1 = [], A2 = [], D = [];
      const lam = D_value(t);
      for (let y = 0; y < N; y++) {
        const r1 = [], r2 = [], rd = [];
        for (let x = 0; x < N; x++) {
          const common = 0.5 + 0.28 * field(x, y, t, 1.7);
          const sig = Math.exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy)) / 4.5);
          const p1 = 0.5 + 0.35 * field(x * 1.7 + 3, y * 1.4 + 2, t * 1.6, 4.1);
          const p2 = 0.5 + 0.35 * field(x * 1.5 + 7, y * 1.8 + 5, t * 1.4, 8.3);
          const a1 = 0.10 + 0.62 * common + 0.64 * sig + 0.10 * p1;
          const a2 = 0.10 + 0.62 * common + 0.10 * p2;
          const a1c = Math.min(1, Math.max(0, a1));
          const a2c = Math.min(1, Math.max(0, a2));
          const d = a1c - lam * a2c;
          r1.push(a1c); r2.push(a2c); rd.push(d);
        }
        A1.push(r1); A2.push(r2); D.push(rd);
      }
      return { A1, A2, D, cx, cy };
    }

    // A little animation of lambda across the toy illustration.
    function D_value(t) {
      return 0.86 + 0.08 * Math.sin(t * 0.4);
    }

    // sequential blue map for A1/A2
    function blue(t) {
      t = Math.min(1, Math.max(0, t));
      const stops = [
        [7, 12, 26], [18, 39, 77], [31, 78, 160], [62, 150, 235], [156, 218, 255], [238, 250, 255]
      ];
      const p = t * (stops.length - 1);
      const i = Math.min(stops.length - 2, Math.floor(p));
      const f = p - i;
      const c0 = stops[i], c1 = stops[i + 1];
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * f),
        Math.round(c0[1] + (c1[1] - c0[1]) * f),
        Math.round(c0[2] + (c1[2] - c0[2]) * f)
      ];
    }

    // diverging map for the difference: red (negative), dark (zero), green (positive)
    function diverge(v, vmax) {
      const t = Math.max(-1, Math.min(1, v / vmax));
      if (t >= 0) {
        const c0 = [8, 18, 33], c1 = [52, 211, 153], c2 = [220, 255, 238];
        return t < 0.55 ? mix(c0, c1, t / 0.55) : mix(c1, c2, (t - 0.55) / 0.45);
      }
      const a = -t;
      const c0 = [8, 18, 33], c1 = [224, 67, 78], c2 = [255, 220, 220];
      return a < 0.55 ? mix(c0, c1, a / 0.55) : mix(c1, c2, (a - 0.55) / 0.45);
    }
    function mix(a, b, f) {
      f = Math.min(1, Math.max(0, f));
      return [Math.round(a[0] + (b[0] - a[0]) * f), Math.round(a[1] + (b[1] - a[1]) * f), Math.round(a[2] + (b[2] - a[2]) * f)];
    }

    function draw(t, scheduledStatic) {
      if (!W || !H) resize();
      const pad = 10;
      const gap = 14;
      const labelH = 22;
      const gridW = (W - pad * 2 - gap * 2) / 3;
      const gridH = Math.min(H - pad * 2 - labelH - 18, gridW);
      const top = Math.max(8, (H - gridH - labelH - 18) / 2);
      const maps = buildMaps(t);
      const panels = [
        { key: "A1", label: "A₁  signal + common noise", data: maps.A1, type: "blue" },
        { key: "A2", label: "A₂  common noise", data: maps.A2, type: "blue" },
        { key: "D", label: "A₁ − λ A₂", data: maps.D, type: "div" }
      ];
      // background
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = "#07101f";
      ctx.fillRect(0, 0, W, H);
      // subtle grid backdrop
      ctx.save();
      ctx.globalAlpha = 0.16;
      ctx.strokeStyle = "rgba(255,255,255,.14)";
      ctx.lineWidth = 1;
      for (let i = 0; i <= 12; i++) {
        const yy = top + (gridH * i) / 12;
        ctx.beginPath(); ctx.moveTo(8, yy); ctx.lineTo(W - 8, yy); ctx.stroke();
      }
      ctx.restore();

      const cell = Math.min(gridW / N, gridH / N);
      const gw = cell * N;
      panels.forEach((p, pi) => {
        const x0 = pad + pi * (gridW + gap) + (gridW - gw) / 2;
        const y0 = top;
        // label
        ctx.font = "600 11px 'Inter','Segoe UI',sans-serif";
        ctx.fillStyle = pi === 2 ? "#8ff0cc" : "rgba(210,226,255,.75)";
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(p.label, Math.max(2, x0), y0 - 8);
        // cells
        for (let r = 0; r < N; r++) {
          for (let c = 0; c < N; c++) {
            const v = p.data[r][c];
            let rgb;
            if (p.type === "div") rgb = diverge(v, 0.62);
            else rgb = blue(v);
            ctx.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
            const x = x0 + c * cell;
            const y = y0 + r * cell;
            ctx.fillRect(x, y, Math.max(1, cell - 1.4), Math.max(1, cell - 1.4));
          }
        }
        // panel border
        ctx.strokeStyle = pi === 2 ? "rgba(52,211,153,.42)" : "rgba(147,197,253,.18)";
        ctx.lineWidth = 1;
        ctx.strokeRect(x0 - 2, y0 - 2, gw + 3, gw + 3);
        // mark signal in the diff panel
        if (pi === 2) {
          const cx = x0 + (maps.cx + 0.5) * cell;
          const cy = y0 + (maps.cy + 0.5) * cell;
          ctx.beginPath();
          ctx.arc(cx, cy, Math.max(4, cell * 0.72), 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(220,255,238,.95)";
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }
      });
      // small caption
      ctx.font = "500 10px 'Inter','Segoe UI',sans-serif";
      ctx.fillStyle = "rgba(190,208,240,.55)";
      ctx.textAlign = "center";
      ctx.fillText("toy illustration · noise is shared between A₁ and A₂", W / 2, H - 8);
    }

    let start = null;
    function frame(ts) {
      if (start === null) start = ts;
      const t = (ts - start) / 1000;
      draw(t);
      requestAnimationFrame(frame);
    }

    resize();
    if (reduce) {
      draw(0.9, true);
    } else {
      // draw one static frame immediately; the animation loop takes over next frame
      draw(0.8);
      requestAnimationFrame(frame);
    }
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        resize();
        if (reduce) draw(0.9, true);
      }, 100);
    });
  }
})();
