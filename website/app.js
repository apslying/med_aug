/* Interactive project page. All numbers come from window.DATA (website/data.js, built from results/*.json). */
(function () {
  "use strict";
  const D = window.DATA;
  if (!D) {
    document.body.insertAdjacentHTML("afterbegin",
      "<p style='padding:16px;color:#c2412f'>data.js is missing: run <code>PYTHONPATH=src python website/build.py</code>.</p>");
    return;
  }
  const T = D.tiles;
  const SVGNS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);
  const P = (c) => D.pretty[c] || c;
  const f3 = (x) => x.toFixed(3);
  const sg = (x) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(3);
  const ci = (a) => `[${sg(a[0])}, ${sg(a[1])}]`;
  const ciAbs = (a) => `[${f3(a[0])}, ${f3(a[1])}]`;
  const run = (id) => D.runs.find((r) => r.id === id);
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const fmtInt = (n) => n.toLocaleString("en-US");

  // ---------------------------------------------------------------- small helpers
  function S(tag, attrs, parent) {
    const e = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "text") e.textContent = v;
      else e.setAttribute(k, v);
    }
    if (parent) parent.appendChild(e);
    return e;
  }
  function H(tag, attrs, parent) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "text") e.textContent = v;
      else if (k === "html") e.innerHTML = v;
      else if (k === "cls") e.className = v;
      else e.setAttribute(k, v);
    }
    if (parent) parent.appendChild(e);
    return e;
  }
  const lin = (d0, d1, r0, r1) => (x) => r0 + ((x - d0) / (d1 - d0)) * (r1 - r0);
  function niceTicks(lo, hi, n = 5) {
    let step = Math.pow(10, Math.floor(Math.log10((hi - lo) / n)));
    const err = (hi - lo) / n / step;
    if (err >= 7.5) step *= 10; else if (err >= 3.5) step *= 5; else if (err >= 1.5) step *= 2;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function quantile(sorted, q) { // numpy default (linear)
    const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }

  // chip groups: items = [{key,label}], returns {set(key)}
  function chipGroup(container, items, initial, onChange, multi = false) {
    container.innerHTML = "";
    let sel = multi ? new Set(initial) : initial;
    const btns = items.map((it) => {
      const b = H("button", { cls: "chip", type: "button", text: it.label }, container);
      if (it.title) b.title = it.title;
      b.addEventListener("click", () => {
        if (multi) {
          if (sel.has(it.key) && sel.size > 1) sel.delete(it.key); else sel.add(it.key);
        } else sel = it.key;
        paint();
        onChange(multi ? [...sel] : sel);
      });
      return [it.key, b];
    });
    function paint() {
      for (const [k, b] of btns) {
        const on = multi ? sel.has(k) : k === sel;
        b.classList.toggle("on", on);
        b.setAttribute("aria-pressed", on);
      }
    }
    paint();
    return { set(k) { sel = k; paint(); onChange(k); } };
  }

  // tooltip
  const tip = $("tooltip");
  function hover(el, html) {
    el.classList.add("hov");
    el.addEventListener("mousemove", (e) => {
      tip.innerHTML = typeof html === "function" ? html() : html;
      tip.classList.add("show");
      const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
      tip.style.left = x + "px";
      tip.style.top = e.clientY + 14 + "px";
    });
    el.addEventListener("mouseleave", () => tip.classList.remove("show"));
  }

  // sprites: tile idx in a sheet {file, cols, rows}
  function sprite(el, sheet, col, row) {
    el.style.backgroundImage = `url("${sheet.file}")`;
    el.style.backgroundSize = `${sheet.cols * 100}% ${sheet.rows * 100}%`;
    const x = sheet.cols > 1 ? (col / (sheet.cols - 1)) * 100 : 0;
    const y = sheet.rows > 1 ? (row / (sheet.rows - 1)) * 100 : 0;
    el.style.backgroundPosition = `${x}% ${y}%`;
  }
  function preload(sheet) { if (sheet) { const i = new Image(); i.src = sheet.file; } }

  // charts are re-rendered on resize
  const renderers = [];
  function chart(container, height, m) {
    container.innerHTML = "";
    const W = Math.max(280, Math.round(container.clientWidth || 600));
    const svg = S("svg", { viewBox: `0 0 ${W} ${height}`, width: W, height: height }, container);
    return { svg, W, H: height, m, iw: W - m.l - m.r, ih: height - m.t - m.b };
  }
  function yAxis(c, y, ticks, fmt, label) {
    const g = S("g", { class: "grid" }, c.svg);
    for (const t of ticks) {
      S("line", { x1: c.m.l, x2: c.W - c.m.r, y1: y(t), y2: y(t) }, g);
      S("text", { x: c.m.l - 6, y: y(t) + 4, "text-anchor": "end", text: fmt(t) }, c.svg);
    }
    if (label) S("text", { x: 12, y: c.m.t + c.ih / 2, transform: `rotate(-90 12 ${c.m.t + c.ih / 2})`,
      "text-anchor": "middle", text: label }, c.svg);
  }
  function xAxisNum(c, x, ticks, fmt, label) {
    const g = S("g", { class: "grid" }, c.svg);
    for (const t of ticks) {
      S("line", { x1: x(t), x2: x(t), y1: c.m.t, y2: c.H - c.m.b }, g);
      S("text", { x: x(t), y: c.H - c.m.b + 15, "text-anchor": "middle", text: fmt(t) }, c.svg);
    }
    if (label) S("text", { x: c.m.l + c.iw / 2, y: c.H - 4, "text-anchor": "middle", text: label }, c.svg);
  }
  let rt;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => renderers.forEach((f) => f()), 120); });

  // ---------------------------------------------------------------- theme
  $("theme-toggle").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark"
      : window.matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) { /* storage unavailable: theme not remembered */ }
  });
  try { const t = localStorage.getItem("theme"); if (t) document.documentElement.dataset.theme = t; } catch (e) { /* ignore */ }

  // ---------------------------------------------------------------- text with numbers
  const eff4 = D.seeds.effects.run4_ours_minus_run3_imb.tail4_ap;
  const eff4b = D.seeds.effects.run4b_calib_minus_run3_imb.tail4_ap;
  const spread = D.seeds.spread.tail4_ap;
  const fstat = D.filter.stats;
  $("tldr-result").innerHTML = `Averaged over ${D.seeds.seeds.length} training seeds, the change in tail-4 PR-AUC is
    <strong>${sg(eff4.mean)}</strong> ${ci(eff4.t_ci95)}, and ${sg(eff4b.mean)} ${ci(eff4b.t_ci95)} with a looser
    duplicate filter: <strong>no reliable benefit</strong>. Seed-to-seed variation of the baseline alone
    (range ${f3(spread.range)}) is as large as any effect.`;
  const sp = D.split;
  $("abstract-text").innerHTML = `Rare findings are where chest X-ray classifiers fail most, and a reweighted loss can
    only reuse the few examples that exist. We test whether diffusion-generated images of the four rarest findings in NIH
    ChestX-ray14 (${D.tail.map(P).join(", ")}) add anything beyond reweighting. A rank-16 LoRA adapts Stable Diffusion
    v1.5 to ${fmtInt(sp.lora_subset.tail_positive + sp.lora_subset.other)} training radiographs; prompts copy the full
    label set of real images so co-occurrences stay realistic; BiomedCLIP keeps only images that score like real
    positives and removes near-duplicates. A DenseNet-121 trained on ${fmtInt(sp.n_images.train)} images with and
    without these images is evaluated on the official test list (${fmtInt(sp.n_images.test)} images,
    ${fmtInt(sp.n_patients.test)} patients) with 1,000× patient-level bootstrap intervals and ${D.seeds.seeds.length}
    training seeds. On a single seed some variants look like significant gains; across seeds none is reliable. Ablations
    over the amount of synthetic data, the filter, and the generator point at the cause: the generator learned the look
    of NIH films, not the findings, and the zero-shot filter cannot tell.`;

  // ---------------------------------------------------------------- teaser: denoising scrubber
  (function teaser() {
    if (!T || !Object.keys(T.denoise).length) return;
    const classes = Object.keys(T.denoise);
    let cls = classes[0], frame = 0, timer = null;
    const img = $("denoise-img"), slider = $("denoise-slider"), out = $("denoise-out"), btn = $("denoise-play");
    classes.forEach((c) => preload(T.denoise[c]));
    function draw() {
      const sh = T.denoise[cls];
      slider.max = sh.n - 1;
      slider.value = frame;
      sprite(img, sh, frame, 0);
      out.textContent = `${frame + 1} / ${sh.n}`;
      $("denoise-badge").textContent = `step ${frame + 1}/${sh.n}`;
      $("denoise-prompt").textContent = `"PA chest x-ray with ${P(cls)}"`;
    }
    function stop() { clearInterval(timer); timer = null; btn.textContent = "▶ Play"; }
    function play() {
      if (frame >= T.denoise[cls].n - 1) frame = 0;
      btn.textContent = "❚❚ Pause";
      timer = setInterval(() => {
        frame++;
        if (frame >= T.denoise[cls].n - 1) { frame = T.denoise[cls].n - 1; stop(); }
        draw();
      }, 140);
    }
    btn.addEventListener("click", () => (timer ? stop() : play()));
    slider.addEventListener("input", () => { stop(); frame = +slider.value; draw(); });
    chipGroup($("denoise-chips"), classes.map((c) => ({ key: c, label: P(c) })), cls, (c) => {
      cls = c; draw(); if (!timer) play();
    });
    draw();
    if (!reduceMotion) play(); else { frame = T.denoise[cls].n - 1; draw(); }
  })();

  // ---------------------------------------------------------------- class frequency
  (function freq() {
    let split = "train", log = true;
    const order = [...D.labels].sort((a, b) => sp.positives.train[b] - sp.positives.train[a]);
    chipGroup($("freq-split"), ["train", "val", "test"].map((s) => ({ key: s, label: s })), split, (s) => { split = s; render(); });
    chipGroup($("freq-scale"), [{ key: true, label: "log" }, { key: false, label: "linear" }], log, (v) => { log = v; render(); });
    function render() {
      const c = chart($("freq-chart"), order.length * 24 + 40, { l: 130, r: 56, t: 6, b: 28 });
      const vals = order.map((k) => sp.positives[split][k]);
      const max = Math.max(...vals), min = Math.min(...vals);
      const lo = log ? Math.pow(10, Math.floor(Math.log10(min))) : 0;
      const hi = log ? Math.pow(10, Math.ceil(Math.log10(max))) : max * 1.05;
      const x = log ? ((f) => (v) => f(Math.log10(Math.max(v, lo))))(lin(Math.log10(lo), Math.log10(hi), c.m.l, c.W - c.m.r))
        : lin(0, hi, c.m.l, c.W - c.m.r);
      const ticks = log ? Array.from({ length: Math.log10(hi / lo) + 1 }, (_, i) => lo * Math.pow(10, i)) : niceTicks(0, hi, 5);
      xAxisNum(c, x, ticks, (t) => (t >= 1000 ? t / 1000 + "k" : t), `positive ${split} images` + (log ? " (log)" : ""));
      order.forEach((k, i) => {
        const y = c.m.t + i * 24, v = sp.positives[split][k], tail = D.tail.includes(k);
        S("text", { x: c.m.l - 8, y: y + 15, "text-anchor": "end", text: P(k),
          style: tail ? "fill:var(--tail);font-weight:600" : "" }, c.svg);
        const r = S("rect", { x: c.m.l, y: y + 4, height: 16, rx: 3, width: Math.max(1, x(v) - c.m.l),
          style: `fill:var(${tail ? "--tail" : "--accent"});opacity:${tail ? 1 : 0.75}` }, c.svg);
        S("text", { x: x(v) + 6, y: y + 16, text: fmtInt(v), style: "font-variant-numeric:tabular-nums" }, c.svg);
        hover(r, `<b>${P(k)}</b>${tail ? " (tail)" : ""}<br>${fmtInt(v)} positive ${split} images<br>` +
          `${(100 * v / sp.n_images[split]).toFixed(2)}% of ${fmtInt(sp.n_images[split])}`);
      });
    }
    renderers.push(render);
    render();
  })();

  // ---------------------------------------------------------------- method pipeline
  (function pipeline() {
    const fs = fstat.orig, fc = fstat.calib;
    const stages = [
      { t: "Split", s: "by patient", d: `<p>The official test list (${fmtInt(sp.n_images.test)} images, ${fmtInt(sp.n_patients.test)} patients)
        is never touched during development. The remaining images are split into train (${fmtInt(sp.n_images.train)} images,
        ${fmtInt(sp.n_patients.train)} patients) and validation (${fmtInt(sp.n_images.val)}) by patient, stratified on
        whether a patient has a tail finding. No patient appears in two splits.</p>` },
      { t: "Generator", s: "SD v1.5 + LoRA", d: `<p>A rank-16 LoRA adapts Stable Diffusion v1.5 for 2,000 steps on
        ${fmtInt(sp.lora_subset.tail_positive)} tail-positive and ${fmtInt(sp.lora_subset.other)} other training images,
        captioned from their labels, e.g. <code>PA chest x-ray with hernia and cardiomegaly</code>.</p>` },
      { t: "Prompts", s: "copy real label sets", d: `<p>Each synthetic image copies the full label set and view of a real
        training image, so co-occurring findings stay realistic, and inherits that label set. Sampling uses 25
        DPM-Solver++ steps at guidance ${D.guidance}.</p>` },
      { t: "Filter", s: "BiomedCLIP", d: `<p>BiomedCLIP scores each image by how much closer it is to
        <code>chest x-ray showing &lt;finding&gt;</code> than to <code>${D.filter.neg_prompt}</code>. The per-finding
        threshold lets ${Math.round(100 * D.filter.pass_frac_real_val)}% of real validation positives pass; near-duplicates
        (cosine &gt; ${fs.dedup_cos}) are removed. ${fmtInt(fs.n_kept_total)} images survived; with the duplicate
        cut-off calibrated on real images (${fc.dedup_cos}), ${fmtInt(fc.n_kept_total)}.
        <a href="#filter">Try the filter below.</a></p>` },
      { t: "Classifier", s: "DenseNet-121", d: `<p>DenseNet-121 at 256 px, the same recipe for every run: up to 8 epochs,
        batch 64, learning rate 1e-4, early stopping on validation. Only the loss (BCE or positive-weighted BCE) and the
        training data (with or without synthetic images) change. <a href="#results">See results.</a></p>` },
    ];
    const box = $("pipeline"), det = $("stage-detail");
    const btns = stages.map((st, i) => {
      const b = H("button", { cls: "stage", type: "button",
        html: `<span class="n">STEP ${i + 1}</span><span class="t">${st.t}</span><span class="s">${st.s}</span>` }, box);
      b.addEventListener("click", () => show(i));
      return b;
    });
    function show(i) {
      btns.forEach((b, j) => b.classList.toggle("on", i === j));
      det.innerHTML = `<h3>${i + 1}. ${stages[i].t}</h3>${stages[i].d}`;
    }
    show(0);
  })();

  // ---------------------------------------------------------------- guidance explorer
  (function guidance() {
    if (!T) return;
    const scales = T.guidance_scales;
    let cls = D.tail[0], si = Math.max(0, scales.indexOf(T.guidance_chosen));
    $("guid-chosen").textContent = `w = ${T.guidance_chosen}`;
    const slider = $("guid-slider");
    slider.max = scales.length - 1; slider.value = si;
    const row = $("guid-row");
    const cells = [0, 1, 2, 3].map(() => H("div", { cls: "sprite" }, row));
    D.tail.forEach((c) => preload(T.guidance[c]));
    function draw() {
      const sh = T.guidance[cls];
      if (!sh) return;
      cells.forEach((el, j) => { sprite(el, sh, j, si); el.title = `seed ${j}, guidance ${scales[si]}`; });
      $("guid-out").textContent = `w = ${scales[si]}${scales[si] === T.guidance_chosen ? " (used)" : ""}`;
    }
    slider.addEventListener("input", () => { si = +slider.value; draw(); });
    chipGroup($("guid-chips"), D.tail.map((c) => ({ key: c, label: P(c) })), cls, (c) => { cls = c; draw(); });
    draw();
  })();

  // ---------------------------------------------------------------- LoRA training
  (function lora() {
    if (!T) return;
    const steps = Object.keys(T.lora_steps).filter((s) => T.lora_steps[s]);
    let step = steps[steps.length - 1], cls = D.tail[0];
    const row = $("lora-row");
    const cells = [0, 1, 2, 3].map(() => H("div", { cls: "sprite" }, row));
    steps.forEach((s) => preload(T.lora_steps[s]));
    function draw() {
      const sh = T.lora_steps[step], r = D.tail.indexOf(cls);
      cells.forEach((el, j) => sprite(el, sh, j, r));
      renderLoss();
    }
    chipGroup($("lora-step"), steps.map((s) => ({ key: s, label: `step ${fmtInt(+s)}` })), step, (s) => { step = s; draw(); });
    chipGroup($("lora-chips"), D.tail.map((c) => ({ key: c, label: P(c) })), cls, (c) => { cls = c; draw(); });
    function renderLoss() {
      const pts = D.curves.lora;
      const c = chart($("lora-loss"), 150, { l: 44, r: 10, t: 8, b: 30 });
      const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
      const x = lin(0, Math.max(...xs), c.m.l, c.W - c.m.r);
      const ylo = Math.min(...ys), yhi = Math.max(...ys);
      const y = lin(ylo - (yhi - ylo) * 0.05, yhi + (yhi - ylo) * 0.05, c.H - c.m.b, c.m.t);
      yAxis(c, y, niceTicks(ylo, yhi, 3), (t) => t.toFixed(3));
      xAxisNum(c, x, niceTicks(0, Math.max(...xs), 4), (t) => fmtInt(t), "LoRA step");
      S("line", { x1: x(+step), x2: x(+step), y1: c.m.t, y2: c.H - c.m.b, style: "stroke:var(--syn);stroke-width:2;stroke-dasharray:4 3" }, c.svg);
      S("path", { d: pts.map((p, i) => `${i ? "L" : "M"}${x(p[0])},${y(p[1])}`).join(""),
        style: "fill:none;stroke:var(--accent);stroke-width:1.6" }, c.svg);
      const dot = S("circle", { r: 0, cx: 0, cy: 0, style: "fill:var(--accent)" }, c.svg);
      const hit = S("rect", { x: c.m.l, y: c.m.t, width: c.iw, height: c.ih, style: "fill:transparent" }, c.svg);
      let cur = pts[0];
      hit.addEventListener("mousemove", (e) => {
        const bb = c.svg.getBoundingClientRect();
        const sx = ((e.clientX - bb.left) / bb.width) * c.W;
        cur = pts.reduce((a, p) => (Math.abs(x(p[0]) - sx) < Math.abs(x(a[0]) - sx) ? p : a));
        dot.setAttribute("r", 4); dot.setAttribute("cx", x(cur[0])); dot.setAttribute("cy", y(cur[1]));
      });
      hover(hit, () => `step ${fmtInt(cur[0])}<br>loss ${cur[1].toFixed(4)}`);
    }
    renderers.push(renderLoss);
    draw();
  })();

  // ---------------------------------------------------------------- base vs LoRA compare slider
  (function compare() {
    if (!T || !T.base_vs_lora) return;
    const sh = T.base_vs_lora, pairs = sh.pairs;
    let i = 0;
    const top = $("cmp-lora"), base = $("cmp-base"), handle = $("cmp-handle"), slider = $("cmp-slider");
    function setPos(p) { top.style.clipPath = `inset(0 ${100 - p}% 0 0)`; handle.style.left = p + "%"; }
    function draw() {
      sprite(top, sh, 0, i); sprite(base, sh, 1, i);
      $("cmp-prompt").textContent = `"${pairs[i].prompt}"`;
    }
    slider.addEventListener("input", () => setPos(+slider.value));
    const count = {};
    chipGroup($("cmp-chips"), pairs.map((p, k) => {
      count[p.cls] = (count[p.cls] || 0) + 1;
      return { key: k, label: `${P(p.cls)} #${count[p.cls]}` };
    }), i, (k) => { i = k; draw(); });
    const b = fstat.base_calib, l = fstat.calib;
    if (b && l) $("cmp-note").innerHTML = `Yet the BiomedCLIP filter kept <strong>${fmtInt(b.n_kept_total)}</strong> base-SD
      images, against ${fmtInt(l.n_kept_total)} LoRA images, under the same thresholds.`;
    draw(); setPos(50);
  })();

  // ---------------------------------------------------------------- quiz
  (function quiz() {
    if (!T || !T.quiz) return;
    const sh = T.quiz, items = sh.items;
    let i = 0, answers = [];
    const img = $("quiz-img"), verdict = $("quiz-verdict"), next = $("quiz-next");
    const choices = [...document.querySelectorAll(".choice")];
    const dots = $("quiz-dots");
    preload(sh);
    function draw() {
      sprite(img, sh, i % sh.cols, Math.floor(i / sh.cols));
      $("quiz-cls").textContent = P(items[i].cls);
      $("quiz-count").textContent = `image ${i + 1} of ${items.length}`;
      const answered = answers[i] !== undefined;
      choices.forEach((b) => (b.disabled = answered));
      next.disabled = !answered || i === items.length - 1;
      verdict.className = "quiz-verdict";
      if (answered) showVerdict();
      const ok = answers.filter(Boolean).length;
      $("quiz-score").textContent = `${ok} / ${answers.filter((a) => a !== undefined).length}`;
      dots.innerHTML = "";
      items.forEach((_, k) => {
        const d = H("i", {}, dots);
        if (answers[k] !== undefined) d.className = answers[k] ? "ok" : "no";
        if (k === i) d.classList.add("cur");
        d.title = `image ${k + 1}`;
        d.style.cursor = "pointer";
        d.addEventListener("click", () => { i = k; draw(); });
      });
      const done = answers.filter((a) => a !== undefined).length === items.length;
      const dg = D.filter.diag;
      $("quiz-hint").innerHTML = done ? `Done: ${ok} of ${items.length} correct (guessing gets about ${items.length / 2}).
        One giveaway: synthetic images resemble each other far more than real ones do. In BiomedCLIP space two synthetic
        images have a median similarity of ${f3(dg.syn_syn_all.q50)}, two real images from different patients
        ${f3(dg.real_real_other_patient.q50)}.` : "Click the dots to jump between images.";
    }
    function showVerdict() {
      const it = items[i], ok = answers[i];
      const truth = it.synthetic ? (it.filtered ? "synthetic (passed the filter)" : "synthetic (unfiltered: none passed for this finding)")
        : "real NIH training image";
      verdict.textContent = `${ok ? "✓ Correct" : "✗ Wrong"}: ${truth}`;
      verdict.classList.add("show", ok ? "ok" : "no");
    }
    choices.forEach((b) => b.addEventListener("click", () => {
      if (answers[i] !== undefined) return;
      answers[i] = (b.dataset.guess === "syn") === items[i].synthetic;
      draw();
    }));
    next.addEventListener("click", () => { if (i < items.length - 1) { i++; draw(); } });
    $("quiz-reset").addEventListener("click", () => { answers = []; i = 0; draw(); });
    document.addEventListener("keydown", (e) => {
      const r = $("quiz").getBoundingClientRect();
      if (r.top > window.innerHeight || r.bottom < 0 || /input|textarea/i.test(e.target.tagName)) return;
      if (e.key === "r" || e.key === "R") choices[0].click();
      else if (e.key === "s" || e.key === "S") choices[1].click();
      else if (e.key === "ArrowRight" && !next.disabled) next.click();
    });
    draw();
  })();

  // ---------------------------------------------------------------- filter explorer
  (function filter() {
    const F = D.filter;
    $("neg-prompt").textContent = F.neg_prompt;
    let cls = D.tail.find((c) => F.real[c]) || D.tail[0], pct = Math.round(100 * F.pass_frac_real_val);
    const slider = $("filt-slider");
    slider.value = pct;
    slider.addEventListener("input", () => { pct = +slider.value; render(); });
    chipGroup($("filt-chips"), D.tail.map((c) => ({ key: c, label: P(c) })), cls, (c) => { cls = c; render(); });
    function render() {
      const real = [...F.real[cls]].sort((a, b) => a - b), syn = F.synthetic[cls];
      const tau = quantile(real, 1 - pct / 100);
      const rp = real.filter((v) => v > tau).length, spass = syn.filter((v) => v > tau).length;
      $("filt-out").textContent = `${pct}%${pct === Math.round(100 * F.pass_frac_real_val) ? " (used)" : ""}`;
      const all = real.concat(syn), lo = Math.min(...all), hi = Math.max(...all);
      const nb = 36, bw = (hi - lo) / nb;
      const hist = (arr) => { const h = new Array(nb).fill(0); arr.forEach((v) => h[Math.min(nb - 1, Math.floor((v - lo) / bw))]++);
        return h.map((n) => n / arr.length); };
      const hr = hist(real), hs = hist(syn);
      const c = chart($("filt-chart"), 230, { l: 44, r: 12, t: 22, b: 34 });
      const x = lin(lo, hi, c.m.l, c.W - c.m.r), ymax = Math.max(...hr, ...hs) * 1.1;
      const y = lin(0, ymax, c.H - c.m.b, c.m.t);
      yAxis(c, y, niceTicks(0, ymax, 4), (t) => Math.round(t * 100) + "%");
      xAxisNum(c, x, niceTicks(lo, hi, 6), (t) => t.toFixed(2), "BiomedCLIP score (finding − normal)");
      S("rect", { x: x(tau), y: c.m.t, width: Math.max(0, c.W - c.m.r - x(tau)), height: c.ih,
        style: "fill:var(--good);opacity:.08" }, c.svg);
      const bars = (h, color, op) => h.forEach((v, k) => {
        if (!v) return;
        const r = S("rect", { x: x(lo + k * bw) + 0.5, width: Math.max(1, x(lo + bw) - x(lo) - 1), y: y(v), height: y(0) - y(v),
          style: `fill:var(${color});opacity:${op}` }, c.svg);
        hover(r, `${color === "--real" ? "real val positives" : "synthetic"}<br>score ${(lo + k * bw).toFixed(3)}–${(lo + (k + 1) * bw).toFixed(3)}<br>${(100 * v).toFixed(1)}% of images`);
      });
      bars(hs, "--syn", 0.6); bars(hr, "--real", 0.6);
      S("line", { x1: x(F.tau[cls]), x2: x(F.tau[cls]), y1: c.m.t, y2: c.H - c.m.b, style: "stroke:var(--muted);stroke-dasharray:3 3" }, c.svg);
      S("line", { x1: x(tau), x2: x(tau), y1: c.m.t - 6, y2: c.H - c.m.b, style: "stroke:var(--ink);stroke-width:2" }, c.svg);
      S("text", { x: x(tau) + 5, y: c.m.t - 8, text: `τ = ${tau.toFixed(3)} → keep`, style: "fill:var(--ink);font-weight:600" }, c.svg);
      const lg = S("g", {}, c.svg);
      [["--real", "real val positives"], ["--syn", "synthetic"]].forEach(([col, lab], k) => {
        S("rect", { x: c.m.l + 6, y: c.m.t + 4 + k * 16, width: 10, height: 10, style: `fill:var(${col});opacity:.7` }, lg);
        S("text", { x: c.m.l + 21, y: c.m.t + 13 + k * 16, text: lab }, lg);
      });
      $("filt-stats").innerHTML = [
        [tau.toFixed(3), "threshold τ"],
        [`${(100 * rp / real.length).toFixed(0)}%`, `real val positives pass (${rp}/${real.length})`],
        [fmtInt(spass), `of ${fmtInt(syn.length)} synthetic pass`],
        [`${(100 * spass / syn.length).toFixed(1)}%`, "synthetic pass rate"],
      ].map(([v, l]) => `<div class="stat"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");
      const st = F.stats.orig.per_class[cls];
      $("filt-caption").innerHTML = `Dashed line: the threshold used in the paper (85% of real positives pass), which let
        ${fmtInt(st.pass_fidelity)} of ${fmtInt(st.generated)} synthetic ${P(cls)} images through.` +
        (spass === 0 ? ` <strong>No synthetic ${P(cls)} image scores like a real one at this setting.</strong>` : "") +
        ` Even at 50%, synthetic images sit mostly left of real positives: the generator reproduces NIH film style, not the finding.`;
    }
    renderers.push(render);
    render();

    // dedup counts
    const sets = Object.entries(F.stats).map(([k, v]) => ({ key: k, v,
      label: k === "orig" ? `cut-off ${v.dedup_cos} (original)` : k === "calib" ? `cut-off ${v.dedup_cos} (calibrated)` : `base SD, ${v.dedup_cos}` }));
    let set = sets[0].key;
    chipGroup($("dedup-seg"), sets, set, (k) => { set = k; renderDedup(); });
    function renderDedup() {
      const s = F.stats[set], cls = Object.keys(s.per_class);
      const keys = [["generated", "generated", "--muted"], ["pass_fidelity", "passed threshold", "--real"], ["kept_after_dedup", "kept after dedup", "--good"]];
      const c = chart($("dedup-chart"), 200, { l: 44, r: 10, t: 24, b: 28 });
      const ymax = Math.max(...cls.map((k) => s.per_class[k].generated)) * 1.08;
      const y = lin(0, ymax, c.H - c.m.b, c.m.t);
      yAxis(c, y, niceTicks(0, ymax, 4), (t) => fmtInt(t));
      const gw = c.iw / cls.length, bw = Math.min(42, (gw - 24) / 3);
      cls.forEach((k, i) => {
        const x0 = c.m.l + i * gw + (gw - 3 * bw - 8) / 2;
        S("text", { x: c.m.l + i * gw + gw / 2, y: c.H - 8, "text-anchor": "middle", text: P(k) }, c.svg);
        keys.forEach(([f, lab, col], j) => {
          const v = s.per_class[k][f];
          const r = S("rect", { x: x0 + j * (bw + 4), width: bw, y: y(v), height: y(0) - y(v), rx: 2, style: `fill:var(${col})` }, c.svg);
          S("text", { x: x0 + j * (bw + 4) + bw / 2, y: y(v) - 4, "text-anchor": "middle", text: fmtInt(v), style: "font-size:10px" }, c.svg);
          hover(r, `${P(k)}: ${fmtInt(v)} ${lab}`);
        });
      });
      keys.forEach(([, lab, col], j) => {
        const lx = c.m.l + j * Math.min(130, c.iw / 3);
        S("rect", { x: lx, y: 4, width: 10, height: 10, style: `fill:var(${col})` }, c.svg);
        S("text", { x: lx + 14, y: 13, text: lab }, c.svg);
      });
      const dg = F.diag.real_real_other_patient;
      $("dedup-caption").innerHTML = `Total kept: <strong>${fmtInt(s.n_kept_total)}</strong>. The original cut-off of 0.95 was
        too strict for chest X-rays: two real training images from <em>different</em> patients already have a median
        similarity of ${f3(dg.q50)}, and ${Math.round(100 * dg["frac_gt_0.95"])}% exceed 0.95. The calibrated cut-off is the
        95th percentile between real patients (${f3(dg.q95)}).`;
    }
    renderers.push(renderDedup);
    renderDedup();
  })();

  // ---------------------------------------------------------------- results
  const MAIN = ["run1_raw", "run2_aug", "run3_imb", "run4_ours", "run5_bce_syn", "run4b_calib"];
  let showAll = false;
  const visibleRuns = () => D.runs.filter((r) => showAll || MAIN.includes(r.id));
  const METRICS = [
    { key: "tail4_ap", ci: "tail4_ap_ci", label: "Tail-4 PR-AUC" },
    { key: "macro_ap", ci: "macro_ap_ci", label: "Macro PR-AUC" },
    { key: "macro_auroc", label: "Macro AUROC" },
    { key: "tail_sens95", label: "Tail sens. @95% spec." },
    { key: "macro_ece", label: "ECE (lower is better)" },
  ];
  function dotWhisker(container, rows, title, base) {
    // rows: [{label, v, lo, hi, hl, tip}]
    const narrow = (container.clientWidth || 600) < 620;
    const c = chart(container, rows.length * 30 + 44, { l: narrow ? 64 : 230, r: 20, t: 8, b: 34 });
    const lo = Math.min(...rows.map((r) => r.lo ?? r.v)), hi = Math.max(...rows.map((r) => r.hi ?? r.v));
    const pad = (hi - lo) * 0.12 || 0.01;
    const x = lin(lo - pad, hi + pad, c.m.l, c.W - c.m.r);
    xAxisNum(c, x, niceTicks(lo - pad, hi + pad, narrow ? 3 : 5), (t) => t.toFixed(narrow ? 2 : 3), title);
    if (base !== undefined) {
      S("line", { x1: x(base), x2: x(base), y1: c.m.t, y2: c.H - c.m.b, style: "stroke:var(--muted);stroke-dasharray:4 3" }, c.svg);
    }
    rows.forEach((r, i) => {
      const y = c.m.t + i * 30 + 15;
      if (r.hl) S("rect", { x: 0, y: y - 14, width: c.W, height: 28, rx: 6, style: "fill:var(--accent);opacity:.08" }, c.svg);
      S("text", { x: c.m.l - 10, y: y + 4, "text-anchor": "end", text: narrow ? r.labelShort : r.label, style: r.hl ? "font-weight:600;fill:var(--ink)" : "" }, c.svg);
      const g = S("g", {}, c.svg);
      if (r.lo !== undefined) {
        S("line", { x1: x(r.lo), x2: x(r.hi), y1: y, y2: y, style: "stroke:var(--ink2);stroke-width:1.5" }, g);
        [r.lo, r.hi].forEach((v) => S("line", { x1: x(v), x2: x(v), y1: y - 5, y2: y + 5, style: "stroke:var(--ink2);stroke-width:1.5" }, g));
      }
      S("circle", { cx: x(r.v), cy: y, r: 6, style: `fill:var(${r.hl ? "--syn" : "--accent"});stroke:var(--surface);stroke-width:2` }, g);
      S("rect", { x: c.m.l, y: y - 14, width: c.iw, height: 28, style: "fill:transparent" }, g);
      hover(g, r.tip);
    });
  }
  function renderResults() {
    const m = METRICS.find((q) => q.key === resMetric);
    const runs = visibleRuns();
    const b3 = run("run3_imb");
    dotWhisker($("res-chart"), runs.map((r) => ({
      label: `${r.short} · ${r.label}`, labelShort: `run ${r.short}`, v: r[m.key], lo: m.ci ? r[m.ci][0] : undefined, hi: m.ci ? r[m.ci][1] : undefined,
      hl: r.id === "run4_ours",
      tip: `<b>Run ${r.short}</b>: ${r.label}<br>${m.label}: ${f3(r[m.key])}${m.ci ? " " + ciAbs(r[m.ci]) : ""}<br>synthetic images: ${fmtInt(r.n_synthetic)}`,
    })), m.label, b3 ? b3[m.key] : undefined);
    const cmp = D.compare["run4_ours:run3_imb"];
    $("res-caption").innerHTML = `Dashed line: run 3 (weighted BCE + augmentation), the baseline that synthetic data must
      beat. ${m.ci ? "Whiskers: 95% patient-bootstrap intervals." : "No interval stored for this metric."}
      ${cmp ? `Run 4 − run 3 on tail-4 PR-AUC (paired bootstrap): <strong>${sg(cmp.tail4_ap_diff)}</strong> ${ci(cmp.tail4_ap_diff_ci95)}${cmp.tail4_ap_significant ? ", significant" : ", not significant"}.` : ""}`;
  }
  let resMetric = "tail4_ap";
  chipGroup($("res-metric"), METRICS.map((m) => ({ key: m.key, label: m.label.replace(" (lower is better)", "") })), resMetric,
    (k) => { resMetric = k; renderResults(); });
  $("res-all").addEventListener("change", (e) => { showAll = e.target.checked; renderResults(); renderClass(); renderTable(); });

  let clsSel = D.tail[0];
  const clsOrder = D.tail.concat(D.labels.filter((l) => !D.tail.includes(l)));
  chipGroup($("cls-chips"), clsOrder.map((c) => ({ key: c, label: (D.tail.includes(c) ? "★ " : "") + P(c) })), clsSel,
    (c) => { clsSel = c; renderClass(); });
  function renderClass() {
    const b3 = run("run3_imb");
    dotWhisker($("cls-chart"), visibleRuns().map((r) => ({
      label: `${r.short} · ${r.label}`, labelShort: `run ${r.short}`, v: r.per_class_ap[clsSel], lo: r.per_class_ap_ci[clsSel][0], hi: r.per_class_ap_ci[clsSel][1],
      hl: r.id === "run4_ours",
      tip: `<b>Run ${r.short}</b><br>${P(clsSel)} PR-AUC ${f3(r.per_class_ap[clsSel])} ${ciAbs(r.per_class_ap_ci[clsSel])}<br>AUROC ${f3(r.per_class_auroc[clsSel])}` +
        (r.sens95[clsSel] !== undefined ? `<br>sens. @95% spec. ${f3(r.sens95[clsSel])}` : ""),
    })), `${P(clsSel)} PR-AUC`, b3 ? b3.per_class_ap[clsSel] : undefined);
  }

  const COLS = [
    { k: "label", h: "Run", f: (r) => `${r.short} · ${r.label}` },
    { k: "n_synthetic", h: "# synthetic", f: (r) => fmtInt(r.n_synthetic) },
    { k: "macro_ap", h: "Macro PR-AUC", f: (r) => `${f3(r.macro_ap)} <span class="ci">${ciAbs(r.macro_ap_ci)}</span>` },
    { k: "tail4_ap", h: "Tail-4 PR-AUC", f: (r) => `${f3(r.tail4_ap)} <span class="ci">${ciAbs(r.tail4_ap_ci)}</span>` },
    { k: "macro_auroc", h: "Macro AUROC", f: (r) => f3(r.macro_auroc) },
    { k: "tail_sens95", h: "Tail sens.@95", f: (r) => f3(r.tail_sens95) },
    { k: "macro_ece", h: "ECE", f: (r) => f3(r.macro_ece) },
  ].concat(D.tail.map((c) => ({ k: "ap_" + c, h: P(c), f: (r) => f3(r.per_class_ap[c]), v: (r) => r.per_class_ap[c] })));
  let sortK = null, asc = false;
  function renderTable() {
    const t = $("res-table");
    let rows = visibleRuns();
    if (sortK) {
      const col = COLS.find((c) => c.k === sortK), val = col.v || ((r) => r[col.k]);
      rows = [...rows].sort((a, b) => {
        const va = val(a), vb = val(b);
        return (typeof va === "string" ? va.localeCompare(vb) : va - vb) * (asc ? 1 : -1);
      });
    }
    t.innerHTML = `<thead><tr>${COLS.map((c) => `<th data-k="${c.k}" class="${sortK === c.k ? "sorted" + (asc ? " asc" : "") : ""}">${c.h}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((r) => `<tr class="${r.id === "run4_ours" ? "ours" : ""}">${COLS.map((c) => `<td>${c.f(r)}</td>`).join("")}</tr>`).join("")}</tbody>`;
    t.querySelectorAll("th").forEach((th) => th.addEventListener("click", () => {
      const k = th.dataset.k;
      if (sortK === k) asc = !asc; else { sortK = k; asc = k === "label" || k === "macro_ece"; }
      renderTable();
    }));
  }
  renderers.push(renderResults, renderClass);
  renderResults(); renderClass(); renderTable();

  // ---------------------------------------------------------------- seeds
  (function seeds() {
    const SD = D.seeds, seedsList = SD.seeds;
    const CONF = ["run3_imb", "run4_ours", "run4b_calib", "run7_syn25", "run7_syn50", "run8_base"].filter((r) => SD.config_stats[r]);
    const short = (r) => (run(r) ? run(r).short : r);
    $("seed-intro").innerHTML = `The intervals above resample <em>test patients</em> but ignore the randomness of
      <em>training</em>. Re-training the same baseline with ${seedsList.length} seeds moved its tail-4 PR-AUC by up to
      <strong>${f3(spread.range)}</strong>. So we trained the key runs with ${seedsList.length} seeds. Pick a single seed to see
      what you would have concluded from it alone.`;
    let view = "abs", pick = "all";
    chipGroup($("seed-view"), [{ key: "abs", label: "tail-4 PR-AUC" }, { key: "diff", label: "paired Δ vs run 3" }], view, (v) => { view = v; render(); });
    chipGroup($("seed-pick"), [{ key: "all", label: "all seeds" }].concat(seedsList.map((s) => ({ key: s, label: `seed ${s}` }))), pick,
      (p) => { pick = p; render(); });
    const val = (r, s) => (SD.per_run[`${r}_s${s}`] || {}).tail4_ap;
    const effOf = (r) => (SD.effects[`${r}_minus_run3_imb`] || {}).tail4_ap;
    function cmpFor(r, s) {
      const a = s === 0 ? r : `${r}_s${s}`, b = s === 0 ? "run3_imb" : `run3_imb_s${s}`;
      return D.compare[`${a}:${b}`];
    }
    function render() {
      const confs = view === "diff" ? CONF.filter((r) => r !== "run3_imb") : CONF;
      const c = chart($("seed-chart"), 290, { l: 68, r: 14, t: 16, b: 52 });
      const pts = [];
      confs.forEach((r) => seedsList.forEach((s) => {
        const v = view === "diff" ? (effOf(r) ? effOf(r).per_seed[seedsList.indexOf(s)] : undefined) : val(r, s);
        if (v !== undefined) pts.push({ r, s, v });
      }));
      const extra = view === "diff" ? confs.flatMap((r) => (effOf(r) && effOf(r).t_ci95) || []) : [];
      const allv = pts.map((p) => p.v).concat(extra, view === "diff" ? [0] : []);
      const lo = Math.min(...allv), hi = Math.max(...allv), pad = (hi - lo) * 0.1;
      const y = lin(lo - pad, hi + pad, c.H - c.m.b, c.m.t);
      yAxis(c, y, niceTicks(lo - pad, hi + pad, 5), (t) => (view === "diff" ? sg(t) : t.toFixed(3)),
        view === "diff" ? "Δ tail-4 PR-AUC" : "tail-4 PR-AUC");
      if (view === "diff") S("line", { x1: c.m.l, x2: c.W - c.m.r, y1: y(0), y2: y(0), style: "stroke:var(--ink2);stroke-width:1.2" }, c.svg);
      const gw = c.iw / confs.length, xc = (i) => c.m.l + gw * i + gw / 2;
      // connect a picked seed across configs
      if (pick !== "all") {
        const line = confs.map((r, i) => pts.find((p) => p.r === r && p.s === pick)).map((p) => p && [xc(confs.indexOf(p.r)) + (seedsList.indexOf(pick) - 1.5) * 9 - 10, y(p.v)]).filter(Boolean);
        S("path", { d: line.map((p, i) => `${i ? "L" : "M"}${p[0]},${p[1]}`).join(""), style: `fill:none;stroke:var(--s${seedsList.indexOf(pick)});stroke-width:1.5;opacity:.6` }, c.svg);
      }
      confs.forEach((r, i) => {
        const lab = run(r) ? `${short(r)}` : r;
        S("text", { x: xc(i), y: c.H - c.m.b + 16, "text-anchor": "middle", text: gw < 70 ? lab : `run ${lab}`, style: "font-weight:600" }, c.svg);
        if (gw >= 70) S("text", { x: xc(i), y: c.H - c.m.b + 30, "text-anchor": "middle", text: run(r) ? `${fmtInt(run(r).n_synthetic)} syn.` : "" }, c.svg);
        // mean and interval
        let mean, l, h;
        if (view === "diff") { const e = effOf(r); mean = e.mean; [l, h] = e.t_ci95; }
        else { const st = SD.config_stats[r].tail4_ap; mean = st.mean; l = st.mean - st.sd; h = st.mean + st.sd; }
        const g = S("g", {}, c.svg);
        S("line", { x1: xc(i) + 26, x2: xc(i) + 26, y1: y(l), y2: y(h), style: "stroke:var(--ink);stroke-width:2" }, g);
        S("line", { x1: xc(i) + 18, x2: xc(i) + 34, y1: y(mean), y2: y(mean), style: "stroke:var(--ink);stroke-width:2.5" }, g);
        S("rect", { x: xc(i) + 14, y: y(h) - 4, width: 24, height: y(l) - y(h) + 8, style: "fill:transparent" }, g);
        hover(g, view === "diff" ? `<b>run ${short(r)} − run 3</b><br>mean ${sg(mean)}<br>95% t-interval over seeds ${ci([l, h])}`
          : `<b>run ${short(r)}</b><br>mean ${f3(mean)} ± ${f3(h - mean)} (SD)`);
      });
      pts.forEach((p) => {
        const k = seedsList.indexOf(p.s), dim = pick !== "all" && p.s !== pick;
        const ci_ = S("circle", { cx: xc(confs.indexOf(p.r)) + (k - 1.5) * 9 - 10, cy: y(p.v), r: dim ? 4 : 5.5,
          style: `fill:var(--s${k});opacity:${dim ? 0.2 : 0.95};stroke:var(--surface);stroke-width:1.5;transition:all .2s` }, c.svg);
        hover(ci_, `<b>run ${short(p.r)}, seed ${p.s}</b><br>${view === "diff" ? "Δ vs run 3: " + sg(p.v) : "tail-4 PR-AUC: " + f3(p.v)}`);
      });
      const lg = S("g", {}, c.svg);
      seedsList.forEach((s, k) => {
        S("circle", { cx: c.W - c.m.r - (seedsList.length - k) * 62 + 6, cy: 6, r: 5, style: `fill:var(--s${k})` }, lg);
        S("text", { x: c.W - c.m.r - (seedsList.length - k) * 62 + 14, y: 10, text: `seed ${s}` }, lg);
      });
      verdict(confs.filter((r) => r !== "run3_imb"));
    }
    function verdict(confs) {
      const tag = (lo, hi) => lo > 0 ? `<span class="pos">gain</span>` : hi < 0 ? `<span class="neg">loss</span>` : `<span class="null">no reliable difference</span>`;
      if (pick === "all") {
        $("seed-verdict").innerHTML = `<b>All ${seedsList.length} seeds</b> (95% t-interval over per-seed paired differences):<br>` +
          confs.map((r) => { const e = effOf(r); return e ? `run ${short(r)} − 3: ${sg(e.mean)} ${ci(e.t_ci95)} → ${tag(...e.t_ci95)}` : ""; }).join("<br>");
      } else {
        $("seed-verdict").innerHTML = `<b>Seed ${pick} alone</b> (95% paired patient-bootstrap interval on the test set):<br>` +
          confs.map((r) => { const c = cmpFor(r, pick); return c ? `run ${short(r)} − 3: ${sg(c.tail4_ap_diff)} ${ci(c.tail4_ap_diff_ci95)} → ${tag(...c.tail4_ap_diff_ci95)}` : `run ${short(r)}: no comparison stored`; }).join("<br>") +
          `<br><span class="small muted">A “gain” here that vanishes over seeds is training noise, not an effect of the synthetic data.</span>`;
      }
    }
    renderers.push(render);
    render();

    // amount slider
    const AMT = [["run3_imb", 0], ["run7_syn25", 25], ["run7_syn50", 50], ["run4b_calib", 100]].filter(([r]) => SD.config_stats[r]);
    const sl = $("amt-slider");
    sl.max = AMT.length - 1; sl.value = AMT.length - 1;
    $("amt-ticks").innerHTML = AMT.map(([, p]) => `<span>${p}%</span>`).join("");
    let ai = AMT.length - 1;
    sl.addEventListener("input", () => { ai = +sl.value; renderAmt(); });
    function renderAmt() {
      const [r, p] = AMT[ai], st = SD.config_stats[r].tail4_ap, n = run(r) ? run(r).n_synthetic : 0;
      $("amt-out").textContent = `${p}% · ${fmtInt(n)} images`;
      const c = chart($("amt-chart"), 190, { l: 56, r: 14, t: 10, b: 30 });
      const vals = AMT.flatMap(([rr]) => seedsList.map((s) => val(rr, s)).filter((v) => v !== undefined));
      const lo = Math.min(...vals), hi = Math.max(...vals), pad = (hi - lo) * 0.15;
      const y = lin(lo - pad, hi + pad, c.H - c.m.b, c.m.t);
      const x = lin(0, 100, c.m.l + 30, c.W - c.m.r - 30);
      yAxis(c, y, niceTicks(lo - pad, hi + pad, 4), (t) => t.toFixed(3), "tail-4 PR-AUC");
      const b = SD.config_stats.run3_imb.tail4_ap;
      S("rect", { x: c.m.l, width: c.iw, y: y(b.mean + b.sd), height: y(b.mean - b.sd) - y(b.mean + b.sd), style: "fill:var(--muted);opacity:.12" }, c.svg);
      S("path", { d: AMT.map(([rr, pp], i) => `${i ? "L" : "M"}${x(pp)},${y(SD.config_stats[rr].tail4_ap.mean)}`).join(""),
        style: "fill:none;stroke:var(--accent);stroke-width:2" }, c.svg);
      AMT.forEach(([rr, pp], i) => {
        S("text", { x: x(pp), y: c.H - 10, "text-anchor": "middle", text: `${pp}%`, style: i === ai ? "font-weight:700;fill:var(--ink)" : "" }, c.svg);
        seedsList.forEach((s, k) => { const v = val(rr, s); if (v !== undefined)
          S("circle", { cx: x(pp) + (k - 1.5) * 6, cy: y(v), r: 3.5, style: `fill:var(--s${k});opacity:${i === ai ? 0.95 : 0.3}` }, c.svg); });
        const m = SD.config_stats[rr].tail4_ap.mean;
        const dot = S("circle", { cx: x(pp), cy: y(m), r: i === ai ? 8 : 5, style: `fill:var(--accent);stroke:var(--surface);stroke-width:2;transition:r .2s` }, c.svg);
        hover(dot, `${pp}% of the pool: mean ${f3(m)}`);
        dot.addEventListener("click", () => { ai = i; sl.value = i; renderAmt(); });
      });
      S("text", { x: c.m.l + 4, y: y(b.mean - b.sd) + 13, text: "shaded: run 3 mean ± SD", style: "fill:var(--muted)" }, c.svg);
      const e = effOf(r);
      $("amt-verdict").innerHTML = r === "run3_imb" ? `No synthetic data: mean ${f3(st.mean)} ± ${f3(st.sd)} over ${seedsList.length} seeds.`
        : `Mean ${f3(st.mean)} ± ${f3(st.sd)}; paired Δ vs run 3: <strong>${sg(e.mean)}</strong> ${ci(e.t_ci95)} → ` +
          (e.t_ci95[0] > 0 ? `<span class="pos">gain</span>` : e.t_ci95[1] < 0 ? `<span class="neg">loss</span>` : `<span class="null">no reliable difference</span>`);
    }
    renderers.push(renderAmt);
    renderAmt();
  })();

  // ---------------------------------------------------------------- calibration
  (function calibration() {
    let cls = D.tail[0], runs = ["run3_imb", "run4_ours"];
    const cand = D.runs.filter((r) => MAIN.includes(r.id));
    const colorOf = (id) => `--c${cand.findIndex((r) => r.id === id) % 6}`;
    chipGroup($("cal-chips"), D.tail.map((c) => ({ key: c, label: P(c) })), cls, (c) => { cls = c; render(); });
    chipGroup($("cal-runs"), cand.map((r) => ({ key: r.id, label: `run ${r.short}`, title: r.label })), runs, (rs) => { runs = rs; render(); }, true);
    function render() {
      const W = $("cal-chart").clientWidth || 600, side = Math.min(W, 420);
      const c = chart($("cal-chart"), side, { l: 56, r: Math.max(14, W - side + 24), t: 10, b: 40 });
      const x = lin(0, 1, c.m.l, c.W - c.m.r), y = lin(0, 1, c.H - c.m.b, c.m.t);
      yAxis(c, y, [0, 0.25, 0.5, 0.75, 1], (t) => t, "observed frequency");
      xAxisNum(c, x, [0, 0.25, 0.5, 0.75, 1], (t) => t, "predicted probability");
      S("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), style: "stroke:var(--muted);stroke-dasharray:4 3" }, c.svg);
      const maxN = Math.max(...runs.flatMap((id) => run(id).reliability[cls].count.slice(1)), 1);
      runs.forEach((id, k) => {
        const rel = run(id).reliability[cls];
        const col = `var(${colorOf(id)})`;
        const pts = rel.conf.map((cf, i) => ({ cf, a: rel.acc[i], n: rel.count[i] })).filter((p) => p.n > 0 && p.a !== null);
        S("path", { d: pts.map((p, i) => `${i ? "L" : "M"}${x(p.cf)},${y(p.a)}`).join(""), style: `fill:none;stroke:${col};stroke-width:1.6;opacity:.7` }, c.svg);
        pts.forEach((p) => {
          const r = S("circle", { cx: x(p.cf), cy: y(p.a), r: 2.5 + 7 * Math.sqrt(Math.min(p.n, maxN) / maxN), style: `fill:${col};opacity:.8;stroke:var(--surface)` }, c.svg);
          hover(r, `<b>run ${run(id).short}</b><br>mean predicted ${p.cf.toFixed(3)}<br>observed ${p.a.toFixed(3)}<br>${fmtInt(p.n)} test images`);
        });
        const lx = c.W - c.m.r + 20, ly = c.m.t + 14 + k * 20;
        if (W - side > 120) {
          S("circle", { cx: lx, cy: ly - 4, r: 5, style: `fill:${col}` }, c.svg);
          S("text", { x: lx + 10, y: ly, text: `run ${run(id).short}: ${run(id).label}` }, c.svg);
        }
      });
    }
    renderers.push(render);
    render();
  })();

  // ---------------------------------------------------------------- takeaways & bibtex
  $("tk1").textContent = `${sg(eff4.mean)}`;
  $("tk1").title = `95% interval over seeds ${ci(eff4.t_ci95)}`;
  $("tk2").textContent = f3(spread.range);
  $("tk3").textContent = fstat.base_calib ? fmtInt(fstat.base_calib.n_kept_total) : "–";
  $("bib-copy").addEventListener("click", async (e) => {
    const b = e.currentTarget;
    try {
      await navigator.clipboard.writeText($("bib-text").textContent);
      b.textContent = "Copied ✓";
    } catch (err) {
      const r = document.createRange(); r.selectNodeContents($("bib-text"));
      const s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
      b.textContent = "Selected: press Ctrl+C";
    }
    setTimeout(() => (b.textContent = "Copy"), 2000);
  });
})();
