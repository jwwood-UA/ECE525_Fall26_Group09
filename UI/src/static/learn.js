// Learn page (default tab): the interactive walkthrough (Jing Shao). It explains the
// model with figures built from one saved Qwen3 run (learn_data.json, no backend calls),
// then links into the live demos.
// The figures, data and text are the walkthrough's own; only the class and id names
// (learn-*) and the scroll container (the Learn pane, not the window) were adapted.

// Called from index.js on DOMContentLoaded
export const init_learn = async () => {
    const response = await fetch("learn_data.json");
    build_walkthrough(await response.json());
};

const build_walkthrough = (D) => {
const L = D.n_layers, T = D.tokens, N = T.length, LAST = N - 1, H = D.cfg.heads;
const NS = "http://www.w3.org/2000/svg";
const REDUCE = matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ---------- helpers ---------- */
function s(tag, attrs, ...kids) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
  kids.flat().forEach(k => k != null && e.append(k));
  return e;
}
function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const k in attrs || {}) {
    if (k === "class") e.className = attrs[k];
    else if (k === "html") e.innerHTML = attrs[k];
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), attrs[k]);
    else e.setAttribute(k, attrs[k]);
  }
  kids.flat().forEach(k => k != null && e.append(k));
  return e;
}
const $ = id => document.getElementById(id);
const esc = t => t.replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
const pct = (p, d = 1) => (p * 100).toFixed(d) + "%";
const num = n => n.toLocaleString("en-US");
const vis = t => t.replace(/^ /, "·");
const wait = ms => new Promise(r => setTimeout(r, ms));
function tok(text) {
  const e = h("code", { class: "learn-token" });
  if (text.startsWith(" ")) e.append(h("span", { class: "learn-space-mark" }, "·"), text.slice(1)); else e.append(text);
  return e;
}
const tokHTML = t => tok(t).outerHTML;
const mix = (v, lo, hi) => `color-mix(in oklab, var(${hi}) ${(Math.max(0, Math.min(1, v)) * 100).toFixed(1)}%, var(${lo}))`;
const seq = v => mix(v, "--seq-lo", "--seq-hi");

const tip = $("learn-tip");
function showTip(evt, html) {
  tip.innerHTML = html; tip.style.opacity = 1;
  const r = tip.getBoundingClientRect();
  let x = evt.clientX + 14, y = evt.clientY + 14;
  if (x + r.width > innerWidth - 8) x = evt.clientX - r.width - 14;
  if (y + r.height > innerHeight - 8) y = evt.clientY - r.height - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => { tip.style.opacity = 0; };

function chips(labels, current, onPick, disabled) {
  const box = h("span", { class: "learn-chips" });
  labels.forEach((label, i) => {
    const b = h("button", { class: "learn-chip", type: "button", "aria-pressed": String(i === current), onclick: () => onPick(i) }, vis(label));
    if (disabled && disabled(i)) b.disabled = true;
    box.append(b);
  });
  return box;
}
function segs(options, current, onPick) {
  return h("span", { class: "learn-segmented" }, options.map(([k, label]) =>
    h("button", { type: "button", "aria-pressed": String(k === current), onclick: () => onPick(k) }, label)));
}
function slider(label, min, max, value, onInput) {
  const out = h("output", {}, String(value));
  const input = h("input", { type: "range", min, max, step: 1, value, "aria-label": label,
    oninput: e => { out.textContent = e.target.value; onInput(+e.target.value); } });
  const wrap = h("label", {}, label + " ", input, " ", out);
  wrap.set = v => { input.value = v; out.textContent = v; };
  return wrap;
}
/* bars that keep their elements, so widths animate */
function barList(n) {
  const box = h("div", { class: "learn-bars" }), rows = [];
  for (let i = 0; i < n; i++) {
    const lab = h("span"), fill = h("span", { class: "learn-bar-fill" }), base = h("span", { class: "learn-bar-base", hidden: "" }), val = h("span", { class: "learn-bar-value" });
    box.append(lab, h("span", { class: "learn-bar-track" }, fill, base), val);
    rows.push({ lab, fill, base, val });
  }
  return { el: box, set(data, max) {
    const m = max || Math.max(...data.map(d => d.v), 1e-9);
    data.forEach((d, i) => {
      const r = rows[i];
      r.lab.replaceChildren(d.label); r.fill.className = "learn-bar-fill " + (d.cls || ""); r.fill.style.setProperty("--w", (d.v / m * 100).toFixed(2) + "%"); r.val.textContent = d.text;
      r.base.hidden = d.base == null;
      if (d.base != null) r.base.style.left = `calc(${(d.base / m * 100).toFixed(2)}% - 1px)`;
    });
  } };
}
function table(head, rows, right) {
  const t = h("table", { class: "learn-data-table" });
  t.append(h("thead", {}, h("tr", {}, head.map((c, i) => h("th", { class: right && right.includes(i) ? "learn-right" : "" }, c)))));
  t.append(h("tbody", {}, rows.map(r => h("tr", {}, r.map((c, i) => h("td", { class: right && right.includes(i) ? "learn-right" : "" }, c))))));
  return h("div", { class: "learn-scroll" }, t);
}
/* Token id of a token text in this run (learn_data.json token_ids: Qwen3 tokenizer) */
const tid = t => D.token_ids[t];
/* Every backend response ends with compute_seconds; the saved run has no timing */
const SECS = "@compute_seconds";
const SECS_TEXT = "…    // server time in seconds, varies by run";
/* What the live demos send instead of the operations shown in Figures 3, 5 and 6 */
const ATTENTION_TAB_NOTE = `The <a href="?tab=attention">Attention</a> tab sends <code>{"operation": "attention_flow", "model", "prompt"}</code>: ` +
  `every reading position at once, with <code>attention_weights</code> (averaged over heads) and <code>attention_flow</code> ` +
  `(weight × size of the value each token passes on), each <code>[block][query][key ≤ query]</code>.`;
const PATCH_TAB_NOTE = `The <a href="?tab=patch">Patching</a> tab sends this <code>patch</code> request, then on a block click ` +
  `<code>{"operation": "patch_detail", …, "layer"}</code>: the logit lens of the original and patched target runs, ` +
  `how far each state moved, and the patched run's <code>attention_flow</code>.`;
const asJSON = v =>(typeof v === "string" ? v : JSON.stringify(v, null, 2)).replaceAll(`"${SECS}"`, SECS_TEXT);

/* request / response: one value, or an array of them for a figure built from several calls.
   note: html shown under the run command (e.g. which operation the live demo sends). */
function devView(host, file, code, note) {
  const req = h("pre"), resp = h("pre"), tbl = h("div");
  host.append(h("details", { class: "learn-dev" }, h("summary", {}, "Developer view"),
    h("div", { class: "learn-dev-grid" },
      h("div", {}, h("h4", {}, "Request"), req,
        h("p", { html: "Run: <code>python -m backend.main --request request.json</code>" }),
        note ? h("p", { class: "learn-note", html: note }) : null,
        h("h4", {}, "Backend code · " + file), h("pre", {}, code)),
      h("div", {}, h("h4", {}, "Response (excerpt)"), resp, h("h4", {}, "Data in this figure"), tbl))));
  const show = v => (Array.isArray(v) ? v : [v]).map(asJSON).join("\n\n");
  return { set(request, response, tableNode) {
    req.textContent = show(request);
    resp.textContent = show(response);
    tbl.replaceChildren(tableNode);
  } };
}
function arrow(x1, y1, x2, y2, attrs) {
  const a = Math.atan2(y2 - y1, x2 - x1), n = 8;
  const p = (dx, dy) => `${(x2 + dx * Math.cos(a) - dy * Math.sin(a)).toFixed(1)},${(y2 + dx * Math.sin(a) + dy * Math.cos(a)).toFixed(1)}`;
  const color = (attrs && attrs.stroke) || "var(--ink2)";
  return s("g", {},
    s("line", Object.assign({ x1, y1, x2: x2 - 4 * Math.cos(a), y2: y2 - 4 * Math.sin(a), stroke: color, "stroke-width": 1.5, "stroke-linecap": "round" }, attrs)),
    s("polygon", { points: `${p(0, 0)} ${p(-n, -n / 2)} ${p(-n, n / 2)}`, fill: color }));
}
function txt(x, y, str, attrs) { const e = s("text", Object.assign({ x, y, "font-size": 12 }, attrs)); e.textContent = str; return e; }
const X_TICKS = [0, 4, 8, 12, 16, 20, 24, L - 1];

/* play button that sweeps an index, and plays once when the figure first scrolls into view */
function sweeper(figure, count, ms, onStep) {
  const btn = h("button", { class: "learn-play-btn", type: "button" });
  let timer = null, i = 0;
  const label = () => { btn.textContent = timer ? "❚❚ Pause" : "▶ Play"; };
  function stop() { clearInterval(timer); timer = null; label(); }
  function start() {
    stop(); i = 0; onStep(0);
    timer = setInterval(() => { i++; if (i >= count) return stop(); onStep(i); }, ms);
    label();
  }
  btn.addEventListener("click", () => timer ? stop() : start());
  label();
  autoplay(figure, start);
  return { btn, stop };
}
function autoplay(figure, start) {
  if (REDUCE || !("IntersectionObserver" in window)) return;
  const io = new IntersectionObserver(entries => {
    if (entries.some(e => e.isIntersecting)) { io.disconnect(); setTimeout(start, 350); }
  }, { threshold: 0.45 });
  io.observe(figure);
}


/* ---------- top bar: active section, progress ---------- */
(function topbar() {
  const links = [...document.querySelectorAll(".learn-nav-group a")];
  const pane = $("learn-content");                            // the Learn pane scrolls, not the window
  const io = new IntersectionObserver(entries => entries.forEach(e => {
    if (e.isIntersecting) links.forEach(a => a.setAttribute("aria-current", String(a.getAttribute("href") === "#" + e.target.id)));
  }), { root: pane, rootMargin: "-45% 0px -50% 0px" });
  document.querySelectorAll("section.learn-section").forEach(sec => io.observe(sec));
  const bar = $("learn-progress");
  pane.addEventListener("scroll", () => {
    const max = pane.scrollHeight - pane.clientHeight;
    bar.style.width = (max > 0 ? pane.scrollTop / max * 100 : 0) + "%";
  }, { passive: true });
})();

/* ---------- hero preview ---------- */
(function hero() {
  const toks = $("learn-hero-tokens");
  T.forEach((t, i) => { const c = tok(t.text); c.style.setProperty("--i", i); toks.append(c); });
  toks.append(h("span", { class: "learn-question" }, "?"));
  const wave = $("learn-hero-wave");
  for (let i = 0; i < L; i++) { const b = h("i"); b.style.setProperty("--i", i); wave.append(b); }
  const bars = barList(3);
  $("learn-hero-bars").append(bars.el);
  bars.set(D.lens[LAST][L - 1].top.slice(0, 3).map(([t, p], i) => ({ label: tok(t), v: p, cls: i === 0 ? "learn-emphasis" : "", text: pct(p) })));
})();

/* ---------- Figure 1: pipeline ---------- */
(function fig1() {
  const ICON = {
    text: '<path d="M4 6h12M4 10h12M4 14h8"/>',
    split: '<rect x="2.5" y="6" width="4" height="8" rx="1"/><rect x="8" y="6" width="4" height="8" rx="1"/><rect x="13.5" y="6" width="4" height="8" rx="1"/>',
    vector: '<rect x="7.5" y="2.5" width="5" height="15" rx="1"/><path d="M7.5 6.5h5M7.5 10h5M7.5 13.5h5"/>',
    layers: '<path d="M10 3l7 3.5-7 3.5-7-3.5z"/><path d="M3 10l7 3.5 7-3.5M3 13.5L10 17l7-3.5"/>',
    norm: '<path d="M3 15c3 0 3-10 7-10s4 10 7 10"/>',
    scores: '<path d="M4 5h3M4 10h9M4 15h6M16 4v12"/>',
    bars: '<path d="M4 16V9M8.5 16V4M13 16v-5M17.5 16v-3"/>',
  };
  const final = D.lens[LAST][L - 1];
  const stag = (node, i) => { node.style.setProperty("--i", i); return node; };
  const vecRow = hl => h("div", { class: "learn-row learn-stagger" }, T.map((t, i) =>
    stag(h("div", { class: "learn-column" }, tok(t.text), h("span", { class: "learn-arrow" }, "↓"), h("div", { class: "learn-vector" + (hl && i === LAST ? " learn-highlight" : "") })), i)));
  const stages = [
    { name: "Text", icon: "text", title: "The prompt", text: "The model receives a string.",
      body: () => h("div", { class: "learn-quote learn-stagger" }, h("span", {}, "“" + D.prompt + "”")) },
    { name: "Tokenizer", icon: "split", title: "Text becomes tokens", text: `${N} tokens, each with an ID in a vocabulary of ${num(D.cfg.vocab)}.`,
      body: () => h("div", { class: "learn-row learn-stagger" }, T.map((t, i) => stag(h("div", { class: "learn-column" }, tok(t.text), h("span", {}, "ID " + t.id)), i))) },
    { name: "Embedding", icon: "vector", title: "Each token becomes a vector", text: `One vector of ${num(D.cfg.hidden)} numbers per position.`, body: () => vecRow(false) },
    { name: `${L} blocks`, icon: "layers", title: `${L} blocks update the vectors`, text: "Each block takes one vector per position and returns one vector per position.",
      body: () => h("div", {}, h("div", { class: "learn-blocks" }, Array.from({ length: L }, (_, i) => stag(h("span", {}, String(i)), i))),
        h("div", { class: "learn-inblock" }, "inside every block", h("b", {}, "attention"), "→", h("b", {}, "MLP"))) },
    { name: "Final norm", icon: "norm", title: "Final normalization", text: "Each vector is rescaled. Only the last position is needed to continue the prompt.", body: () => vecRow(true) },
    { name: "Unembedding", icon: "scores", title: "One score per vocabulary token", text: `${num(D.cfg.hidden)} numbers become ${num(D.cfg.vocab)} scores, the logits.`,
      body: () => h("div", { class: "learn-row learn-stagger", style: "align-items:center" }, stag(h("div", { class: "learn-column" }, h("div", { class: "learn-vector learn-highlight" }), h("span", {}, num(D.cfg.hidden))), 0),
        stag(h("span", { class: "learn-arrow" }, "→"), 2), stag(h("div", { class: "learn-column" }, h("div", { class: "learn-vector", style: "width:220px" }), h("span", {}, num(D.cfg.vocab) + " logits")), 4)) },
    { name: "Softmax", icon: "bars", title: "Scores become probabilities", text: "The five most likely next tokens.",
      body: () => { const b = barList(5); b.el.style.maxWidth = "560px";
        const rows = final.top.map(([t, p], i) => ({ label: tok(t), v: p, cls: i === 0 ? "learn-emphasis" : "", text: pct(p) }));
        b.set(rows.map(r => Object.assign({}, r, { v: 0 }))); requestAnimationFrame(() => requestAnimationFrame(() => b.set(rows)));
        return b.el; } },
  ];
  const host = $("learn-fig1-body"), fillbar = h("span", { class: "learn-pipeline-fill" }), pipe = h("div", { class: "learn-pipeline", role: "group", "aria-label": "Stages of the model" }, fillbar);
  const detail = h("div", { class: "learn-stage-detail", "aria-live": "polite" });
  const buttons = stages.map((st, i) => h("button", { class: "learn-stage", type: "button", onclick: () => { sw.stop(); pick(i); },
    html: `<span class="learn-stage-dot"><svg class="learn-icon" viewBox="0 0 20 20" aria-hidden="true">${ICON[st.icon]}</svg></span>${esc(st.name)}` }));
  pipe.append(...buttons);
  function pick(i) {
    buttons.forEach((b, j) => { b.setAttribute("aria-pressed", String(j === i)); b.classList.toggle("learn-done", j < i); });
    fillbar.style.width = `calc(${i} / 6 * (100% - 100% / 7))`;
    detail.replaceChildren(h("h4", {}, stages[i].title), h("p", {}, stages[i].text), stages[i].body());
  }
  const sw = sweeper($("learn-fig1"), stages.length, 2000, pick);
  const preds = h("div", { class: "learn-predictions" }, T.map((t, i) => {
    const cell = D.lens[i][L - 1], [top, p] = cell.top[0], ok = top === cell.ref[0];
    return h("div", { class: "learn-prediction" + (i === LAST ? " learn-last" : "") }, tok(t.text), h("span", { class: "learn-arrow" }, "↓"), tok(top), h("span", { class: "learn-prediction-prob" }, pct(p)),
      h("span", { class: "learn-prediction-check" }, i === LAST ? "continues the prompt" : ok ? "✓ correct" : h("span", {}, "✗ actual ", tok(cell.ref[0]))));
  }));
  host.append(h("div", { class: "learn-controls" }, sw.btn, h("span", { class: "learn-label" }, "or pick a stage")), pipe, detail,
    h("div", { class: "learn-divider" }, h("p", { class: "learn-caption" }, "Every position predicts the token after it"),
      h("p", { class: "learn-prose" }, "To continue the prompt, use the last position. Its prefix includes every token in the input."), preds));
  pick(0);

  const dev = devView($("learn-fig1-dev"), "backend/model.py",
`def last_prediction(self, output):
    logits = output.logits[0, -1].float()
    probabilities = logits.softmax(dim=-1)
    token_id = logits.argmax().item()
    return {
        "token_id": token_id,
        "text": self.resource.tokenizer.decode([token_id], clean_up_tokenization_spaces=False),
        "probability": probabilities[token_id].item(),
    }, probabilities`);
  dev.set({ operation: "predict", model: "qwen3", prompt: D.prompt },
    { model: "qwen3", prompt: D.prompt, tokens: T.map((t, i) => ({ position: i, token_id: t.id, text: t.text })),
      top1: { token_id: tid(D.predict[0]), text: D.predict[0], probability: D.predict[1] }, compute_seconds: SECS },
    table(["Position", "Token", "Top prediction", "Probability", "Actual next token", "Its rank"],
      T.map((t, i) => { const c = D.lens[i][L - 1]; return [String(i), tok(t.text), tok(c.top[0][0]), pct(c.top[0][1]), tok(c.ref[0]), num(c.ref[1])]; }), [0, 3, 5]));
})();

/* ---------- Figure 2: residual stream ---------- */
(function fig2() {
  const host = $("learn-fig2-body");
  const svg = s("svg", { viewBox: "0 0 760 292", role: "img", "aria-label": "One Transformer block: attention and the MLP each add an update to the residual stream" });
  const box = (x, y, w, hgt, label, sub) => s("g", {},
    s("rect", { x, y, width: w, height: hgt, rx: 10, fill: "var(--tint)", stroke: "var(--s1)", "stroke-width": 1.5 }),
    txt(x + w / 2, y + hgt / 2 - 3, label, { "text-anchor": "middle", "font-size": 15, "font-weight": 600 }),
    txt(x + w / 2, y + hgt / 2 + 15, sub, { "text-anchor": "middle", class: "learn-muted", "font-size": 11.5 }));
  const plus = x => s("g", {}, s("circle", { cx: x, cy: 90, r: 13, fill: "var(--surface)", stroke: "var(--ink)", "stroke-width": 1.5 }),
    s("path", { d: `M${x - 6},90H${x + 6}M${x},84V96`, stroke: "var(--ink)", "stroke-width": 1.5 }));
  const node = (x, label) => s("g", {}, s("circle", { cx: x, cy: 90, r: 5, fill: "var(--ink)" }), txt(x, 62, label, { "text-anchor": "middle", "font-size": 17 }));
  const stream = (x1, x2) => s("line", { x1, y1: 90, x2, y2: 90, stroke: "var(--ink)", "stroke-width": 3.5, "stroke-linecap": "round" });
  const wire = d => s("path", { d, fill: "none", stroke: "var(--ink2)", "stroke-width": 1.5 });
  const g1 = s("g", {}, stream(30, 287), node(80, "hₜ"), txt(30, 24, "residual stream at ·is", { class: "learn-muted", "font-size": 12.5 }));
  const reads = s("g", {});
  T.forEach((t, i) => { const x = 150 + i * 32; reads.append(s("line", { x1: x, y1: 258, x2: x, y2: 230, stroke: "var(--axis)", "stroke-width": 1.5 })); });
  reads.append(txt(214, 276, "The · capital · of · France · is", { "text-anchor": "middle", class: "learn-muted learn-mono", "font-size": 11 }));
  const g2 = s("g", {}, wire("M120,90V200H140"), box(140, 172, 148, 56, "Attention", "reads other positions"), reads,
    wire("M288,200H300"), arrow(300, 200, 300, 105), txt(310, 158, "+ aₜ", { "font-size": 16, "font-weight": 600 }),
    stream(313, 577), plus(300), node(400, "uₜ = hₜ + aₜ"));
  const g3 = s("g", {}, wire("M440,90V200H452"), box(452, 172, 126, 56, "MLP", "this position only"),
    wire("M578,200H590"), arrow(590, 200, 590, 105), txt(600, 158, "+ mₜ", { "font-size": 16, "font-weight": 600 }),
    stream(603, 715), plus(590), node(672, "h′ₜ = uₜ + mₜ"), arrow(715, 90, 740, 90, { stroke: "var(--ink)", "stroke-width": 3.5 }));
  const packets = s("g", {});
  svg.append(g1, g2, g3, packets);
  const captions = ["The block starts with the state the previous block left here.", "Attention reads other positions and adds its update.", "The MLP reads the updated state and adds its own update."];
  const caption = h("p", { class: "learn-readout", "aria-live": "polite" });
  let step = 0, run = 0;
  const stepSeg = h("span");
  function pick(i) {
    step = i;
    [g1, g2, g3].forEach((g, j) => { g.style.transition = "opacity .4s"; g.style.opacity = j <= i ? 1 : 0.15; });
    stepSeg.replaceChildren(segs([[0, "1 · Input"], [1, "2 · Attention writes"], [2, "3 · MLP writes"]], i, k => { run++; label(false); pick(k); }));
    caption.textContent = captions[i];
  }
  function fly(points, ms) {                                 // a dot travels along a polyline
    const id = run, dot = s("circle", { r: 6.5, fill: "var(--s1)", stroke: "var(--surface)", "stroke-width": 2 });
    const lens = points.slice(1).map((p, i) => Math.hypot(p[0] - points[i][0], p[1] - points[i][1])), total = lens.reduce((a, b) => a + b, 0);
    packets.append(dot);
    return new Promise(resolve => {
      const t0 = performance.now();
      (function frame(now) {
        const t = Math.min(1, (now - t0) / ms); let d = t * total, k = 0;
        while (k < lens.length - 1 && d > lens[k]) { d -= lens[k]; k++; }
        const f = lens[k] ? d / lens[k] : 0;
        dot.setAttribute("cx", points[k][0] + (points[k + 1][0] - points[k][0]) * f);
        dot.setAttribute("cy", points[k][1] + (points[k + 1][1] - points[k][1]) * f);
        if (t < 1 && id === run) requestAnimationFrame(frame); else { dot.remove(); resolve(); }
      })(t0);
    });
  }
  const btn = h("button", { class: "learn-play-btn", type: "button" });
  const label = playing => { btn.textContent = playing ? "❚❚ Pause" : "▶ Play"; btn.dataset.on = playing ? "1" : ""; };
  async function play() {
    const id = ++run; label(true);
    pick(0); await fly([[30, 90], [287, 90]], 900); if (id !== run) return;
    pick(1); await fly([[120, 90], [120, 200], [140, 200]], 700); if (id !== run) return;
    await fly([[288, 200], [300, 200], [300, 103]], 700); if (id !== run) return;
    await fly([[313, 90], [577, 90]], 800); if (id !== run) return;
    pick(2); await fly([[440, 90], [440, 200], [452, 200]], 700); if (id !== run) return;
    await fly([[578, 200], [590, 200], [590, 103]], 700); if (id !== run) return;
    await fly([[603, 90], [738, 90]], 600); if (id !== run) return;
    await spin(id); if (id === run) label(false);
  }
  btn.addEventListener("click", () => { if (btn.dataset.on) { run++; label(false); } else play(); });
  label(false);

  /* toy: writing = adding a vector */
  const O = [56, 150], S = 66, hv = [1.3, 0.9];
  const P = v => [O[0] + v[0] * S, O[1] - v[1] * S];
  const toy = s("svg", { viewBox: "0 0 360 196", role: "img", "aria-label": "Toy two-dimensional picture of adding an update vector to a state" });
  const dyn = s("g", {});
  toy.append(arrow(16, O[1], 344, O[1], { stroke: "var(--axis)", "stroke-width": 2 }),
    txt(344, O[1] + 22, "direction that favours one token", { "text-anchor": "end", class: "learn-muted", "font-size": 11.5 }), dyn);
  const comp = barList(2), verdict = h("p", { class: "learn-readout", "aria-live": "polite" });
  function draw(deg) {
    const a = [Math.cos(deg * Math.PI / 180), Math.sin(deg * Math.PI / 180)], r = [hv[0] + a[0], hv[1] + a[1]];
    const ph = P(hv), pr = P(r), change = r[0] - hv[0];
    dyn.replaceChildren(
      s("line", { x1: pr[0], y1: pr[1], x2: pr[0], y2: O[1], stroke: "var(--axis)", "stroke-width": 1 }),
      s("line", { x1: ph[0], y1: ph[1], x2: ph[0], y2: O[1], stroke: "var(--axis)", "stroke-width": 1 }),
      arrow(O[0], O[1], pr[0], pr[1], { stroke: "var(--ink2)", "stroke-width": 1.5 }),
      arrow(O[0], O[1], ph[0], ph[1], { stroke: "var(--ink)", "stroke-width": 2.5 }),
      arrow(ph[0], ph[1], pr[0], pr[1], { stroke: "var(--s1)", "stroke-width": 2.5 }),
      s("circle", { cx: ph[0], cy: O[1], r: 4.5, fill: "var(--surface)", stroke: "var(--ink)", "stroke-width": 1.5 }),
      s("circle", { cx: pr[0], cy: O[1], r: 4.5, fill: "var(--s1)", stroke: "var(--surface)", "stroke-width": 2 }));
    comp.set([{ label: "before", v: hv[0], text: hv[0].toFixed(2) }, { label: "after", v: r[0], cls: "learn-emphasis", text: r[0].toFixed(2) }], 2.4);
    verdict.innerHTML = Math.abs(change) < 0.05 ? "Barely changed." : change > 0 ? "The update <strong>reinforces</strong> this direction." : "The update <strong>partly cancels</strong> this direction.";
  }
  const sl = slider("Turn the update", 0, 355, 330, v => { run++; label(false); draw(v); });
  sl.querySelector("input").step = 5;
  function spin(id) {                                         // one full turn of the update vector
    return new Promise(resolve => {
      const t0 = performance.now();
      (function frame(now) {
        const t = Math.min(1, (now - t0) / 5000), deg = Math.round((330 + 360 * t) % 360 / 5) * 5 % 360;
        sl.set(deg); draw(deg);
        if (t < 1 && id === run) requestAnimationFrame(frame); else resolve();
      })(t0);
    });
  }
  host.append(h("div", { class: "learn-controls" }, btn, stepSeg), svg, caption,
    h("div", { class: "learn-divider" }, h("p", { class: "learn-caption" }, "Adding one update in 2-D"),
      h("p", { class: "learn-prose" }, "Look at one plus sign in the block above. These two-dimensional arrows illustrate that addition with invented coordinates. The bars track only the horizontal component."),
      h("div", { class: "learn-toy" },
        h("div", {}, toy, h("div", { class: "learn-legend", html: '<span><i style="background:var(--ink)"></i>state</span><span><i style="background:var(--s1)"></i>update</span><span><i style="background:var(--ink2)"></i>sum</span>' })),
        h("div", {}, h("div", { class: "learn-controls", style: "margin:0 0 14px" }, sl), h("p", { class: "learn-caption" }, "Component along the marked direction"), comp.el, verdict))));
  pick(0); draw(330);
  autoplay($("learn-fig2"), play);
})();

/* ---------- Figure 3: attention ---------- */
const bestFrance = (() => {
  let best = { w: -1 };
  D.attn[LAST].forEach((heads, l) => heads.forEach((w, hd) => { if (w[3] > best.w) best = { w: w[3], l, hd }; }));
  return best;
})();
(function fig3() {
  const host = $("learn-fig3-body");
  const st = { q: LAST, l: bestFrance.l, hd: 0, src: 3 };
  const X = i => 70 + i * 115;
  const view = s("svg", { viewBox: "0 0 600 250", role: "img", "aria-label": "Attention weights from the reading position to each token" });
  const heat = s("svg", { viewBox: "0 0 560 300", role: "img", "aria-label": "Heatmap of attention weight by block and head" });
  const cells = s("g", {}), ring = s("rect", { rx: 3, fill: "none", stroke: "var(--ink)", "stroke-width": 2, "pointer-events": "none" });
  const eq = h("p", { class: "learn-equation" }), heatCap = h("p", { class: "learn-caption learn-plain" }), qBox = h("span"), srcBox = h("span");
  const sw = sweeper($("learn-fig3"), H, 750, hd => { st.hd = hd; update(); });
  const sBlock = slider("Block", 0, L - 1, st.l, v => { sw.stop(); st.l = v; update(); });
  const sHead = slider("Head", 0, H - 1, st.hd, v => { sw.stop(); st.hd = v; update(); });
  const dev = devView($("learn-fig3-dev"), "backend/attention.py",
`output, _ = engine.forward(input_ids, output_attentions=True)
return {
    "model": engine.resource.model,
    "query_position": query_position,
    "tokens": tokens,
    "weights": [layer[0, :, query_position, :].tolist() for layer in output.attentions],
    "compute_seconds": perf_counter() - start,
}`, ATTENTION_TAB_NOTE);
  host.append(h("div", { class: "learn-controls" }, sw.btn, h("span", {}, h("span", { class: "learn-label" }, "Reading position "), qBox), sBlock, sHead),
    h("div", { class: "learn-split learn-even" },
      h("div", {}, h("p", { class: "learn-caption" }, "One head: where it reads from"), view, eq),
      h("div", {}, heatCap, heat, h("div", { class: "learn-controls", style: "margin:8px 0 0" }, h("span", {}, h("span", { class: "learn-label" }, "Weight on "), srcBox),
        h("span", { class: "learn-label" }, "0", h("span", { class: "learn-ramp" }), "1")))));

  const cw = 18, ch = 15, x0 = 40, y0 = 4;
  let arcs = [], wbars = [], wvals = [], head = null;
  function build() {                                          // everything that depends on the reading position
    if (st.src > st.q) st.src = st.q;
    qBox.replaceChildren(chips(T.map(t => t.text), st.q, i => { sw.stop(); st.q = i; build(); }));
    view.replaceChildren(); arcs = []; wbars = []; wvals = [];
    head = txt(4, 18, "", { "font-size": 14, "font-weight": 600 }); view.append(head);
    T.forEach((t, i) => {
      const masked = i > st.q, x = X(i), d = st.q - i;
      if (!masked) {
        const path = d === 0 ? `M${x - 12},152C${x - 34},108 ${x + 34},108 ${x + 12},152` : `M${X(st.q) - 6},152Q${(X(st.q) + x) / 2},${152 - (34 + 30 * d)} ${x + 6},152`;
        const arc = s("path", { d: path, fill: "none", stroke: "var(--s1)", "stroke-linecap": "round", class: "learn-arc" });
        view.append(arc); arcs[i] = arc;
        const bar = s("rect", { x: x - 40, y: 218, height: 7, rx: 3.5, fill: "var(--s1)", class: "learn-weight-bar" });
        wbars[i] = bar; wvals[i] = txt(x, 208, "", { "text-anchor": "middle", "font-size": 14, "font-weight": 600 });
        view.append(s("rect", { x: x - 40, y: 218, width: 80, height: 7, rx: 3.5, fill: "var(--grid)" }), bar, wvals[i]);
      } else view.append(txt(x, 208, "masked", { "text-anchor": "middle", class: "learn-muted", "font-size": 11.5 }));
      if (i === st.q) view.append(s("rect", { x: x - 44, y: 160, width: 88, height: 28, rx: 7, fill: "var(--tint)", stroke: "var(--s1)", "stroke-width": 1.5 }));
      view.append(txt(x, 179, vis(t.text), { "text-anchor": "middle", "font-size": 15, class: "learn-mono", "fill-opacity": masked ? 0.35 : 1 }));
    });
    view.append(txt(X(st.q), 244, "reads from here", { "text-anchor": "middle", class: "learn-muted", "font-size": 11.5 }));
    buildHeat(); update();
  }
  function buildHeat() {
    srcBox.replaceChildren(chips(T.map(t => t.text), st.src, i => { st.src = i; buildHeat(); }, i => i > st.q));
    heatCap.textContent = `All ${L * H} heads: weight from ${vis(T[st.q].text)} to ${vis(T[st.src].text)}`;
    cells.replaceChildren();
    for (let l = 0; l < L; l++) for (let hd = 0; hd < H; hd++) {
      const v = D.attn[st.q][l][hd][st.src];
      const r = s("rect", { x: x0 + l * cw, y: y0 + hd * ch, width: cw - 2, height: ch - 2, rx: 2, fill: seq(v), style: "cursor:pointer" });
      r.addEventListener("mousemove", e => showTip(e, `Block ${l}, head ${hd}<br>${esc(vis(T[st.q].text))} reads ${esc(vis(T[st.src].text))}: <b>${v.toFixed(3)}</b>`));
      r.addEventListener("mouseleave", hideTip);
      r.addEventListener("click", () => { sw.stop(); st.l = l; st.hd = hd; update(); });
      cells.append(r);
    }
  }
  heat.append(cells, ring);
  X_TICKS.forEach(l => heat.append(txt(x0 + l * cw + (cw - 2) / 2, y0 + H * ch + 14, String(l), { "text-anchor": "middle", class: "learn-muted", "font-size": 11 })));
  [0, 5, 10, 15].forEach(hd => heat.append(txt(x0 - 8, y0 + hd * ch + 10, String(hd), { "text-anchor": "end", class: "learn-muted", "font-size": 11 })));
  heat.append(txt(x0 + L * cw / 2, y0 + H * ch + 32, "Block", { "text-anchor": "middle", class: "learn-muted" }),
    s("text", { x: 10, y: y0 + H * ch / 2, "text-anchor": "middle", "font-size": 12, class: "learn-muted", transform: `rotate(-90 10 ${y0 + H * ch / 2})` }, "Head"));

  function update() {                                         // block or head changed: arcs and bars animate
    const w = D.attn[st.q][st.l][st.hd];
    sBlock.set(st.l); sHead.set(st.hd);
    head.textContent = `Block ${st.l} · head ${st.hd}`;
    for (let i = 0; i <= st.q; i++) {
      arcs[i].style.strokeWidth = (1 + w[i] * 16).toFixed(1) + "px"; arcs[i].style.strokeOpacity = (0.2 + 0.8 * w[i]).toFixed(2);
      wbars[i].style.width = Math.max(2, 80 * w[i]).toFixed(1) + "px"; wvals[i].textContent = w[i].toFixed(2);
    }
    ring.setAttribute("x", x0 + st.l * cw - 2); ring.setAttribute("y", y0 + st.hd * ch - 2); ring.setAttribute("width", cw + 2); ring.setAttribute("height", ch + 2);
    eq.innerHTML = `<span class="learn-math">z</span> = ` + T.slice(0, st.q + 1).map((t, i) => `${w[i].toFixed(2)}·<span class="learn-math">v</span>(${tokHTML(t.text)})`).join(" + ");
    dev.set({ operation: "attention", model: "qwen3", prompt: D.prompt, query_position: st.q },
      `{\n  "model": "qwen3",\n  "query_position": ${st.q},\n  "tokens": [ … ${N} × {"position", "token_id", "text"} … ],\n  "weights": [            // ${L} blocks × ${H} heads × ${N} positions\n    …\n    [                     // block ${st.l}\n      …\n      ${JSON.stringify(w)},   // head ${st.hd}\n      …\n    ],\n    …\n  ],\n  "compute_seconds": ${SECS_TEXT}\n}`,
      table(["Head (block " + st.l + ")", ...T.map(t => vis(t.text))], D.attn[st.q][st.l].map((row, hd) => [String(hd), ...row.map((v, i) => i > st.q ? "masked" : v.toFixed(3))]), [0, 1, 2, 3, 4, 5]));
  }
  build();
})();

/* ---------- line-chart frame shared by Figures 4 and 6 ---------- */
function frame(svg, o) {
  const xOf = l => o.x + l * o.w / (L - 1);
  o.ticks.forEach(t => {
    const y = o.yOf(t.v);
    svg.append(s("line", { x1: o.x, y1: y, x2: o.x + o.w, y2: y, stroke: t.base ? "var(--axis)" : "var(--grid)", "stroke-width": 1 }),
      txt(o.x - 8, y + 4, t.label, { "text-anchor": "end", class: "learn-muted", "font-size": 11 }));
  });
  if (o.xlabel) {
    X_TICKS.forEach(l => svg.append(txt(xOf(l), o.y + o.h + 16, String(l), { "text-anchor": "middle", class: "learn-muted", "font-size": 11 })));
    svg.append(txt(o.x + o.w / 2, o.y + o.h + 34, o.xlabel, { "text-anchor": "middle", class: "learn-muted" }));
  }
  return xOf;
}
const linePath = pts => "M" + pts.map(p => p[0].toFixed(1) + "," + p[1].toFixed(1)).join("L");
function series(svg, pts, upTo, color) {                     // faint full line, solid up to the selected block
  svg.append(s("path", { d: linePath(pts), fill: "none", stroke: color, "stroke-width": 2, "stroke-opacity": 0.22, "stroke-linejoin": "round" }),
    s("path", { d: linePath(pts.slice(0, upTo + 1).concat(upTo === 0 ? [pts[0]] : [])), fill: "none", stroke: color, "stroke-width": 2.5, "stroke-linejoin": "round", "stroke-linecap": "round" }),
    s("circle", { cx: pts[upTo][0], cy: pts[upTo][1], r: 5.5, fill: color, stroke: "var(--surface)", "stroke-width": 2 }));
}
function hoverBlocks(svg, vbWidth, area, onBlock, tipOf) {
  const over = s("rect", { x: area.x - 8, y: area.y, width: area.w + 16, height: area.h, fill: "transparent", style: "cursor:crosshair" });
  over.addEventListener("mousemove", e => {
    const box = svg.getBoundingClientRect(), vx = (e.clientX - box.left) * vbWidth / box.width;
    const l = Math.max(0, Math.min(L - 1, Math.round((vx - area.x) / (area.w / (L - 1)))));
    showTip(e, tipOf(l)); onBlock(l);
  });
  over.addEventListener("mouseleave", hideTip);
  svg.append(over);
}

/* ---------- Figure 4: logit lens ---------- */
(function fig4() {
  const host = $("learn-fig4-body");
  const st = { pos: LAST, l: L - 1 };
  const svg = s("svg", { viewBox: "0 0 600 392", role: "img", "aria-label": "Probability and rank of the actual next token after each block" });
  const posBox = h("span"), headline = h("div", { class: "learn-big-output" }), top5 = barList(5), stat = h("p", { class: "learn-readout" });
  const sw = sweeper($("learn-fig4"), L, 330, l => { st.l = l; render(); });
  const sBlock = slider("Block", 0, L - 1, st.l, v => { sw.stop(); st.l = v; render(); });
  const dev = devView($("learn-fig4-dev"), "backend/logit_lens.py",
`_, final_norm, output_head = engine.lens_modules()
...
for layer, hidden in enumerate(block_outputs):
    ...
        logits = output_head(final_norm(chunk)).float()
        probabilities = logits.softmax(dim=-1)
        values, ids = probabilities.topk(top_k, dim=-1)
        ...
            reference = {
                "token_id": token_id, "token": target["text"],
                "rank": 1 + (row > row[token_id]).sum().item(),
                "probability": probabilities[offset, token_id].item(),
            }`);
  host.append(h("div", { class: "learn-controls" }, sw.btn, sBlock, h("span", {}, h("span", { class: "learn-label" }, "Position "), posBox)),
    h("div", { class: "learn-split" }, svg, h("div", {}, headline, top5.el, stat)));

  const A = { x: 52, y: 26, w: 500, h: 180 }, B = { x: 52, y: 262, w: 500, h: 84 };
  const logMax = Math.log10(D.cfg.vocab);
  const yP = p => A.y + A.h * (1 - p), yR = r => B.y + B.h * (Math.log10(r) / logMax);
  let lastTop = null;
  function render() {
    const cells = D.lens[st.pos], ref = cells[0].ref[0], here = cells[st.l];
    posBox.replaceChildren(chips(T.map(t => t.text), st.pos, i => { sw.stop(); st.pos = i; render(); }));
    sBlock.set(st.l);
    svg.replaceChildren();
    svg.append(txt(A.x, 14, `Probability of ${vis(ref)}`, { "font-size": 12.5, "font-weight": 600 }),
      txt(B.x, B.y - 14, `Rank of ${vis(ref)} among ${num(D.cfg.vocab)} tokens (1 = top, log scale)`, { "font-size": 12.5, "font-weight": 600 }));
    const xOf = frame(svg, Object.assign({}, A, { yOf: yP, ticks: [0, .25, .5, .75, 1].map(v => ({ v, label: pct(v, 0), base: v === 0 })) }));
    frame(svg, Object.assign({}, B, { yOf: yR, xlabel: "Block", ticks: [1, 10, 100, 1000, 10000, 100000].map(v => ({ v, label: v >= 1000 ? v / 1000 + "k" : String(v), base: v === 1 })) }));
    svg.append(s("line", { x1: xOf(st.l), y1: A.y, x2: xOf(st.l), y2: B.y + B.h, stroke: "var(--axis)", "stroke-width": 1 }));
    const pp = cells.map((c, l) => [xOf(l), yP(c.ref[2])]), rp = cells.map((c, l) => [xOf(l), yR(c.ref[1])]);
    series(svg, pp, st.l, "var(--s1)"); series(svg, rp, st.l, "var(--s1)");
    svg.append(txt(pp[st.l][0] + (st.l > L - 5 ? -10 : 10), pp[st.l][1] - 10, pct(here.ref[2]), { "text-anchor": st.l > L - 5 ? "end" : "start", "font-size": 13, "font-weight": 600 }));
    hoverBlocks(svg, 600, { x: A.x, y: A.y, w: A.w, h: B.y + B.h - A.y }, l => { if (l !== st.l) { sw.stop(); st.l = l; render(); } },
      l => `Block ${l}<br>${esc(vis(ref))}: <b>${pct(cells[l].ref[2], 2)}</b>, rank ${num(cells[l].ref[1])}<br>top: ${esc(vis(cells[l].top[0][0]))} ${pct(cells[l].top[0][1])}`);

    const top = here.top[0][0], chip = tok(top);
    if (top !== lastTop && lastTop !== null) chip.classList.add("learn-flash");
    lastTop = top;
    headline.replaceChildren(h("span", { style: "font-size:13px;font-weight:500;color:var(--ink2)" }, `After block ${st.l}, the head says`), chip);
    top5.set(here.top.map(([t, p]) => ({ label: tok(t), v: p, cls: t === ref ? "learn-emphasis" : "", text: pct(p) })), 1);
    stat.innerHTML = `${tokHTML(ref)}: rank <strong>${num(here.ref[1])}</strong>, probability <strong>${pct(here.ref[2], here.ref[2] < 0.001 ? 4 : 1)}</strong>` +
      (st.l === L - 1 ? `<br><span class="learn-note">Last block: the distribution the model actually uses.</span>` : "");

    // The reference token is the next input token, or at the last position the generated one
    const rec = { block_index: st.l, token_position: st.pos, target_token_position: st.pos + 1, generation_step: st.pos === LAST ? 0 : null,
      predictions: here.top.map(([t, p], i) => ({ token_id: tid(t), token: t, probability: p, rank: i + 1 })),
      reference_token: { token_id: tid(here.ref[0]), token: here.ref[0], rank: here.ref[1], probability: here.ref[2] } };
    dev.set({ operation: "logit_lens", model: "qwen3", prompt: D.prompt, top_k: 5, max_new_tokens: 1 },
      `{\n  "model": "qwen3", "method": "logit_lens", "top_k": 5, "n_layers": ${L},\n  "input_token_count": ${N}, "generated_text": ${JSON.stringify(D.generated)},\n` +
      `  "tokens": [ … ${N + 1} × {"position", "token_id", "text", "source", "generation_step"} … ],\n` +
      `  "results": [            // one per (position, block), position-major\n    …\n    ${JSON.stringify(rec, null, 2).replace(/\n/g, "\n    ")},\n    …\n  ],\n  "compute_seconds": ${SECS_TEXT}\n}`,
      table(["Block", "Top token", "Its probability", "Rank of " + vis(ref), "Probability of " + vis(ref)],
        cells.map((c, l) => [String(l), tok(c.top[0][0]), pct(c.top[0][1]), num(c.ref[1]), pct(c.ref[2], 2)]), [0, 2, 3, 4]));
  }
  render();
  const cells = D.lens[LAST];
  const first5 = cells.findIndex(c => c.ref[1] <= 5), first1 = cells.findIndex(c => c.ref[1] === 1);
  let peak = 0; cells.forEach((c, l) => { if (c.ref[2] > cells[peak].ref[2]) peak = l; });
  $("learn-fig4-answer").innerHTML = `Block ${first5} (rank ${cells[first5].ref[1]}, ${pct(cells[first5].ref[2])}); top token from block ${first1}. It does not keep rising: ${pct(cells[peak].ref[2])} after block ${peak}, then ${pct(cells[L - 1].ref[2])} after the last block. ` +
    `Before block ${first5} the probability is near zero while the rank moves from about ${num(cells[0].ref[1])} to ${num(cells[first5 - 1].ref[1])}. A low early rank through the final head does not show that earlier states lack the information.`;
})();

/* ---------- Figure 5: weight versus effect ---------- */
(function fig5() {
  const host = $("learn-fig5-body");
  const st = { mode: "mean", l: bestFrance.l };
  const P3 = D.patch["3"];
  const stat = { mean: (l, i) => D.attn[LAST][l].reduce((a, w) => a + w[i], 0) / H, max: (l, i) => Math.max(...D.attn[LAST][l].map(w => w[i])) };
  const svg = s("svg", { viewBox: "0 0 660 262", role: "img", "aria-label": "Attention weight from the final position to each token by block, above the effect of patching the country position at each block" });
  const cursor = s("rect", { rx: 4, fill: "none", stroke: "var(--ink)", "stroke-width": 2, "pointer-events": "none" }), grid = s("g", {});
  const segBox = h("span"), sideCap = h("p", { class: "learn-caption learn-plain" }), wBars = barList(N), eBars = barList(1), eNote = h("p", { class: "learn-note" });
  const sw = sweeper($("learn-fig5"), L, 300, l => { st.l = l; update(); });
  const sBlock = slider("Block", 0, L - 1, st.l, v => { sw.stop(); st.l = v; update(); });
  const dev = devView($("learn-fig5-dev"), "backend/attention.py and backend/patching.py",
`# attention.py: weights from the final position, for every block and head
"weights": [layer[0, :, query_position, :].tolist() for layer in output.attentions]

# patching.py: probability of the source answer after patching one block
results.append({"block_index": layer, **scores})`, ATTENTION_TAB_NOTE);
  const cw = 19, ch = 26, x0 = 76, y0 = 26, ys = y0 + N * ch + 44;
  svg.append(txt(x0, 14, "Attention weight from ·is to each token", { "font-size": 12.5, "font-weight": 600 }),
    txt(x0, ys - 10, `Probability of ${vis(P3.expected)} after replacing the state at the country position`, { "font-size": 12.5, "font-weight": 600 }), grid, cursor);
  T.forEach((t, i) => svg.append(txt(x0 - 10, y0 + i * ch + 16, vis(t.text), { "text-anchor": "end", "font-size": 13, class: "learn-mono" })));
  svg.append(txt(x0 - 10, ys + 16, "effect", { "text-anchor": "end", "font-size": 13 }));
  X_TICKS.forEach(l => svg.append(txt(x0 + l * cw + (cw - 2) / 2, ys + ch + 14, String(l), { "text-anchor": "middle", class: "learn-muted", "font-size": 11 })));
  svg.append(txt(x0 + L * cw / 2, ys + ch + 32, "Block", { "text-anchor": "middle", class: "learn-muted" }));
  host.append(h("div", { class: "learn-controls" }, sw.btn, sBlock, h("span", {}, h("span", { class: "learn-label" }, "Per block show "), segBox)),
    h("div", { class: "learn-split learn-wide" },
      h("div", {}, svg, h("div", { class: "learn-legend", style: "margin-top:8px" }, h("span", {}, "weight 0", h("span", { class: "learn-ramp" }), "1"), h("span", {}, "probability 0", h("span", { class: "learn-ramp learn-ramp-second" }), "40%"))),
      h("div", {}, sideCap, wBars.el, h("p", { class: "learn-caption learn-plain", style: "margin-top:20px" }, "Replace the country state after this block"), eBars.el, eNote)));

  function build() {
    segBox.replaceChildren(segs([["mean", "average of 16 heads"], ["max", "largest head"]], st.mode, k => { st.mode = k; build(); }));
    grid.replaceChildren();
    for (let l = 0; l < L; l++) {
      T.forEach((t, i) => {
        const v = stat[st.mode](l, i);
        const r = s("rect", { x: x0 + l * cw, y: y0 + i * ch, width: cw - 2, height: ch - 2, rx: 2, fill: seq(v) });
        r.addEventListener("mousemove", e => showTip(e, `Block ${l} → ${esc(vis(t.text))}<br>average of 16 heads: <b>${stat.mean(l, i).toFixed(3)}</b><br>largest head: <b>${stat.max(l, i).toFixed(3)}</b>`));
        r.addEventListener("mouseleave", hideTip); r.addEventListener("click", () => { sw.stop(); st.l = l; update(); });
        grid.append(r);
      });
      const e = P3.res[l][2];
      const r = s("rect", { x: x0 + l * cw, y: ys, width: cw - 2, height: ch - 2, rx: 2, fill: mix(e / 0.4, "--seq2-lo", "--seq2-hi") });
      r.addEventListener("mousemove", ev => showTip(ev, `Patch after block ${l}<br>${esc(vis(P3.expected))}: <b>${pct(e)}</b><br>top token: ${esc(vis(P3.res[l][0]))}`));
      r.addEventListener("mouseleave", hideTip); r.addEventListener("click", () => { sw.stop(); st.l = l; update(); });
      grid.append(r);
    }
    update();
  }
  function update() {
    sBlock.set(st.l);
    cursor.setAttribute("x", x0 + st.l * cw - 3); cursor.setAttribute("y", y0 - 3); cursor.setAttribute("width", cw + 4); cursor.setAttribute("height", ys + ch - y0 + 4);
    sideCap.textContent = `Block ${st.l}: where ·is reads (${st.mode === "mean" ? "average" : "largest head"})`;
    wBars.set(T.map((t, i) => ({ label: tok(t.text), v: stat[st.mode](st.l, i), cls: i === 3 ? "learn-emphasis" : "", text: stat[st.mode](st.l, i).toFixed(2) })), 1);
    const e = P3.res[st.l];
    eBars.set([{ label: tok(P3.expected), v: e[2], cls: "learn-second", text: pct(e[2]) }], 1);
    eNote.innerHTML = `The target then answers ${tokHTML(e[0])}.`;
    // Top grid: one attention request. Bottom row: the patch sweep at the country position.
    dev.set([{ operation: "attention", model: "qwen3", prompt: D.prompt, query_position: LAST },
             { operation: "patch", model: "qwen3", source_prompt: P3.source.prompt, target_prompt: P3.target.prompt, source_position: 3, target_position: 3 }],
      [`// attention\n{\n  "model": "qwen3",\n  "query_position": ${LAST},\n  "tokens": [ … ],\n  "weights": [ … ${L} blocks × ${H} heads × ${N} positions … ],\n  "compute_seconds": ${SECS_TEXT}\n}`,
       `// patch\n{\n  "model": ${JSON.stringify(D.model)},\n  "method": "residual_patching",\n  "answers": { "expected": {"token_id": ${tid(P3.expected)}, "text": ${JSON.stringify(P3.expected)}}, … },\n` +
       `  "results": [\n    …\n    {"block_index": ${st.l}, "top1": {"token_id": ${tid(e[0])}, "text": ${JSON.stringify(e[0])}, "probability": ${e[1]}}, "expected_probability": ${e[2]}, …},\n    …\n  ],\n  "compute_seconds": ${SECS_TEXT}\n}`],
      table(["Block", ...T.map(t => vis(t.text)), "Patch → " + vis(P3.expected)], Array.from({ length: L }, (_, l) => [String(l), ...T.map((_, i) => stat[st.mode](l, i).toFixed(3)), pct(P3.res[l][2])]), [0, 1, 2, 3, 4, 5, 6]));
  }
  build();
  const overall = i => { let a = 0; for (let l = 0; l < L; l++) a += stat.mean(l, i); return a / L; };
  const order = T.map((t, i) => [t.text, overall(i)]).sort((a, b) => b[1] - a[1]);
  const lastFlip = P3.res.map(r => r[0] === P3.expected).lastIndexOf(true);
  $("learn-fig5-answer").innerHTML = `${tokHTML(order[0][0])} gets the most: ${order[0][1].toFixed(2)} on average, against ${overall(3).toFixed(2)} for ${tokHTML(" France")}. ` +
    `Yet the bottom row shows that replacing the state at the country position, which gets little weight, turns the answer into ${tokHTML(P3.expected)} through block ${lastFlip}. ` +
    `The largest single weight on ${tokHTML(" France")} is ${bestFrance.w.toFixed(2)} (block ${bestFrance.l}, head ${bestFrance.hd}). Weights say where heads read. The patch is what connects a state to the answer.`;
})();

/* ---------- Figure 6: activation patching ---------- */
(function fig6() {
  const host = $("learn-fig6-body");
  const st = { pos: "3", l: 19 };
  const diagram = s("svg", { viewBox: "0 0 570 210", role: "img", "aria-label": "Source and target prompts with the patched position" });
  const chart = s("svg", { viewBox: "0 0 600 262", role: "img", "aria-label": "Probability of the source and target answers after patching each block" });
  const segBox = h("span"), out = barList(2), legend = h("div", { class: "learn-legend" }), verdict = h("p", { class: "learn-readout" });
  const sw = sweeper($("learn-fig6"), L, 330, l => { st.l = l; render(); });
  const sBlock = slider("Patch after block", 0, L - 1, st.l, v => { sw.stop(); st.l = v; render(); });
  const dev = devView($("learn-fig6-dev"), "backend/model.py and backend/patching.py",
`# model.py: a forward hook replaces one residual vector in the target run
def replace(module, args, output):
    hidden = output[0] if isinstance(output, tuple) else output
    updated = hidden.clone()
    updated[0, position] = vector
    ...
handles.append(blocks[layer].register_forward_hook(replace))

# patching.py: one patched run per block, each from the unmodified target
for layer, vector in enumerate(vectors):
    output, _ = engine.forward(target_ids, patch=(layer, target_position, vector))
    top1, probabilities = engine.last_prediction(output)
    scores = _scores(top1, probabilities, original_id, expected_id)
    results.append({"block_index": layer, **scores})`, PATCH_TAB_NOTE);
  host.append(h("div", { class: "learn-controls" }, sw.btn, sBlock, h("span", {}, h("span", { class: "learn-label" }, "Patch at "), segBox)),
    h("div", { class: "learn-split learn-even" },
      h("div", {}, diagram, out.el, verdict),
      h("div", {}, h("p", { class: "learn-caption" }, "One independent patch per block"), legend, chart)));

  const X = i => 100 + i * 82, P = { x: 46, y: 14, w: 450, h: 190 }, YMAX = 0.5;
  const yOf = p => P.y + P.h * (1 - p / YMAX);
  let lastTop = null;
  function render() {
    const r = D.patch[st.pos], p = +st.pos, res = r.res[st.l], exp = r.expected, org = r.original;
    segBox.replaceChildren(segs([["3", "the country token"], ["4", "the final token"]], st.pos, k => { sw.stop(); st.pos = k; render(); }));
    sBlock.set(st.l);
    diagram.replaceChildren();
    const rowOf = (side, y, label) => {
      diagram.append(txt(8, y + 5, label, { "font-size": 13, "font-weight": 600 }));
      side.tokens.forEach((t, i) => diagram.append(
        s("rect", { x: X(i) - 37, y: y - 16, width: 74, height: 32, rx: 7, fill: i === p ? "var(--tint)" : "var(--wash)", stroke: i === p ? "var(--s1)" : "var(--border)", "stroke-width": i === p ? 2 : 1 }),
        txt(X(i), y + 5, vis(t), { "text-anchor": "middle", "font-size": 13.5, class: "learn-mono" })));
    };
    rowOf(r.source, 40, "Source"); rowOf(r.target, 152, "Target");
    const flipped = res[0] === exp;
    diagram.append(txt(X(4) + 48, 45, `→ ${vis(r.source.top[0])}`, { "font-size": 15, "font-weight": 600 }),
      s("rect", { x: X(4) + 44, y: 136, width: 92, height: 32, rx: 7, fill: flipped ? "var(--s1)" : "var(--s2)", class: res[0] !== lastTop && lastTop !== null ? "learn-flash" : "" }),
      txt(X(4) + 90, 157, vis(res[0]), { "text-anchor": "middle", "font-size": 15, "font-weight": 700, style: "fill:#fff" }),
      arrow(X(p), 60, X(p), 132, { stroke: "var(--s1)", "stroke-width": 3 }),
      txt(X(p) + (p === 4 ? -12 : 12), 100, `state after block ${st.l}`, { "font-size": 12.5, "font-weight": 600, "text-anchor": p === 4 ? "end" : "start" }),
      txt(X(4) + 90, 190, "prediction", { "text-anchor": "middle", class: "learn-muted", "font-size": 11.5 }));
    lastTop = res[0];
    out.set([{ label: h("span", {}, tok(exp), " source answer"), v: res[2], cls: "learn-emphasis", text: pct(res[2]), base: r.base.exp },
      { label: h("span", {}, tok(org), " target answer"), v: res[3], cls: "learn-second", text: pct(res[3]), base: r.base.orig }], YMAX);
    verdict.innerHTML = (flipped ? "<strong>The source answer carried across.</strong>" : "<strong>The target keeps its own answer.</strong>") +
      ` <span class="learn-note">Thin marks: the unpatched target.</span>`;

    legend.innerHTML = `<span><i style="background:var(--s1)"></i>${esc(vis(exp))} (source answer)</span><span><i style="background:var(--s2)"></i>${esc(vis(org))} (target answer)</span>`;
    chart.replaceChildren();
    const xOf = frame(chart, Object.assign({}, P, { yOf, xlabel: "Block whose output is replaced", ticks: [0, .1, .2, .3, .4, .5].map(v => ({ v, label: pct(v, 0), base: v === 0 })) }));
    chart.append(s("line", { x1: xOf(st.l), y1: P.y, x2: xOf(st.l), y2: P.y + P.h, stroke: "var(--axis)", "stroke-width": 1 }));
    [[2, "var(--s1)", exp], [3, "var(--s2)", org]].forEach(([k, color, name]) => {
      const pts = r.res.map((row, l) => [xOf(l), yOf(row[k])]);
      series(chart, pts, st.l, color);
      chart.append(txt(pts[L - 1][0] + 10, pts[L - 1][1] + 4, `${vis(name)} ${pct(r.res[L - 1][k])}`, { "font-size": 12 }));
    });
    hoverBlocks(chart, 600, P, l => { if (l !== st.l) { sw.stop(); st.l = l; render(); } },
      l => `Patch after block ${l}<br>${esc(vis(exp))}: <b>${pct(r.res[l][2])}</b><br>${esc(vis(org))}: <b>${pct(r.res[l][3])}</b><br>top token: ${esc(vis(r.res[l][0]))}`);

    dev.set({ operation: "patch", model: "qwen3", source_prompt: r.source.prompt, target_prompt: r.target.prompt, source_position: p, target_position: p },
      { model: D.model, n_layers: L, method: "residual_patching",
        source: { prompt: r.source.prompt, tokens: "…", position: p, top1: { token_id: tid(r.source.top[0]), text: r.source.top[0], probability: r.source.top[1] } },
        target: { prompt: r.target.prompt, tokens: "…", position: p, top1: { token_id: tid(r.target.top[0]), text: r.target.top[0], probability: r.target.top[1] } },
        answers: { original: { token_id: tid(org), text: org }, expected: { token_id: tid(exp), text: exp }, same_token: org === exp },
        baseline: { top1: { token_id: tid(r.target.top[0]), text: r.target.top[0], probability: r.target.top[1] }, original_probability: r.base.orig, expected_probability: r.base.exp },
        results: ["…", { block_index: st.l, top1: { token_id: tid(res[0]), text: res[0], probability: res[1] }, original_probability: res[3], expected_probability: res[2] }, "…"],
        compute_seconds: SECS },
      table(["Block", "Top token", "Probability of " + vis(exp), "Probability of " + vis(org)], r.res.map((row, l) => [String(l), tok(row[0]), pct(row[2], 2), pct(row[3], 2)]), [0, 2, 3]));
  }
  render();

  const a = D.patch["3"], b = D.patch["4"];
  const lastFlip = a.res.map(r => r[0] === a.expected).lastIndexOf(true), firstFlip = b.res.findIndex(r => r[0] === b.expected);
  $("learn-fig6-answer").innerHTML = `Country position: blocks 0 to ${lastFlip} give ${tokHTML(a.expected)}; from block ${lastFlip + 1} the target keeps ${tokHTML(a.original)}. Final position: the reverse, with ${tokHTML(b.expected)} from block ${firstFlip}. ` +
    `For this pair, the difference the prediction depends on is carried at the country position through block ${lastFlip} and has reached the final position by block ${firstFlip}. ` +
    `At the last block of the final position, ${tokHTML(b.expected)} is ${pct(b.res[L - 1][2])}, exactly the source's own value: the output head received the source vector, so this says nothing about where the association formed. Whole vectors, one pair of prompts: no single head or feature is identified.`;
})();
};
