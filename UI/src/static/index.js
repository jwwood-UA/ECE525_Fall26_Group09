// Site-wide code: helpers shared by every page, and startup.
// Each page lives in its own module and exposes an init function called below.
import { init_logit_lens } from "./logit_lens.js";
import { init_patching } from "./patching.js";
import { init_latency } from "./latency.js";

// The model every page sends requests to. `let` + ES module live binding: pages that
// import MODEL_NAME always see the current value after set_model() changes it.
export let MODEL_NAME = "gpt2";
export const MODEL_DATA = {
    "gpt2": {
        name: "GPT-2",
        num_layers: 12
    },
    "qwen3": {
        name: "Qwen3-0.6B-Base",
        num_layers: 28
    }
}

// ---------- Token display ----------

// Escape HTML special characters and make invisible whitespace visible
const HTML_ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

// Visible stand-ins for whitespace characters (rendered muted via .ws)
const WS_GLYPHS = { " ": "␣", "\t": "⇥", "\n": "↵", "\r": "␍" };
const ws_span = (ch) => `<span class="ws">${WS_GLYPHS[ch]}</span>`;

export const escape_token = (tok) =>
    String(tok)
        .replace(/[&<>"']/g, (ch) => HTML_ESCAPES[ch])
        .replace(/[ \t\n\r]/g, ws_span);   // every space, tab, newline -> visible glyph

// ---------- Probability color scale ----------

// Color scale shared by the grid cells and the color bar.
// prob_scale maps probability (0-1) to color intensity (0-1); swap in Math.sqrt(p) to emphasize small values.
export const COLOR_LOW = "white";
export const COLOR_HIGH = "#1d4ed8";
export const prob_scale = (p) => Math.min(Math.max(Number(p) || 0, 0), 1);

// Probability (0-1) -> background color on a white-to-blue scale
export const prob_color = (p) => {
    const pct = Math.round(prob_scale(p) * 100);
    return `color-mix(in oklab, ${COLOR_HIGH} ${pct}%, ${COLOR_LOW})`;
};

// Vertical color bar: gradient plus tick labels placed with the same scale as the cells
export const build_colorbar = (el, ticks = [0, 0.25, 0.5, 0.75, 1]) => {
    let html = `<div class="colorbar-body">`;
    html += `<div class="colorbar-gradient" style="background: linear-gradient(to top in oklab, ${COLOR_LOW}, ${COLOR_HIGH})"></div>`;
    html += `<div class="colorbar-ticks">`;
    for (const t of ticks) {
        html += `<span class="colorbar-tick" style="bottom:${prob_scale(t) * 100}%">${t}</span>`;
    }
    html += `</div></div>`;
    el.innerHTML = html;
};

// ---------- Grid sizing ----------

// Let cells take their natural size, find the largest, make every cell that square size
export const size_cells = (table) => {
    table.classList.add("measuring");
    let max = 0;
    for (const c of table.querySelectorAll(".cell")) {
        max = Math.max(max, c.offsetWidth, c.offsetHeight);
    }
    table.classList.remove("measuring");
    if (max === 0) return;  // table is in a hidden tab: keep the current size
    const MAX_CELL = 140;   // long tokens get truncated with … instead of inflating every cell
    table.style.setProperty("--cell", Math.min(Math.ceil(max), MAX_CELL) + "px");
};

// 0.62 -> "62.0%", 0.0004 -> "0.040%": keep small probabilities readable
export const fmt_pct = (p) => {
    const pct = Number(p) * 100;
    return pct >= 10 ? `${pct.toFixed(1)}%` : `${pct.toPrecision(2)}%`;
};

// ---------- Timed requests (latency measurement) ----------

// Every timed request is appended here; the benchmark in latency.js reads it too
export const latency_log = [];

// Resolves after the browser has painted the current DOM: rAF runs just before
// the next paint, and a 0 ms timeout queued from inside it runs just after.
const after_paint = () => new Promise(r => requestAnimationFrame(() => setTimeout(r, 0)));

// POST JSON, render the response, and time each stage:
//   server_ms     compute inside the backend (compute_seconds / latency in the response)
//   transfer_ms   round trip minus server compute: HTTP, JSON encode/decode, queueing
//   display_ms    render() plus layout and paint of the result
// Throws Error(detail) on a 4xx/5xx response.
export const timed_post = async (url, body, label, render, { signal } = {}) => {
    const t0 = performance.now();
    const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal,
    });
    const text = await response.text();
    const data = JSON.parse(text);
    const t1 = performance.now();
    if (!response.ok) {   // FastAPI errors: 400 -> string, 422 -> list of problems
        throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
    }
    await render(data);
    await after_paint();
    const t2 = performance.now();

    const server_ms = data.compute_seconds != null ? data.compute_seconds * 1000
                    : data.latency != null ? data.latency : null;
    const timing = {
        label, model: body.model,
        tokens: data.input_token_count ?? data.target?.tokens?.length ?? null,
        server_ms,
        transfer_ms: server_ms == null ? null : t1 - t0 - server_ms,
        round_trip_ms: t1 - t0,
        display_ms: t2 - t1,
        total_ms: t2 - t0,
        payload_kb: text.length / 1024,
        at: new Date().toISOString(),
    };
    latency_log.push(timing);
    console.log(`[latency] ${label} (${timing.model}, ${timing.tokens} tok): total ${timing.total_ms.toFixed(0)} ms = `
        + `server ${server_ms?.toFixed(0)} + transfer ${timing.transfer_ms?.toFixed(0)} + display ${timing.display_ms.toFixed(0)}`
        + ` | ${timing.payload_kb.toFixed(0)} KB`);
    return { data, timing };
};

// ---------- Model selector (top right of the navbar) ----------

const model_listeners = [];
// Pages register here to reset themselves when the model changes
export const on_model_change = (fn) => model_listeners.push(fn);

export const set_model = (name) => {
    if (!(name in MODEL_DATA) || name === MODEL_NAME) return;
    MODEL_NAME = name;
    document.getElementById("model-select").value = name;
    for (const fn of model_listeners) fn(name);
};

const init_model_selector = () => {
    const select = document.getElementById("model-select");
    select.innerHTML = Object.entries(MODEL_DATA)
        .map(([key, info]) => `<option value="${key}">${info.name}</option>`).join("");
    select.value = MODEL_NAME;
    select.addEventListener("change", () => set_model(select.value));
};

// ---------- Tab switching ----------

// Each .nav-btn names its page with data-pane="<content-pane id>".
// Tabs without data-pane (placeholders) do nothing when clicked.
const show_tab = (btn) => {
    const pane_id = btn.dataset.pane;
    if (!pane_id) return;
    for (const b of document.querySelectorAll("#navbar .nav-btn")) {
        b.classList.toggle("nav-selected", b === btn);
    }
    for (const pane of document.querySelectorAll(".content-pane")) {
        pane.classList.toggle("inactive", pane.id !== pane_id);
    }
};

// Show a page by its content-pane id (used by the latency benchmark)
export const show_pane = (pane_id) => {
    const btn = document.querySelector(`#navbar .nav-btn[data-pane="${pane_id}"]`);
    if (btn) show_tab(btn);
};

const init_tabs = () => {
    document.getElementById("navbar").addEventListener("click", (e) => {
        const btn = e.target.closest(".nav-btn");
        if (btn) show_tab(btn);
    });
};

// ---------- Startup ----------

document.addEventListener("DOMContentLoaded", () => {
    init_tabs();
    init_model_selector();
    init_logit_lens();
    init_patching();
    init_latency();
});
