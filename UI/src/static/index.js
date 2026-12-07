// Site-wide code: helpers shared by every page, and startup.
// Each page lives in its own module and exposes an init function called below.
import { init_learn } from "./learn.js";
import { init_logit_lens, open_logit_link } from "./logit_lens.js";
import { init_patching, open_patching_link } from "./patching.js";
import { init_attention, open_attention_link } from "./attention.js";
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

// Color scale shared by the grid cells and the color bar: the sequential ramp from
// base.css, so it follows light and dark mode (text on the dark end uses .cell.dark).
// prob_scale maps probability (0-1) to color intensity (0-1); swap in Math.sqrt(p) to emphasize small values.
export const COLOR_LOW = "var(--seq-lo)";
export const COLOR_HIGH = "var(--seq-hi)";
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

// ---------- Attention arcs over a token x layer grid ----------

const ARC_MIN_WEIGHT = 0.02;   // skip arcs too faint to see

// Block b's attention reads the residual coming OUT of block b-1 (the cells in
// column b-1) and writes into block b's output (column b). So "query q reads key k
// in block b" is an arc from cell (b-1, k) to cell (b, q). For block 0 the arc starts
// at the token's row header: the input embedding. Thicker/darker = larger weight.
// arcs: [{block, key, query, weight, cls}]; cls picks the color (see base.css).
// Every column an arc enters gets an empty gap on its left (.arc-gap), and the arcs
// are drawn inside that gap, so they don't cover the cells.
// The SVG is laid over the grid inside its scroll box, so arcs scroll with the cells.
export const draw_arcs = (scroll, grid, arcs) => {
    scroll.querySelector("svg.attn-arcs")?.remove();
    arcs = arcs.filter(a => a.weight >= ARC_MIN_WEIGHT);
    // Gaps first: they move every cell to their right
    const blocks = new Set(arcs.map(a => a.block));
    for (const row of grid.rows) {
        [...row.cells].forEach((cell, i) => cell.classList.toggle("arc-gap", blocks.has(i - 1)));
    }
    const body = grid.tBodies[0];
    if (!body || !arcs.length || scroll.getBoundingClientRect().width === 0) return;   // nothing to draw, or hidden tab

    const box = scroll.getBoundingClientRect();
    const dx = scroll.scrollLeft - box.left, dy = scroll.scrollTop - box.top;
    // layer -1 -> cell 0, the token's row header
    const cell_at = (layer, pos) => body.rows[pos].cells[layer + 1];

    let paths = "";
    const classes = new Set();
    for (const { block, key, query, weight, cls } of arcs) {
        classes.add(cls);
        const from = cell_at(block - 1, key).getBoundingClientRect();
        const target = cell_at(block, query), to = target.getBoundingClientRect();
        const x1 = from.right + dx - 2, y1 = from.top + from.height / 2 + dy;
        const x2 = to.left + target.clientLeft + dx, y2 = to.top + to.height / 2 + dy;   // after the gap
        // S-curve: leaves the source cell heading right and enters the target cell heading
        // right. Control points halfway across keep the whole curve inside the gap.
        const c = (x2 - x1) / 2;
        paths += `<path class="${cls}" d="M ${x1} ${y1} C ${x1 + c} ${y1} ${x2 - c} ${y2} ${x2} ${y2}"
            stroke-width="${(1 + 7 * weight).toFixed(2)}" stroke-opacity="${(0.25 + 0.75 * weight).toFixed(2)}"
            marker-end="url(#${grid.id}-${cls}-head)"></path>`;
    }
    const markers = [...classes].map(cls => `
        <marker id="${grid.id}-${cls}-head" class="${cls}" viewBox="0 0 10 10" refX="8" refY="5"
                markerWidth="4" markerHeight="4" orient="auto">
            <path d="M0,0 L10,5 L0,10 z"></path>
        </marker>`).join("");
    scroll.insertAdjacentHTML("beforeend", `
        <svg class="attn-arcs" width="${grid.offsetWidth}" height="${grid.offsetHeight}">
            <defs>${markers}</defs>${paths}
        </svg>`);
};

// ---------- Timed requests (latency measurement) ----------

// Every timed request is appended here; the benchmark in latency.js reads it too
export const latency_log = [];

// Resolves after the browser has painted the current DOM: rAF runs just before
// the next paint, and a 0 ms timeout queued from inside it runs just after.
const after_paint = () => new Promise(r => requestAnimationFrame(() => setTimeout(r, 0)));

// POST JSON, render the response, and time each stage:
//   server_ms     compute inside the backend (compute_seconds in the response)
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

    const server_ms = data.compute_seconds != null ? data.compute_seconds * 1000 : null;
    const timing = {
        label, model: body.model,
        // logit lens | patch prepare/sweep | attention | patch detail ([layer][position] arrays)
        tokens: data.input_token_count ?? data.target?.tokens?.length ?? data.tokens?.length
                ?? data.divergence?.[0]?.length ?? null,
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

// ---------- Tabs and links ----------

// Tab name in links (?tab=...) -> content pane id. Each .nav-btn names its pane with data-pane.
const TABS = {
    learn: "learn-content",
    logit: "logit-content",
    patch: "patch-content",
    attention: "attention-content",
    code: "code-content",
};
const tab_of_pane = (pane_id) => Object.keys(TABS).find(tab => TABS[tab] === pane_id);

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

// What a link opens, per tab, after the tab is shown. Links look like
//   ?tab=learn&section=s4                         a section of the walkthrough
//   ?tab=logit&model=qwen3&prompt=...&top_k=5      a demo, filled in and run
//   ?tab=patch&source=...&target=...&source_pos=3&target_pos=3&layer=19
//   ?tab=attention&prompt=...
const LINK_HANDLERS = {
    learn: (params) => {
        const section = params.get("section");
        if (section) document.getElementById(`learn-${section}`)?.scrollIntoView();
    },
    logit: open_logit_link,
    patch: open_patching_link,
    attention: open_attention_link,
};

// Open the page a link (its ?query) describes; no query opens the Learn page
const apply_link = async (search) => {
    const params = new URLSearchParams(search);
    const tab = params.get("tab") ?? "learn";
    if (!(tab in TABS)) return;
    if (params.has("model")) set_model(params.get("model"));
    show_pane(TABS[tab]);
    await LINK_HANDLERS[tab]?.(params);
};

// Tabs and in-app links change the URL, so the back button and bookmarks work
const init_tabs = () => {
    document.getElementById("navbar").addEventListener("click", (e) => {
        const btn = e.target.closest(".nav-btn");
        if (!btn) return;
        show_tab(btn);
        if (btn.dataset.pane === "learn-content") {
            document.getElementById("learn-content").scrollTo({ top: 0, behavior: "instant" });
        }
        history.pushState(null, "", `?tab=${tab_of_pane(btn.dataset.pane)}`);
    });
    document.addEventListener("click", (e) => {
        const link = e.target.closest('a[href^="?"]');
        if (!link || e.ctrlKey || e.metaKey || e.shiftKey || e.button !== 0) return;   // new tab/window: let the browser do it
        e.preventDefault();
        history.pushState(null, "", link.getAttribute("href"));
        apply_link(location.search);
    });
    window.addEventListener("popstate", () => apply_link(location.search));
};

// ---------- Startup ----------

document.addEventListener("DOMContentLoaded", () => {
    init_tabs();
    init_model_selector();
    init_learn();
    init_logit_lens();
    init_patching();
    init_attention();
    init_latency();
    apply_link(location.search);
});
