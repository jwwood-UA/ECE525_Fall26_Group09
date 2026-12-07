// Attention page (tab 3): where each token reads from, in every layer.
// Calls POST /api/attention (backend operation "attention_flow"), which returns two
// measures for every layer, query and earlier key:
//   attention_flow     share of information read (attention x size of what is passed on)
//   attention_weights  attention weight averaged over heads
// Grid: tokens x layers, like the walkthrough's section 5. Each cell is how much the
// FINAL token reads from that token in that layer (color = that weight).
// Click cells to draw arcs from everything that token reads; click again to remove them.
import { MODEL_NAME, escape_token, prob_color, build_colorbar, fmt_pct, size_cells,
         timed_post, on_model_change, draw_arcs } from "./index.js";

var prompt_input, measure_input, run_button, clear_button, grid, grid_scroll;

var attention_data = null;     // last response, or null
var selected = new Map();      // "layer:pos" -> {layer, pos}: cells whose arcs are drawn

const MEASURES = {
    attention_flow: "share of information the final token reads",
    attention_weights: "attention weight from the final token (average of heads)",
};

const tok_span = (text) => `<span class="tok">${escape_token(text)}</span>`;
const dark = (p) => (p > 0.55 ? " dark" : "");   // light text on the dark end of the scale
const cell_key = (layer, pos) => `${layer}:${pos}`;

// ---------- Grid ----------

var render_grid = () => {
    const { tokens, n_layers } = attention_data;
    const values = attention_data[measure_input.value];
    const last = tokens.length - 1;
    let html = `<thead><tr><th>Token</th>`;
    for (let l = 0; l < n_layers; l++) html += `<th>${l}</th>`;
    html += `</tr></thead><tbody>`;
    tokens.forEach((tok, k) => {
        // The final token's own row: it reads from itself too
        html += `<tr><th${k === last ? ' class="reader-row"' : ""}>${tok_span(tok.text)}</th>`;
        for (let l = 0; l < n_layers; l++) {
            const w = values[l][last][k];
            const title = `Layer ${l}: the final token "${tokens[last].text}" reads ${fmt_pct(w)} from "${tok.text}"`
                + `${k === last ? " (itself)" : ""}
Click to show everything "${tok.text}" reads in this layer`;
            const sel = selected.has(cell_key(l, k)) ? " arc-source" : "";
            html += `<td class="${sel}" data-l="${l}" data-p="${k}" style="background:${prob_color(w)}" title="${escape_attr(title)}">`
                + `<div class="cell${dark(w)}">${fmt_pct(w)}</div></td>`;
        }
        html += `</tr>`;
    });
    grid.innerHTML = html + `</tbody>`;
    size_cells(grid);
    document.getElementById("attention-colorbar-label").textContent = MEASURES[measure_input.value];
    build_colorbar(document.getElementById("attention-colorbar"));
    draw_attention_arcs();
};

const escape_attr = (s) => String(s).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");

// ---------- Arcs from the selected cells (geometry: draw_arcs in index.js) ----------

var draw_attention_arcs = () => {
    if (!attention_data) return grid_scroll.querySelector("svg.attn-arcs")?.remove();
    const values = attention_data[measure_input.value];
    const arcs = [];
    for (const { layer, pos } of selected.values()) {
        values[layer][pos].forEach((weight, key) => arcs.push({ block: layer, key, query: pos, weight, cls: "arc-selected" }));
    }
    draw_arcs(grid_scroll, grid, arcs);
    clear_button.disabled = selected.size === 0;
};

// Click a cell to add its arcs; click it again to remove them
var toggle_cell = (td) => {
    const key = cell_key(+td.dataset.l, +td.dataset.p);
    if (selected.has(key)) selected.delete(key);
    else selected.set(key, { layer: +td.dataset.l, pos: +td.dataset.p });
    td.classList.toggle("arc-source", selected.has(key));
    draw_attention_arcs();
};

var clear_selection = () => {
    selected.clear();
    for (const td of grid.querySelectorAll("td.arc-source")) td.classList.remove("arc-source");
    draw_attention_arcs();
};

// ---------- Running the model ----------

let attention_controller = null;   // aborts a request when a newer one replaces it

// Returns {data, timing}, or null if replaced by a newer request or failed.
// throw_errors=true (the latency benchmark) rethrows failures.
export const run_attention = (prompt, throw_errors = false) => {
    if (!prompt.trim()) return Promise.resolve(null);
    if (attention_controller) attention_controller.abort();
    attention_controller = new AbortController();
    const controller = attention_controller;
    run_button.disabled = true;
    run_button.textContent = "Running…";

    return timed_post("/api/attention", { prompt, model: MODEL_NAME }, "attention", (data) => {
        attention_data = data;
        selected.clear();                          // positions refer to the old prompt
        document.getElementById("attention-results").classList.remove("inactive");
        document.getElementById("attention-empty").classList.add("inactive");
        render_grid();
    }, { signal: controller.signal })
        .catch(err => {
            if (err.name === "AbortError") return null;
            if (throw_errors) throw err;
            console.error("Attention request failed:", err);
            alert(`Error running attention: ${err.message}`);
            return null;
        })
        .finally(() => {
            if (controller !== attention_controller) return;
            run_button.disabled = false;
            run_button.textContent = "Run";
        });
};

// ---------- Links from the Learn page (?tab=attention&prompt=...) ----------

export const open_attention_link = async (params) => {
    if (!params.has("prompt")) return;
    prompt_input.value = params.get("prompt");
    await run_attention(prompt_input.value);
};

// A new model tokenizes differently and has a different depth: start over
var reset_for_model = () => {
    attention_data = null;
    selected.clear();
    grid.innerHTML = "";
    grid_scroll.querySelector("svg.attn-arcs")?.remove();
    document.getElementById("attention-results").classList.add("inactive");
    document.getElementById("attention-empty").classList.remove("inactive");
};

// ---------- Setup (called from index.js on DOMContentLoaded) ----------

export const init_attention = () => {
    prompt_input = document.getElementById("attention-prompt");
    measure_input = document.getElementById("attention-measure");
    run_button = document.getElementById("attention-run");
    clear_button = document.getElementById("attention-clear");
    grid = document.getElementById("attention-grid");
    grid_scroll = grid.closest(".grid-scroll");

    document.getElementById("attention-form").addEventListener("submit", (e) => {
        e.preventDefault();
        run_attention(prompt_input.value);
    });
    grid.addEventListener("click", (e) => {
        const td = e.target.closest("td[data-l]");
        if (td) toggle_cell(td);
    });
    clear_button.addEventListener("click", clear_selection);
    // Another measure: new colors and arcs
    measure_input.addEventListener("change", () => attention_data && render_grid());
    // Cells move when the grid resizes or the tab is first shown
    new ResizeObserver(draw_attention_arcs).observe(grid);
    on_model_change(reset_for_model);
};
