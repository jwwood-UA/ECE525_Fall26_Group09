// The API returns both measures as [block][query][key], truncated after the query.
import { MEASURES, percent } from "./measures.js";
import { MODEL_NAME, escape_token, prob_color, build_colorbar, size_cells,
         timed_post, on_model_change, draw_arcs } from "./index.js";

var prompt_input, measure_input, run_button, clear_button, grid, grid_scroll;

var attention_data = null;     // last response, or null
let query, query_buttons;
const selected = new Set();   // blocks with incoming arcs for the current query

function render_grid() {
    const { tokens, n_layers } = attention_data;
    const values = attention_data[measure_input.value];
    const name = MEASURES[measure_input.value].name;
    const reader = `${tokens[query].text} (position ${query})`;
    document.getElementById("attention-title").textContent = `Query: ${reader} · ${name}`;
    for (const button of query_buttons.children) {
        button.setAttribute("aria-pressed", Number(button.dataset.q) === query);
    }
    let html = "<thead><tr><th>Token ↓ / Block →</th>";
    for (let l = 0; l < n_layers; l++) html += `<th>${l}</th>`;
    html += "</tr></thead><tbody>";
    tokens.forEach((tok, k) => {
        html += `<tr><th${k === query ? ' class="reader-row"' : ""}>${k} · <span class="tok">${escape_token(tok.text)}</span>${k === query ? " (self)" : ""}</th>`;
        for (let l = 0; l < n_layers; l++) {
            if (k > query) {
                html += '<td class="masked"><div class="cell">Masked</div></td>';
                continue;
            }
            const w = values[l][query][k];
            const title = `Block ${l} · Query: ${reader} · ${name} for "${tok.text}" (position ${k}${k === query ? ", self" : ""}): ${percent(w)}`;
            const active = selected.has(l) && k === query ? "arc-source" : "";
            html += `<td class="${active}" data-l="${l}" data-p="${k}" style="background:${prob_color(w)}" title="${escape_attr(title)}">
                <div class="cell${w > 0.55 ? " dark" : ""}">${percent(w)}</div></td>`;
        }
        html += "</tr>";
    });
    grid.innerHTML = html + "</tbody>";
    size_cells(grid);
    document.getElementById("attention-colorbar-label").textContent = name + " · " + reader;
    build_colorbar(document.getElementById("attention-colorbar"));
    draw_attention_arcs();
}

const escape_attr = s => s.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");

function draw_attention_arcs() {
    if (!attention_data) return;
    const values = attention_data[measure_input.value];
    const arcs = [];
    for (const block of selected) {
        values[block][query].forEach((weight, key) => arcs.push({ block, key, query, weight, cls: "arc-selected" }));
    }
    draw_arcs(grid_scroll, grid, arcs);
    clear_button.disabled = selected.size === 0;
}

function clear_selection() {
    selected.clear();
    grid.querySelectorAll(".arc-source").forEach(td => td.classList.remove("arc-source"));
    draw_attention_arcs();
}

function update_measure() {
    document.getElementById("attention-definition").textContent = MEASURES[measure_input.value].description;
    if (attention_data) render_grid();
}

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
        if (controller.signal.aborted) return;
        attention_data = data;
        query = data.tokens.length - 1;
        query_buttons.innerHTML = data.tokens.map((t, i) =>
            `<button type="button" data-q="${i}">${i} · ${escape_token(t.text)}</button>`).join("");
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
    attention_controller?.abort();
    query_buttons.replaceChildren();
    clear_button.disabled = true;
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
    query_buttons = document.getElementById("attention-query");
    for (const [key, m] of Object.entries(MEASURES)) measure_input.add(new Option(m.name, key));
    update_measure();
    prompt_input.addEventListener("input", reset_for_model);
    query_buttons.addEventListener("click", e => {
        const button = e.target.closest("button");
        if (!button) return;
        query = Number(button.dataset.q);
        selected.clear();
        render_grid();
    });

    document.getElementById("attention-form").addEventListener("submit", (e) => {
        e.preventDefault();
        run_attention(prompt_input.value);
    });
    grid.addEventListener("click", (e) => {
        const td = e.target.closest("td[data-l]");
        if (!td) return;
        const l = Number(td.dataset.l);
        if (selected.has(l)) selected.delete(l);
        else selected.add(l);
        grid.tBodies[0].rows[query].cells[l+1].classList.toggle("arc-source", selected.has(l));
        draw_attention_arcs();
    });
    clear_button.addEventListener("click", clear_selection);
    // Another measure: new colors and arcs
    measure_input.addEventListener("change", update_measure);
    // Cells move when the grid resizes or the tab is first shown
    new ResizeObserver(draw_attention_arcs).observe(grid);
    on_model_change(reset_for_model);
};
