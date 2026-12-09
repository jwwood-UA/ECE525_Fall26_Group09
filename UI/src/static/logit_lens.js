import { init_lens_popup } from "./lens_popup.js";
// Logit lens page (tab 1): token x layer grid, Top-N popup, and running the model.
import { escape_token, prob_color, build_colorbar, size_cells, MODEL_NAME, timed_post } from "./index.js";

// ---------- Grid ----------

let logit_state = null;
let unpin_popup;

const fill_logit_lens = (logit_data) => {
    unpin_popup();                       // old cells are about to be replaced
    logit_state = logit_data;
    const nLayers = logit_data.n_layers;
    let logit_grid = "<thead><tr><th>Token</th>";
    for (let l=0; l<nLayers; l++) logit_grid += `<th>${l}</th>`;
    logit_grid += "</tr></thead><tbody>";
    let tok = -1;
    for(const token_data of logit_data.tokens){
        tok+=1;
        const token = escape_token(token_data.text);
        logit_grid += `<tr><th><span class="tok">${token}</span></th>`;
        let lay = -1;
        for(const layer_data of logit_data.results.slice(tok*nLayers,(tok+1)*nLayers)){
            lay+=1;
            const top_p = Number(layer_data.predictions[0].probability);
            const text_class = top_p > 0.55 ? " dark" : ""; // white text on dark backgrounds
            logit_grid += `<td data-pos="${tok}" data-layer="${lay}" style="background:${prob_color(top_p)}"><div class="cell${text_class}">`; // open layer box
            logit_grid += `<span class="top-pred tok">${escape_token(layer_data.predictions[0].token)}</span>`; // show highest confidence
            // Add banner to see true next token's position if there is a next token
            if(layer_data.reference_token){
                logit_grid += `<p class="true-next-token-banner"><span class="tok">${escape_token(layer_data.reference_token.token)}</span>: ${Number(layer_data.reference_token.rank)}</p>`;
            }
            logit_grid += "</div></td>"; // close layer box
        }

        logit_grid += "</tr>"; // close token row
    }
    logit_grid += "</tbody>" // close table

    // fetch grid element and insert new table data
    document.getElementById("logit-results").classList.remove("inactive");
    document.getElementById("logit-empty").classList.add("inactive");
    const grid = document.querySelector('#logit-content .grid');
    grid.innerHTML = logit_grid;
    size_cells(grid);
    build_colorbar(document.querySelector('#logit-colorbar'));

};

let logit_prompt = null;
let logit_N_selector = null;

// ---------- Running the model ----------

const N_DEFAULT = 5;
const N_MIN = 1;
const N_MAX = 10;

// Read the N input, clamp to [N_MIN, N_MAX], and write the clean value back into the box
const read_N = () => {
    let N = Math.round(logit_N_selector.valueAsNumber);
    if (!Number.isFinite(N)) N = N_DEFAULT;          // empty or non-numeric input
    N = Math.min(Math.max(N, N_MIN), N_MAX);
    logit_N_selector.value = N;
    return N;
};

let lens_controller = null;   // aborts a request when a newer one replaces it

// Returns {data, timing}, or null if replaced by a newer request or failed.
// throw_errors=true (the latency benchmark) rethrows failures.
export const run_lens = (prompt, N, throw_errors = false) => {
    if (!prompt.trim()) return Promise.resolve(null);
    if (lens_controller) lens_controller.abort();     // drop the stale request
    lens_controller = new AbortController();
    const controller = lens_controller;

    const run_btn = document.getElementById("logit-run");
    run_btn.disabled = true;
    run_btn.textContent = "Running…";

    return timed_post("/api/logit_lens",                // must match the route in app.py
        { prompt, top_k: N, model: MODEL_NAME }, "logit_lens", fill_logit_lens,
        { signal: controller.signal })
        .catch(err => {
            if (err.name === "AbortError") return null; // replaced by a newer request
            if (throw_errors) throw err;
            console.error("Logit lens request failed:", err);
            return null;
        })
        .finally(() => {
            if (controller !== lens_controller) return; // a newer request owns the button
            run_btn.disabled = false;
            run_btn.textContent = "Run";
        });
};

// ---------- Links from the Learn page (?tab=logit&prompt=...&top_k=...) ----------

export const open_logit_link = async (params) => {
    if (!params.has("prompt")) return;
    logit_prompt.value = params.get("prompt");
    if (params.has("top_k")) logit_N_selector.value = params.get("top_k");
    await run_lens(logit_prompt.value, read_N());
};

// ---------- Setup (called from index.js on DOMContentLoaded) ----------

export const init_logit_lens = () => {
    logit_prompt = document.getElementById("logit-prompt");
    logit_N_selector = document.getElementById("logit-count-input");
    const grid = document.querySelector("#logit-content .grid");
    unpin_popup = init_lens_popup(grid, document.getElementById("logit-popup"), td => {
        const pos = Number(td.dataset.pos), layer = Number(td.dataset.layer);
        const cell = logit_state.results[pos * logit_state.n_layers + layer];
        return { layer, token: logit_state.tokens[pos].text, ...cell };
    });

    // Enter in either box or clicking Run submits the form
    const logit_form = document.getElementById("logit-form");
    logit_form.addEventListener("submit", (ev) => {
        ev.preventDefault();                           // stop the page from reloading
        run_lens(logit_prompt.value, read_N());
    });
};
