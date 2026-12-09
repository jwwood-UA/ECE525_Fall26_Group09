import { init_lens_popup } from "./lens_popup.js";
import { percent } from "./measures.js";
// Activation patching page (tab 2). Calls POST /api/patching
// (operation "prepare" for tokens, then "patch" with source/target positions).
import { MODEL_NAME, MODEL_DATA, escape_token, prob_color, build_colorbar, fmt_pct,
         timed_post, on_model_change } from "./index.js";

var source_prompt_input, target_prompt_input;
var source_position_input, target_position_input;
var layer_input, patch_prepare_button, patch_button;
var prompt_display_box, source_prompt_display, target_prompt_display;
let controller, unpin_popup, detail;

var prepare_data = null;  // filled by prepare_patching() and used by the prompt display
var sweep_data = null;    // all-layer sweep (operation "patch")
var sweep_key = null;     // the request the sweep belongs to: reused while it still matches

// ---------- Prompt display (one line per prompt, above the grid) ----------

const PROMPT_WINDOW = 5;  // tokens shown on each side of the patch position

// One prompt line: label, then tokens center-5 .. center+5, with "…" where cut off
var prompt_line_html = (label, tokens, center) => {
    const lo = Math.max(0, center - PROMPT_WINDOW);
    const hi = Math.min(tokens.length - 1, center + PROMPT_WINDOW);
    // Label and tokens are separate grid cells: labels align left, tokens share a centerline
    let html = `<span class="prompt-label">${label}</span><span class="prompt-tokens">`;
    if (lo > 0) html += `<span class="prompt-ellipsis">…</span>`;
    for (let i = lo; i <= hi; i++) {
        const cls = i === center ? "prompt-token patch-position" : "prompt-token";
        html += `<span class="${cls}">${escape_token(tokens[i].text)}</span>`;
    }
    if (hi < tokens.length - 1) html += `<span class="prompt-ellipsis">…</span>`;
    return html + `</span>`;
};

// Arrow from the source token (top line) down to the target token (bottom line).
// Drawn in an SVG laid over the box, using the tokens' on-screen positions.
var draw_patch_arrow = () => {
    prompt_display_box.querySelector("svg.patch-arrow")?.remove();
    const from = source_prompt_display.querySelector(".patch-position");
    const to = target_prompt_display.querySelector(".patch-position");
    const box = prompt_display_box.getBoundingClientRect();
    if (!from || !to || box.width === 0) return;   // nothing selected, or tab hidden
    const f = from.getBoundingClientRect();
    const t = to.getBoundingClientRect();
    const dx = prompt_display_box.scrollLeft - box.left;  // box-relative, scroll-aware
    const dy = prompt_display_box.scrollTop - box.top;
    const x1 = f.left + f.width / 2 + dx, y1 = f.bottom + dy + 2;
    const x2 = t.left + t.width / 2 + dx, y2 = t.top + dy - 3;
    const y_mid = y1 + (y2 - y1) / 4;   // down, across, then down again
    prompt_display_box.insertAdjacentHTML("beforeend", `
        <svg class="patch-arrow" width="${prompt_display_box.scrollWidth}" height="${prompt_display_box.scrollHeight}">
            <defs>
                <marker id="patch-arrowhead" viewBox="0 0 10 10" refX="9" refY="5"
                        markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                    <path d="M0,0 L10,5 L0,10 z"></path>
                </marker>
            </defs>
            <path d="M ${x1} ${y1} V ${y_mid} H ${x2} V ${y2}" marker-end="url(#patch-arrowhead)"></path>
        </svg>`);
};

var set_prompt_display = () => {
    if (!prepare_data) return;
    const source_position = parseInt(source_position_input.value) || 0;
    const target_position = parseInt(target_position_input.value) || 0;
    source_prompt_display.innerHTML =
        prompt_line_html("Source Prompt:", prepare_data.source.tokens, source_position);
    target_prompt_display.innerHTML =
        prompt_line_html("Target Prompt:", prepare_data.target.tokens, target_position);
    draw_patch_arrow();
    const chosen = source_prompt_display.querySelector(".patch-position");
    prompt_display_box.scrollLeft = chosen.offsetLeft - prompt_display_box.clientWidth / 2;
}

var fill_position_inputs = () => {
    if (!prepare_data) return;
    for (const [select, side] of [[source_position_input, prepare_data.source], [target_position_input, prepare_data.target]]) {
        select.replaceChildren();
        for (const { position, text } of side.tokens) {
            select.add(new Option(position + " · " + text.replaceAll(" ", "␣"), position));
        }
    }
    // Preselect the first token where the prompts differ, in both dropdowns
    const src = prepare_data.source.tokens, tgt = prepare_data.target.tokens;
    const n = Math.min(src.length, tgt.length);
    let first_diff = 0;
    while (first_diff < n && src[first_diff].token_id === tgt[first_diff].token_id) first_diff++;
    if (first_diff === n) first_diff = n - 1;   // one prompt is a prefix of the other: use its last token
    source_position_input.value = first_diff;
    target_position_input.value = first_diff;
}

// Both requests return {data, timing} on success, or null after reporting the error.
// throw_errors=true (the latency benchmark) rethrows instead of showing an alert.
var report_error = (what, error, throw_errors) => {
    if (error.name === "AbortError") return null;
    if (throw_errors) throw error;
    console.error(`Error ${what}:`, error);
    alert(`Error ${what}: ${error.message}`);
    return null;
};

// One active operation. A new choice invalidates any pending response.
const post = (operation, body, render) => {
    controller?.abort();
    controller = new AbortController();
    const { signal } = controller;
    return timed_post("/api/patching", { ...body, operation }, operation, data => {
        if (!signal.aborted) render(data);
    }, { signal }).then(result => signal.aborted ? null : result);
};

export const prepare_patching = (throw_errors = false) => {
    reset_for_model();
    return post("prepare", {
        model: MODEL_NAME,
        source_prompt: source_prompt_input.value,
        target_prompt: target_prompt_input.value,
    }, data => {
        prepare_data = data;
        fill_position_inputs();
        source_position_input.disabled = target_position_input.disabled = patch_button.disabled = false;
        prompt_display_box.classList.remove("inactive");
        document.getElementById("patch-empty").classList.add("inactive");
        document.getElementById("patch-instructions").classList.remove("inactive");
        set_prompt_display();
    }).catch(error => report_error("preparing patching", error, throw_errors));
};

const current_request = () => ({
    model: MODEL_NAME,
    source_prompt: source_prompt_input.value,
    target_prompt: target_prompt_input.value,
    source_position: Number(source_position_input.value),
    target_position: Number(target_position_input.value),
});

const set_running = message => {
    const status = document.getElementById("patch-status");
    status.textContent = message || "";
    status.classList.toggle("inactive", !message);
    patch_button.disabled = Boolean(message) || !prepare_data;
    patch_button.textContent = message ? "Running…" : "Run";
};

export const request_sweep = () => {
    const req = current_request();
    return post("patch", req, data => {
        sweep_data = data;
        sweep_key = JSON.stringify(req);
        document.getElementById("patch-results").classList.remove("inactive");
        layer_input.disabled = false;
        render_summary();
        render_sweep();
    });
};

export const request_detail = layer => {
    layer_input.value = layer;
    select_block(layer);
    return post("patch_detail", { ...current_request(), layer }, render_detail);
};

const run_patching = async () => {
    if (!prepare_data) return;
    const layer = Number(layer_input.value);
    const prepared = prepare_data;
    try {
        if (JSON.stringify(current_request()) !== sweep_key) {
            set_running("Running a separate patch for each block…");
            if (!await request_sweep()) return;
        }
        if (layer >= 0) {
            set_running(`Reading predictions for Block ${layer}…`);
            await request_detail(layer);
        } else {
            controller?.abort();
            select_block(-1);
        }
    } catch (error) {
        report_error("running patching", error);
    } finally {
        if (prepared === prepare_data && layer === Number(layer_input.value)) set_running(null);
    }
};

const tok_span = text => `<span class="tok">${escape_token(text)}</span>`;
const chart = () => document.getElementById("patch-chart");

function render_summary() {
    const { source, target, answers } = sweep_data;
    const prediction = side => `${tok_span(side.top1.text)} (${percent(side.top1.probability)})`;
    document.getElementById("patch-summary").innerHTML =
        `Source predicts ${prediction(source)} · Target predicts ${prediction(target)}` +
        (answers.same_token ? '<div class="patch-warning">Both prompts predict the same token. Their probabilities share one line.</div>' : "");
    document.getElementById("patch-last").textContent = target.position === target.tokens.length - 1
        ? "At the last block, the copied state goes directly to the output head. This alone cannot locate knowledge."
        : "At the last block, no later attention can read the replaced position, so the final prediction stays unchanged.";
}

const answer_keys = () => sweep_data.answers.same_token ? ["expected"] : ["expected", "original"];
const value = (r, key) => r[key + "_probability"];
const scores = r => answer_keys().map((key, i) =>
        `<span class="answer-${i}">${tok_span(sweep_data.answers[key].text)} <b>${percent(value(r, key))}</b></span>`).join(" · ");

function show_block(layer) {
    const rows = sweep_data.results;
    const r = rows.find(row => row.block_index === layer) || rows[0];
    document.getElementById("patch-readout").innerHTML =
        `<strong>Block ${r.block_index}</strong> · ${scores(r)} · Top prediction ${tok_span(r.top1.text)} (${percent(r.top1.probability)})`;
}

function render_sweep() {
    const { baseline, results } = sweep_data;
    const rows = [...results].sort((a, b) => a.block_index - b.block_index);
    const series = answer_keys();
    const peak = Math.max(...[baseline, ...rows].flatMap(r => series.map(key => value(r, key))));
    const max = Math.max(0.01, Math.ceil(peak * 20) / 20);
    const left = 58, width = 798, bottom = 185, height = 165;
    const step = width / Math.max(1, rows.at(-1).block_index - rows[0].block_index);
    const x = r => left + (r.block_index - rows[0].block_index) * step;
    const y = p => bottom - height * p / max;
    let svg = '<svg viewBox="0 0 890 234" aria-label="Final next-token probability by patched block">';
    for (let i = 0; i <= 4; i++) {
        const v = max * i / 4;
        svg += `<line x1="${left}" x2="${left + width}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/>
            <text x="49" y="${y(v)+4}" text-anchor="end">${+(v*100).toFixed(2)}%</text>`;
    }
    series.forEach((key, i) => {
        const points = rows.map(r => `${x(r)},${y(value(r, key))}`).join(" ");
        svg += `<g fill="var(--s${i+1})"><polyline points="${points}" fill="none" stroke="var(--s${i+1})" stroke-width="2.5"/>`;
        for (const r of rows) svg += `<circle cx="${x(r)}" cy="${y(value(r,key))}" r="3.5"/>`;
        svg += "</g>";
    });
    for (const r of rows) {
        svg += `<text x="${x(r)}" y="204" text-anchor="middle">${r.block_index}</text>
            <rect data-layer="${r.block_index}" x="${x(r)-step/2}" width="${step}" y="6" height="203" rx="4"/>`;
    }
    chart().innerHTML = `<div class="patch-axis"><strong>Final next-token probability</strong>
        <span>Unpatched target · ${scores(baseline)}</span></div>
        ${svg}<text x="457" y="228" text-anchor="middle">Patched block</text></svg>`;
    chart().querySelectorAll("[data-layer]").forEach(hit => {
        hit.onpointerenter = () => show_block(Number(hit.dataset.layer));
        hit.onclick = () => {
            layer_input.value = hit.dataset.layer;
            run_patching();
        };
    });
    chart().onpointerleave = () => show_block(Number(layer_input.value));
    show_block(Number(layer_input.value));
}

function select_block(layer) {
    unpin_popup();
    detail = null;
    document.getElementById("patch-detail").classList.add("inactive");
    document.getElementById("patch-hint").classList.remove("inactive");
    for (const hit of chart().querySelectorAll("[data-layer]")) {
        hit.classList.toggle("chosen", Number(hit.dataset.layer) === layer);
    }
    show_block(layer);
    const hit = chart().querySelector(".chosen");
    if (hit && chart().scrollWidth > chart().clientWidth) {
        const offset = hit.getBoundingClientRect().left - chart().getBoundingClientRect().left;
        chart().scrollLeft += offset - chart().clientWidth / 2;
    }
}

function render_detail(data) {
    detail = data;
    const { layer, lens, token_text } = data;
    const { target, source, n_layers } = sweep_data;
    const location = side => `${tok_span(side.tokens[side.position].text)} (position ${side.position})`;
    document.getElementById("patch-detail-title").innerHTML =
        `Logit lens · Patched after Block ${layer} at ${location(target)} using the state from ${location(source)}.`;
    document.getElementById("patch-hint").classList.add("inactive");
    document.getElementById("patch-detail").classList.remove("inactive");
    const grid = document.getElementById("patch-detail-grid");
    let html = "<thead><tr><th>Token</th>";
    for (let l = 0; l < n_layers; l++) html += `<th>${l}</th>`;
    html += "</tr></thead><tbody>";
    target.tokens.forEach((tok, pos) => {
        html += `<tr><th>${pos} · ${tok_span(tok.text)}</th>`;
        for (let l = 0; l < n_layers; l++) {
            const text = token_text[lens.patched.token_id[l][pos]];
            const p = lens.patched.probability[l][pos];
            const site = l === layer && pos === target.position ? "patch-site" : "";
            html += `<td class="${site}" data-l="${l}" data-p="${pos}" style="background:${prob_color(p)}">
                <div class="cell${p > 0.55 ? " dark" : ""}">${tok_span(text)}</div></td>`;
        }
        html += "</tr>";
    });
    grid.innerHTML = html + "</tbody>";
    for (const cell of grid.querySelectorAll("td")) {
        const { l, p } = cell.dataset;
        cell.setAttribute("aria-label", `Block ${l} · position ${p} → "${token_text[lens.patched.token_id[l][p]]}" (${fmt_pct(lens.patched.probability[l][p])})`);
    }
    document.getElementById("patch-colorbar-label").textContent = "Top prediction probability";
    build_colorbar(document.getElementById("patch-colorbar"));
    const site = grid.querySelector(".patch-site");
    const rowLabel = site.parentElement.cells[0].offsetWidth;
    grid.parentElement.scrollLeft = site.offsetLeft - Math.max(rowLabel, grid.parentElement.clientWidth / 3);
}

function clear_results() {
    unpin_popup();
    detail = null;
    controller?.abort();
    sweep_data = sweep_key = null;
    layer_input.value = -1;
    layer_input.disabled = true;
    chart().onpointerleave = null;
    chart().replaceChildren();
    document.getElementById("patch-detail-grid").replaceChildren();
    document.getElementById("patch-results").classList.add("inactive");
    document.getElementById("patch-detail").classList.add("inactive");
    set_running(null);
}
// ---------- Setup (called from index.js on DOMContentLoaded) ----------
export const init_patching = () => {
    source_prompt_input = document.getElementById("patch-source-prompt");
    target_prompt_input = document.getElementById("patch-target-prompt");
    source_position_input = document.getElementById("patch-source-position-input");
    target_position_input = document.getElementById("patch-target-position-input");
    patch_prepare_button = document.getElementById("patch-prepare");
    patch_button = document.getElementById("patch-run");
    prompt_display_box = document.getElementById("patch-prompt-display-box");
    source_prompt_display = document.getElementById("patch-source-prompt-display");
    target_prompt_display = document.getElementById("patch-target-prompt-display");
    layer_input = document.getElementById("patch-layer-input");

    const grid = document.getElementById("patch-detail-grid");
    unpin_popup = init_lens_popup(grid, document.getElementById("patch-popup"), td => {
        const layer = Number(td.dataset.l), pos = Number(td.dataset.p);
        const { tokens } = sweep_data.target;
        const { top5, reference } = detail.lens.patched;
        const next = tokens[pos + 1];
        return {
            layer, token: tokens[pos].text,
            predictions: top5[layer][pos].map(t => ({ ...t, token: detail.token_text[t.token_id] })),
            reference_token: next && { ...reference[layer][pos], token: next.text, token_id: next.token_id },
        };
    });
    layer_input.addEventListener("change", run_patching);
    for (const input of [source_prompt_input, target_prompt_input]) input.addEventListener("input", reset_for_model);
    for (const select of [source_position_input, target_position_input]) {
        select.addEventListener("change", () => {
            clear_results();
            set_prompt_display();
        });
    }

    patch_prepare_button.addEventListener("click", (e) => {
        e.preventDefault();
        if (!source_prompt_input.value.trim() || !target_prompt_input.value.trim()) {
            alert("Please enter both source and target prompts.");
            return;
        }
        prepare_patching();
    });
    document.getElementById("patching-form").addEventListener("submit", (e) => {
        e.preventDefault();
        run_patching();
    });

    // Token positions move when the box resizes or the tab is first shown
    new ResizeObserver(draw_patch_arrow).observe(prompt_display_box);

    fill_layer_options();
    on_model_change(reset_for_model);
};

// ---------- Links from the Learn page (?tab=patch&source=...&target=...) ----------

// Fill the prompts, prepare, pick the positions and layer, and run. Positions and
// layer that do not exist for these prompts keep the defaults.
export const open_patching_link = async (params) => {
    if (!params.has("source") && !params.has("target")) return;
    if (params.has("source")) source_prompt_input.value = params.get("source");
    if (params.has("target")) target_prompt_input.value = params.get("target");
    if (!(await prepare_patching())) return;
    const choose = (select, name) => {
        const value = params.get(name);
        if (value !== null && [...select.options].some(o => o.value === value)) select.value = value;
    };
    choose(source_position_input, "source_pos");
    choose(target_position_input, "target_pos");
    choose(layer_input, "layer");
    set_prompt_display();
    await run_patching();
};

// Layer dropdown: "None" (-1) plus one entry per layer of the current model
var fill_layer_options = () => {
    layer_input.innerHTML = "";
    for (let i = -1; i < MODEL_DATA[MODEL_NAME].num_layers; i++) {
        const opt = document.createElement("option");
        opt.value = i;
        opt.innerHTML = i === -1 ? "None" : `${i}`;
        layer_input.appendChild(opt);
    }
    layer_input.value = -1;
};

// A new model tokenizes differently and has a different depth: start over from "prepare"
var reset_for_model = () => {
    prepare_data = null;
    clear_results();
    document.getElementById("patch-instructions").classList.add("inactive");
    fill_layer_options();
    for (const el of [source_position_input, target_position_input]) el.innerHTML = "";
    for (const el of [source_position_input, target_position_input, layer_input, patch_button]) el.disabled = true;
    for (const el of [source_prompt_display, target_prompt_display]) {
        el.replaceChildren();
    }
    prompt_display_box.querySelector("svg.patch-arrow")?.remove();
    prompt_display_box.classList.add("inactive");
    document.getElementById("patch-empty").classList.remove("inactive");
    document.getElementById("patch-results").classList.add("inactive");
};
