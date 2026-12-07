// Activation patching page (tab 2). Calls POST /api/patching
// (operation "prepare" for tokens, then "patch" with source/target positions).
import { MODEL_NAME, MODEL_DATA, escape_token, prob_color, build_colorbar, fmt_pct, size_cells,
         timed_post, on_model_change } from "./index.js";



var source_prompt_input, target_prompt_input;
var source_position_input, target_position_input;
var layer_input, patch_prepare_button, patch_button;
var prompt_display_box, source_prompt_display, target_prompt_display;
var arcs_toggle;

var prepare_data = null;  // filled by prepare_patching() and used by run_patching()
var sweep_data = null;    // all-layer sweep (operation "patch")
var sweep_key = null;     // the request the sweep belongs to: reused while it still matches
var detail_data = null;   // one layer's internals (operation "patch_detail"), or null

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
}

var fill_position_inputs = () => {
    if (!prepare_data) return;
    source_position_input.innerHTML = "";
    target_position_input.innerHTML = "";
    for (const tok of prepare_data.source.tokens){
        const i = tok.position;
        const opt = document.createElement("option");
        opt.value = i;
        opt.innerHTML = escape_token(tok.text);
        source_position_input.appendChild(opt);
    }
    for (const tok of prepare_data.target.tokens){
        const i = tok.position;
        const opt = document.createElement("option");
        opt.value = i;
        opt.innerHTML = escape_token(tok.text);
        target_position_input.appendChild(opt);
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
    if (throw_errors) throw error;
    console.error(`Error ${what}:`, error);
    alert(`Error ${what}: ${error.message}`);
    return null;
};

export const prepare_patching = (throw_errors = false) =>
    timed_post("/api/patching", {
        operation: "prepare",
        model: MODEL_NAME,
        source_prompt: source_prompt_input.value,
        target_prompt: target_prompt_input.value,
    }, "prepare", (data) => {
        prepare_data = data;
        console.log("Patching prepare response:", data);
        fill_position_inputs();
        source_position_input.disabled = false;
        target_position_input.disabled = false;
        patch_button.disabled = false;
        layer_input.disabled = false;
        set_prompt_display();
    })
    .catch(error => report_error("preparing patching", error, throw_errors));

// Prompts, positions and model of the current form: identifies a sweep
var current_request = () => ({
    model: MODEL_NAME,
    source_prompt: source_prompt_input.value,
    target_prompt: target_prompt_input.value,
    source_position: parseInt(source_position_input.value),
    target_position: parseInt(target_position_input.value),
});

// Running state: Qwen requests take seconds, so say what is being computed
var set_running = (message) => {
    const status = document.getElementById("patch-status");
    status.textContent = message || "";
    status.classList.toggle("inactive", !message);
    patch_button.disabled = Boolean(message);
    patch_button.textContent = message ? "Running…" : "Run";
};

// The all-layer sweep for the current form. Returns {data, timing}.
export const request_sweep = () => {
    const req = current_request();
    return timed_post("/api/patching", { ...req, operation: "patch" }, "patch", (data) => {
        sweep_data = data;
        sweep_key = JSON.stringify(req);
        detail_data = null;
        console.log("Patching sweep response:", data);
        render_patch_results();
    });
};

// One layer's internals for the current form. Returns {data, timing}.
export const request_detail = (layer) =>
    timed_post("/api/patching", { ...current_request(), operation: "patch_detail", layer },
               "patch_detail", (data) => {
        detail_data = data;
        console.log("Patching detail response:", data);
        render_sweep();          // highlight the chosen column
        render_detail();
    });

// Run button / sweep-column click: re-run the sweep only if the prompts, positions or
// model changed; then fetch the detail if a layer is chosen. Returns the last
// request's {data, timing}, or null after reporting an error.
export const run_patching = async (throw_errors = false) => {
    const layer = parseInt(layer_input.value);
    let last = null;
    try {
        if (JSON.stringify(current_request()) !== sweep_key) {
            set_running("Patching each layer…");
            last = await request_sweep();
        }
        if (layer >= 0) {
            set_running(`Computing the detail for layer ${layer}…`);
            last = await request_detail(layer);
        } else if (detail_data) {
            detail_data = null;
            render_sweep();
            render_detail();
        }
        return last;
    } catch (error) {
        return report_error("running patching", error, throw_errors);
    } finally {
        set_running(null);
    }
};

// ---------- Results ----------

const tok_span = (text) => `<span class="tok">${escape_token(text)}</span>`;
const dark = (p) => (p > 0.55 ? " dark" : "");   // white text on dark backgrounds

// Summary line: what each prompt predicts on its own
var render_summary = () => {
    const { source, target, answers } = sweep_data;
    let html = `Source predicts ${tok_span(source.top1.text)} (${fmt_pct(source.top1.probability)})`
             + ` · Target predicts ${tok_span(target.top1.text)} (${fmt_pct(target.top1.probability)})`;
    if (answers.same_token) {
        html += `<div class="patch-warning">Both prompts predict the same token, so patching cannot change the answer. Try prompts with different answers.</div>`;
    }
    document.getElementById("patch-summary").innerHTML = html;
};

// Sweep grid: one column per patched layer (plus the unpatched run), three rows:
// the final top-1 token, p(source answer), p(target answer). Click a column for detail.
var render_sweep = () => {
    const { answers, baseline, results, n_layers } = sweep_data;
    const layer = detail_data ? detail_data.layer : null;
    // The last block is left out: nothing reads its output except the final prediction
    // at the last position, so patching it changes nothing elsewhere and only copies
    // the source's answer at the last position
    const columns = [{ label: "none", entry: baseline, layer: null }]
        .concat(results.filter(r => r.block_index < n_layers - 1)
                       .map(r => ({ label: r.block_index, entry: r, layer: r.block_index })));
    const col_attrs = (c) => {
        if (c.layer === null) return "";
        const sel = c.layer === layer ? " detail-col" : "";
        return ` data-layer="${c.layer}" class="sweep-col${sel}" title="Click to show the detail for layer ${c.layer}"`;
    };

    let html = `<thead><tr><th>Patched layer</th>`;
    for (const c of columns) html += `<th${col_attrs(c)}>${c.label}</th>`;
    html += `</tr></thead><tbody>`;

    const row = (header, value) => {
        html += `<tr><th>${header}</th>`;
        for (const c of columns) {
            const [p, text] = value(c.entry);
            html += `<td${col_attrs(c)} style="background:${prob_color(p)}"><div class="cell${dark(p)}">${text}</div></td>`;
        }
        html += `</tr>`;
    };
    row("Prediction", e => [e.top1.probability,
        `<span class="top-pred tok">${escape_token(e.top1.text)}</span><span>${fmt_pct(e.top1.probability)}</span>`]);
    row(`p(${tok_span(answers.expected.text)}) <span class="row-note">source</span>`,
        e => [e.expected_probability, fmt_pct(e.expected_probability)]);
    row(`p(${tok_span(answers.original.text)}) <span class="row-note">target</span>`,
        e => [e.original_probability, fmt_pct(e.original_probability)]);
    html += `</tbody>`;

    const grid = document.getElementById("patch-sweep-grid");
    grid.innerHTML = html;
    size_cells(grid);
};

// Detail grid (only when a layer was chosen): logit lens of the PATCHED run,
// tokens x layers like tab 1. Color = p(source answer) at that point.
// Cells the patch cannot reach (earlier layers, earlier tokens) are faded:
// their residual is identical to the clean run (divergence exactly 0).
var render_detail = () => {
    const detail_box = document.getElementById("patch-detail");
    if (!detail_data) {
        detail_box.classList.add("inactive");
        return;
    }
    detail_box.classList.remove("inactive");
    const { layer, lens, token_text, divergence } = detail_data;
    const { answers, target, n_layers } = sweep_data;   // the detail is always for the current sweep
    document.getElementById("patch-detail-title").innerHTML =
        `Inside the run patched at layer ${layer}: logit lens of every token`;

    if (selected_cell && selected_cell.pos >= target.tokens.length) selected_cell = null;
    let html = `<thead><tr><th>Token</th>`;
    for (let l = 0; l < n_layers; l++) html += `<th${l === layer ? ' class="detail-col"' : ""}>${l}</th>`;
    html += `</tr></thead><tbody>`;
    target.tokens.forEach((tok, pos) => {
        html += `<tr><th>${tok_span(tok.text)}</th>`;
        for (let l = 0; l < n_layers; l++) {
            // lens[run] holds parallel [layer][position] arrays; token_text maps ids to text
            const cell = { id: lens.patched.token_id[l][pos], p_top: lens.patched.probability[l][pos] };
            const clean = { id: lens.clean.token_id[l][pos], p_top: lens.clean.probability[l][pos],
                            p: lens.clean.expected_probability[l][pos] };
            cell.text = token_text[cell.id];
            clean.text = token_text[clean.id];
            const p = lens.patched.expected_probability[l][pos];
            const changed = divergence[l][pos] > 0;
            const classes = [changed ? "" : "unaffected",
                             l === layer && pos === target.position ? "patch-site" : ""].join(" ");
            const title = `Layer ${l}, after "${tok.text}"\n`
                + `patched top-1: "${cell.text}" (${fmt_pct(cell.p_top)})\n`
                + `clean top-1: "${clean.text}" (${fmt_pct(clean.p_top)})\n`
                + `p("${answers.expected.text}"): ${fmt_pct(p)} (clean ${fmt_pct(clean.p)})\n`
                + `change in residual: ${(divergence[l][pos] * 100).toFixed(1)}%`;
            const sel = selected_cell && selected_cell.layer === l && selected_cell.pos === pos ? " arc-source" : "";
            html += `<td class="${classes}${sel}" data-l="${l}" data-p="${pos}" style="background:${prob_color(p)}" title="${escape_attr(title)}">`;
            html += `<div class="cell${dark(p)}"><span class="top-pred tok">${escape_token(cell.text)}</span>`;
            if (cell.id !== clean.id) {
                html += `<span class="was-banner">was ${tok_span(clean.text)}</span>`;
            }
            html += `</div></td>`;
        }
        html += `</tr>`;
    });
    html += `</tbody>`;

    const grid = document.getElementById("patch-detail-grid");
    grid.innerHTML = html;
    size_cells(grid);
    document.getElementById("patch-colorbar-label").innerHTML = `p(${tok_span(answers.expected.text)})`;
    build_colorbar(document.getElementById("patch-colorbar"));
    draw_attention_arcs();
};

// ---------- Attention arcs on the detail grid ----------

const ARC_MIN_WEIGHT = 0.02;   // skip arcs too faint to see
var selected_cell = null;      // {layer, pos} clicked in the detail grid, or null

// Block b's attention reads the residual coming OUT of block b-1 (the cells in
// column b-1) and writes into block b's output (column b). So "query q attends to
// key k in block b" is an arc from cell (b-1, k) to cell (b, q). For block 0 the
// arc starts at the token's row header: the input embedding.
// Weight = attention FLOW in the patched run: the share of information the query
// actually reads from that key (attention x size of what the key passes on, summed
// over heads). Raw attention would overstate "sink" tokens like the first one.
// Thicker/darker = more.
//   orange: every later token attending TO the patched token (checkbox)
//   blue:   everything the selected cell attends to, i.e. where its input comes from
var draw_attention_arcs = () => {
    const scroll = document.querySelector("#patch-detail .grid-scroll");
    scroll.querySelector("svg.attn-arcs")?.remove();
    if (!detail_data) return;
    const grid = document.getElementById("patch-detail-grid");
    const body = grid.tBodies[0];
    if (!body || scroll.getBoundingClientRect().width === 0) return;   // hidden tab

    const box = scroll.getBoundingClientRect();
    const dx = scroll.scrollLeft - box.left, dy = scroll.scrollTop - box.top;
    // layer -1 -> cell 0, the token's row header
    const cell_rect = (layer, pos) => body.rows[pos].cells[layer + 1].getBoundingClientRect();

    const arc = (block, key, query, w, cls) => {
        if (w < ARC_MIN_WEIGHT) return "";
        const from = cell_rect(block - 1, key), to = cell_rect(block, query);
        const x1 = from.right + dx - 4, y1 = from.top + from.height / 2 + dy;
        const x2 = to.left + dx + 4, y2 = to.top + to.height / 2 + dy;
        // S-curve: leaves the source cell heading right and enters the target cell heading
        // right. The two cells sit in adjacent columns, so the curve stays within about a
        // third of a cell of their shared border and never runs past the edge of the grid.
        const c = (to.right - to.left) * 0.6;
        return `<path class="${cls}" d="M ${x1} ${y1} C ${x1 + c} ${y1} ${x2 - c} ${y2} ${x2} ${y2}"
            stroke-width="${(1 + 7 * w).toFixed(2)}" stroke-opacity="${(0.25 + 0.75 * w).toFixed(2)}"
            marker-end="url(#${cls}-head)"></path>`;
    };

    let paths = "";
    if (arcs_toggle.checked) {
        // Blocks after the patch, later tokens reading from the patched token
        const { attention_flow: flow, layer } = detail_data;
        const { target, n_layers } = sweep_data;
        const p = target.position;
        for (let b = layer + 1; b < n_layers; b++) {
            for (let q = p + 1; q < target.tokens.length; q++) {
                paths += arc(b, p, q, flow[b][q][p], "arc-patched");
            }
        }
    }
    if (selected_cell) {
        const { layer: b, pos: q } = selected_cell;
        const row = detail_data.attention_flow[b][q];              // shares over keys 0..q
        for (let k = 0; k <= q; k++) paths += arc(b, k, q, row[k], "arc-selected");
    }

    const marker = (cls) => `
        <marker id="${cls}-head" class="${cls}" viewBox="0 0 10 10" refX="8" refY="5"
                markerWidth="4" markerHeight="4" orient="auto">
            <path d="M0,0 L10,5 L0,10 z"></path>
        </marker>`;
    scroll.insertAdjacentHTML("beforeend", `
        <svg class="attn-arcs" width="${grid.offsetWidth}" height="${grid.offsetHeight}">
            <defs>${marker("arc-patched")}${marker("arc-selected")}</defs>
            ${paths}
        </svg>`);
};

// Click a detail cell to show where its information comes from; click again to clear
var select_detail_cell = (td) => {
    const grid = document.getElementById("patch-detail-grid");
    grid.querySelector("td.arc-source")?.classList.remove("arc-source");
    const cell = td ? { layer: +td.dataset.l, pos: +td.dataset.p } : null;
    const same = selected_cell && cell && selected_cell.layer === cell.layer && selected_cell.pos === cell.pos;
    selected_cell = same ? null : cell;
    if (selected_cell) td.classList.add("arc-source");
    draw_attention_arcs();
};

const escape_attr = (s) => String(s).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");

var render_patch_results = () => {
    if (!sweep_data) return;
    document.getElementById("patch-results").classList.remove("inactive");
    render_summary();
    render_sweep();
    render_detail();
};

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

    source_prompt_input.addEventListener("input", () => {
        source_position_input.innerHTML = "";
        patch_button.disabled = true;
        source_position_input.disabled = true;
        target_position_input.disabled = true;
        layer_input.disabled = true;
    });
    target_prompt_input.addEventListener("input", () => {
        target_position_input.innerHTML = "";
        patch_button.disabled = true;
        source_position_input.disabled = true;
        target_position_input.disabled = true;
        layer_input.disabled = true;
    });

    patch_prepare_button.addEventListener("click", (e) => {
        e.preventDefault();
        if (!source_prompt_input.value || !target_prompt_input.value) {
            alert("Please enter both source and target prompts.");
            return;
        }
        prepare_patching();
    });
    patch_button.addEventListener("click", (e) => {
        e.preventDefault();
        run_patching();
    });

    // Attention arcs: toggle, and redraw when cell sizes change or the tab is shown
    arcs_toggle = document.getElementById("patch-arcs-toggle");
    arcs_toggle.addEventListener("change", draw_attention_arcs);
    document.getElementById("patch-detail-grid").addEventListener("click", (e) => {
        const td = e.target.closest("td[data-l]");
        if (td) select_detail_cell(td);
    });
    new ResizeObserver(draw_attention_arcs).observe(document.getElementById("patch-detail-grid"));

    // Click a sweep column to see that layer's detail
    document.getElementById("patch-sweep-grid").addEventListener("click", (e) => {
        const col = e.target.closest("[data-layer]");
        if (!col || !sweep_data || patch_button.textContent !== "Run") return;   // ignore while running
        layer_input.value = col.dataset.layer;
        run_patching();
    });

    // Re-center the prompt lines on the chosen tokens
    source_position_input.addEventListener("change", set_prompt_display);
    target_position_input.addEventListener("change", set_prompt_display);
    // Token positions move when the box resizes or the tab is first shown
    new ResizeObserver(draw_patch_arrow).observe(prompt_display_box);

    fill_layer_options();
    on_model_change(reset_for_model);
};

// Layer dropdown: "None" (-1) plus one entry per layer of the current model
var fill_layer_options = () => {
    layer_input.innerHTML = "";
    // The last layer is left out: patching its output can't change the prediction
    // (except trivially at the last token); the sweep grid leaves it out too
    for (let i = -1; i < MODEL_DATA[MODEL_NAME].num_layers - 1; i++) {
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
    sweep_data = sweep_key = detail_data = null;
    selected_cell = null;
    fill_layer_options();
    for (const el of [source_position_input, target_position_input]) el.innerHTML = "";
    for (const el of [source_position_input, target_position_input, layer_input, patch_button]) el.disabled = true;
    for (const el of [source_prompt_display, target_prompt_display]) {
        el.querySelector(".prompt-tokens").innerHTML = "";
    }
    prompt_display_box.querySelector("svg.patch-arrow")?.remove();
    document.getElementById("patch-results").classList.add("inactive");
};
