// Latency benchmark. Run from the browser console:
//     await run_latency_benchmark()                         // both models, all sizes, 5 reps
//     await run_latency_benchmark({ models: ["gpt2"], sizes: ["short"], reps: 3 })
//     download_latency_csv()                                // raw timings of the last run
// It drives the real page (same requests, same rendering), so "display" includes
// building the grids, layout and paint. Every normal request is also timed and
// logged to the console as "[latency] ...", and kept in window.latency_log.
import { MODEL_NAME, MODEL_DATA, latency_log, set_model, show_pane } from "./index.js";
import { run_lens } from "./logit_lens.js";
import { prepare_patching, request_sweep, request_detail } from "./patching.js";
import { run_attention } from "./attention.js";

// Minimal pairs (same token count in both models) at three lengths: 14 / 36 / ~92 tokens
const TAIL = "When Mary and John went to the store, {} gave a drink to";
const PREFIX = {
    short: "",
    medium: "It was a warm Saturday afternoon and the market in the small town was busy with people buying fruit and bread. ",
    long: "It was a warm Saturday afternoon and the market in the small town was busy with people buying fruit, bread, cheese "
        + "and fresh flowers. Children ran between the stalls while their parents talked with neighbors about the weather, the "
        + "harvest and the festival planned for next weekend. Music drifted from a cafe on the corner, and the smell of coffee "
        + "filled the square. An old dog slept in the shade nearby. ",
};
// prepare = two predict calls (app.py); patch_detail recomputes the source and clean
// runs each time (no server cache); attention = attention_flow for every position.
const OPERATIONS = ["logit_lens", "attention", "prepare", "patch", "patch_detail"];

let last_rows = [];

const set_value = (id, value) => { document.getElementById(id).value = value; };

// One operation through the real UI path; returns its timing
const run_operation = async (op, source, target, n_layers) => {
    if (op === "logit_lens") {
        show_pane("logit-content");
        set_value("logit-prompt", target);
        return (await run_lens(target, 5, true))?.timing;
    }
    if (op === "attention") {
        show_pane("attention-content");
        set_value("attention-prompt", target);
        return (await run_attention(target, true))?.timing;
    }
    show_pane("patch-content");
    set_value("patch-source-prompt", source);
    set_value("patch-target-prompt", target);
    if (op === "prepare") return (await prepare_patching(true))?.timing;
    await prepare_patching(true);              // fills and preselects the token dropdowns (not timed here)
    if (op === "patch") return (await request_sweep()).timing;
    await request_sweep();                     // the detail is shown with its sweep (not timed here)
    return (await request_detail(Math.floor(n_layers / 2))).timing;
};

const quantile = (xs, q) => {
    const s = [...xs].sort((a, b) => a - b);
    const i = (s.length - 1) * q, lo = Math.floor(i), hi = Math.ceil(i);
    return s[lo] + (s[hi] - s[lo]) * (i - lo);
};

const summarize = (rows) => {
    const groups = new Map();
    for (const r of rows) {
        const key = `${r.model}|${r.size}|${r.op}`;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(r);
    }
    return [...groups.values()].map(g => {
        const col = (name) => g.map(r => r[name]).filter(v => v != null);
        const med = (name) => Math.round(quantile(col(name), 0.5));
        return {
            model: g[0].model, size: g[0].size, tokens: g[0].tokens, op: g[0].op, n: g.length,
            "server med": med("server_ms"),
            "transfer med": med("transfer_ms"),
            "display med": med("display_ms"),
            "total med": med("total_ms"),
            "total p90": Math.round(quantile(col("total_ms"), 0.9)),
            "total min": Math.round(Math.min(...col("total_ms"))),
            "total max": Math.round(Math.max(...col("total_ms"))),
            KB: Math.round(g[0].payload_kb),
        };
    });
};

export const run_latency_benchmark = async ({
    models = Object.keys(MODEL_DATA), sizes = Object.keys(PREFIX), operations = OPERATIONS, reps = 5,
} = {}) => {
    const start_model = MODEL_NAME;
    const rows = [];
    const cold = [];
    try {
        for (const model of models) {
            set_model(model);
            const n_layers = MODEL_DATA[model].num_layers;
            // Warm-up: the first request may load the model; not part of the statistics
            const t0 = performance.now();
            await run_operation("prepare", PREFIX.short + TAIL.replace("{}", "John"),
                                PREFIX.short + TAIL.replace("{}", "Mary"), n_layers);
            cold.push({ model, "first request ms (may include model load)": Math.round(performance.now() - t0) });

            for (const size of sizes) {
                const source = PREFIX[size] + TAIL.replace("{}", "John");
                const target = PREFIX[size] + TAIL.replace("{}", "Mary");
                for (const op of operations) {
                    await run_operation(op, source, target, n_layers);       // warm-up per case
                    for (let rep = 0; rep < reps; rep++) {
                        const timing = await run_operation(op, source, target, n_layers);
                        rows.push({ ...timing, model, size, op, rep });
                        console.log(`[benchmark] ${model} ${size} ${op} ${rep + 1}/${reps}`);
                    }
                }
            }
        }
    } finally {
        set_model(start_model);
    }
    last_rows = rows;
    const summary = summarize(rows);
    console.table(cold);
    console.table(summary);
    window.latency_summary = summary;
    return summary;
};

export const download_latency_csv = () => {
    if (!last_rows.length) return console.warn("Run run_latency_benchmark() first.");
    const cols = ["model", "size", "tokens", "op", "rep", "server_ms", "transfer_ms", "round_trip_ms",
                  "display_ms", "total_ms", "payload_kb", "at"];
    const csv = [cols.join(",")].concat(last_rows.map(r => cols.map(c => r[c] ?? "").join(","))).join("\n");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    link.download = `latency_${new Date().toISOString().slice(0, 19).replace(/:/g, "-")}.csv`;
    link.click();
    URL.revokeObjectURL(link.href);
};

// Called from index.js on DOMContentLoaded: expose the benchmark to the console
export const init_latency = () => {
    window.run_latency_benchmark = run_latency_benchmark;
    window.download_latency_csv = download_latency_csv;
    window.latency_log = latency_log;
};
