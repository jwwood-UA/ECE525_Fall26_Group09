import { escape_token, prob_scale, fmt_pct } from "./index.js";

// One row: rank | token | probability bar | percentage
const popup_row = (rank, tok, p, is_truth) => `
    <li class="popup-row${is_truth ? " hit" : ""}">
        <span class="popup-rank">${rank}</span>
        <span class="popup-tok">${escape_token(tok)}</span>
        <span class="popup-bar-track"><span class="popup-bar" style="width:${prob_scale(p) * 100}%"></span></span>
        <span class="popup-pct">${fmt_pct(p)}</span>
    </li>`;

// Each grid owns its pinned cell. Read the current run only when a cell is opened.
export function init_lens_popup(grid, logit_popup, read_cell) {
    let pinned_td = null;
    const show_popup = td => {
        const { layer, token, ...celldat } = read_cell(td);
        const truthdat = celldat.reference_token;
        const has_truth = truthdat != null;
        const N = celldat.predictions.length;
        const rows = [];
        for (let i = 0; i < N; i++) {
            const tok = celldat.predictions[i].token;
            const p = celldat.predictions[i].probability;
            rows.push(popup_row(i + 1, tok, p, has_truth && celldat.predictions[i].token_id === truthdat.token_id));
        }
        // True next token ranked outside the top N: show it below a separator
        if (has_truth && truthdat.rank > N) {
            rows.push(`<li class="popup-sep"></li>`);
            rows.push(popup_row(`#${truthdat.rank}`, truthdat.token, truthdat.probability, true));
        }

        const note = has_truth
            ? `<span class="popup-key"></span>actual next token`
            : `No next token in the prompt`;
        const pin_hint = td === pinned_td ? " · click or Esc to close" : " · click to pin";

        logit_popup.innerHTML = `
            <div class="popup-title">
                Layer ${layer}
                <span class="popup-sub">after <span class="popup-tok">${escape_token(token)}</span></span>
            </div>
            <ol class="popup-rows">${rows.join("")}</ol>
            <div class="popup-note">${note}${pin_hint}</div>`;

        place_popup(td);
    };

    const hide_popup = () => logit_popup && logit_popup.classList.add("inactive");

    const pin_popup = (td) => {
        unpin_popup();
        pinned_td = td;
        td.classList.add("pinned");
        logit_popup.classList.add("pinned");
        show_popup(td);                                // redraw with the "close" hint
    };

    const unpin_popup = () => {
        if (pinned_td) pinned_td.classList.remove("pinned");
        pinned_td = null;
        if (logit_popup) logit_popup.classList.remove("pinned");
        hide_popup();
    };

    const place_popup = (td) => {
        const GAP = 8;
        const MARGIN = 8;
        logit_popup.classList.remove("inactive");      // must be visible to measure
        const rect = td.getBoundingClientRect();
        const w = logit_popup.offsetWidth;
        const h = logit_popup.offsetHeight;

        let left = rect.right + GAP;                   // prefer the right of the cell
        if (left + w > window.innerWidth - MARGIN) {
            left = rect.left - GAP - w;                // flip to the left
        }
        let top = rect.top;
        top = Math.min(top, window.innerHeight - MARGIN - h);
        top = Math.max(top, MARGIN);

        logit_popup.style.left = `${Math.max(left, MARGIN)}px`;
        logit_popup.style.top = `${top}px`;
    };

    // Hover preview (ignored while a popup is pinned)
    grid.addEventListener("pointerover", (e) => {
        if (pinned_td) return;
        const td = e.target.closest("td");
        if (td) show_popup(td);
        else hide_popup();
    });
    grid.addEventListener("pointerleave", () => {
        if (!pinned_td) hide_popup();
    });

    // Click a cell to pin/unpin; click anywhere else to unpin
    document.addEventListener("click", (e) => {
        if (logit_popup.contains(e.target)) return;          // clicks inside the pinned popup
        const td = e.target.closest("td");
        if (td && grid.contains(td)) {
            td === pinned_td ? unpin_popup() : pin_popup(td);
        } else if (pinned_td) {
            unpin_popup();
        }
    });
    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") unpin_popup();
    });

    // Keep a pinned popup attached to its cell; hide hover previews
    const follow = () => (pinned_td ? place_popup(pinned_td) : hide_popup());
    grid.closest(".content-pane").addEventListener("scroll", follow, true);
    window.addEventListener("resize", follow);

    return unpin_popup;
}
