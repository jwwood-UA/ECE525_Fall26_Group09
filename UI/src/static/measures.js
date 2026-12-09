// Both measures use fractions over the visible key positions for one query.
export const MEASURES = {
    attention_weights: {
        name: "Attention weight (mean across heads)",
        description: "Average the attention weight assigned to each position across all heads.",
    },
    attention_flow: {
        name: "Relative attention output contribution",
        description: "For each position, combine the heads’ weighted value vectors through the output projection. Divide that vector’s length by the sum of all positions’ vector lengths.",
    },
};
export const percent = value => (100 * value).toFixed(2) + "%";
