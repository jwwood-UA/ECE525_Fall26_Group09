from time import perf_counter

from backend.model import tokenize_prompt


def run(engine, *, prompt: str, query_position: int) -> dict:
    start = perf_counter()
    tokens = tokenize_prompt(engine.resource, prompt)
    input_ids = engine.prepare_input(tokens, operation="attention")
    if type(query_position) is not int or not 0 <= query_position < len(tokens):
        raise ValueError(f"query_position must be an integer between 0 and {len(tokens) - 1}")

    output, _ = engine.forward(input_ids, output_attentions=True)
    return {
        "model": engine.resource.model,
        "query_position": query_position,
        "tokens": tokens,
        "weights": [layer[0, :, query_position, :].tolist() for layer in output.attentions],
        "compute_seconds": perf_counter() - start,
    }


def _lower_triangle(tensor):
    """[layer, query, key] -> nested lists with only keys 0..query (later keys are
    always 0 under the causal mask), rounded to keep the JSON short."""
    return [[[round(value, 4) for value in row[:query + 1]] for query, row in enumerate(layer)]
            for layer in tensor.tolist()]


def flow(engine, *, prompt: str) -> dict:
    """Attention of every query position at once, in two measures:

    attention_weights[layer][query][key]: attention weight averaged over heads
    attention_flow[layer][query][key]: share of information the query reads from the
        key, attention x size of what the key passes on (see ModelEngine._attention_flow)
    """
    import torch

    start = perf_counter()
    tokens = tokenize_prompt(engine.resource, prompt)
    input_ids = engine.prepare_input(tokens, operation="attention_flow")
    output, _ = engine.forward(input_ids, attention_flow=True)
    weights = torch.stack([layer[0].float().mean(dim=0) for layer in output.attentions])
    return {
        "model": engine.resource.model,
        "tokens": tokens,
        "n_layers": len(output.attentions),
        "attention_weights": _lower_triangle(weights),
        "attention_flow": _lower_triangle(output.attention_flow),
        "compute_seconds": perf_counter() - start,
    }
