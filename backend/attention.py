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
