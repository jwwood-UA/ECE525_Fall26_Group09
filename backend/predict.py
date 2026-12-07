from time import perf_counter

from backend.model import ModelEngine, tokenize_prompt


def run(engine: ModelEngine, *, prompt: str) -> dict:
    start = perf_counter()
    tokens = tokenize_prompt(engine.resource, prompt)
    return {
        "model": engine.resource.model,
        "prompt": prompt,
        "tokens": tokens,
        "top1": engine.next_token(tokens),
        "compute_seconds": perf_counter() - start,
    }
