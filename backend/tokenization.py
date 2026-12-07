from time import perf_counter

from backend.model import TokenizerResource, tokenize_prompt


def run(tokenizer: TokenizerResource, *, prompt: str) -> dict:
    start = perf_counter()
    return {
        "model": tokenizer.model,
        "prompt": prompt,
        "tokens": tokenize_prompt(tokenizer, prompt),
        "compute_seconds": perf_counter() - start,
    }
