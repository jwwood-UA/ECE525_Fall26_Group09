from backend.model import ModelEngine, tokenize_prompt


def run(engine: ModelEngine, *, prompt: str) -> dict:
    tokens = tokenize_prompt(engine.resource, prompt)
    return {
        "model": engine.resource.model,
        "prompt": prompt,
        "tokens": tokens,
        "top1": engine.next_token(tokens),
    }
