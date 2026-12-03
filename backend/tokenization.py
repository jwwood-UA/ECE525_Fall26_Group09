from backend.model import TokenizerResource, tokenize_prompt


def run(tokenizer: TokenizerResource, *, prompt: str) -> dict:
    return {
        "model": tokenizer.model,
        "prompt": prompt,
        "tokens": tokenize_prompt(tokenizer, prompt),
    }
