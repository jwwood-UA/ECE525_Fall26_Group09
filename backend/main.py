"""Dispatch a unified backend request to one operation."""

from . import attention, logit_lens, patching, predict, tokenization


def _text(request, name):
    value = request.get(name)
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _integer(request, name, *, default=None, minimum=0, maximum=None):
    value = request.get(name, default)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return value


def run(request: dict, *, get_engine, get_tokenizer) -> dict:
    """Validate a decoded JSON request, then request its resource by model name."""
    if not isinstance(request, dict):
        raise ValueError("request must be a JSON object")
    operation = _text(request, "operation")
    model = _text(request, "model")
    if model not in ("gpt2", "qwen3"):
        raise ValueError(f"Unsupported model: {model}")

    if operation == "patch":
        source_prompt = _text(request, "source_prompt")
        target_prompt = _text(request, "target_prompt")
        source_position = _integer(request, "source_position")
        target_position = _integer(request, "target_position")
        return patching.run(
            get_engine(model),
            source_prompt=source_prompt,
            target_prompt=target_prompt,
            source_position=source_position,
            target_position=target_position,
        )

    if operation not in ("predict", "tokenize", "attention", "logit_lens"):
        raise ValueError(f"Unknown operation: {operation}")
    prompt = _text(request, "prompt")
    if operation == "tokenize":
        return tokenization.run(get_tokenizer(model), prompt=prompt)
    if operation == "predict":
        return predict.run(get_engine(model), prompt=prompt)
    if operation == "attention":
        position = _integer(request, "query_position")
        return attention.run(get_engine(model), prompt=prompt, query_position=position)

    top_k = _integer(request, "top_k", default=5, minimum=1, maximum=50)
    max_new_tokens = _integer(request, "max_new_tokens", default=1, maximum=1)
    return logit_lens.run(
        get_engine(model), prompt=prompt, top_k=top_k, max_new_tokens=max_new_tokens
    )
