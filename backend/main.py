"""Dispatch a unified backend request to one operation."""

import argparse
import json
import sys
from pathlib import Path

# Direct script execution starts with backend/ on the import path.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import attention, logit_lens, model, patching, predict, tokenization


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


def run(request: dict, *, get_engine=model.get_engine, get_tokenizer=model.get_tokenizer) -> dict:
    """Validate a decoded JSON request, then request its resource by model name."""
    if not isinstance(request, dict):
        raise ValueError("request must be a JSON object")
    operation = _text(request, "operation")
    model = _text(request, "model")
    if model not in ("gpt2", "qwen3"):
        raise ValueError(f"Unsupported model: {model}")

    if operation == "tokenize":
        prompt = _text(request, "prompt")
        return tokenization.run(get_tokenizer(model), prompt=prompt)

    if operation == "predict":
        prompt = _text(request, "prompt")
        return predict.run(get_engine(model), prompt=prompt)

    if operation == "logit_lens":
        prompt = _text(request, "prompt")
        top_k = _integer(request, "top_k", default=5, minimum=1, maximum=50)
        max_new_tokens = _integer(request, "max_new_tokens", default=1, maximum=1)
        return logit_lens.run(
            get_engine(model), prompt=prompt, top_k=top_k, max_new_tokens=max_new_tokens
        )

    if operation == "attention":
        prompt = _text(request, "prompt")
        position = _integer(request, "query_position")
        return attention.run(get_engine(model), prompt=prompt, query_position=position)

    if operation == "attention_flow":
        return attention.flow(get_engine(model), prompt=_text(request, "prompt"))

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

    if operation == "patch_detail":
        return patching.detail(
            get_engine(model),
            source_prompt=_text(request, "source_prompt"),
            target_prompt=_text(request, "target_prompt"),
            source_position=_integer(request, "source_position"),
            target_position=_integer(request, "target_position"),
            layer=_integer(request, "layer"),
        )

    raise ValueError(f"Unknown operation: {operation}")


def main():
    parser = argparse.ArgumentParser(description="Run one backend JSON request")
    parser.add_argument("--request", required=True, type=Path, help="request JSON file")
    args = parser.parse_args()
    try:
        with args.request.open(encoding="utf-8") as stream:
            request = json.load(stream)
        response = run(request)
    except (OSError, ValueError, NotImplementedError) as error:
        parser.exit(1, f"{error}\n")
    # Token text is not ASCII (e.g. Qwen's full-width punctuation); a Windows console
    # defaults to a legacy code page that cannot encode it
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(response, ensure_ascii=False))


if __name__ == "__main__":
    main()
