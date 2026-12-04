from time import perf_counter

from backend.model import CHECKPOINTS, tokenize_prompt


def _prepare(engine, prompt, position, field):
    tokens = tokenize_prompt(engine.resource, prompt)
    ids = engine.prepare_input(tokens, operation="patch")
    if type(position) is not int or not 0 <= position < len(tokens):
        raise ValueError(f"{field} must be an integer between 0 and {len(tokens) - 1}")
    return {"prompt": prompt, "tokens": tokens, "position": position}, ids


def _scores(top1, probabilities, original_id, expected_id):
    return {
        "top1": top1,
        "original_probability": probabilities[original_id].item(),
        "expected_probability": probabilities[expected_id].item(),
    }


def run(
    engine,
    *,
    source_prompt: str,
    target_prompt: str,
    source_position: int,
    target_position: int,
) -> dict:
    start = perf_counter()
    source, source_ids = _prepare(engine, source_prompt, source_position, "source_position")
    target, target_ids = _prepare(engine, target_prompt, target_position, "target_position")

    output, vectors = engine.forward(source_ids, capture_position=source_position)
    source["top1"], _ = engine.last_prediction(output)
    output, _ = engine.forward(target_ids)
    target["top1"], probabilities = engine.last_prediction(output)
    original_id = target["top1"]["token_id"]
    expected_id = source["top1"]["token_id"]
    baseline = _scores(target["top1"], probabilities, original_id, expected_id)

    results = []
    for layer, vector in enumerate(vectors):
        output, _ = engine.forward(target_ids, patch=(layer, target_position, vector))
        top1, probabilities = engine.last_prediction(output)
        scores = _scores(top1, probabilities, original_id, expected_id)
        results.append({"block_index": layer, **scores})

    return {
        "model": CHECKPOINTS[engine.resource.model][0],
        "n_layers": len(vectors),
        "method": "residual_patching",
        "source": source,
        "target": target,
        "answers": {
            "original": {"token_id": original_id, "text": target["top1"]["text"]},
            "expected": {"token_id": expected_id, "text": source["top1"]["text"]},
            "same_token": original_id == expected_id,
        },
        "baseline": baseline,
        "results": results,
        "compute_seconds": perf_counter() - start,
    }
