from time import perf_counter
from uuid import uuid4

from backend.model import tokenize_prompt


def _build_results(engine, tokens, block_outputs, top_k):
    _, final_norm, output_head = engine.lens_modules()
    tokenizer = engine.resource.tokenizer
    layers = len(block_outputs)
    results = [None] * (len(tokens) * layers)
    for layer, hidden in enumerate(block_outputs):
        start = 0
        for chunk in hidden[0].split(16):
            logits = output_head(final_norm(chunk)).float()
            probabilities = logits.softmax(dim=-1)
            values, ids = probabilities.topk(top_k, dim=-1)
            for offset, (scores, candidates) in enumerate(zip(values.tolist(), ids.tolist())):
                position = start + offset
                predictions = [
                    {"token_id": token_id,
                     "token": tokenizer.decode([token_id], clean_up_tokenization_spaces=False),
                     "probability": score, "rank": rank}
                    for rank, (token_id, score) in enumerate(zip(candidates, scores), start=1)
                ]
                target = tokens[position + 1] if position + 1 < len(tokens) else None
                reference = None
                if target is not None:
                    token_id = target["token_id"]
                    row = logits[offset]
                    reference = {
                        "token_id": token_id, "token": target["text"],
                        "rank": 1 + (row > row[token_id]).sum().item(),
                        "probability": probabilities[offset, token_id].item(),
                    }
                results[position * layers + layer] = {
                    "block_index": layer, "token_position": position,
                    "target_token_position": target["position"] if target else None,
                    "generation_step": target["generation_step"] if target else None,
                    "predictions": predictions, "reference_token": reference,
                }
            start += len(chunk)
    return results


def run(engine, *, prompt: str, top_k: int, max_new_tokens: int) -> dict:
    import torch

    start = perf_counter()
    tokens = tokenize_prompt(engine.resource, prompt)
    input_ids = engine.prepare_input(tokens, operation="logit_lens", max_new_tokens=max_new_tokens)
    for token in tokens:
        token.update(source="input", generation_step=None)
    input_count = len(tokens)
    tokenizer = engine.resource.tokenizer
    generated_ids = []
    stop_reason = "max_new_tokens"
    with torch.inference_mode():
        output, hidden = engine.forward(input_ids, capture_blocks=True, use_cache=bool(max_new_tokens))
        if max_new_tokens:
            next_id = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            token_id = next_id.item()
            generated_ids.append(token_id)
            tokens.append({
                "position": input_count, "token_id": token_id,
                "text": tokenizer.decode([token_id], clean_up_tokenization_spaces=False),
                "source": "generated", "generation_step": 0,
            })
            if token_id == tokenizer.eos_token_id:
                stop_reason = "eos_token"
            _, generated_hidden = engine.forward(
                next_id, capture_blocks=True, use_cache=True, past_key_values=output.past_key_values
            )
            hidden = [torch.cat((prompt_layer, new_layer), dim=1)
                      for prompt_layer, new_layer in zip(hidden, generated_hidden)]
        results = _build_results(engine, tokens, hidden, top_k)

    return {
        "schema_version": "1.1", "request_id": str(uuid4()), "status": "success",
        "model": engine.resource.model, "method": "logit_lens", "is_mock": False,
        "input_text": prompt, "max_new_tokens": max_new_tokens, "top_k": top_k,
        "n_layers": len(hidden), "context_window": engine.model.config.max_position_embeddings,
        "input_token_count": input_count, "generated_token_count": len(generated_ids),
        "generated_text": tokenizer.decode(generated_ids, clean_up_tokenization_spaces=False),
        "output_text": tokenizer.decode([t["token_id"] for t in tokens], clean_up_tokenization_spaces=False),
        "stop_reason": stop_reason, "tokens": tokens, "results": results,
        "compute_seconds": perf_counter() - start,
    }
