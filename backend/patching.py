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


def _lens(engine, block_outputs, expected_id, target_tokens=None):
    """Logit lens of every (layer, position): top-1 id, its probability, and p(expected)."""
    import torch

    _, final_norm, output_head = engine.lens_modules()
    top_ids, top_probabilities, expected = [], [], []
    top5, references = [], []
    if target_tokens is not None:
        next_ids = [t["token_id"] for t in target_tokens[1:]]
    with torch.inference_mode():
        for hidden in block_outputs:              # one block at a time: Qwen vocab is ~152k
            logits = output_head(final_norm(hidden[0])).float()
            probabilities = logits.softmax(dim=-1)
            if target_tokens is None:
                top_probability, top_id = probabilities.max(dim=-1)
            else:
                # Reuse the patched readout. Keep full-vocabulary probabilities.
                scores, ids = probabilities.topk(5, dim=-1)
                top_probability, top_id = scores[:, 0], ids[:, 0]
                top5.append([
                    [{"token_id": i, "probability": p} for i, p in zip(row_ids, row_scores)]
                    for row_ids, row_scores in zip(ids.tolist(), scores.tolist())
                ])
                # Rank the actual next prompt token, including when outside the top five.
                positions = range(len(next_ids))
                actual = logits[positions, next_ids]
                ranks = (logits[:-1] > actual[:, None]).sum(dim=-1) + 1
                references.append([
                    {"rank": rank, "probability": p}
                    for rank, p in zip(ranks.tolist(), probabilities[positions, next_ids].tolist())
                ] + [None])
            top_ids.append(top_id.tolist())
            top_probabilities.append([round(p, 6) for p in top_probability.tolist()])
            expected.append([round(p, 6) for p in probabilities[:, expected_id].tolist()])
    lens = {"token_id": top_ids, "probability": top_probabilities, "expected_probability": expected}
    if target_tokens is not None:
        lens.update(top5=top5, reference=references)
    return lens


def detail(
    engine,
    *,
    source_prompt: str,
    target_prompt: str,
    source_position: int,
    target_position: int,
    layer: int,
) -> dict:
    """Internals of the run patched at one block, next to the clean target run.

    Only what run() does not already return:
    lens[clean | patched]: token_id / probability / expected_probability, each
        [layer][position]: logit-lens top-1 and p(source answer)
    lens.patched: also top5 and reference, indexed by [layer][position]
    token_text: text of every token id in lens
    divergence[layer][position]: ||h_patched - h_clean|| / ||h_clean||
    attention_flow[block][query][key <= query]: share of information each query reads
        from each earlier key in the patched run (see ModelEngine._attention_flow)
    """
    import torch

    start = perf_counter()
    source, source_ids = _prepare(engine, source_prompt, source_position, "source_position")
    target, target_ids = _prepare(engine, target_prompt, target_position, "target_position")
    n_layers = len(engine.lens_modules()[0])
    if type(layer) is not int or not 0 <= layer < n_layers:
        raise ValueError(f"layer must be an integer between 0 and {n_layers - 1}")

    output, vectors = engine.forward(source_ids, capture_position=source_position)
    expected_id = engine.last_prediction(output)[0]["token_id"]
    vector = vectors[layer]
    _, clean = engine.forward(target_ids, capture_blocks=True)
    output, patched = engine.forward(target_ids, patch=(layer, target_position, vector),
                                     capture_blocks=True, attention_flow=True)
    # The capture of the patched block sees its output before the replacement
    patched[layer] = patched[layer].clone()
    patched[layer][0, target_position] = vector

    lens = {"clean": _lens(engine, clean, expected_id), "patched": _lens(engine, patched, expected_id, target["tokens"])}
    ids = {i for run in lens.values() for row in run["token_id"] for i in row}
    ids.update(t["token_id"] for block in lens["patched"]["top5"] for row in block for t in row)
    tokenizer = engine.resource.tokenizer
    with torch.inference_mode():
        clean, patched = torch.cat(clean).float(), torch.cat(patched).float()   # [layer, position, hidden]
        divergence = (patched - clean).norm(dim=-1) / clean.norm(dim=-1).clamp_min(1e-6)
    flow = output.attention_flow.tolist()

    return {
        "model": CHECKPOINTS[engine.resource.model][0],
        "method": "residual_patching_detail",
        "layer": layer,
        "lens": lens,
        "token_text": {i: tokenizer.decode([i], clean_up_tokenization_spaces=False) for i in sorted(ids)},
        "divergence": [[round(d, 4) for d in row] for row in divergence.tolist()],
        # Keys after the query are always 0 (causal): send only keys 0..q
        "attention_flow": [[[round(w, 4) for w in row[:q + 1]] for q, row in enumerate(block)]
                           for block in flow],
        "compute_seconds": perf_counter() - start,
    }
