"""Independent residual patching, token preparation, and a JSON CLI."""
import argparse
import json
import os
from collections import OrderedDict
from pathlib import Path
from time import perf_counter

import torch

from model import ModelEngine, ModelWrapper, RequestError, validate_prompt


def _rounded(tensor, places):
    """Tensor -> nested lists rounded to `places` decimals. Rounding in float64 keeps
    the JSON short ("0.1235", not the float32 echo "0.12349999696016312")."""
    scale = 10 ** places
    return (tensor.double() * scale).round().div(scale).tolist()


class Patching(ModelWrapper):
    """Compare fixed next-token answers after one residual replacement per run."""

    CACHE_SIZE = 4   # prompt pairs whose unpatched runs are kept (see _cached_runs)

    @property
    def patchable_layers(self):
        """Blocks worth patching: all but the last (see patch())."""
        return self.n_layers - 1

    # ---------- shared helpers ----------

    def _pair_inputs(self, model, source_prompt, target_prompt):
        model = self.model_name if model is None else model
        sides = []
        for prompt in (source_prompt, target_prompt):
            validate_prompt(prompt, self.settings)
            if model != self.model_name:
                raise RequestError(f"This engine loaded {self.model_name!r}, not {model!r}")
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            if not 1 <= len(ids) <= self.context_window:
                raise RequestError(f"Each prompt must encode to 1..{self.context_window} tokens")
            sides.append(dict(prompt=prompt, tokens=[
                dict(position=p, token_id=i, text=self._decode([i]))
                for p, i in enumerate(ids)]))
        return sides

    def _with_positions(self, model, source_prompt, target_prompt,
                        source_position, target_position):
        source, target = self._pair_inputs(model, source_prompt, target_prompt)
        for name, side, position in (("source", source, source_position),
                                     ("target", target, target_position)):
            if type(position) is not int or not 0 <= position < len(side["tokens"]):
                raise RequestError(f"{name}_position must be a valid 0-based token index")
            side["position"] = position
        return source, target

    def _run(self, side, patch=None, record=False, attentions=False):
        """ONE forward pass over `side`; every patching operation is built from this.

        patch=(block, position, vector): overwrite that post-block residual and
            pass the modified tensor on to the next block.
        record=True: also return every block's post-block residual [L, seq, d]
            (recorded after patching, so the patched block shows the new vector).
        attentions=True: also return attention FLOW [L, query, key]: the share of
            the information each query position reads from each key position
            (see _attention_flow).
        """
        residuals = [None] * self.n_layers
        values = [None] * self.n_layers

        def make_value_hook(index):
            def hook(_module, _args, output):
                values[index] = output[0]
            return hook

        def make_hook(index):
            def hook(_module, _args, output):
                is_tuple = isinstance(output, tuple)
                raw = output[0] if is_tuple else output
                patched = patch is not None and patch[0] == index
                if patched:
                    raw = raw.clone()
                    raw[0, patch[1]] = patch[2]
                if record:
                    residuals[index] = raw[0]
                if patched:
                    return (raw, *output[1:]) if is_tuple else raw
            return hook

        ids = torch.tensor([[t["token_id"] for t in side["tokens"]]], device=self.device)
        handles = [block.register_forward_hook(make_hook(i))
                   for i, block in enumerate(self.blocks)]
        if attentions:
            handles += [self._attention_parts(block)[0].register_forward_hook(make_value_hook(i))
                        for i, block in enumerate(self.blocks)]
        try:
            out = self.model(input_ids=ids, use_cache=False,
                             output_attentions=attentions, return_dict=True)
        finally:
            for handle in handles:
                handle.remove()
        result = dict(probs=out.logits[0, -1].float().softmax(dim=-1))
        if record:
            result["residuals"] = torch.stack(residuals)
        if attentions:
            if out.attentions is None:
                raise RuntimeError("Model did not return attentions (needs eager attention)")
            result["flow"] = torch.stack([self._attention_flow(block, a[0], v)
                                          for block, a, v in zip(self.blocks, out.attentions, values)])
        return result

    def _attention_parts(self, block):
        """(module whose output holds the value vectors, function -> values [seq, kv_heads, D],
        output projection per head [heads, D, hidden]) for GPT-2 and Qwen3 blocks."""
        if hasattr(block, "attn"):                      # GPT-2: fused q|k|v Conv1D (x @ W)
            attn, cfg = block.attn, self.model.config
            heads, hidden = cfg.n_head, cfg.n_embd
            dim = hidden // heads
            split = lambda qkv: qkv[:, 2 * hidden:].view(-1, heads, dim)
            w_o = attn.c_proj.weight.view(heads, dim, hidden)
            return attn.c_attn, split, w_o
        attn, cfg = block.self_attn, self.model.config  # Qwen3: separate v_proj Linear (x @ W.T)
        heads, kv_heads, dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        split = lambda v: v.view(-1, kv_heads, dim)
        w_o = attn.o_proj.weight.T.reshape(heads, dim, cfg.hidden_size)
        return attn.v_proj, split, w_o

    def _attention_flow(self, block, attn, value_output, chunk=32):
        """Share of information each query reads from each key, in one block: [query, key].

        Attention weight alone overstates "sink" tokens (e.g. the first token), whose
        value vectors are nearly empty. What a key actually adds to a query is
            sum over heads h of  a_h[q, k] * W_O[h] v_h[k]
        so its size is the information moved (Kobayashi et al., 2020). Each query's
        row is normalized to sum to 1, like attention weights.
        """
        _, split, w_o = self._attention_parts(block)
        v = split(value_output).float()                          # [seq, kv_heads, D]
        heads = w_o.shape[0]
        v = v.repeat_interleave(heads // v.shape[1], dim=1)      # Qwen: kv heads shared by query-head groups
        per_key = torch.einsum("khd,hdm->khm", v, w_o.float())   # each key's output vector per head
        attn = attn.float()
        rows = []
        for start in range(0, attn.shape[1], chunk):             # chunk queries: [chunk, seq, hidden] at a time
            moved = torch.einsum("hqk,khm->qkm", attn[:, start:start + chunk], per_key)
            rows.append(moved.norm(dim=-1))
        flow = torch.cat(rows)                                   # [query, key]
        return flow / flow.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def _top1(self, probs):
        token_id = int(probs.argmax().item())
        return dict(token_id=token_id, text=self._decode([token_id]),
                    probability=float(probs[token_id].item()))

    def _answers(self, source, target, source_probs, target_probs):
        """Fill top1 on both sides; return (original, expected, answers JSON)."""
        source["top1"] = self._top1(source_probs)
        target["top1"] = self._top1(target_probs)
        original = target["top1"]["token_id"]
        expected = source["top1"]["token_id"]
        answers = dict(original=dict(token_id=original, text=self._decode([original])),
                       expected=dict(token_id=expected, text=self._decode([expected])),
                       same_token=original == expected)
        return original, expected, answers

    @staticmethod
    def _scores(top1, probs, original, expected):
        return dict(top1=top1, original_probability=float(probs[..., original]),
                    expected_probability=float(probs[..., expected]))

    def _cached_runs(self, source, target):
        """Source run and clean (unpatched) target run for this prompt pair.

        Every operation on the same pair needs these two runs, and they never change,
        so they are kept on the engine (shared by all wrappers, guarded by its lock).
        The clean run's logit lens, the most expensive part of a detail request, is
        added to the entry the first time a detail request needs it.
        """
        cache = self.engine.__dict__.setdefault("_patching_cache", OrderedDict())
        key = (tuple(t["token_id"] for t in source["tokens"]),
               tuple(t["token_id"] for t in target["tokens"]))
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        entry = dict(source=self._run(source, record=True), clean=self._run(target, record=True))
        cache[key] = entry
        while len(cache) > self.CACHE_SIZE:
            cache.popitem(last=False)
        return entry

    def _lens(self, residuals, expected):
        """Logit lens of every (layer, position): top-1 id, its probability, p(expected)."""
        top_ids, top_ps, expected_ps = [], [], []
        for block_resid in residuals:                   # one block at a time: Qwen vocab is ~152k
            probs = self._project(block_resid).float().softmax(dim=-1)
            top_p, top_id = probs.max(dim=-1)
            top_ids.append(top_id)
            top_ps.append(top_p)
            expected_ps.append(probs[:, expected])
        return dict(token_id=torch.stack(top_ids), probability=torch.stack(top_ps),
                    expected_probability=torch.stack(expected_ps))

    # ---------- operations ----------

    def prepare(self, source_prompt, target_prompt, model=None):
        """Return actual token positions and unpatched next-token top1.
        Also warms the run cache, so the following patch requests start faster."""
        with self._lock, torch.inference_mode():
            started = perf_counter()
            source, target = self._pair_inputs(model, source_prompt, target_prompt)
            runs = self._cached_runs(source, target)
            source["top1"] = self._top1(runs["source"]["probs"])
            target["top1"] = self._top1(runs["clean"]["probs"])
            return dict(model=self.model_name, n_layers=self.n_layers,
                        method="prepare", source=source, target=target,
                        compute_seconds=perf_counter() - started)

    def patch(self, source_prompt, target_prompt, source_position,
              target_position, model=None):
        """Independently replace one complete post-block residual per layer.

        The last block is skipped: nothing reads its output except the final
        prediction at the last position, so a patch there either changes nothing
        (any other position) or just copies the source's answer (last position).
        """
        with self._lock, torch.inference_mode():
            started = perf_counter()
            source, target = self._with_positions(model, source_prompt, target_prompt,
                                                  source_position, target_position)
            runs = self._cached_runs(source, target)
            src, clean = runs["source"], runs["clean"]
            original, expected, answers = self._answers(source, target, src["probs"], clean["probs"])

            results = []
            for i in range(self.patchable_layers):
                vector = src["residuals"][i, source_position]
                probs = self._run(target, patch=(i, target_position, vector))["probs"]
                results.append(dict(block_index=i,
                                    **self._scores(self._top1(probs), probs, original, expected)))
            return dict(
                model=self.model_name, n_layers=self.n_layers,
                method="residual_patching", source=source, target=target, answers=answers,
                baseline=self._scores(target["top1"], clean["probs"], original, expected),
                results=results, compute_seconds=perf_counter() - started,
            )

    def patch_detail(self, source_prompt, target_prompt, source_position,
                     target_position, layer, model=None):
        """Internals of ONE patch (block `layer`), comparing clean and patched runs.

        lens[run]: token_id / probability / expected_probability, each [layer][position]
            (logit-lens top-1 and p(source answer)); token_text maps ids to text
        divergence[layer][position]: ||h_patched - h_clean|| / ||h_clean||
        attention_flow[block][query][key <= query]: share of information each query
            reads from each earlier key in the patched run (see _attention_flow)
        result: final scores of this patched run, as in patch()'s results
        """
        with self._lock, torch.inference_mode():
            started = perf_counter()
            source, target = self._with_positions(model, source_prompt, target_prompt,
                                                  source_position, target_position)
            if type(layer) is not int or not 0 <= layer < self.patchable_layers:
                raise RequestError(f"layer must be an integer in [0, {self.patchable_layers - 1}]")
            runs = self._cached_runs(source, target)
            src, clean = runs["source"], runs["clean"]
            original, expected, answers = self._answers(source, target, src["probs"], clean["probs"])

            vector = src["residuals"][layer, source_position]
            patched = self._run(target, patch=(layer, target_position, vector),
                                record=True, attentions=True)
            if "clean_lens" not in runs:
                runs["clean_lens"] = self._lens(clean["residuals"], expected)
            lens = dict(clean=runs["clean_lens"], patched=self._lens(patched["residuals"], expected))
            ids = torch.cat([run["token_id"].flatten() for run in lens.values()]).unique().tolist()

            diff = (patched["residuals"] - clean["residuals"]).float().norm(dim=-1)
            base = clean["residuals"].float().norm(dim=-1).clamp_min(1e-6)
            flow = _rounded(patched["flow"], 4)
            return dict(
                model=self.model_name, n_layers=self.n_layers,
                method="residual_patching_detail", layer=layer,
                source=source, target=target, answers=answers,
                baseline=self._scores(target["top1"], clean["probs"], original, expected),
                result=dict(block_index=layer, **self._scores(
                    self._top1(patched["probs"]), patched["probs"], original, expected)),
                lens={name: dict(token_id=run["token_id"].tolist(),
                                 probability=_rounded(run["probability"], 6),
                                 expected_probability=_rounded(run["expected_probability"], 6))
                      for name, run in lens.items()},
                token_text={i: self._decode([i]) for i in ids},
                divergence=_rounded(diff / base, 4),
                # Keys after the query are always 0 (causal): send only keys 0..q
                attention_flow=[[row[:q + 1] for q, row in enumerate(block)] for block in flow],
                compute_seconds=perf_counter() - started,
            )


def read_request(path):
    try:
        request = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RequestError(f"Cannot read request JSON: {exc}") from exc
    if not isinstance(request, dict):
        raise RequestError("request JSON must be an object")
    operation = request.get("operation", "patch")
    if operation not in ("prepare", "patch", "patch_detail"):
        raise RequestError("operation must be prepare, patch or patch_detail")
    required = {"model", "source_prompt", "target_prompt"}
    if operation != "prepare":
        required |= {"source_position", "target_position"}
    if operation == "patch_detail":
        required |= {"layer"}
    unknown = set(request) - required - {"operation"}
    missing = required - set(request)
    if unknown:
        raise RequestError(f"Unknown request fields: {sorted(unknown)}")
    if missing:
        raise RequestError(f"Missing request fields: {sorted(missing)}")
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "auto"], default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    try:
        request = read_request(args.request)
        operation = request.pop("operation", "patch")
        engine = Patching(ModelEngine(request["model"], args.device,
                          cache_dir=os.environ.get("ECE525_MODEL_CACHE"),
                          local_files_only=args.local_files_only))
        result = getattr(engine, operation)(**request)
    except RequestError as exc:
        parser.error(str(exc))
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.output:
        try:
            args.output.write_text(text, encoding="utf-8")
        except OSError as exc:
            parser.error(f"Cannot write output JSON: {exc}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
