"""Independent residual patching, token preparation, and a JSON CLI."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from model import ModelEngine, ModelWrapper, RequestError, validate_prompt


class Patching(ModelWrapper):
    """Compare fixed next-token answers after one residual replacement per run."""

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

    def _next_probs(self, side):
        ids = [token["token_id"] for token in side["tokens"]]
        output = self.model(input_ids=torch.tensor([ids], device=self.device),
                            use_cache=False, return_dict=True)
        return output.logits[0, -1].float().softmax(dim=-1)

    def _top1(self, probs):
        token_id = int(probs.argmax().item())
        return dict(token_id=token_id, text=self._decode([token_id]),
                    probability=float(probs[token_id].item()))

    def prepare(self, source_prompt, target_prompt, model=None):
        """Return actual token positions and unpatched next-token top1."""
        with self._lock, torch.inference_mode():
            started = perf_counter()
            source, target = self._pair_inputs(model, source_prompt, target_prompt)
            for side in (source, target):
                side["top1"] = self._top1(self._next_probs(side))
            return dict(model=self.model_name, n_layers=self.n_layers,
                        method="prepare", source=source, target=target,
                        compute_seconds=perf_counter() - started)

    def patch(self, source_prompt, target_prompt, source_position,
              target_position, model=None):
        """Independently replace one complete post-block residual per layer."""
        with self._lock, torch.inference_mode():
            started = perf_counter()
            source, target = self._pair_inputs(model, source_prompt, target_prompt)
            for name, side, position in (("source", source, source_position),
                                         ("target", target, target_position)):
                if type(position) is not int or not 0 <= position < len(side["tokens"]):
                    raise RequestError(f"{name}_position must be a valid 0-based token index")
                side["position"] = position
            vectors = [None] * self.n_layers

            def capture(index):
                def hook(_module, _args, output):
                    raw = output[0] if isinstance(output, tuple) else output
                    # Clone only the selected vector; do not retain the sequence.
                    vectors[index] = raw[0, source_position].clone()
                return hook

            handles = []
            try:
                for i, block in enumerate(self.blocks):
                    handles.append(block.register_forward_hook(capture(i)))
                source_probs = self._next_probs(source)
            finally:
                for handle in handles:
                    handle.remove()
            target_probs = self._next_probs(target)
            source["top1"] = self._top1(source_probs)
            target["top1"] = self._top1(target_probs)
            original = target["top1"]["token_id"]
            expected = source["top1"]["token_id"]

            def scores(probs):
                return dict(top1=self._top1(probs),
                            original_probability=float(probs[original].item()),
                            expected_probability=float(probs[expected].item()))

            results = []
            for i, block in enumerate(self.blocks):
                def replace(_module, _args, output):
                    raw = output[0] if isinstance(output, tuple) else output
                    patched = raw.clone()
                    patched[0, target_position] = vectors[i]
                    return (patched, *output[1:]) if isinstance(output, tuple) else patched

                handle = block.register_forward_hook(replace)
                try:
                    probs = self._next_probs(target)
                finally:
                    handle.remove()
                results.append(dict(block_index=i, **scores(probs)))
            return dict(
                model=self.model_name, n_layers=self.n_layers,
                method="residual_patching", source=source, target=target,
                answers=dict(original=dict(token_id=original, text=self._decode([original])),
                             expected=dict(token_id=expected, text=self._decode([expected])),
                             same_token=original == expected),
                baseline=scores(target_probs), results=results,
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
    if operation not in ("prepare", "patch"):
        raise RequestError("operation must be prepare or patch")
    required = {"model", "source_prompt", "target_prompt"}
    if operation == "patch":
        required |= {"source_position", "target_position"}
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
