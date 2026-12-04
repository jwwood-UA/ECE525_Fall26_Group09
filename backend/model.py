"""Resource interfaces for backend operations."""

from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


CHECKPOINTS = {
    "gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
    "qwen3": ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),
}


@dataclass(frozen=True)
class TokenizerResource:
    model: str
    tokenizer: "PreTrainedTokenizerBase"


def get_tokenizer(model: str) -> TokenizerResource:
    from transformers import AutoTokenizer

    checkpoint, revision = CHECKPOINTS[model]
    return TokenizerResource(model, AutoTokenizer.from_pretrained(checkpoint, revision=revision))


def tokenize_prompt(resource: TokenizerResource, prompt: str) -> list:
    tokenizer = resource.tokenizer
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    return [
        {
            "position": position,
            "token_id": token_id,
            "text": tokenizer.decode([token_id], clean_up_tokenization_spaces=False),
        }
        for position, token_id in enumerate(ids)
    ]


@dataclass
class ModelEngine:
    resource: TokenizerResource
    model: "PreTrainedModel"

    _inference_lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def prepare_input(self, tokens, *, operation, max_new_tokens=0):
        import torch

        if not tokens:
            raise ValueError(f"{operation} requires at least one input token")
        limit = self.model.config.max_position_embeddings
        length = len(tokens) + max_new_tokens
        if length > limit:
            raise ValueError(f"requested {length} tokens, exceeding the context limit of {limit}")
        return torch.tensor([[token["token_id"] for token in tokens]], device=self.model.device)

    def lens_modules(self):
        if self.resource.model == "gpt2":
            backbone = self.model.transformer
            return backbone.h, backbone.ln_f, self.model.get_output_embeddings()
        backbone = self.model.model
        return backbone.layers, backbone.norm, self.model.get_output_embeddings()

    def forward(self, input_ids, *, capture_blocks=False, use_cache=False, past_key_values=None,
                output_attentions=False, capture_position=None, patch=None):
        import torch

        block_outputs = []
        handles = []
        with self._inference_lock, torch.inference_mode():
            previous = self.model.config._attn_implementation if output_attentions else None
            try:
                if output_attentions and previous != "eager":
                    self.model.set_attn_implementation("eager")
                if capture_blocks or capture_position is not None:
                    blocks, _, _ = self.lens_modules()
                    block_outputs = [None] * len(blocks)
                    for index, block in enumerate(blocks):
                        def capture(module, args, output, layer=index):
                            hidden = output[0] if isinstance(output, tuple) else output
                            if capture_position is not None:
                                hidden = hidden[0, capture_position].clone()
                            block_outputs[layer] = hidden

                        handles.append(block.register_forward_hook(capture))
                if patch is not None:
                    layer, position, vector = patch
                    blocks, _, _ = self.lens_modules()

                    def replace(module, args, output):
                        hidden = output[0] if isinstance(output, tuple) else output
                        updated = hidden.clone()
                        updated[0, position] = vector
                        if isinstance(output, tuple):
                            return (updated, *output[1:])
                        return updated

                    handles.append(blocks[layer].register_forward_hook(replace))
                output = self.model(input_ids=input_ids, use_cache=use_cache,
                                    past_key_values=past_key_values, output_attentions=output_attentions)
            finally:
                for handle in handles:
                    handle.remove()
                if output_attentions and previous != "eager":
                    self.model.set_attn_implementation(previous)
        return output, block_outputs

    def last_prediction(self, output):
        logits = output.logits[0, -1].float()
        probabilities = logits.softmax(dim=-1)
        token_id = logits.argmax().item()
        return {
            "token_id": token_id,
            "text": self.resource.tokenizer.decode([token_id], clean_up_tokenization_spaces=False),
            "probability": probabilities[token_id].item(),
        }, probabilities

    def next_token(self, tokens: list) -> dict:
        input_ids = self.prepare_input(tokens, operation="predict")
        output, _ = self.forward(input_ids)
        top1, _ = self.last_prediction(output)
        return top1


_engines: dict[str, ModelEngine] = {}
_engine_lock = Lock()


def get_engine(model: str) -> ModelEngine:
    from transformers import AutoModelForCausalLM

    with _engine_lock:
        if model not in _engines:
            checkpoint, revision = CHECKPOINTS[model]
            resource = get_tokenizer(model)
            weights = AutoModelForCausalLM.from_pretrained(checkpoint, revision=revision)
            _engines[model] = ModelEngine(resource, weights.eval())
        return _engines[model]
