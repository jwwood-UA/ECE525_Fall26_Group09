"""Resource interfaces for backend operations."""

from dataclasses import dataclass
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

    def next_token(self, tokens: list) -> dict:
        import torch

        if not tokens:
            raise ValueError("predict requires at least one input token")
        limit = self.model.config.max_position_embeddings
        if len(tokens) > limit:
            raise ValueError(f"prompt has {len(tokens)} tokens, exceeding the context limit of {limit}")

        ids = [token["token_id"] for token in tokens]
        input_ids = torch.tensor([ids], device=self.model.device)
        with torch.inference_mode():
            output = self.model(input_ids=input_ids, use_cache=False)
            logits = output.logits[0, -1].float()
            token_id = logits.argmax().item()
            probability = logits.softmax(dim=-1)[token_id].item()
        return {
            "token_id": token_id,
            "text": self.resource.tokenizer.decode([token_id], clean_up_tokenization_spaces=False),
            "probability": probability,
        }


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
