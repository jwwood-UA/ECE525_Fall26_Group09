"""Resource interfaces for backend operations."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


@dataclass(frozen=True)
class TokenizerResource:
    model: str
    tokenizer: "PreTrainedTokenizerBase"


def get_tokenizer(model: str) -> TokenizerResource:
    from transformers import AutoTokenizer

    checkpoints = {
        "gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
        "qwen3": ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),
    }
    checkpoint, revision = checkpoints[model]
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


def get_engine(model: str):
    raise NotImplementedError(f"Engine loading for {model} is not implemented yet")
