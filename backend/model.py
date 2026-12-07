"""Shared pretrained model loading and token decoding for backend analyses."""
from threading import RLock

import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM


class RequestError(ValueError):
    """An invalid request."""


def load_settings():
    # Actual layer/context counts come from each pinned config.
    return {
        "allowed_models": {
            "gpt2": {
                "pretrained_id": "openai-community/gpt2",
                "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
            },
            "qwen3": {
                "pretrained_id": "Qwen/Qwen3-0.6B-Base",
                "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
            },
        },
        "max_new_tokens": 1,
        "max_top_k": 50,
        "max_input_characters": 100000,
        "projection_chunk_size": 32,
    }


def validate_prompt(prompt, settings):
    if not isinstance(prompt, str) or not prompt:
        raise RequestError("prompt must be a non-empty string (spaces are preserved)")
    if len(prompt) > settings["max_input_characters"]:
        raise RequestError("prompt exceeds max_input_characters")


class ModelEngine:
    """Load one pinned model on CPU or MPS and own its inference lock."""

    def __init__(self, model="gpt2", device="cpu", cache_dir=None,
                 local_files_only=False):
        self.settings = load_settings()
        if not isinstance(model, str) or model not in self.settings["allowed_models"]:
            raise RequestError(f"model must be one of {list(self.settings['allowed_models'])}")
        spec = self.settings["allowed_models"][model]
        kwargs = dict(revision=spec["revision"], cache_dir=cache_dir,
                      local_files_only=local_files_only, token=False)
        config = AutoConfig.from_pretrained(spec["pretrained_id"], **kwargs)
        if config.model_type not in ("gpt2", "qwen3"):
            raise ValueError("Only GPT-2 and Qwen3 architectures are supported")
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        if device not in ("cpu", "mps"):
            raise ValueError("device must be cpu, mps, or auto")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable; use device='cpu'")
        self.device = torch.device(device)
        self.model_name = model
        self.model = AutoModelForCausalLM.from_pretrained(
            spec["pretrained_id"], config=config, use_safetensors=True,
            attn_implementation="eager", **kwargs,
        ).float().to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(spec["pretrained_id"], **kwargs)
        if config.model_type == "gpt2":
            self.blocks = self.model.transformer.h
            self.final_norm = self.model.transformer.ln_f
            self.n_layers = config.n_layer
            self.context_window = config.n_positions
        elif config.model_type == "qwen3":
            self.blocks = self.model.model.layers
            self.final_norm = self.model.model.norm
            self.n_layers = config.num_hidden_layers
            self.context_window = config.max_position_embeddings
        self._lock = RLock()

    def _decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)


class ModelWrapper:
    """Small wrapper for an engine. Processing pipelines will extend this class
        to work with the singleton model objects that get loaded on start.
    
    Holds no weights. Attribute lookups that miss on the wrapper are forwarded to
    the engine, so all wrappers on one engine also share its inference lock.
    """

    def __init__(self, engine):
        if not isinstance(engine, ModelEngine):
            raise TypeError("engine must be a loaded ModelEngine")
        self.engine = engine

    def __getattr__(self, name):
        # Only called when normal lookup fails
        return getattr(self.engine, name)

    def _project(self, raw):
        """Logit lens: decode residuals with the model's final norm and output head."""
        return self.model.lm_head(self.final_norm(raw))
