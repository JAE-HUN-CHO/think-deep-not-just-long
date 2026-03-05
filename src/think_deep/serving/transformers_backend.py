"""In-process transformers serving backend (fallback, always available)."""

from __future__ import annotations

import logging
from typing import Any

from think_deep.serving.base import GenerationResult, ServingBackend
from think_deep.utils.env import get_torch_device

logger = logging.getLogger("think_deep.serving.transformers")


class TransformersBackend(ServingBackend):
    """HuggingFace Transformers backend running in-process.

    This backend loads a model directly via AutoModelForCausalLM and
    generates text using the transformers generate() API. It serves as
    the universal fallback since it requires no external server process.
    """

    def __init__(self, model_id: str, device: str = "auto") -> None:
        self._model_id = model_id
        self._requested_device = device
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: str = ""

    @property
    def name(self) -> str:
        return "transformers"

    def start(self) -> None:
        """Load model and tokenizer into memory."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._device = (
            get_torch_device() if self._requested_device == "auto" else self._requested_device
        )
        # Fall back to cpu if torch reports no device
        if self._device == "none":
            self._device = "cpu"

        logger.info("Loading model %s on device %s", self._model_id, self._device)

        self._tokenizer = AutoTokenizer.from_pretrained(self._model_id)
        self._model = AutoModelForCausalLM.from_pretrained(self._model_id)
        self._model.to(self._device)

        # Ensure pad token is set for generation
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        logger.info("Model %s loaded successfully", self._model_id)

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 0,
        seed: int | None = None,
    ) -> GenerationResult:
        """Generate text using the loaded transformers model."""
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Backend not started. Call start() first.")

        import torch

        if seed is not None:
            torch.manual_seed(seed)

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)
        input_length = inputs["input_ids"].shape[1]

        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if temperature > 0:
            generate_kwargs["temperature"] = temperature
            generate_kwargs["top_p"] = top_p
            if top_k > 0:
                generate_kwargs["top_k"] = top_k

        with torch.no_grad():
            output = self._model.generate(inputs["input_ids"], **generate_kwargs)

        # Extract only the newly generated tokens
        new_token_ids = output[0][input_length:].tolist()
        generated_text = self._tokenizer.decode(new_token_ids, skip_special_tokens=True)

        # Determine finish reason
        eos_id = self._tokenizer.eos_token_id
        hit_eos = len(new_token_ids) > 0 and new_token_ids[-1] == eos_id
        finish_reason = "stop" if hit_eos else "length"

        return GenerationResult(
            text=generated_text,
            token_ids=new_token_ids,
            num_tokens=len(new_token_ids),
            finish_reason=finish_reason,
            metadata={"model_id": self._model_id, "device": self._device},
        )

    def health(self) -> bool:
        """Check if model is loaded and ready."""
        return self._model is not None and self._tokenizer is not None

    def shutdown(self) -> None:
        """Unload model from memory."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None

        # Attempt to free GPU/MPS memory
        try:
            import torch

            if hasattr(torch, "cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except ImportError:
            pass

        logger.info("TransformersBackend shut down")
