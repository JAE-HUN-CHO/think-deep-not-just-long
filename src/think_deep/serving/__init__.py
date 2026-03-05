"""Serving backend adapters."""

from think_deep.serving.base import GenerationResult, ServingBackend
from think_deep.serving.selector import select_backend

__all__ = ["GenerationResult", "ServingBackend", "select_backend"]
