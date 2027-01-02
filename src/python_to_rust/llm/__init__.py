"""LLM models behind one ChatModel interface. The only package that knows vendors."""

from .catalog import DEFAULT_CATALOG, CatalogError, key_env_vars
from .registry import ModelRegistry, load_models
from .types import (
    ChatModel,
    Completion,
    FinishReason,
    MissingAPIKeyError,
    ModelError,
    ModelTimeout,
    Prompt,
)

__all__ = [
    "DEFAULT_CATALOG",
    "CatalogError",
    "ChatModel",
    "Completion",
    "FinishReason",
    "MissingAPIKeyError",
    "ModelError",
    "ModelRegistry",
    "ModelTimeout",
    "Prompt",
    "key_env_vars",
    "load_models",
]
