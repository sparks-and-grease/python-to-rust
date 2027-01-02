"""Types shared by the LLM package and its adapters."""

from dataclasses import dataclass
from typing import Literal, Protocol

FinishReason = Literal["stop", "length", "other"]


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str


@dataclass(frozen=True)
class Completion:
    text: str | None
    finish: FinishReason
    # The provider's finish reason as received, for diagnostics. PortResult reports it.
    raw_finish: str | None = None


class ModelError(Exception):
    """A model call failed. str(error) is the original "<ExceptionType>: <message>"."""


class ModelTimeout(ModelError):
    """A model call timed out."""


class ChatModel(Protocol):
    id: str  # stable key shown in the UI
    max_tokens: int

    def complete(self, prompt: Prompt) -> Completion:
        """Ask the model once. Raises ModelTimeout or ModelError."""
        ...


class MissingAPIKeyError(RuntimeError):
    """Raised when a provider's API key env var is unset or blank."""
