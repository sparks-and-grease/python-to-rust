"""OpenAI chat-completions protocol. The only module that imports openai."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from ..catalog import ModelConfig, ProviderConfig
from ..types import (
    Completion,
    FinishReason,
    MissingAPIKeyError,
    ModelError,
    ModelTimeout,
    Prompt,
)

if TYPE_CHECKING:
    from openai import OpenAI

_TOKEN_PARAMS = ("max_tokens", "max_completion_tokens")
_OPTION_KEYS = {"max_tokens_param", "reasoning_effort"}


class Model:
    """A ChatModel served by one OpenAI-compatible client."""

    @staticmethod
    def build_client(provider: ProviderConfig) -> OpenAI:
        from openai import OpenAI

        api_key = (os.getenv(provider.key_env) or "").strip()
        if not api_key:
            raise MissingAPIKeyError(f"{provider.key_env} is not set")
        return OpenAI(api_key=api_key, base_url=provider.base_url)

    @staticmethod
    def validate_options(config: ModelConfig) -> tuple[str, str | None]:
        """Check a model's protocol-specific options. Returns (max_tokens_param, reasoning_effort)."""
        options = config.options
        where = f"model {config.id!r}"
        if extra := set(options) - _OPTION_KEYS:
            raise ValueError(f"{where}: unknown options {sorted(extra)}")
        token_param = options.get("max_tokens_param", "max_tokens")
        if token_param not in _TOKEN_PARAMS:
            raise ValueError(
                f"{where}: max_tokens_param must be one of {_TOKEN_PARAMS}"
            )
        effort = options.get("reasoning_effort")
        if effort is not None and not isinstance(effort, str):
            raise ValueError(f"{where}: reasoning_effort must be a string")
        return token_param, effort

    def __init__(self, config: ModelConfig, client: Any) -> None:
        token_param, effort = Model.validate_options(config)
        self.id = config.id
        self.max_tokens = config.max_tokens
        self._client = client
        self._request_options: dict[str, Any] = {
            "timeout": config.timeout_s,
            token_param: config.max_tokens,
        }
        if effort is not None:
            self._request_options["reasoning_effort"] = effort

    def complete(self, prompt: Prompt) -> Completion:
        try:
            response = self._client.chat.completions.create(
                model=self.id,
                messages=[
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user},
                ],
                **self._request_options,
            )
            choice = response.choices[0]
            raw_finish = choice.finish_reason
            text = choice.message.content
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            if _is_timeout(exc):
                raise ModelTimeout(detail) from exc
            raise ModelError(detail) from exc
        finish: FinishReason = (
            raw_finish if raw_finish in ("stop", "length") else "other"
        )
        return Completion(text=text, finish=finish, raw_finish=raw_finish)


def _is_timeout(exc: BaseException) -> bool:
    """True for builtin and SDK timeout errors (any class with Timeout in its name)."""
    return isinstance(exc, TimeoutError) or any(
        "Timeout" in cls.__name__ for cls in type(exc).__mro__
    )
