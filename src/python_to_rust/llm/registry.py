"""Load the models whose providers have an API key."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .adapters.openai_chat import Model as _openai_chat_model
from .catalog import DEFAULT_CATALOG, check_protocols, key_env_vars, load_catalog
from .types import ChatModel, MissingAPIKeyError


@dataclass(frozen=True)
class ModelRegistry:
    """The models whose provider has an API key, in catalog order."""

    models: Mapping[str, ChatModel]

    @property
    def ids(self) -> list[str]:
        return list(self.models)

    def get(self, model_id: str) -> ChatModel | None:
        return self.models.get(model_id)


_ADAPTERS = {"openai_chat": _openai_chat_model}


def load_models(
    catalog: Path = DEFAULT_CATALOG, *, load_env: bool = True
) -> ModelRegistry:
    """Build one client per provider and keep the models whose provider has a key.

    A .env file found from the working directory upward is loaded first
    (load_env=True); it takes precedence over variables already in the shell.
    """
    adapters = _ADAPTERS
    parsed = load_catalog(catalog)
    check_protocols(parsed, adapters.keys())
    if load_env:
        _load_dotenv_from_cwd()

    for config in parsed.models:
        adapters[parsed.providers[config.provider].protocol].validate_options(config)

    clients: dict[str, object] = {}
    for name, provider in parsed.providers.items():
        adapter = adapters[provider.protocol]
        try:
            clients[name] = adapter.build_client(provider)
        except MissingAPIKeyError:
            continue

    models: dict[str, ChatModel] = {}
    for config in parsed.models:
        if config.provider in clients:
            adapter = adapters[parsed.providers[config.provider].protocol]
            models[config.id] = adapter(config, clients[config.provider])
    if not models:
        raise RuntimeError(
            "No model API key is configured. Set at least one of: "
            + ", ".join(key_env_vars(catalog))
        )
    return ModelRegistry(models)


def _load_dotenv_from_cwd() -> None:
    """Load .env from the working directory upward; .env beats stale environment variables."""
    from dotenv import find_dotenv, load_dotenv

    if env_path := find_dotenv(usecwd=True):
        load_dotenv(env_path, override=True)
