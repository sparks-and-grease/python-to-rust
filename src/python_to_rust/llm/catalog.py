"""Parse and validate models.toml. Data only: no vendor SDKs."""

import tomllib
from collections.abc import Collection
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any

DEFAULT_CATALOG = Path(str(files("python_to_rust.llm").joinpath("models.toml")))

_PROVIDER_KEYS = {"protocol", "key_env", "base_url"}
_MODEL_KEYS = {"id", "provider", "timeout_s", "max_tokens", "options"}


class CatalogError(ValueError):
    """models.toml is malformed or inconsistent."""


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    protocol: str
    key_env: str
    base_url: str | None = None


@dataclass(frozen=True)
class ModelConfig:
    id: str
    provider: str
    timeout_s: float = 120.0
    max_tokens: int = 8192
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Catalog:
    providers: dict[str, ProviderConfig]  # in file order
    models: tuple[ModelConfig, ...]  # in file order


def _require_str(table: dict[str, Any], key: str, where: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value:
        raise CatalogError(f"{where}: {key} must be a non-empty string")
    return value


def load_catalog(catalog: Path = DEFAULT_CATALOG) -> Catalog:
    """Parse models.toml and check its structure. Protocols are checked by load_models()."""
    try:
        with Path(catalog).open("rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise CatalogError(f"Cannot read model catalog {catalog}: {exc}") from exc
    if unknown := set(data) - {"providers", "models"}:
        raise CatalogError(f"Unknown top-level keys: {sorted(unknown)}")

    providers: dict[str, ProviderConfig] = {}
    for name, table in data.get("providers", {}).items():
        where = f"providers.{name}"
        if not isinstance(table, dict):
            raise CatalogError(f"{where} must be a table")
        if extra := set(table) - _PROVIDER_KEYS:
            raise CatalogError(f"{where}: unknown keys {sorted(extra)}")
        base_url = table.get("base_url")
        if base_url is not None and not isinstance(base_url, str):
            raise CatalogError(f"{where}: base_url must be a string")
        providers[name] = ProviderConfig(
            name=name,
            protocol=_require_str(table, "protocol", where),
            key_env=_require_str(table, "key_env", where),
            base_url=base_url,
        )

    models: list[ModelConfig] = []
    seen: set[str] = set()
    for i, table in enumerate(data.get("models", [])):
        where = f"models[{i}]"
        if extra := set(table) - _MODEL_KEYS:
            raise CatalogError(f"{where}: unknown keys {sorted(extra)}")
        model_id = _require_str(table, "id", where)
        provider = _require_str(table, "provider", where)
        if model_id in seen:
            raise CatalogError(f"{where}: duplicate model id {model_id!r}")
        seen.add(model_id)
        if provider not in providers:
            raise CatalogError(f"{where}: unknown provider {provider!r}")
        timeout_s = table.get("timeout_s", 120.0)
        max_tokens = table.get("max_tokens", 8192)
        options = table.get("options", {})
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, int | float):
            raise CatalogError(f"{where}: timeout_s must be a number")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            raise CatalogError(f"{where}: max_tokens must be an integer")
        if not isinstance(options, dict):
            raise CatalogError(f"{where}: options must be a table")
        models.append(
            ModelConfig(model_id, provider, float(timeout_s), max_tokens, dict(options))
        )
    return Catalog(providers, tuple(models))


def check_protocols(catalog: Catalog, known: Collection[str]) -> None:
    for provider in catalog.providers.values():
        if provider.protocol not in known:
            raise CatalogError(
                f"providers.{provider.name}: unknown protocol {provider.protocol!r}"
            )


def key_env_vars(catalog: Path = DEFAULT_CATALOG) -> tuple[str, ...]:
    """Key variable of every provider in the catalog, including providers with no models."""
    return tuple(
        dict.fromkeys(p.key_env for p in load_catalog(catalog).providers.values())
    )
