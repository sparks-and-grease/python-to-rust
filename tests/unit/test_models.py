from pathlib import Path

import pytest
from helpers import FIXTURE_CATALOG, FIXTURE_IDS

from python_to_rust.llm import DEFAULT_CATALOG, CatalogError, key_env_vars, load_models
from python_to_rust.llm.catalog import load_catalog
from python_to_rust.llm.registry import _ADAPTERS


def test_fixture_catalog_lists_models_in_file_order():
    catalog = load_catalog(FIXTURE_CATALOG)
    assert [m.id for m in catalog.models] == FIXTURE_IDS


def _assert_catalog_is_valid(path: Path) -> None:
    catalog = load_catalog(path)
    assert catalog.models, "catalog has no models"
    protocols = {p.protocol for p in catalog.providers.values()}
    assert protocols <= set(_ADAPTERS), (
        f"protocols with no adapter: {protocols - set(_ADAPTERS)}"
    )
    for model in catalog.models:
        _ADAPTERS[catalog.providers[model.provider].protocol].validate_options(model)


def test_shipped_catalog_parses_and_every_protocol_has_an_adapter():
    _assert_catalog_is_valid(DEFAULT_CATALOG)


def test_catalog_check_fails_when_model_names_unknown_provider(tmp_path):
    p = tmp_path / "models.toml"
    p.write_text(
        '[providers.alpha]\nprotocol = "openai_chat"\nkey_env = "ALPHA_API_KEY"\n'
        '[[models]]\nid = "fake-one"\nprovider = "nobody"\n'
    )
    with pytest.raises(CatalogError, match="unknown provider 'nobody'"):
        _assert_catalog_is_valid(p)


def test_key_env_vars_includes_providers_with_no_models():
    assert key_env_vars(FIXTURE_CATALOG) == (
        "ALPHA_API_KEY",
        "BETA_API_KEY",
        "GAMMA_API_KEY",
        "RETIRED_API_KEY",
    )


def write(tmp_path, text):
    p = tmp_path / "models.toml"
    p.write_text(text)
    return p


BASE = '[providers.alpha]\nprotocol = "openai_chat"\nkey_env = "ALPHA_API_KEY"\n'


def test_duplicate_model_ids_are_rejected(tmp_path):
    p = write(
        tmp_path,
        BASE + '[[models]]\nid = "fake-one"\nprovider = "alpha"\n' * 2,
    )
    with pytest.raises(CatalogError, match="duplicate model id"):
        load_catalog(p)


def test_unknown_provider_is_rejected(tmp_path):
    p = write(tmp_path, BASE + '[[models]]\nid = "fake-one"\nprovider = "nobody"\n')
    with pytest.raises(CatalogError, match="unknown provider"):
        load_catalog(p)


def test_unknown_protocol_is_rejected(tmp_path, monkeypatch):
    p = write(
        tmp_path,
        '[providers.alpha]\nprotocol = "carrier_pigeon"\nkey_env = "ALPHA_API_KEY"\n'
        '[[models]]\nid = "fake-one"\nprovider = "alpha"\n',
    )
    monkeypatch.setenv("ALPHA_API_KEY", "k")
    with pytest.raises(CatalogError, match="unknown protocol"):
        load_models(p, load_env=False)


@pytest.mark.parametrize(
    "options",
    [
        '{ colour = "red" }',
        '{ max_tokens_param = "max_output" }',
        "{ reasoning_effort = 3 }",
    ],
)
def test_adapter_rejects_bad_options_at_startup(tmp_path, monkeypatch, options):
    p = write(
        tmp_path,
        BASE
        + f'[[models]]\nid = "fake-one"\nprovider = "alpha"\noptions = {options}\n',
    )
    monkeypatch.setenv("ALPHA_API_KEY", "k")
    with pytest.raises(ValueError, match="fake-one"):
        load_models(p, load_env=False)


def test_model_timeout_and_max_tokens_come_from_the_catalog(tmp_path, monkeypatch):
    import openai
    from helpers import client

    sdk = client()
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: sdk)
    p = write(
        tmp_path,
        BASE
        + '[[models]]\nid = "fake-one"\nprovider = "alpha"\ntimeout_s = 7.5\nmax_tokens = 99\n',
    )
    monkeypatch.setenv("ALPHA_API_KEY", "k")
    from python_to_rust.llm import Prompt

    m = load_models(p, load_env=False).get("fake-one")
    m.complete(Prompt("s", "u"))
    assert sdk.calls[0]["timeout"] == 7.5
    assert sdk.calls[0]["max_tokens"] == 99
    assert m.max_tokens == 99
