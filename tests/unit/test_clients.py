from types import SimpleNamespace

import pytest
from helpers import FIXTURE_CATALOG, FIXTURE_KEY_VARS, clear_keys

from python_to_rust.llm import (
    MissingAPIKeyError,
    ModelError,
    ModelTimeout,
    Prompt,
    load_models,
)
from python_to_rust.llm.adapters import openai_chat
from python_to_rust.llm.catalog import ProviderConfig, load_catalog


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    clear_keys(monkeypatch)


PROVIDERS = list(load_catalog(FIXTURE_CATALOG).providers.values())


@pytest.mark.parametrize("provider", PROVIDERS, ids=lambda p: p.name)
def test_build_client_reads_its_key_and_base_url_and_never_prints_it(
    provider, monkeypatch, capsys
):
    monkeypatch.setenv(provider.key_env, "sk-secret-abcdef")
    c = openai_chat.Model.build_client(provider)
    assert c.api_key == "sk-secret-abcdef"
    if provider.base_url is None:
        assert str(c.base_url) == "https://api.openai.com/v1/"
    else:
        assert str(c.base_url).rstrip("/") == provider.base_url.rstrip("/")
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


@pytest.mark.parametrize("provider", PROVIDERS, ids=lambda p: p.name)
def test_build_client_raises_naming_the_missing_key(provider):
    with pytest.raises(MissingAPIKeyError, match=provider.key_env):
        openai_chat.Model.build_client(provider)


@pytest.mark.parametrize("blank", ["", " ", "   ", "\t\n"])
def test_build_client_treats_blank_keys_as_missing(blank, monkeypatch):
    for var in FIXTURE_KEY_VARS:
        monkeypatch.setenv(var, blank)
    for provider in PROVIDERS:
        with pytest.raises(MissingAPIKeyError):
            openai_chat.Model.build_client(provider)


def test_build_client_strips_whitespace_around_keys(monkeypatch):
    monkeypatch.setenv("GAMMA_API_KEY", "  sk-padded \n")
    gamma = next(p for p in PROVIDERS if p.name == "gamma")
    assert openai_chat.Model.build_client(gamma).api_key == "sk-padded"


def test_missing_api_key_error_is_a_runtime_error():
    assert issubclass(MissingAPIKeyError, RuntimeError)


def test_providers_never_borrow_another_providers_key(monkeypatch):
    monkeypatch.setenv("ALPHA_API_KEY", "alpha-only")
    for provider in PROVIDERS:
        if provider.name != "alpha":
            with pytest.raises(MissingAPIKeyError):
                openai_chat.Model.build_client(provider)


def test_provider_without_base_url_passes_none():
    p = ProviderConfig("x", "openai_chat", "ALPHA_API_KEY")
    assert p.base_url is None


# --- complete() ---------------------------------------------------------------


def model_for(model_id, sdk):
    registry = None
    import os

    for var in ("ALPHA_API_KEY", "BETA_API_KEY", "GAMMA_API_KEY"):
        os.environ[var] = "k"
    import openai

    real = openai.OpenAI
    openai.OpenAI = lambda **kw: sdk
    try:
        registry = load_models(FIXTURE_CATALOG, load_env=False)
    finally:
        openai.OpenAI = real
    return registry.get(model_id)


def test_complete_sends_system_and_user_messages_and_model_id():
    from helpers import client

    sdk = client(content="hello", finish_reason="stop")
    m = model_for("fake-beta", sdk)
    result = m.complete(Prompt("sys", "usr"))
    assert (result.text, result.finish, result.raw_finish) == ("hello", "stop", "stop")
    assert sdk.calls == [
        {
            "model": "fake-beta",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "usr"},
            ],
            "timeout": 120.0,
            "max_tokens": 8192,
        }
    ]


@pytest.mark.parametrize(
    ("raw", "finish"),
    [
        ("stop", "stop"),
        ("length", "length"),
        ("content_filter", "other"),
        (None, "other"),
    ],
)
def test_complete_maps_finish_reason_and_keeps_the_raw_value(raw, finish):
    from helpers import client

    result = model_for("fake-beta", client(finish_reason=raw)).complete(
        Prompt("s", "u")
    )
    assert (result.finish, result.raw_finish) == (finish, raw)


class APITimeoutError(Exception):
    pass


class ReadTimeout(OSError):
    pass


@pytest.mark.parametrize(
    "exc",
    [TimeoutError("slow"), APITimeoutError("Request timed out."), ReadTimeout("r")],
)
def test_complete_translates_timeouts(exc):
    from helpers import client

    with pytest.raises(ModelTimeout) as info:
        model_for("fake-beta", client(raises=exc)).complete(Prompt("s", "u"))
    assert str(info.value) == f"{type(exc).__name__}: {exc}"


def test_complete_detects_timeout_through_subclass_mro():
    from helpers import client

    class Wrapped(APITimeoutError):
        pass

    with pytest.raises(ModelTimeout):
        model_for("fake-beta", client(raises=Wrapped("x"))).complete(Prompt("s", "u"))


@pytest.mark.parametrize("exc", [RuntimeError("503"), ValueError("bad"), KeyError("k")])
def test_complete_translates_other_errors(exc):
    from helpers import client

    with pytest.raises(ModelError) as info:
        model_for("fake-beta", client(raises=exc)).complete(Prompt("s", "u"))
    assert not isinstance(info.value, ModelTimeout)
    assert str(info.value) == f"{type(exc).__name__}: {exc}"


def test_complete_malformed_response_is_model_error():
    from helpers import client

    sdk = client()
    sdk.chat.completions.create = lambda **kw: SimpleNamespace(choices=[])
    with pytest.raises(ModelError, match="IndexError"):
        model_for("fake-beta", sdk).complete(Prompt("s", "u"))


def test_models_of_one_provider_share_one_client(monkeypatch, tmp_path):
    import openai
    from helpers import client

    made = []

    def make(**kw):
        made.append(client())
        return made[-1]

    monkeypatch.setattr(openai, "OpenAI", make)
    catalog = tmp_path / "models.toml"
    catalog.write_text(
        '[providers.alpha]\nprotocol = "openai_chat"\nkey_env = "ALPHA_API_KEY"\n'
        '[[models]]\nid = "fake-one"\nprovider = "alpha"\n'
        '[[models]]\nid = "fake-two"\nprovider = "alpha"\n'
    )
    monkeypatch.setenv("ALPHA_API_KEY", "k")
    registry = load_models(catalog, load_env=False)
    assert registry.ids == ["fake-one", "fake-two"]
    assert len(made) == 1
    assert registry.get("fake-one")._client is registry.get("fake-two")._client
