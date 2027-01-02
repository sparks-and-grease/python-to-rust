import sys
import types

import pytest
from helpers import (
    FIXTURE_CATALOG,
    FIXTURE_IDS,
    FIXTURE_KEY_VARS,
    RUSTC_NAME,
    build,
    clear_keys,
    client,
    fake_rustc,
)

from python_to_rust.runtime import build_runtime
from python_to_rust.toolchain import ToolchainError


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path_factory):
    """No API keys in the environment and an empty cwd, so no stray .env is found."""
    clear_keys(monkeypatch)
    # Not tmp_path: on Windows, shutil.which() looks in the current folder first.
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))


def recorder(monkeypatch):
    """Replace openai.OpenAI with a fake that records constructor kwargs per key."""
    import openai

    made: dict[str, object] = {}
    built: list[dict] = []

    def make(**kw):
        built.append(kw)
        c = client(api_key=kw["api_key"])
        c.base_url = kw.get("base_url")
        made[kw["api_key"]] = c
        return c

    monkeypatch.setattr(openai, "OpenAI", make)
    return made, built


def test_build_runtime_registers_all_configured(tmp_path, monkeypatch):
    made, built = recorder(monkeypatch)
    rt = build(tmp_path, monkeypatch, alpha="ka", beta="kb", gamma="kg")
    assert rt.model_ids == FIXTURE_IDS
    assert [kw["api_key"] for kw in built] == ["ka", "kb", "kg"]
    assert rt.system_info == {"os": "test"}
    assert rt.toolchain.rustc == tmp_path / RUSTC_NAME
    assert set(made) == {"ka", "kb", "kg"}


def test_build_runtime_skips_unconfigured_provider(tmp_path, monkeypatch):
    recorder(monkeypatch)
    rt = build(tmp_path, monkeypatch, beta="kb", gamma="kg")
    assert rt.model_ids == ["fake-beta", "fake-gamma"]


def test_build_runtime_single_provider(tmp_path, monkeypatch):
    recorder(monkeypatch)
    rt = build(tmp_path, monkeypatch, gamma="kg")
    assert rt.model_ids == ["fake-gamma"]


def test_build_runtime_with_no_configured_provider_fails_loudly(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="No model API key"):
        build(tmp_path, monkeypatch)


def test_build_runtime_missing_rustc_raises_toolchain_error(tmp_path, monkeypatch):
    recorder(monkeypatch)
    monkeypatch.setenv("ALPHA_API_KEY", "k")
    monkeypatch.setenv("PATH", "")
    with pytest.raises(ToolchainError):
        build_runtime(
            catalog=FIXTURE_CATALOG,
            system_info_fn=lambda: "info",
            rust_info_fn=lambda: None,
            load_env=False,
        )


def test_build_runtime_passes_rust_info_to_resolver(tmp_path, monkeypatch):
    recorder(monkeypatch)
    monkeypatch.setenv("ALPHA_API_KEY", "k")
    reported = fake_rustc(tmp_path)
    monkeypatch.setenv("PATH", "")
    rt = build_runtime(
        catalog=FIXTURE_CATALOG,
        system_info_fn=lambda: "info",
        rust_info_fn=lambda: {"rustc": {"path": str(reported)}},
        platform="win32",
        load_env=False,
    )
    assert rt.toolchain.rustc == reported
    assert rt.toolchain.exe_suffix == ".exe"


def test_build_runtime_uses_catalog_clients_and_lazy_system_info(tmp_path, monkeypatch):
    """build_runtime builds clients from the catalog and lazily imports system_info."""
    _, built = recorder(monkeypatch)
    fake_rustc(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("ALPHA_API_KEY", "ka")
    monkeypatch.setenv("GAMMA_API_KEY", "kg")
    calls: list[str] = []

    m = types.ModuleType("python_to_rust.system_info")
    m.retrieve_system_info = lambda: calls.append("sys") or {"os": "fake"}
    m.rust_toolchain_info = lambda: calls.append("rust") or {}
    monkeypatch.setitem(sys.modules, "python_to_rust.system_info", m)

    rt = build_runtime(catalog=FIXTURE_CATALOG, load_env=False)
    assert rt.model_ids == ["fake-alpha", "fake-gamma"]
    assert rt.system_info == {"os": "fake"}
    assert sorted(calls) == ["rust", "sys"]
    assert [kw["api_key"] for kw in built] == ["ka", "kg"]


# --- env loading and the missing-key error -----------------------------------


def _runtime(tmp_path, monkeypatch, **kw):
    fake_rustc(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    kw.setdefault("catalog", FIXTURE_CATALOG)
    return build_runtime(system_info_fn=lambda: "info", rust_info_fn=dict, **kw)


def test_build_runtime_dotenv_beats_stale_environment_key(tmp_path, monkeypatch):
    made, _ = recorder(monkeypatch)
    project = tmp_path / "project"
    (project / "sub").mkdir(parents=True)
    (project / ".env").write_text("GAMMA_API_KEY=from-file\nBETA_API_KEY=rotated\n")
    monkeypatch.chdir(project / "sub")  # find_dotenv(usecwd=True) walks up from cwd
    monkeypatch.setenv("BETA_API_KEY", "stale")
    rt = _runtime(tmp_path, monkeypatch)
    assert rt.model_ids == ["fake-beta", "fake-gamma"]
    assert set(made) == {"rotated", "from-file"}


def test_build_runtime_without_dotenv_file_loads_nothing(tmp_path, monkeypatch):
    import dotenv

    recorder(monkeypatch)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: pytest.fail("called"))
    monkeypatch.setenv("GAMMA_API_KEY", "k")
    assert _runtime(tmp_path, monkeypatch).model_ids == ["fake-gamma"]


def test_build_runtime_load_env_false_skips_dotenv(tmp_path, monkeypatch):
    import dotenv

    recorder(monkeypatch)

    def boom(*a, **k):
        raise AssertionError("load_dotenv called")

    monkeypatch.setattr(dotenv, "load_dotenv", boom)
    monkeypatch.setenv("GAMMA_API_KEY", "k")
    rt = _runtime(tmp_path, monkeypatch, load_env=False)
    assert rt.model_ids == ["fake-gamma"]


def test_build_runtime_without_keys_names_catalog_env_vars(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError) as info:
        _runtime(tmp_path, monkeypatch)
    for var in FIXTURE_KEY_VARS:
        assert var in str(info.value)


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("bad config"),
        RuntimeError("sdk broke"),
        ImportError("x"),
        KeyError("k"),
    ],
)
def test_sdk_client_errors_propagate_instead_of_looking_like_missing_keys(
    exc, tmp_path, monkeypatch
):
    import openai

    def broken(**kw):
        raise exc

    monkeypatch.setattr(openai, "OpenAI", broken)
    monkeypatch.setenv("GAMMA_API_KEY", "k")
    with pytest.raises(type(exc)) as info:
        _runtime(tmp_path, monkeypatch, load_env=False)
    assert info.value is exc
