import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from python_to_rust.llm import (
    Completion,
    FinishReason,
    ModelRegistry,
    Prompt,
)
from python_to_rust.runtime import Runtime, build_runtime
from python_to_rust.toolchain import Toolchain

RUSTC_NAME = "rustc.exe" if sys.platform == "win32" else "rustc"
FIXTURE_CATALOG = Path(__file__).parent / "fixtures" / "models.toml"
FIXTURE_KEY_VARS = ("ALPHA_API_KEY", "BETA_API_KEY", "GAMMA_API_KEY", "RETIRED_API_KEY")
FIXTURE_IDS = ["fake-alpha", "fake-beta", "fake-gamma"]


def clear_keys(monkeypatch) -> None:
    """Remove every fixture key and every shipped key, so no stray .env matters."""
    from python_to_rust.llm import key_env_vars

    for var in (*FIXTURE_KEY_VARS, *key_env_vars()):
        monkeypatch.setenv(var, "x")
        monkeypatch.delenv(var)


def build(tmp_path, monkeypatch, **keys: str | None):
    """build_runtime on the fixture catalog; keys maps provider name to its key value."""
    fake_rustc(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    for provider, value in keys.items():
        if value is not None:
            monkeypatch.setenv(f"{provider.upper()}_API_KEY", value)
    return build_runtime(
        catalog=FIXTURE_CATALOG,
        system_info_fn=lambda: {"os": "test"},
        rust_info_fn=dict,
        load_env=False,
    )


def probe_env() -> dict[str, str]:
    """Minimal env for import probes; Windows needs these for socket/RNG init."""
    keep = ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE")
    return {k: v for k, v in os.environ.items() if k.upper() in keep}


def fake_rustc(tmp_path: Path) -> Path:
    p = tmp_path / RUSTC_NAME
    p.write_text("#!/bin/sh\n")
    p.chmod(0o755)
    return p


class FakeSDKClient:
    """A fake OpenAI-style client; chat.completions.create records its calls."""

    def __init__(self, api_key: object = "k", **create_kwargs: object) -> None:
        self.api_key = api_key
        self.calls: list[dict] = []

        def create(**kw):
            self.calls.append(kw)
            if "raises" in create_kwargs:
                raise create_kwargs["raises"]  # type: ignore[misc]
            choice = SimpleNamespace(
                message=SimpleNamespace(
                    content=create_kwargs.get("content", "fn main() {}")
                ),
                finish_reason=create_kwargs.get("finish_reason", "stop"),
            )
            return SimpleNamespace(choices=[choice])

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def client(api_key: object = "k", **create_kwargs: object) -> FakeSDKClient:
    return FakeSDKClient(api_key, **create_kwargs)


@dataclass
class FakeChatModel:
    """A ChatModel that records prompts and returns a canned Completion or raises."""

    id: str = "fake-model"
    max_tokens: int = 8192
    content: str | None = "fn main() {}"
    finish_reason: str | None = "stop"
    raises: BaseException | None = None
    prompts: list[Prompt] = field(default_factory=list)

    def complete(self, prompt: Prompt) -> Completion:
        self.prompts.append(prompt)
        if self.raises is not None:
            raise self.raises
        raw = self.finish_reason
        finish: FinishReason = raw if raw in ("stop", "length") else "other"  # type: ignore[assignment]
        return Completion(text=self.content, finish=finish, raw_finish=raw)


def runtime_with(model: FakeChatModel | None = None) -> Runtime:
    model = model or FakeChatModel()
    return Runtime(
        toolchain=Toolchain(rustc=Path("/usr/bin/rustc")),
        system_info={"os": "test"},
        models=ModelRegistry({model.id: model}),
        key_vars=FIXTURE_KEY_VARS,
    )


def handlers(ui) -> dict:
    # Skip Gradio's own cancel step, which has no handler function.
    return {f.api_name: f.fn for f in ui.fns.values() if f.fn is not None}
