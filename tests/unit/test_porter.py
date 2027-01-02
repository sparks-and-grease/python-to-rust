from pathlib import Path

import pytest
from helpers import FakeChatModel, build, client, runtime_with

from python_to_rust.llm import Completion, ModelError, ModelTimeout
from python_to_rust.porter import _interpret_reply, messages_for, port, user_prompt_for
from python_to_rust.results import PortResult
from python_to_rust.toolchain import Toolchain


def test_port_ok_strips_fence_and_sends_prompt():
    m = FakeChatModel(content="```rust\nfn main() {}\n```")
    res = port(runtime_with(m), "fake-model", "print(1)")
    assert res == PortResult(status="ok", code="fn main() {}", finish_reason="stop")
    (prompt,) = m.prompts
    assert prompt.system.startswith("You are an assistant")
    assert prompt.user.count("print(1)") == 1


def test_fake_alpha_sends_reasoning_effort_and_completion_token_limit(
    tmp_path, monkeypatch
):
    c = client()
    import openai

    monkeypatch.setattr(openai, "OpenAI", lambda **kw: c)
    rt = build(tmp_path, monkeypatch, alpha="k")
    assert port(rt, "fake-alpha", "x = 1").status == "ok"
    (call,) = c.calls
    assert call["reasoning_effort"] == "high"
    assert call["max_completion_tokens"] == 8192
    assert "max_tokens" not in call
    assert call["timeout"] == 120.0


def test_fake_models_without_options_send_max_tokens_and_no_reasoning(
    tmp_path, monkeypatch
):
    c = client()
    import openai

    monkeypatch.setattr(openai, "OpenAI", lambda **kw: c)
    rt = build(tmp_path, monkeypatch, beta="k", gamma="k")
    for model_id in ("fake-beta", "fake-gamma"):
        c.calls.clear()
        port(rt, model_id, "x = 1")
        (call,) = c.calls
        assert "reasoning_effort" not in call
        assert call["timeout"] == 120.0
        assert call["max_tokens"] == 8192
        assert "max_completion_tokens" not in call


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("fn main() {}", "fn main() {}"),
        ("  fn main() {}\n\n", "fn main() {}"),
        ("```rust\nfn main() {}\n```", "fn main() {}"),
        ("```rs\nfn main() {}\n```\n", "fn main() {}"),
        ("```\nfn main() {}\n```", "fn main() {}"),
        ("Here you go:\n```rust\nfn main() {}\n```\nEnjoy.", "fn main() {}"),
        ("```rust\nfn main() {}", "fn main() {}"),
        ('```rust\nlet a = "x";\nlet b = 1;\n```', 'let a = "x";\nlet b = 1;'),
    ],
)
def test_port_fence_stripping(raw, expected):
    res = port(runtime_with(FakeChatModel(content=raw)), "fake-model", "x")
    assert (res.status, res.code) == ("ok", expected)


def test_port_truncated_on_length_even_with_partial_content():
    res = port(
        runtime_with(FakeChatModel(content="fn main() {", finish_reason="length")),
        "fake-model",
        "x",
    )
    assert res.status == "truncated"
    assert res.code == ""
    assert res.finish_reason == "length"
    assert "8192" in res.detail


@pytest.mark.parametrize(
    "content", [None, "", "   \n", "```rust\n```", "```", "```rust\n  \n```"]
)
def test_port_error_on_empty_content(content):
    res = port(
        runtime_with(FakeChatModel(content=content, finish_reason="stop")),
        "fake-model",
        "x",
    )
    assert res.status == "error"
    assert res.code == ""
    assert res.finish_reason == "stop"
    assert res.detail


def test_empty_reply_that_finished_normally_is_an_error_not_truncated():
    res = _interpret_reply(
        FakeChatModel(), Completion(text="", finish="stop", raw_finish="stop")
    )
    assert res.status == "error"


def test_unmapped_finish_reason_is_reported_as_received():
    res = port(
        runtime_with(
            FakeChatModel(content="fn main() {}", finish_reason="content_filter")
        ),
        "fake-model",
        "x",
    )
    assert (res.status, res.finish_reason) == ("ok", "content_filter")


def test_port_truncated_when_reasoning_model_returns_none_content_at_length():
    res = port(
        runtime_with(FakeChatModel(content=None, finish_reason="length")),
        "fake-model",
        "x",
    )
    assert (res.status, res.finish_reason) == ("truncated", "length")


def test_port_timeout():
    exc = ModelTimeout("APITimeoutError: Request timed out.")
    res = port(runtime_with(FakeChatModel(raises=exc)), "fake-model", "x")
    assert res.status == "timeout"
    assert res.code == ""
    assert res.detail == "APITimeoutError: Request timed out."


def test_port_model_error():
    res = port(
        runtime_with(FakeChatModel(raises=ModelError("RuntimeError: 503"))),
        "fake-model",
        "x",
    )
    assert res.status == "error"
    assert res.code == ""
    assert res.detail == "RuntimeError: 503"


def test_port_unexpected_exception_is_error():
    res = port(runtime_with(FakeChatModel(raises=ValueError("bad"))), "fake-model", "x")
    assert res.status == "error"
    assert res.detail == "ValueError: bad"


def test_port_unknown_model_is_error_and_makes_no_call():
    m = FakeChatModel()
    res = port(runtime_with(m), "nope", "x")
    assert res.status == "error"
    assert "nope" in res.detail
    assert m.prompts == []


# --- prompts -----------------------------------------------------------------


@pytest.mark.parametrize("suffix", ["", ".exe"])
def test_user_prompt_uses_main_rs_and_formatted_compile_cmd(suffix):
    tc = Toolchain(rustc=Path("/x/rustc"), exe_suffix=suffix)
    prompt = user_prompt_for("print('hi')", {"os": "Linux"}, tc)
    expected = tc.compile_cmd(Path("main.rs"), Path(f"main{suffix}"))
    assert str(expected) in prompt
    assert "main.rs" in prompt
    assert "main.Rust" not in prompt
    assert "print('hi')" in prompt
    assert "Linux" in prompt


def test_messages_for_shape():
    tc = Toolchain(rustc=Path("/x/rustc"))
    msgs = messages_for("print(1)", "info", tc)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[1]["content"] == user_prompt_for("print(1)", "info", tc)
    assert "main.Rust" not in msgs[0]["content"]
