# ============================================================================
# runners.py — compile and run Rust, or run Python, each in its own subprocess
# Depends on: llm.catalog, results, toolchain.
# ============================================================================

import contextlib
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Collection
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

from .llm.catalog import key_env_vars
from .results import RunResult
from .toolchain import SOURCE_EXTENSION, Toolchain

PYTHON_RUN_TIMEOUT_S = 300.0  # slow laptops: the Python baseline can take minutes


@cache
def _default_key_vars() -> tuple[str, ...]:
    """Key variables of the shipped catalog, read once, for callers that pass none."""
    return key_env_vars()


def _child_env(key_vars: Collection[str]) -> dict[str, str]:
    """Parent env minus API keys; generated code never sees credentials."""
    env = os.environ.copy()
    for var in key_vars:
        env.pop(var, None)
    return env


def _kill_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            check=False,
            capture_output=True,
        )
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)


def _spawn(
    cmd: list[str], *, timeout: float, capture_output: bool = True, **kwargs
) -> subprocess.CompletedProcess:
    """subprocess.run, except any exception kills the whole process tree, not just the child."""
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=os.name != "nt",
        **kwargs,
    ) as proc:
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _kill_tree(proc)
            exc.stdout, exc.stderr = proc.communicate()
            raise
        except BaseException:
            _kill_tree(proc)
            # Popen.__exit__ waits at most 0.25 s after KeyboardInterrupt; reap explicitly.
            proc.wait()
            raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def compile_and_run(
    code: str,
    toolchain: Toolchain,
    timeout_s: float = 30.0,
    *,
    compile_timeout_s: float | None = None,
    key_vars: Collection[str] | None = None,
) -> RunResult:
    """Compile then run Rust code. elapsed_s is run time; compile time is separate."""
    if key_vars is None:
        key_vars = _default_key_vars()
    if compile_timeout_s is None:
        compile_timeout_s = timeout_s
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        workdir = Path(tmp)
        source = workdir / f"main.{SOURCE_EXTENSION}"
        binary = workdir / f"main{toolchain.exe_suffix}"
        source.write_text(code, encoding="utf-8")

        compiled = _run_process(
            toolchain.compile_cmd(source, binary),
            timeout_s=compile_timeout_s,
            cwd=workdir,
            doing="compiling",
            key_vars=key_vars,
        )
        if not compiled.succeeded:
            return compiled.to_run_result(
                "compile", compile_elapsed_s=compiled.elapsed_s
            )

        ran = _run_process(
            toolchain.run_cmd(binary),
            timeout_s=timeout_s,
            cwd=workdir,
            doing="running",
            key_vars=key_vars,
        )
        return ran.to_run_result("run", compile_elapsed_s=compiled.elapsed_s)


def run_python(
    code: str,
    timeout_s: float = PYTHON_RUN_TIMEOUT_S,
    *,
    key_vars: Collection[str] | None = None,
) -> RunResult:
    """Run Python code in a fresh interpreter, in a throwaway directory."""
    if key_vars is None:
        key_vars = _default_key_vars()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        script = Path(tmp) / "main.py"
        script.write_text(code, encoding="utf-8")
        ran = _run_process(
            [sys.executable, str(script)],
            timeout_s=timeout_s,
            cwd=Path(tmp),
            doing="running",
            key_vars=key_vars,
        )
    return ran.to_run_result("run", compile_elapsed_s=None)


@dataclass(frozen=True)
class _ProcessOutcome:
    """What happened to one subprocess: it exited, timed out, or never started."""

    how: Literal["exited", "timed_out", "not_started"]
    returncode: int | None
    stdout: str
    stderr: str
    elapsed_s: float

    @property
    def succeeded(self) -> bool:
        return self.how == "exited" and self.returncode == 0

    def to_run_result(
        self, stage: Literal["run", "compile"], *, compile_elapsed_s: float | None
    ) -> RunResult:
        """Report this outcome as a RunResult for the given stage."""
        return RunResult(
            ok=self.succeeded,
            stage=stage,
            stdout=self.stdout,
            stderr=self.stderr,
            elapsed_s=self.elapsed_s,
            compile_elapsed_s=compile_elapsed_s,
            timed_out=self.how == "timed_out",
        )


def _run_process(
    cmd: list[str],
    *,
    timeout_s: float,
    cwd: Path | None,
    doing: str,
    key_vars: Collection[str] | None = None,
) -> _ProcessOutcome:
    """Run cmd, decode its output as UTF-8, and time it. Never raises."""
    started = time.perf_counter()
    try:
        done = _spawn(
            cmd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            cwd=cwd,
            env=_child_env(_default_key_vars() if key_vars is None else key_vars),
        )
    except subprocess.TimeoutExpired as exc:
        message = f"\nTimed out after {exc.timeout}s while {doing}."
        return _ProcessOutcome(
            "timed_out",
            None,
            _decode(exc.stdout),
            _decode(exc.stderr) + message,
            time.perf_counter() - started,
        )
    except OSError as exc:
        return _ProcessOutcome(
            "not_started", None, "", str(exc), time.perf_counter() - started
        )
    return _ProcessOutcome(
        "exited",
        done.returncode,
        done.stdout,
        done.stderr,
        time.perf_counter() - started,
    )


def _decode(data: str | bytes | None) -> str:
    """Partial output from a timed-out process may be bytes, str or None."""
    if isinstance(data, bytes):
        return data.decode(errors="replace")
    return data or ""
