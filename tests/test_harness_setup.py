"""Tests for perf_agent/harness/setup.py with a fake process runner (no JDK needed)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from perf_agent.harness import setup
from perf_agent.harness.setup import HarnessError, class_dirs, compile_harness, java_sources
from perf_agent.infra.process import ProcessResult


class FakeRun:
    """Records each command; `fail_on` = text that makes a command fail like javac would."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.commands: list[list[str]] = []
        self._fail_on = fail_on

    def __call__(self, cmd: list[str], cwd: Path, timeout_s: float, **_: Any) -> ProcessResult:
        self.commands.append(cmd)
        failed = self._fail_on is not None and any(self._fail_on in arg for arg in cmd)
        return ProcessResult(
            cmd=cmd,
            returncode=1 if failed else 0,
            stdout="",
            stderr="GraphBench.java:7: error: cannot find symbol" if failed else "",
            duration_ns=1,
            timed_out=False,
        )


@pytest.fixture
def project(tmp_path: Path) -> tuple[Path, Path]:
    """A perf folder with one adapter, and a compiled client classes folder."""
    perf_dir = tmp_path / ".perf"
    (perf_dir / "adapters").mkdir(parents=True)
    (perf_dir / "adapters" / "GraphBench.java").write_text("class GraphBench {}", encoding="utf-8")
    client_classes = tmp_path / "graph_V1" / "out"
    client_classes.mkdir(parents=True)
    return perf_dir, client_classes


def test_java_sources_ship_with_the_package() -> None:
    names = {p.name for p in (java_sources() / "perf").glob("*.java")}

    assert (java_sources() / "Build.java").is_file()
    assert names == {
        "Benchmark.java",
        "Benches.java",
        "Canonical.java",
        "BenchCheck.java",
        "BenchMain.java",
    }


def test_harness_then_adapters_are_compiled_against_the_client_classes(
    project: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    perf_dir, client_classes = project
    fake = FakeRun()
    monkeypatch.setattr(setup, "run", fake)

    paths = compile_harness(perf_dir, client_classes, "17", 60)

    harness_cmd, adapters_cmd = fake.commands
    assert harness_cmd[:3] == ["javac", "--release", "17"]
    assert str(paths.harness_classes) in harness_cmd
    assert any(arg.endswith("BenchMain.java") for arg in harness_cmd)
    classpath = adapters_cmd[adapters_cmd.index("-cp") + 1]
    assert classpath == os.pathsep.join([str(client_classes), str(paths.harness_classes)])
    assert str(paths.adapter_classes) in adapters_cmd
    assert adapters_cmd[-1].endswith("GraphBench.java")
    assert paths == class_dirs(perf_dir)


def test_old_classes_are_deleted_first(
    project: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    perf_dir, client_classes = project
    stale = perf_dir / "classes" / "adapters" / "Old.class"
    stale.parent.mkdir(parents=True)
    stale.write_text("", encoding="utf-8")
    monkeypatch.setattr(setup, "run", FakeRun())

    compile_harness(perf_dir, client_classes, "17", 60)

    assert not stale.exists()


def test_adapter_compile_error_raises_with_the_compiler_message(
    project: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    perf_dir, client_classes = project
    monkeypatch.setattr(setup, "run", FakeRun(fail_on="GraphBench.java"))

    with pytest.raises(HarnessError, match="cannot compile the adapters") as excinfo:
        compile_harness(perf_dir, client_classes, "17", 60)
    assert "cannot find symbol" in str(excinfo.value)


def test_missing_adapters_raise(tmp_path: Path) -> None:
    with pytest.raises(HarnessError, match="no adapter"):
        compile_harness(tmp_path / ".perf", tmp_path, "17", 60)


def test_missing_client_classes_raise(project: tuple[Path, Path], tmp_path: Path) -> None:
    perf_dir, _ = project

    with pytest.raises(HarnessError, match="not compiled"):
        compile_harness(perf_dir, tmp_path / "graph_V1" / "missing", "17", 60)
