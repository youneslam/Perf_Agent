"""Tests for `perf-agent record` on the stub project."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from perf_agent.cli import EXIT_INVALID_SCENARIO, EXIT_RUN_FAILED, app
from tests.conftest import STUBS_DIR

runner = CliRunner()
COMPONENT = "project/graph_V1/src/main/java/com/example/graph/Component.java"


@pytest.fixture
def stub_copy(tmp_path: Path) -> Path:
    """A writable copy of tests/stubs/ whose scenario has a record_cmd."""
    shutil.copytree(STUBS_DIR, tmp_path / "stubs")
    path = tmp_path / "stubs" / "scenario.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["project"]["record_cmd"] = [sys.executable, "-c", "print('6/6 cases recorded')"]
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_record_builds_then_records(stub_copy: Path) -> None:
    result = runner.invoke(app, ["record", str(stub_copy)])

    assert result.exit_code == 0, result.output
    assert "6/6 cases recorded" in result.output


def test_record_stops_when_the_base_does_not_build(stub_copy: Path) -> None:
    component = stub_copy.parent / COMPONENT
    component.write_text("// BREAK_BUILD\n" + component.read_text(encoding="utf-8"))

    result = runner.invoke(app, ["record", str(stub_copy)])

    assert result.exit_code == EXIT_RUN_FAILED
    assert "graph_V1 does not build" in result.output


def test_record_without_record_cmd_exits_2(stub_copy: Path) -> None:
    data = yaml.safe_load(stub_copy.read_text(encoding="utf-8"))
    del data["project"]["record_cmd"]
    stub_copy.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    result = runner.invoke(app, ["record", str(stub_copy)])

    assert result.exit_code == EXIT_INVALID_SCENARIO
    assert "project.record_cmd is not set" in result.output


def test_validate_shows_and_checks_the_client_project(stub_copy: Path, tmp_path: Path) -> None:
    data = yaml.safe_load(stub_copy.read_text(encoding="utf-8"))
    data["client_project"] = str(tmp_path / "missing-app")
    stub_copy.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    missing = runner.invoke(app, ["validate", str(stub_copy)])
    shutil.copytree(stub_copy.parent / "project" / "graph_V1", tmp_path / "missing-app")
    found = runner.invoke(app, ["validate", str(stub_copy)])

    assert missing.exit_code == EXIT_INVALID_SCENARIO
    assert "component not found in the real project" in missing.output
    assert found.exit_code == 0, found.output
    assert "adds to" in found.output
    assert "next class: ComponentV2" in found.output


def test_validate_reports_a_missing_adapter_folder(stub_copy: Path) -> None:
    data = yaml.safe_load(stub_copy.read_text(encoding="utf-8"))
    data["project"]["test_cmd"] = ["java", "-cp", "{classpath}", "perf.BenchCheck"]
    stub_copy.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    result = runner.invoke(app, ["validate", str(stub_copy)])

    assert result.exit_code == EXIT_INVALID_SCENARIO
    assert "no adapter (*.java)" in result.output
