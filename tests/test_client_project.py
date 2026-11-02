"""Tests for perf_agent/client/project.py: accepted versions are added as new classes."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from perf_agent.client.project import ClientProject, ClientProjectError, as_version_class

PACKAGE_DIR = "src/demo"
SOURCE_FILE = f"{PACKAGE_DIR}/Graph.java"
ORIGINAL = "package demo;\r\n\r\npublic class Graph {\r\n    public Graph() { }\r\n}\r\n"
FASTER = """package demo;

public class Graph {
    private static final String NAME = "Graph";

    public Graph() { }

    Graph(int size) { }

    public Graph withArcs(String file) {
        return this;
    }

    private static String target(String arc) {
        return Graph.helper(arc) + 'G';
    }

    private static String helper(String arc) {
        return arc;
    }
}
"""
PASS = [sys.executable, "-c", "pass"]
FAIL = [sys.executable, "-c", "import sys; print('GraphV4.java:3: error: oops'); sys.exit(1)"]


def _client(tmp_path: Path, compile_cmd: list[str] | None = None) -> ClientProject:
    real = tmp_path / "client" / SOURCE_FILE
    real.parent.mkdir(parents=True, exist_ok=True)
    real.write_bytes(ORIGINAL.encode("utf-8"))
    return ClientProject(tmp_path / "client", SOURCE_FILE, compile_cmd)


def _files(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in (tmp_path / "client" / PACKAGE_DIR).iterdir())


def test_next_version_follows_the_existing_ones(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert client.next_version_name() == "GraphV2"

    for name in ("GraphV2.java", "GraphV3.java", "GraphViewer.java"):
        (tmp_path / "client" / PACKAGE_DIR / name).write_text("", encoding="utf-8")

    assert client.next_version_name() == "GraphV4"


def test_add_version_creates_a_new_class_and_leaves_the_others(tmp_path: Path) -> None:
    client = _client(tmp_path, PASS)
    (tmp_path / "client" / PACKAGE_DIR / "GraphV2.java").write_text("v2", encoding="utf-8")
    (tmp_path / "client" / PACKAGE_DIR / "GraphV3.java").write_text("v3", encoding="utf-8")

    name = client.add_version(FASTER)

    assert name == "GraphV4"
    assert _files(tmp_path) == ["Graph.java", "GraphV2.java", "GraphV3.java", "GraphV4.java"]
    assert client.path.read_bytes().decode() == ORIGINAL
    added = (tmp_path / "client" / PACKAGE_DIR / "GraphV4.java").read_bytes().decode()
    assert "public class GraphV4 extends Graph {" in added
    assert "\r\n" in added  # same line endings as the client's Graph.java


def test_the_class_is_renamed_but_string_literals_are_not() -> None:
    added = as_version_class(FASTER, "Graph", "GraphV4")

    assert "public class GraphV4 extends Graph {" in added
    assert "public GraphV4() { }" in added
    assert "GraphV4(int size) { }" in added
    assert "public GraphV4 withArcs(String file)" in added
    assert "GraphV4.helper(arc)" in added
    assert 'NAME = "Graph";' in added  # a literal can reach the output: never renamed
    assert "'G'" in added


def test_generic_and_implements_declarations() -> None:
    source = "public class Graph<T> implements Comparable<Graph<T>> {\n}\n"

    added = as_version_class(source, "Graph", "GraphV2")

    assert added.startswith(
        "public class GraphV2<T> extends Graph implements Comparable<GraphV2<T>> {"
    )


def test_a_class_that_already_extends_cannot_be_added() -> None:
    with pytest.raises(ClientProjectError, match="already extends"):
        as_version_class("public class Graph extends Base {\n}\n", "Graph", "GraphV2")


def test_a_new_class_that_does_not_compile_is_removed(tmp_path: Path) -> None:
    client = _client(tmp_path, FAIL)

    with pytest.raises(ClientProjectError, match="does not compile") as excinfo:
        client.add_version(FASTER)

    assert "GraphV4.java:3: error: oops" in str(excinfo.value)
    assert _files(tmp_path) == ["Graph.java"]


def test_remove_version_deletes_the_added_class(tmp_path: Path) -> None:
    client = _client(tmp_path, PASS)
    name = client.add_version(FASTER)

    client.remove_version(name)

    assert _files(tmp_path) == ["Graph.java"]


def test_check_unchanged_ignores_line_endings_and_detects_edits(tmp_path: Path) -> None:
    client = _client(tmp_path)

    client.check_unchanged(ORIGINAL.replace("\r\n", "\n"))
    with pytest.raises(ClientProjectError, match="differs"):
        client.check_unchanged("package demo;\n\npublic class Graph { int edited; }\n")


def test_missing_real_file_raises(tmp_path: Path) -> None:
    client = ClientProject(tmp_path / "nowhere", SOURCE_FILE)

    with pytest.raises(ClientProjectError, match="cannot read"):
        client.check_unchanged(ORIGINAL)
