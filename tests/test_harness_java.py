"""The real harness with a JDK, on a tiny client project; skipped when there is no javac."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from perf_agent.adapters.java import JavaAdapter, output_hash
from perf_agent.config.scenario import Scenario
from tests.conftest import ScenarioData

pytestmark = pytest.mark.skipif(
    shutil.which("javac") is None or shutil.which("java") is None, reason="needs a JDK"
)

COUNTER = """package demo;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

public class Counter {
    private String text = "";

    public Counter load(String path) throws IOException {
        text = Files.readString(Path.of(path));
        return this;
    }

    public int count(String letter) {
        int n = 0;
        for (char c : text.toCharArray()) {
            if (String.valueOf(c).equals(letter)) {
                n++;
            }
        }
        return n%s;
    }
}
"""

ADAPTER = """package perf.benches;

import demo.Counter;
import perf.Benchmark;

public class CounterBench implements Benchmark {
    private Counter counter;

    public void setup(String input) throws Exception {
        counter = new Counter().load(input);
    }

    public Object run(String query) {
        return counter.count(query);
    }
}
"""


@pytest.fixture
def scenario(scenario_data: ScenarioData, tmp_path: Path) -> Scenario:
    """A client project (graph_V1) and its harness folder (.perf), outside the client."""
    source = tmp_path / "graph_V1" / "src" / "demo" / "Counter.java"
    source.parent.mkdir(parents=True)
    source.write_text(COUNTER % "", encoding="utf-8")
    perf = tmp_path / ".perf"
    (perf / "adapters").mkdir(parents=True)
    (perf / "adapters" / "CounterBench.java").write_text(ADAPTER, encoding="utf-8")
    (perf / "data").mkdir()
    (perf / "data" / "text.txt").write_text("abracadabra", encoding="utf-8")
    (perf / "cases.txt").write_text("text.txt a\ntext.txt b\ntext.txt z\n", encoding="utf-8")

    check = ["java", "-cp", "{classpath}", "perf.BenchCheck"]
    cases = ["CounterBench", "{perf}/cases.txt", "{perf}/data"]
    scenario_data["workspace"] = str(tmp_path)
    scenario_data["component"] = {"source_file": "src/demo/Counter.java", "class_name": "demo.Counter"}
    scenario_data["benchmark"] = {"graphs": ["text.txt"], "queries": ["a"]}
    scenario_data["project"] = {
        "build_cmd": ["java", "{harness}/Build.java", "--release", "17", "src"],
        "test_cmd": [*check, "verify", *cases],
        "record_cmd": [*check, "record", *cases],
        "run_cmd": [
            "java", "-cp", "{classpath}", "perf.BenchMain", "CounterBench",
            "{perf}/data/{graph}", "{query}", "--warmup-ms", "50",
        ],
    }
    return Scenario.model_validate(scenario_data)


def test_build_record_verify_and_time_without_touching_the_client(
    scenario: Scenario, tmp_path: Path
) -> None:
    adapter = JavaAdapter(scenario)
    base = tmp_path / "graph_V1"

    assert adapter.build(base).ok
    adapter.prepare(base)
    record = adapter.record(base)
    test = adapter.test(base)
    bench = adapter.benchmark(base, scenario.combos())

    assert record.ok, record.log
    assert "3/3 cases recorded" in record.log
    assert test.ok, test.log
    assert "3/3 cases match" in test.log
    measurement = bench.measurements[0]
    assert measurement.time_ns > 0
    assert measurement.output_hash == output_hash("5\n")
    compiled = sorted(p.relative_to(base / "out").as_posix() for p in (base / "out").rglob("*.class"))
    assert compiled == ["demo/Counter.class"]  # only the client's code in the client's folder


def test_a_wrong_version_fails_verify(scenario: Scenario, tmp_path: Path) -> None:
    adapter = JavaAdapter(scenario)
    base = tmp_path / "graph_V1"
    adapter.build(base)
    adapter.prepare(base)
    adapter.record(base)
    trial = tmp_path / "graph_V2_trial"
    shutil.copytree(base, trial)
    adapter.write_component(trial, COUNTER % " + 1")

    assert adapter.build(trial).ok
    test = adapter.test(trial)

    assert test.ok is False
    assert "FAIL text.txt a" in test.log


def test_a_version_class_is_added_and_compiled_in_the_real_project(tmp_path: Path) -> None:
    from perf_agent.client.project import ClientProject, ClientProjectError
    from perf_agent.harness.setup import java_sources

    project = tmp_path / "client"
    source = project / "src" / "demo" / "Counter.java"
    source.parent.mkdir(parents=True)
    source.write_text(COUNTER % "", encoding="utf-8")
    build = [
        "java", str(java_sources() / "Build.java"), "--release", "17",
        "--out", str(tmp_path / "check"), str(project / "src"),
    ]
    client = ClientProject(project, "src/demo/Counter.java", build)

    name = client.add_version(COUNTER % " * 2")
    broken = (COUNTER % "").replace("return n;", "return n")

    assert name == "CounterV2"
    assert (tmp_path / "check" / "demo" / "CounterV2.class").is_file()
    assert not (project / "out").exists()  # compiled outside the client project
    with pytest.raises(ClientProjectError, match="does not compile"):
        client.add_version(broken)
    assert sorted(p.name for p in source.parent.iterdir()) == ["Counter.java", "CounterV2.java"]
