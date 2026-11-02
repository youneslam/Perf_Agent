"""Compile the harness and the project's adapters, apart from the client's code.

The client project is never modified: its own classes are compiled into each version folder by
`Build.java`, while the generic harness (`perf_agent/harness/java/perf`) and the project's
adapters (`<perf dir>/adapters/*.java`) are compiled once into `<perf dir>/classes/`. The
commands then join both with the `{classpath}` placeholder.
"""

from __future__ import annotations

import logging
import os
import shutil
from importlib.resources import files
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from perf_agent.infra.process import run

logger = logging.getLogger(__name__)

# How many lines of compiler output are kept in a HarnessError.
ERROR_LOG_LINES = 40


# Raised when the harness or an adapter does not compile, or a folder it needs is missing.
class HarnessError(Exception):
    """The harness or a project adapter cannot be compiled."""


# The two folders of compiled harness classes, added to the classpath of every check and run.
class HarnessPaths(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    harness_classes: Path
    adapter_classes: Path

    def entries(self) -> list[Path]:
        return [self.harness_classes, self.adapter_classes]


# Folder of the harness's Java sources inside the installed perf_agent package.
def java_sources() -> Path:
    return Path(str(files("perf_agent.harness").joinpath("java")))


# Where the compiled harness and adapters of a project live.
def class_dirs(perf_dir: Path) -> HarnessPaths:
    classes = perf_dir / "classes"
    return HarnessPaths(harness_classes=classes / "harness", adapter_classes=classes / "adapters")


# Compile the generic harness, then the project's adapters against the client's classes.
def compile_harness(
    perf_dir: Path, client_classes: Path, release: str, timeout_s: float
) -> HarnessPaths:
    """Recompile `<perf_dir>/classes/` from scratch and return its folders.

    `client_classes` is the compiled original version (e.g. `graph_V1/out`): the adapters call
    the client's classes by name, so they compile against it once and work with every version.
    """
    adapters_dir = perf_dir / "adapters"
    adapters = sorted(str(p) for p in adapters_dir.rglob("*.java")) if adapters_dir.is_dir() else []
    if not adapters:
        raise HarnessError(f"no adapter (*.java) in {adapters_dir}")
    if not client_classes.is_dir():
        raise HarnessError(f"the client classes are not compiled: {client_classes} not found")

    paths = class_dirs(perf_dir)
    shutil.rmtree(perf_dir / "classes", ignore_errors=True)
    harness = sorted(str(p) for p in (java_sources() / "perf").glob("*.java"))
    _javac("the harness", ["-d", str(paths.harness_classes), *harness], perf_dir, release, timeout_s)
    classpath = os.pathsep.join([str(client_classes), str(paths.harness_classes)])
    _javac(
        "the adapters",
        ["-cp", classpath, "-d", str(paths.adapter_classes), *adapters],
        perf_dir,
        release,
        timeout_s,
    )
    logger.info("compiled the harness and %d adapter(s) into %s", len(adapters), perf_dir / "classes")
    return paths


# Run javac (no shell, so the files are listed here) and raise HarnessError if it fails.
def _javac(what: str, args: list[str], cwd: Path, release: str, timeout_s: float) -> None:
    cmd = ["javac", "--release", release, "-encoding", "UTF-8", "-proc:none", *args]
    result = run(cmd, cwd, timeout_s)
    if result.ok:
        return
    status = "timed out" if result.timed_out else f"exit code {result.returncode}"
    output = (result.stdout + "\n" + result.stderr).strip().splitlines()
    raise HarnessError(
        f"cannot compile {what} ({status}):\n" + "\n".join(output[-ERROR_LOG_LINES:])
    )
