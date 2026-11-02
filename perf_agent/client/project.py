"""Add accepted versions of the component to the client's real project as new classes (no git).

The loop works on copies (`graph_V1/`, `graph_V2_trial/`, …) and the LLM always rewrites the
component under its own name (e.g. `Graph`). The client's project keeps its versions side by
side (`Graph`, `GraphV2`, `GraphV3`, …), so when a trial passes the threshold its source becomes
a NEW class next to the component, with the next free number: `GraphV4 extends Graph`. The
component and the existing versions are never modified.

Adding a version is one transaction with the promotion (see `agent/nodes.py::promote`): the new
file is written atomically, the client project is compiled (output kept in the harness folder,
never in the client project), and the file is removed again if anything fails.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from pathlib import Path

from perf_agent.infra.process import run

logger = logging.getLogger(__name__)

# How many lines of compiler output are kept in a ClientProjectError.
ERROR_LOG_LINES = 40

# String, text block and char literals: never renamed (they can reach the output).
_LITERALS = re.compile(r'"""[\s\S]*?"""|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'')


# Raised when the real project cannot be checked, or a new version cannot be added.
class ClientProjectError(Exception):
    """The client's real project cannot be checked or a version class cannot be added."""


# The client's real project, where accepted versions are added as new classes.
class ClientProject:
    def __init__(
        self,
        project_dir: Path,
        source_file: str,
        compile_cmd: list[str] | None = None,
        compile_timeout_s: float = 120,
    ) -> None:
        """`compile_cmd` (run in `project_dir`) must compile the project without writing into
        it; None skips the compile check."""
        self._component = project_dir / source_file
        self._compile_cmd = compile_cmd
        self._compile_timeout_s = compile_timeout_s

    # Full path of the component (e.g. Graph.java) in the client's real project.
    @property
    def path(self) -> Path:
        return self._component

    # Raise unless the real component holds `expected` (line endings ignored).
    def check_unchanged(self, expected: str) -> None:
        if _normalized(_read(self._component)) != _normalized(expected):
            raise ClientProjectError(
                f"{self._component} differs from the version the run started from"
            )

    # The name the next added version gets: <Component>V<max existing + 1>, at least V2.
    def next_version_name(self) -> str:
        base = self._component.stem
        pattern = re.compile(rf"^{re.escape(base)}V(\d+)\.java$")
        numbers = [
            int(match.group(1))
            for entry in self._component.parent.iterdir()
            if (match := pattern.match(entry.name))
        ]
        return f"{base}V{max(numbers, default=1) + 1}"

    # Add `source` (a rewrite of the component) as a new class; return its name.
    def add_version(self, source: str) -> str:
        """Write `<Component>V<n>.java` (`class <Component>V<n> extends <Component>`), then
        compile the project; the file is removed again if the compilation fails."""
        name = self.next_version_name()
        target = self._component.with_name(f"{name}.java")
        if target.exists():
            raise ClientProjectError(f"{target} already exists")
        text = as_version_class(source, self._component.stem, name)
        _write_new(target, _with_newlines(text, _newline(_read(self._component))))
        try:
            self._compile()
        except ClientProjectError:
            target.unlink(missing_ok=True)
            raise
        logger.info("added %s to the client project", target)
        return name

    # Delete a class added by `add_version` (undo when the promotion fails).
    def remove_version(self, name: str) -> None:
        target = self._component.with_name(f"{name}.java")
        target.unlink(missing_ok=True)
        logger.warning("removed %s from the client project", target)

    def _compile(self) -> None:
        if self._compile_cmd is None:
            return
        result = run(self._compile_cmd, self._component.parent, self._compile_timeout_s)
        if not result.ok:
            output = (result.stdout + "\n" + result.stderr).strip().splitlines()
            raise ClientProjectError(
                "the client project does not compile with the new class:\n"
                + "\n".join(output[-ERROR_LOG_LINES:])
            )


# Turn a rewrite of class `base` into `class <name> extends <base>`, renaming its references.
def as_version_class(source: str, base: str, name: str) -> str:
    """Rename `base` to `name` outside literals (class, constructors, self references), then
    make the new class extend `base`."""
    renamed = _outside_literals(source, lambda code: re.sub(rf"\b{base}\b", name, code))
    declaration = re.compile(rf"\bclass\s+{name}\b(\s*<[^>{{]*>)?(\s+extends\b)?")
    match = declaration.search(renamed)
    if match is None:
        raise ClientProjectError(f"no 'class {base}' declaration in the new source")
    if match.group(2):
        raise ClientProjectError(f"class {base} already extends another class: cannot add {name}")
    return renamed[: match.end()] + f" extends {base}" + renamed[match.end() :]


# Apply `change` to the code between literals, keeping the literals as they are.
def _outside_literals(source: str, change: Callable[[str], str]) -> str:
    parts, last = [], 0
    for literal in _LITERALS.finditer(source):
        parts.append(change(source[last : literal.start()]))
        parts.append(literal.group(0))
        last = literal.end()
    parts.append(change(source[last:]))
    return "".join(parts)


def _read(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ClientProjectError(f"cannot read {path}: {exc}") from exc


# Write a temporary file next to the target, then move it into place in one step.
def _write_new(target: Path, text: str) -> None:
    temporary = target.with_name(f".{target.name}.perf-agent.tmp")
    try:
        temporary.write_bytes(text.encode("utf-8"))
        os.replace(temporary, target)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise ClientProjectError(f"cannot write {target}: {exc}") from exc


def _normalized(text: str) -> str:
    return text.replace("\r\n", "\n")


# "\r\n" if the file uses Windows line endings, else "\n".
def _newline(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def _with_newlines(text: str, newline: str) -> str:
    return _normalized(text).replace("\n", newline)
