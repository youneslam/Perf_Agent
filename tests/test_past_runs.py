"""Tests for perf_agent/storage/past_runs.py: ideas of earlier runs read from their run.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from perf_agent.models import PLANNER_FAILED_TITLE, TrialStatus
from perf_agent.storage.past_runs import load_past_ideas


def _trial(title: str, status: str = "accepted", **fields: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "idea": {"title": title, "rationale": f"why {title}"},
        "status": status,
        "gain_pct": 10.0,
        "critique": {"explanation": "e", "next_direction": f"after {title}"},
    }
    values.update(fields)
    return values


def _report(reports: Path, run_id: str, *trials: dict[str, Any]) -> None:
    folder = reports / run_id
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"run_id": run_id, "trials": list(trials)}))


def test_no_reports_folder_means_no_past_idea(tmp_path: Path) -> None:
    assert load_past_ideas(tmp_path / "reports") == []


def test_ideas_are_merged_by_title_newest_first(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    _report(
        reports,
        "20261101-000000-aaaaaa",
        _trial("Avoid split", gain_pct=30.0),
        _trial("Use loops", "rejected_no_gain", gain_pct=-2.0),
    )
    _report(
        reports,
        "20261102-000000-bbbbbb",
        _trial("  avoid   SPLIT ", gain_pct=50.0, critique=None),
    )

    ideas = load_past_ideas(reports)

    assert [idea.title for idea in ideas] == ["Avoid split", "Use loops"]
    split = ideas[0]
    assert split.statuses == [TrialStatus.ACCEPTED, TrialStatus.ACCEPTED]
    assert split.best_gain_pct == 50.0
    assert split.next_direction == "after Avoid split"  # kept: the newer trial has no critique
    assert split.last_run_id == "20261102-000000-bbbbbb"
    assert ideas[1].statuses == [TrialStatus.REJECTED_NO_GAIN]


def test_current_run_placeholders_and_dry_runs_are_left_out(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    _report(reports, "20261101-000000-aaaaaa", _trial("Dry-run idea 1", "rejected_no_gain"))
    _report(reports, "20261102-000000-bbbbbb", _trial(PLANNER_FAILED_TITLE, "error", gain_pct=None))
    _report(reports, "20261103-000000-cccccc", _trial("Kept"))
    _report(reports, "20261104-000000-dddddd", _trial("Current run"))

    ideas = load_past_ideas(reports, exclude_run_id="20261104-000000-dddddd")

    assert [idea.title for idea in ideas] == ["Kept"]


def test_bad_reports_and_trials_are_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    reports = tmp_path / "reports"
    (reports / "20261101-000000-aaaaaa").mkdir(parents=True)
    (reports / "20261101-000000-aaaaaa" / "run.json").write_text("{not json")
    (reports / "20261102-000000-bbbbbb").mkdir()  # interrupted run: no run.json
    _report(
        reports,
        "20261103-000000-cccccc",
        {"idea": {}, "status": "accepted"},
        _trial("Bad status", "unknown"),
        _trial("Good", gain_pct=None),
    )

    ideas = load_past_ideas(reports)

    assert [idea.title for idea in ideas] == ["Good"]
    assert ideas[0].best_gain_pct is None
    assert "skipping unreadable report" in caplog.text


def test_only_the_most_recent_ideas_are_kept(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    _report(reports, "20261101-000000-aaaaaa", *(_trial(f"idea {i}") for i in range(5)))

    ideas = load_past_ideas(reports, limit=2)

    assert [idea.title for idea in ideas] == ["idea 4", "idea 3"]
