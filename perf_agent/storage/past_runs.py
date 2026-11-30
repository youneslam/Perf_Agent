"""Ideas tried in earlier runs, read back from `workspace/reports/<run_id>/run.json`.

Each run starts with an empty history, so without this the Planner proposes the same idea run
after run. The reports are read leniently: an unreadable report, or a trial missing a field, is
skipped with a warning instead of stopping the run.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from perf_agent.llm.dry_run import DRY_RUN_TITLE_PREFIX
from perf_agent.models import PLANNER_FAILED_TITLE, PastIdea, TrialStatus

logger = logging.getLogger(__name__)

# At most this many distinct past ideas are given to the Planner (the most recent ones).
MAX_PAST_IDEAS = 40


# The same idea written with different case or spacing gets the same key.
def idea_key(title: str) -> str:
    return " ".join(title.casefold().split())


def load_past_ideas(
    reports_dir: Path, exclude_run_id: str | None = None, limit: int = MAX_PAST_IDEAS
) -> list[PastIdea]:
    """Every idea tried in the runs under `reports_dir`, merged by title, most recent first.

    `exclude_run_id` is the current run: when it is resumed, its own trials are already in the
    loop state. Placeholder ideas (Planner failure) and dry-run ideas are left out.
    """
    if not reports_dir.is_dir():
        return []
    merged: dict[str, PastIdea] = {}
    # Run ids start with a UTC timestamp, so sorting the folders sorts the runs by date.
    for run_dir in sorted(p for p in reports_dir.iterdir() if p.is_dir()):
        if run_dir.name == exclude_run_id:
            continue
        for trial in _read_trials(run_dir / "run.json"):
            _merge(merged, trial, run_dir.name)
    # dicts keep insertion order; an idea seen again is moved to the end, so reverse = newest first.
    return list(reversed(merged.values()))[:limit]


# The trials of one run.json, or [] if the file is missing or unreadable.
def _read_trials(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        trials = report["trials"]
        if not isinstance(trials, list):
            raise TypeError("'trials' is not a list")
        return [t for t in trials if isinstance(t, dict)]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("skipping unreadable report %s: %s", path, exc)
        return []


# Add one trial to the merged ideas (same title = same idea).
def _merge(merged: dict[str, PastIdea], trial: dict[str, Any], run_id: str) -> None:
    try:
        title = str(trial["idea"]["title"]).strip()
        rationale = str(trial["idea"].get("rationale", ""))
        status = TrialStatus(trial["status"])
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        logger.warning("skipping a trial of run %s: %s", run_id, exc)
        return
    if not title or title == PLANNER_FAILED_TITLE or title.startswith(DRY_RUN_TITLE_PREFIX):
        return
    gain = trial.get("gain_pct")
    gain = float(gain) if isinstance(gain, (int, float)) else None
    critique = trial.get("critique")
    next_direction = critique.get("next_direction") if isinstance(critique, dict) else None

    key = idea_key(title)
    previous = merged.pop(key, None)  # re-inserted below, so it moves to the newest position
    if previous is None:
        merged[key] = PastIdea(
            title=title,
            rationale=rationale,
            statuses=[status],
            best_gain_pct=gain,
            next_direction=next_direction,
            last_run_id=run_id,
        )
        return
    gains = [g for g in (previous.best_gain_pct, gain) if g is not None]
    merged[key] = previous.model_copy(
        update={
            "rationale": rationale or previous.rationale,
            "statuses": [*previous.statuses, status],
            "best_gain_pct": max(gains) if gains else None,
            "next_direction": next_direction or previous.next_direction,
            "last_run_id": run_id,
        }
    )
