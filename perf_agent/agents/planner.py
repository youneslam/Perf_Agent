"""Planner: proposes ONE optimization idea for the next trial."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Any

from perf_agent.agents.prompting import chat_prompt
from perf_agent.config.scenario import Objective
from perf_agent.models import BenchmarkResult, Idea, PastIdea, Trial
from perf_agent.ports import ModelRegistryPort

logger = logging.getLogger(__name__)

# Two titles this similar (0..1) name the same idea, e.g. "...the whole string" / "...the entire
# string" (0.92), while "Use a BitSet for visited nodes" / "Use an int[] for visited nodes"
# (0.87) stay different ideas.
SAME_IDEA_RATIO = 0.88
# Past rationales and critic suggestions are cut to this length in the prompt.
PAST_TEXT_CHARS = 240


# Asks the LLM for one idea, given the code, current timings, past trials and the objective.
class Planner:
    def __init__(self, registry: ModelRegistryPort, directive: str = "") -> None:
        self._registry = registry
        self._chain = chat_prompt(
            "planner_system", "planner_task", directive
        ) | registry.structured(Idea)

    # Return a new idea; if it repeats an idea of this run or of an earlier run (`past_ideas`),
    # ask once more for something else.
    def propose(
        self,
        component_source: str,
        baseline: BenchmarkResult,
        history: list[Trial],
        objective: Objective,
        past_ideas: Sequence[PastIdea] = (),
    ) -> Idea:
        values: dict[str, Any] = {
            "target_gain_pct": f"{objective.target_gain_pct:g}",
            "accept_threshold_pct": f"{objective.accept_threshold_pct:g}",
            "baseline_times": format_times(baseline),
            "history": format_history(history),
            "past_ideas": format_past_ideas(past_ideas),
            "component_source": component_source,
            "extra_instruction": "",
        }
        titles = [trial.idea.title for trial in history] + [p.title for p in past_ideas]
        idea = self._ask(values)
        if not _already_tried(idea, titles):
            return idea

        tried = ", ".join(f'"{title}"' for title in dict.fromkeys(titles))
        values["extra_instruction"] = (
            f'\nThe idea "{idea.title}" was already tried. '
            f"Propose something different from: {tried}."
        )
        retry = self._ask(values)
        if _already_tried(retry, titles):
            logger.warning("the Planner repeated a past idea twice: %r", retry.title)
        return retry

    # One LLM call, after checking that budget is left.
    def _ask(self, values: dict[str, Any]) -> Idea:
        self._registry.check_budget()
        return self._chain.invoke(values)


# One line per benchmark case with its execution time in milliseconds.
def format_times(result: BenchmarkResult) -> str:
    return "\n".join(
        f"- {m.combo.key}: {m.time_ns / 1_000_000:.3f} ms" for m in result.measurements
    )


# Compact history: title, outcome, gain and the critic's suggestion of each past trial.
def format_history(history: list[Trial]) -> str:
    if not history:
        return "No trial yet: this is the first one."
    lines = []
    for trial in sorted(history, key=lambda t: t.index):
        gain = "" if trial.gain_pct is None else f", gain {trial.gain_pct:+.1f} %"
        lines.append(f'- Trial {trial.index}: "{trial.idea.title}" -> {trial.status.value}{gain}')
        if trial.critique:
            lines.append(f"  Critic: {trial.critique.next_direction}")
    latest = next((t.critique for t in sorted(history, key=lambda t: -t.index) if t.critique), None)
    if latest:
        lines.append(f"\nLatest suggestion from the critic: {latest.next_direction}")
    return "\n".join(lines)


# Ideas tried in earlier runs: title, outcomes, best gain, rationale and the critic's advice.
def format_past_ideas(past_ideas: Sequence[PastIdea]) -> str:
    if not past_ideas:
        return "None: this is the first run on this component."
    lines = []
    for past in past_ideas:
        counts: dict[str, int] = {}
        for status in past.statuses:
            counts[status.value] = counts.get(status.value, 0) + 1
        outcome = ", ".join(f"{s} x{n}" if n > 1 else s for s, n in counts.items())
        gain = "" if past.best_gain_pct is None else f", best gain {past.best_gain_pct:+.1f} %"
        lines.append(f'- "{past.title}" -> {outcome}{gain}')
        if past.rationale:
            lines.append(f"  Rationale: {_shorten(past.rationale)}")
        if past.next_direction:
            lines.append(f"  Critic: {_shorten(past.next_direction)}")
    return "\n".join(lines)


# True if this idea's title names an idea already tried (ignoring case, spacing and rewording
# small enough to keep the titles at least SAME_IDEA_RATIO similar).
def _already_tried(idea: Idea, titles: Sequence[str]) -> bool:
    return any(same_idea(idea.title, title) for title in titles)


def same_idea(left: str, right: str) -> bool:
    a, b = _normalized(left), _normalized(right)
    return a == b or SequenceMatcher(None, a, b).ratio() >= SAME_IDEA_RATIO


def _normalized(title: str) -> str:
    return " ".join(title.casefold().split())


def _shorten(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= PAST_TEXT_CHARS else text[: PAST_TEXT_CHARS - 1] + "…"
