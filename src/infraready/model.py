"""Data model, JSON loading and input validation for a development programme.

A *project* is a network of activities (permits, utility connections, roads,
site works, buildings) linked by precedence relationships, plus a list of
milestones whose readiness is to be tracked.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

RELATIONSHIP_TYPES = ("FS", "SS", "FF")


class ValidationError(ValueError):
    """Raised when the input file does not describe a valid project."""


class CycleError(ValidationError):
    """Raised when the precedence relationships contain a cycle."""


@dataclass(frozen=True)
class Link:
    """A precedence relationship from ``pred`` to the activity that owns it.

    ``type`` is ``FS`` (finish-to-start), ``SS`` (start-to-start) or ``FF``
    (finish-to-finish); ``lag`` is added to the constraint and may be negative
    (a lead).
    """

    pred: str
    type: str = "FS"
    lag: float = 0.0


@dataclass
class Activity:
    """One schedulable activity with a three-point duration estimate."""

    id: str
    name: str
    category: str
    agency: str
    optimistic: float
    most_likely: float
    pessimistic: float
    predecessors: list[Link] = field(default_factory=list)
    percent_complete: float = 0.0
    weight: float | None = None

    @property
    def expected(self) -> float:
        """PERT expected duration ``(a + 4m + b) / 6``."""
        return (self.optimistic + 4.0 * self.most_likely + self.pessimistic) / 6.0

    @property
    def variance(self) -> float:
        """PERT variance ``((b - a) / 6) ** 2``."""
        return ((self.pessimistic - self.optimistic) / 6.0) ** 2

    @property
    def std(self) -> float:
        """PERT standard deviation ``(b - a) / 6``."""
        return (self.pessimistic - self.optimistic) / 6.0


@dataclass
class Milestone:
    """A milestone reached when all ``requires`` activities are finished."""

    id: str
    name: str
    requires: list[str]
    target_duration: float | None = None


@dataclass
class Project:
    """A validated activity network."""

    name: str
    activities: dict[str, Activity]
    milestones: list[Milestone] = field(default_factory=list)
    target_duration: float | None = None
    start_date: date | None = None
    status_day: float | None = None
    time_unit: str = "days"
    note: str = ""

    def successors(self) -> dict[str, list[tuple[str, Link]]]:
        """Map each activity id to ``(successor id, link)`` pairs."""
        succ: dict[str, list[tuple[str, Link]]] = {a: [] for a in self.activities}
        for act in self.activities.values():
            for link in act.predecessors:
                succ[link.pred].append((act.id, link))
        return succ

    def topological_order(self) -> list[str]:
        """Return activity ids so that every predecessor precedes its successors.

        Raises
        ------
        CycleError
            If the relationships contain a cycle; the message names one cycle.
        """
        indegree = {a: len(act.predecessors) for a, act in self.activities.items()}
        succ = self.successors()
        ready = [a for a in self.activities if indegree[a] == 0]
        order: list[str] = []
        while ready:
            current = ready.pop(0)
            order.append(current)
            for nxt, _ in succ[current]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    ready.append(nxt)
        if len(order) != len(self.activities):
            remaining = {a for a in self.activities if a not in set(order)}
            cycle = _find_cycle(self, remaining)
            raise CycleError(
                "The precedence relationships contain a cycle: "
                + " -> ".join(cycle)
                + ". Remove or reverse one of these links."
            )
        return order

    def prerequisites(self, requires: list[str]) -> list[str]:
        """All activities that must finish for ``requires`` to finish.

        Returns the required activities and all of their transitive
        predecessors, in topological order.
        """
        seen: set[str] = set()
        stack = list(requires)
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(link.pred for link in self.activities[current].predecessors)
        return [a for a in self.topological_order() if a in seen]


def _find_cycle(project: Project, nodes: set[str]) -> list[str]:
    """Find one cycle among ``nodes`` (all of which lie on or after a cycle)."""
    start = sorted(nodes)[0]
    path: list[str] = []
    position: dict[str, int] = {}
    current = start
    # Every remaining node has at least one remaining predecessor, so walking
    # predecessor links inside ``nodes`` must eventually revisit a node.
    while current not in position:
        position[current] = len(path)
        path.append(current)
        current = next(
            link.pred for link in project.activities[current].predecessors if link.pred in nodes
        )
    loop = path[position[current]:]
    loop.reverse()  # predecessor walk -> report in execution direction
    return loop + [loop[0]]


def _number(value: Any, label: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{label} must be a number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValidationError(f"{label} must be finite, got {value!r}.")
    if minimum is not None and number < minimum:
        raise ValidationError(f"{label} must be >= {minimum:g}, got {number:g}.")
    return number


def _parse_date(value: Any, label: str) -> date:
    if not isinstance(value, str):
        raise ValidationError(f"{label} must be an ISO date string (YYYY-MM-DD).")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValidationError(f"{label} is not a valid ISO date: {value!r}.") from exc


def _parse_link(raw: Any, owner: str) -> Link:
    if isinstance(raw, str):
        return Link(pred=raw)
    if not isinstance(raw, dict) or "id" not in raw:
        raise ValidationError(
            f"Activity {owner!r}: each predecessor must be an id string or an object "
            f'like {{"id": "A1", "type": "SS", "lag": 5}}; got {raw!r}.'
        )
    rel = str(raw.get("type", "FS")).upper()
    if rel not in RELATIONSHIP_TYPES:
        raise ValidationError(
            f"Activity {owner!r}: relationship type {raw.get('type')!r} is not supported; "
            f"use one of {', '.join(RELATIONSHIP_TYPES)}."
        )
    lag = _number(raw.get("lag", 0.0), f"Activity {owner!r}: lag to {raw['id']!r}")
    return Link(pred=str(raw["id"]), type=rel, lag=lag)


def _parse_activity(raw: Any, index: int) -> Activity:
    if not isinstance(raw, dict):
        raise ValidationError(f"Activity #{index + 1} must be a JSON object.")
    if "id" not in raw:
        raise ValidationError(f"Activity #{index + 1} has no 'id'.")
    aid = str(raw["id"])
    if "duration" in raw:
        a = m = b = _number(raw["duration"], f"Activity {aid!r}: duration", minimum=0.0)
    else:
        missing = [k for k in ("optimistic", "most_likely", "pessimistic") if k not in raw]
        if missing:
            raise ValidationError(
                f"Activity {aid!r}: provide either 'duration' or all of 'optimistic', "
                f"'most_likely', 'pessimistic' (missing: {', '.join(missing)})."
            )
        a = _number(raw["optimistic"], f"Activity {aid!r}: optimistic", minimum=0.0)
        m = _number(raw["most_likely"], f"Activity {aid!r}: most_likely", minimum=0.0)
        b = _number(raw["pessimistic"], f"Activity {aid!r}: pessimistic", minimum=0.0)
        if not a <= m <= b:
            raise ValidationError(
                f"Activity {aid!r}: durations must satisfy optimistic <= most_likely <= "
                f"pessimistic, got {a:g}, {m:g}, {b:g}."
            )
    pct = _number(raw.get("percent_complete", 0.0), f"Activity {aid!r}: percent_complete")
    if not 0.0 <= pct <= 100.0:
        raise ValidationError(f"Activity {aid!r}: percent_complete must be within 0-100.")
    weight = raw.get("weight")
    if weight is not None:
        weight = _number(weight, f"Activity {aid!r}: weight", minimum=0.0)
    preds_raw = raw.get("predecessors", [])
    if not isinstance(preds_raw, list):
        raise ValidationError(f"Activity {aid!r}: 'predecessors' must be a list.")
    links = [_parse_link(p, aid) for p in preds_raw]
    return Activity(
        id=aid,
        name=str(raw.get("name", aid)),
        category=str(raw.get("category", "uncategorised")),
        agency=str(raw.get("agency", "unassigned")),
        optimistic=a,
        most_likely=m,
        pessimistic=b,
        predecessors=links,
        percent_complete=pct,
        weight=weight,
    )


def parse_project(data: Any) -> Project:
    """Build a :class:`Project` from a decoded JSON document, validating it."""
    if not isinstance(data, dict):
        raise ValidationError("The input must be a JSON object with an 'activities' list.")
    raw_acts = data.get("activities")
    if not isinstance(raw_acts, list) or not raw_acts:
        raise ValidationError("'activities' must be a non-empty list.")

    activities: dict[str, Activity] = {}
    for index, raw in enumerate(raw_acts):
        act = _parse_activity(raw, index)
        if act.id in activities:
            raise ValidationError(f"Duplicate activity id {act.id!r}.")
        activities[act.id] = act
    for act in activities.values():
        seen: set[tuple[str, str]] = set()
        for link in act.predecessors:
            if link.pred not in activities:
                raise ValidationError(
                    f"Activity {act.id!r} lists unknown predecessor {link.pred!r}."
                )
            if link.pred == act.id:
                raise CycleError(f"Activity {act.id!r} lists itself as a predecessor.")
            if (link.pred, link.type) in seen:
                raise ValidationError(
                    f"Activity {act.id!r} lists predecessor {link.pred!r} more than once "
                    f"with relationship type {link.type}."
                )
            seen.add((link.pred, link.type))

    milestones: list[Milestone] = []
    raw_ms = data.get("milestones", [])
    if not isinstance(raw_ms, list):
        raise ValidationError("'milestones' must be a list.")
    for index, raw in enumerate(raw_ms):
        if not isinstance(raw, dict) or "id" not in raw:
            raise ValidationError(f"Milestone #{index + 1} must be an object with an 'id'.")
        mid = str(raw["id"])
        if any(m.id == mid for m in milestones):
            raise ValidationError(f"Duplicate milestone id {mid!r}.")
        requires = raw.get("requires")
        if not isinstance(requires, list) or not requires:
            raise ValidationError(
                f"Milestone {mid!r}: 'requires' must be a non-empty list of activity ids."
            )
        requires = [str(r) for r in requires]
        for req in requires:
            if req not in activities:
                raise ValidationError(f"Milestone {mid!r} requires unknown activity {req!r}.")
        ms_target = raw.get("target_duration")
        if ms_target is not None:
            ms_target = _number(ms_target, f"Milestone {mid!r}: target_duration", minimum=0.0)
        milestones.append(
            Milestone(id=mid, name=str(raw.get("name", mid)), requires=requires,
                      target_duration=ms_target)
        )

    start = data.get("start_date")
    start_date = _parse_date(start, "start_date") if start is not None else None

    target = data.get("target_duration")
    if target is not None:
        target = _number(target, "target_duration", minimum=0.0)
    elif data.get("target_date") is not None:
        if start_date is None:
            raise ValidationError("'target_date' requires 'start_date' to be given as well.")
        target = float((_parse_date(data["target_date"], "target_date") - start_date).days)
        if target < 0:
            raise ValidationError("'target_date' is earlier than 'start_date'.")

    status = data.get("status_day")
    if status is not None:
        status = _number(status, "status_day", minimum=0.0)
    elif data.get("status_date") is not None:
        if start_date is None:
            raise ValidationError("'status_date' requires 'start_date' to be given as well.")
        status = float((_parse_date(data["status_date"], "status_date") - start_date).days)
        if status < 0:
            raise ValidationError("'status_date' is earlier than 'start_date'.")

    project = Project(
        name=str(data.get("name", "Unnamed project")),
        activities=activities,
        milestones=milestones,
        target_duration=target,
        start_date=start_date,
        status_day=status,
        time_unit=str(data.get("time_unit", "days")),
        note=str(data.get("note", "")),
    )
    project.topological_order()  # raises CycleError on cyclic input
    return project


def load_project(path: str | Path) -> Project:
    """Read and validate a project JSON file."""
    file = Path(path)
    try:
        text = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValidationError(f"Cannot read input file {str(file)!r}: {exc.strerror}.") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"{file.name} is not valid JSON: {exc}.") from exc
    return parse_project(data)
