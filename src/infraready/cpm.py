"""Critical Path Method with FS / SS / FF relationships and lags."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .model import Link, Project

#: Floats smaller than this are treated as zero when flagging critical work.
FLOAT_TOLERANCE = 1e-6


@dataclass(frozen=True)
class ActivitySchedule:
    """Early/late dates and floats of one activity."""

    id: str
    duration: float
    es: float
    ef: float
    ls: float
    lf: float
    total_float: float
    free_float: float
    critical: bool


@dataclass
class CPMResult:
    """Result of a forward and backward pass."""

    order: list[str]
    schedule: dict[str, ActivitySchedule]
    project_duration: float
    critical_activities: list[str]
    critical_path: list[str]
    #: Coefficient of each activity's duration in the length of the driving
    #: path (1 for ordinary membership; 0 or -1 can arise with SS / FF links).
    path_coefficients: dict[str, float]


def passes(
    project: Project, order: list[str], durations: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], Any]:
    """Forward and backward pass.

    ``durations`` may hold floats (one schedule) or equal-length numpy arrays
    (one schedule per Monte Carlo iteration); all arithmetic is element-wise.

    Forward pass, for activity *j* with duration ``d_j``::

        ES_j = max(0, EF_i + lag  [FS],  ES_i + lag  [SS],  EF_i + lag - d_j  [FF])
        EF_j = ES_j + d_j

    Backward pass, for activity *i* and project duration ``T = max EF``::

        LF_i = min(T, LS_j - lag  [FS],  LS_j - lag + d_i  [SS],  LF_j - lag  [FF])
        LS_i = LF_i - d_i

    Returns ``(es, ef, ls, lf, project_duration)``.
    """
    acts = project.activities
    es: dict[str, Any] = {}
    ef: dict[str, Any] = {}
    for j in order:
        start: Any = 0.0
        for link in acts[j].predecessors:
            start = np.maximum(start, _start_constraint(link, es, ef, durations[j]))
        es[j] = start
        ef[j] = start + durations[j]

    duration: Any = 0.0
    for j in order:
        duration = np.maximum(duration, ef[j])

    succ = project.successors()
    ls: dict[str, Any] = {}
    lf: dict[str, Any] = {}
    for i in reversed(order):
        finish: Any = duration
        for j, link in succ[i]:
            if link.type == "FS":
                bound = ls[j] - link.lag
            elif link.type == "SS":
                bound = ls[j] - link.lag + durations[i]
            else:  # FF
                bound = lf[j] - link.lag
            finish = np.minimum(finish, bound)
        lf[i] = finish
        ls[i] = finish - durations[i]
    return es, ef, ls, lf, duration


def _start_constraint(link: Link, es: Mapping[str, Any], ef: Mapping[str, Any], d_j: Any) -> Any:
    """Earliest start of the successor implied by one relationship."""
    if link.type == "FS":
        return ef[link.pred] + link.lag
    if link.type == "SS":
        return es[link.pred] + link.lag
    return ef[link.pred] + link.lag - d_j  # FF


def _clean(value: Any) -> float:
    """Convert to float, snapping rounding noise around zero to exactly 0.0."""
    number = float(value)
    return 0.0 if abs(number) < FLOAT_TOLERANCE else number


def compute_cpm(project: Project, durations: Mapping[str, float] | None = None) -> CPMResult:
    """Run CPM on ``project``.

    Parameters
    ----------
    project:
        A validated project.
    durations:
        Optional duration per activity id. Defaults to the PERT expected
        duration ``(a + 4m + b) / 6`` of every activity.
    """
    order = project.topological_order()
    acts = project.activities
    d = {a: float(durations[a]) if durations is not None else acts[a].expected for a in order}
    es, ef, ls, lf, duration = passes(project, order, d)
    duration = float(duration)
    succ = project.successors()

    schedule: dict[str, ActivitySchedule] = {}
    for a in order:
        slacks = []
        for j, link in succ[a]:
            if link.type == "FS":
                slacks.append(es[j] - link.lag - ef[a])
            elif link.type == "SS":
                slacks.append(es[j] - link.lag - es[a])
            else:  # FF
                slacks.append(ef[j] - link.lag - ef[a])
        free = min(slacks) if slacks else duration - ef[a]
        total = float(ls[a] - es[a])
        total = 0.0 if abs(total) < FLOAT_TOLERANCE else total
        free = float(free)
        free = 0.0 if abs(free) < FLOAT_TOLERANCE else free
        schedule[a] = ActivitySchedule(
            id=a,
            duration=d[a],
            es=_clean(es[a]),
            ef=_clean(ef[a]),
            ls=_clean(ls[a]),
            lf=_clean(lf[a]),
            total_float=total,
            free_float=free,
            critical=total <= FLOAT_TOLERANCE,
        )

    critical = [a for a in order if schedule[a].critical]
    path, coefficients = _driving_path(project, order, schedule, d)
    return CPMResult(
        order=order,
        schedule=schedule,
        project_duration=duration,
        critical_activities=critical,
        critical_path=path,
        path_coefficients=coefficients,
    )


def _driving_path(
    project: Project,
    order: list[str],
    schedule: Mapping[str, ActivitySchedule],
    d: Mapping[str, float],
) -> tuple[list[str], dict[str, float]]:
    """Trace one longest (driving) path back from the last-finishing activity.

    Also returns the coefficient with which each activity's duration enters
    the path length.  With FS links every activity on the path has coefficient
    1.  An SS link uses only the predecessor's *start*, so the predecessor's
    duration does not contribute; an FF link fixes the successor's *finish*,
    so the successor's own duration cancels out.
    """
    acts = project.activities
    end = max(order, key=lambda a: schedule[a].ef)
    coefficients: dict[str, float] = defaultdict(float)
    chain: list[str] = []
    current, point = end, "finish"
    while True:
        if point == "finish":
            coefficients[current] += 1.0
        if current not in chain:
            chain.append(current)
        driver: Link | None = None
        best = -np.inf
        es_map = {a: schedule[a].es for a in schedule}
        ef_map = {a: schedule[a].ef for a in schedule}
        for link in acts[current].predecessors:
            value = _start_constraint(link, es_map, ef_map, d[current])
            if value > best:
                best, driver = value, link
        if driver is None or best < schedule[current].es - FLOAT_TOLERANCE:
            break  # starts at time zero, not driven by a predecessor
        if driver.type == "FS":
            current, point = driver.pred, "finish"
        elif driver.type == "SS":
            current, point = driver.pred, "start"
        else:  # FF
            coefficients[current] -= 1.0
            current, point = driver.pred, "finish"
    chain.reverse()
    return chain, {a: coefficients[a] for a in chain}
