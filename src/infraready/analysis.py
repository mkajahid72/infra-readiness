"""PERT probability, bottleneck aggregation, milestone readiness and the
top-level :func:`run_analysis` entry point."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from .cpm import CPMResult, compute_cpm
from .model import Project, ValidationError
from .simulate import SimulationResult, simulate


@dataclass(frozen=True)
class PertResult:
    """Analytic PERT estimate along the critical (driving) path."""

    mean: float
    variance: float
    std: float
    target: float | None
    z: float | None
    probability: float | None


@dataclass(frozen=True)
class GroupSummary:
    """Float and criticality of all activities of one agency or category."""

    key: str
    activities: int
    critical_activities: int
    expected_days: float
    min_total_float: float
    mean_total_float: float
    max_criticality: float | None
    mean_criticality: float | None
    #: Sum of ``criticality index x expected duration`` - the expected number
    #: of activity-days this group spends on the critical path.
    expected_critical_days: float | None


@dataclass(frozen=True)
class Blocker:
    """An unfinished prerequisite of a milestone."""

    id: str
    name: str
    agency: str
    percent_complete: float
    total_float: float
    status: str  # "in progress", "ready to start" or "waiting on predecessors"
    behind_plan: bool | None


@dataclass(frozen=True)
class MilestoneReadiness:
    """Readiness of one milestone at the status date."""

    id: str
    name: str
    prerequisites: int
    complete: int
    readiness: float
    planned_readiness: float | None
    early_finish: float
    blockers: list[Blocker]


@dataclass
class Analysis:
    """Everything produced by :func:`run_analysis`."""

    project: Project
    cpm: CPMResult
    pert: PertResult
    simulation: SimulationResult | None
    by_agency: list[GroupSummary]
    by_category: list[GroupSummary]
    milestones: list[MilestoneReadiness]
    status_day: float | None
    target: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation of the analysis."""
        project = self.project
        sim = self.simulation
        activities = []
        for a in self.cpm.order:
            act, s = project.activities[a], self.cpm.schedule[a]
            activities.append(
                {
                    "id": a,
                    "name": act.name,
                    "category": act.category,
                    "agency": act.agency,
                    "optimistic": act.optimistic,
                    "most_likely": act.most_likely,
                    "pessimistic": act.pessimistic,
                    "expected_duration": act.expected,
                    "variance": act.variance,
                    "percent_complete": act.percent_complete,
                    "es": s.es,
                    "ef": s.ef,
                    "ls": s.ls,
                    "lf": s.lf,
                    "total_float": s.total_float,
                    "free_float": s.free_float,
                    "critical": s.critical,
                    "criticality_index": sim.criticality_index[a] if sim else None,
                }
            )
        simulation = None
        if sim is not None:
            simulation = {
                "iterations": sim.iterations,
                "seed": sim.seed,
                "mean": sim.mean,
                "std": sim.std,
                "p10": sim.p10,
                "p50": sim.p50,
                "p80": sim.p80,
                "p90": sim.p90,
                "target": sim.target,
                "prob_meet_target": sim.prob_meet_target,
                "milestones": sim.milestones,
            }
        return {
            "project": {
                "name": project.name,
                "note": project.note,
                "time_unit": project.time_unit,
                "start_date": project.start_date.isoformat() if project.start_date else None,
                "target_duration": self.target,
                "status_day": self.status_day,
            },
            "cpm": {
                "project_duration": self.cpm.project_duration,
                "critical_path": self.cpm.critical_path,
                "critical_activities": self.cpm.critical_activities,
                "activities": activities,
            },
            "pert": self.pert.__dict__,
            "simulation": simulation,
            "bottlenecks": {
                "by_agency": [g.__dict__ for g in self.by_agency],
                "by_category": [g.__dict__ for g in self.by_category],
            },
            "milestones": [
                {**{k: v for k, v in m.__dict__.items() if k != "blockers"},
                 "blockers": [b.__dict__ for b in m.blockers]}
                for m in self.milestones
            ],
        }

    def calendar(self, day: float) -> str | None:
        """Calendar date of a project day, if a start date was given."""
        if self.project.start_date is None:
            return None
        return (self.project.start_date + timedelta(days=math.ceil(day))).isoformat()


def normal_cdf(z: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def pert_probability(project: Project, cpm: CPMResult, target: float | None) -> PertResult:
    """Analytic PERT probability of finishing within ``target``.

    The project duration is approximated by a normal distribution with mean
    equal to the CPM duration on expected activity durations and variance equal
    to the sum of the PERT variances along the critical path::

        P(T <= target) = Phi((target - mu) / sigma)

    This ignores near-critical paths and is therefore optimistic for networks
    with parallel paths; compare with the Monte Carlo result.
    """
    variance = sum(
        (coef**2) * project.activities[a].variance for a, coef in cpm.path_coefficients.items()
    )
    std = math.sqrt(variance)
    mean = cpm.project_duration
    if target is None:
        return PertResult(mean, variance, std, None, None, None)
    if std == 0.0:
        return PertResult(mean, variance, std, target, None, 1.0 if target >= mean else 0.0)
    z = (target - mean) / std
    return PertResult(mean, variance, std, target, z, normal_cdf(z))


def aggregate(
    project: Project, cpm: CPMResult, sim: SimulationResult | None, attribute: str
) -> list[GroupSummary]:
    """Aggregate float and criticality by ``attribute`` ('agency' or 'category').

    Groups are sorted with the strongest coordination bottleneck first:
    by expected critical days when a simulation is available, otherwise by
    number of critical activities and smallest float.
    """
    if attribute not in ("agency", "category"):
        raise ValidationError("attribute must be 'agency' or 'category'.")
    groups: dict[str, list[str]] = {}
    for a, act in project.activities.items():
        groups.setdefault(getattr(act, attribute), []).append(a)
    result: list[GroupSummary] = []
    for key, members in groups.items():
        floats = [cpm.schedule[a].total_float for a in members]
        crit = [sim.criticality_index[a] for a in members] if sim else None
        result.append(
            GroupSummary(
                key=key,
                activities=len(members),
                critical_activities=sum(cpm.schedule[a].critical for a in members),
                expected_days=sum(project.activities[a].expected for a in members),
                min_total_float=min(floats),
                mean_total_float=sum(floats) / len(floats),
                max_criticality=max(crit) if crit else None,
                mean_criticality=sum(crit) / len(crit) if crit else None,
                expected_critical_days=(
                    sum(c * project.activities[a].expected for a, c in zip(members, crit))
                    if crit
                    else None
                ),
            )
        )
    if sim:
        result.sort(key=lambda g: (-(g.expected_critical_days or 0.0), g.min_total_float, g.key))
    else:
        result.sort(key=lambda g: (-g.critical_activities, g.min_total_float, g.key))
    return result


def milestone_readiness(
    project: Project, cpm: CPMResult, status_day: float | None = None
) -> list[MilestoneReadiness]:
    """Readiness index of every milestone.

    For a milestone with prerequisite set *S* (its required activities and all
    their transitive predecessors)::

        readiness = sum_{i in S} w_i * p_i / sum_{i in S} w_i

    where ``p_i`` is the fraction complete and ``w_i`` the activity weight
    (its ``weight`` field if given, else its expected duration).  When a
    status day ``t`` is known, the *planned* readiness uses the early schedule,
    ``p_i = clip((t - ES_i) / d_i, 0, 1)``, so the two can be compared.
    """
    acts = project.activities
    results: list[MilestoneReadiness] = []
    for ms in project.milestones:
        prereq = project.prerequisites(ms.requires)
        weights = {
            a: acts[a].weight if acts[a].weight is not None else acts[a].expected for a in prereq
        }
        if sum(weights.values()) <= 0:
            weights = {a: 1.0 for a in prereq}
        total = sum(weights.values())
        done = {a: acts[a].percent_complete / 100.0 for a in prereq}
        readiness = sum(weights[a] * done[a] for a in prereq) / total

        planned: dict[str, float] | None = None
        planned_readiness = None
        if status_day is not None:
            planned = {a: _planned_fraction(cpm, a, status_day) for a in prereq}
            planned_readiness = sum(weights[a] * planned[a] for a in prereq) / total

        blockers: list[Blocker] = []
        for a in prereq:
            if done[a] >= 1.0:
                continue
            if done[a] > 0.0:
                status = "in progress"
            elif _can_start(project, a):
                status = "ready to start"
            else:
                status = "waiting on predecessors"
            blockers.append(
                Blocker(
                    id=a,
                    name=acts[a].name,
                    agency=acts[a].agency,
                    percent_complete=acts[a].percent_complete,
                    total_float=cpm.schedule[a].total_float,
                    status=status,
                    behind_plan=(done[a] < planned[a] - 1e-9) if planned is not None else None,
                )
            )
        blockers.sort(key=lambda b: (b.total_float, b.id))
        results.append(
            MilestoneReadiness(
                id=ms.id,
                name=ms.name,
                prerequisites=len(prereq),
                complete=sum(1 for a in prereq if done[a] >= 1.0),
                readiness=readiness,
                planned_readiness=planned_readiness,
                early_finish=max(cpm.schedule[a].ef for a in ms.requires),
                blockers=blockers,
            )
        )
    return results


def _planned_fraction(cpm: CPMResult, activity: str, status_day: float) -> float:
    s = cpm.schedule[activity]
    if s.duration <= 0:
        return 1.0 if status_day >= s.es else 0.0
    return min(1.0, max(0.0, (status_day - s.es) / s.duration))


def _can_start(project: Project, activity: str) -> bool:
    """True if the logic allows ``activity`` to start given reported progress."""
    for link in project.activities[activity].predecessors:
        pct = project.activities[link.pred].percent_complete
        if link.type == "FS" and pct < 100.0:
            return False
        if link.type == "SS" and pct <= 0.0:
            return False
    return True


def run_analysis(
    project: Project,
    target: float | None = None,
    iterations: int = 10000,
    seed: int | None = None,
    status_day: float | None = None,
) -> Analysis:
    """Run CPM, PERT, Monte Carlo, bottleneck aggregation and readiness.

    ``target`` and ``status_day`` override the values in the project file.
    Set ``iterations`` to 0 to skip the simulation.
    """
    if target is None:
        target = project.target_duration
    elif target < 0:
        raise ValidationError("target must be >= 0.")
    if status_day is None:
        status_day = project.status_day
    elif status_day < 0:
        raise ValidationError("status day must be >= 0.")
    cpm = compute_cpm(project)
    pert = pert_probability(project, cpm, target)
    sim = simulate(project, iterations, seed, target) if iterations else None
    return Analysis(
        project=project,
        cpm=cpm,
        pert=pert,
        simulation=sim,
        by_agency=aggregate(project, cpm, sim, "agency"),
        by_category=aggregate(project, cpm, sim, "category"),
        milestones=milestone_readiness(project, cpm, status_day),
        status_day=status_day,
        target=target,
    )
