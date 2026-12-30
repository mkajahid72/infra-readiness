"""Monte Carlo schedule simulation with beta-PERT duration sampling."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .cpm import FLOAT_TOLERANCE, passes
from .model import Project, ValidationError


@dataclass
class SimulationResult:
    """Summary of a Monte Carlo schedule simulation."""

    iterations: int
    seed: int | None
    target: float | None
    mean: float
    std: float
    p10: float
    p50: float
    p80: float
    p90: float
    prob_meet_target: float | None
    #: Share of iterations in which each activity had zero total float.
    criticality_index: dict[str, float]
    #: Per milestone id: mean, p50, p80 and (if a target is set) probability.
    milestones: dict[str, dict[str, float | None]] = field(default_factory=dict)
    #: Simulated project durations, one per iteration.
    durations: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)


def sample_beta_pert(
    rng: np.random.Generator,
    optimistic: float,
    most_likely: float,
    pessimistic: float,
    size: int,
    lam: float = 4.0,
) -> np.ndarray:
    """Draw ``size`` durations from a beta-PERT distribution.

    With ``a``, ``m``, ``b`` the three-point estimate and shape ``lam`` (4 by
    convention)::

        alpha = 1 + lam * (m - a) / (b - a)
        beta  = 1 + lam * (b - m) / (b - a)
        X     = a + (b - a) * Beta(alpha, beta)

    whose mean is ``(a + lam * m + b) / (lam + 2)`` - the PERT expected
    duration when ``lam = 4``.
    """
    span = pessimistic - optimistic
    if span <= 0:
        return np.full(size, float(most_likely))
    alpha = 1.0 + lam * (most_likely - optimistic) / span
    beta = 1.0 + lam * (pessimistic - most_likely) / span
    return optimistic + span * rng.beta(alpha, beta, size)


def simulate(
    project: Project,
    iterations: int = 10000,
    seed: int | None = None,
    target: float | None = None,
) -> SimulationResult:
    """Simulate the schedule ``iterations`` times.

    Every iteration draws an independent beta-PERT duration for each activity,
    then runs the same forward/backward pass as :func:`infraready.cpm.passes`.

    Parameters
    ----------
    project:
        A validated project.
    iterations:
        Number of Monte Carlo iterations (>= 1).
    seed:
        Seed for ``numpy.random.default_rng``; the same seed reproduces the
        same result.
    target:
        Target project duration. Defaults to ``project.target_duration``.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValidationError(f"iterations must be a positive integer, got {iterations!r}.")
    if target is None:
        target = project.target_duration
    rng = np.random.default_rng(seed)
    order = project.topological_order()
    acts = project.activities
    # Sample in input order so results do not depend on the topological sort.
    samples = {
        a: sample_beta_pert(rng, act.optimistic, act.most_likely, act.pessimistic, iterations)
        for a, act in acts.items()
    }
    es, ef, ls, _lf, duration = passes(project, order, samples)
    duration = np.asarray(duration, dtype=float) * np.ones(iterations)

    tolerance = FLOAT_TOLERANCE * np.maximum(1.0, duration)
    criticality = {a: float(np.mean((ls[a] - es[a]) <= tolerance)) for a in acts}

    milestones: dict[str, dict[str, float | None]] = {}
    for ms in project.milestones:
        finish = np.zeros(iterations)
        for req in ms.requires:
            finish = np.maximum(finish, ef[req])
        milestones[ms.id] = {
            "mean": float(np.mean(finish)),
            "p50": float(np.percentile(finish, 50)),
            "p80": float(np.percentile(finish, 80)),
            "prob_meet_target": (
                float(np.mean(finish <= ms.target_duration))
                if ms.target_duration is not None
                else None
            ),
        }

    return SimulationResult(
        iterations=iterations,
        seed=seed,
        target=target,
        mean=float(np.mean(duration)),
        std=float(np.std(duration, ddof=1)) if iterations > 1 else 0.0,
        p10=float(np.percentile(duration, 10)),
        p50=float(np.percentile(duration, 50)),
        p80=float(np.percentile(duration, 80)),
        p90=float(np.percentile(duration, 90)),
        prob_meet_target=float(np.mean(duration <= target)) if target is not None else None,
        criticality_index=criticality,
        milestones=milestones,
        durations=duration,
    )
