"""Tests for infraready, including hand-computed CPM/PERT reference cases."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from infraready import (
    CycleError,
    ValidationError,
    aggregate,
    compute_cpm,
    load_project,
    milestone_readiness,
    parse_project,
    pert_probability,
    run_analysis,
    sample_beta_pert,
    simulate,
)
from infraready.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "industrial_site.json"


def act(aid, duration=None, preds=(), **extra):
    data = {"id": aid, "predecessors": list(preds), **extra}
    if duration is not None:
        data["duration"] = duration
    return data


def hand_network():
    """Six activities solved by hand.

    A(3) -> B(4) -> D(5) -> F(1)   and   A -> C(2) -> E(3) -> F
    Critical path A-B-D-F = 13.  C and E share 4 days of total float;
    only E (the last one on the branch) owns it as free float.
    """
    return parse_project(
        {
            "activities": [
                act("A", 3),
                act("B", 4, ["A"]),
                act("C", 2, ["A"]),
                act("D", 5, ["B"]),
                act("E", 3, ["C"]),
                act("F", 1, ["D", "E"]),
            ]
        }
    )


def test_cpm_hand_computed_network():
    cpm = compute_cpm(hand_network())
    assert cpm.project_duration == pytest.approx(13)
    expected = {  # id: (ES, EF, LS, LF, total float, free float)
        "A": (0, 3, 0, 3, 0, 0),
        "B": (3, 7, 3, 7, 0, 0),
        "C": (3, 5, 7, 9, 4, 0),
        "D": (7, 12, 7, 12, 0, 0),
        "E": (5, 8, 9, 12, 4, 4),
        "F": (12, 13, 12, 13, 0, 0),
    }
    for aid, (es, ef, ls, lf, tf, ff) in expected.items():
        s = cpm.schedule[aid]
        assert (s.es, s.ef, s.ls, s.lf) == pytest.approx((es, ef, ls, lf)), aid
        assert s.total_float == pytest.approx(tf), aid
        assert s.free_float == pytest.approx(ff), aid
    assert cpm.critical_path == ["A", "B", "D", "F"]
    assert cpm.critical_activities == ["A", "B", "D", "F"]


def test_pert_mean_and_variance():
    project = parse_project(
        {"activities": [{"id": "X", "optimistic": 2, "most_likely": 5, "pessimistic": 14}]}
    )
    x = project.activities["X"]
    assert x.expected == pytest.approx((2 + 4 * 5 + 14) / 6)  # 6.0
    assert x.variance == pytest.approx(((14 - 2) / 6) ** 2)  # 4.0
    assert compute_cpm(project).project_duration == pytest.approx(6.0)


def test_cycle_detection_names_the_cycle():
    data = {
        "activities": [
            act("A", 1, ["C"]),
            act("B", 1, ["A"]),
            act("C", 1, ["B"]),
            act("D", 1),
        ]
    }
    with pytest.raises(CycleError) as info:
        parse_project(data)
    message = str(info.value)
    assert "cycle" in message
    for aid in "ABC":
        assert aid in message
    assert "D" not in message.split(":")[1].split(".")[0]
    with pytest.raises(CycleError):
        parse_project({"activities": [act("A", 1, ["A"])]})


def test_lags_and_relationship_types():
    project = parse_project(
        {
            "activities": [
                act("A", 10),
                act("B", 4, [{"id": "A", "type": "SS", "lag": 3}]),
                act("C", 5, [{"id": "A", "type": "FF", "lag": 2}]),
                act("D", 2, [{"id": "A", "type": "FS", "lag": 5}]),
            ]
        }
    )
    cpm = compute_cpm(project)
    s = cpm.schedule
    assert (s["B"].es, s["B"].ef) == pytest.approx((3, 7))  # starts 3 after A starts
    assert (s["C"].es, s["C"].ef) == pytest.approx((7, 12))  # finishes 2 after A finishes
    assert (s["D"].es, s["D"].ef) == pytest.approx((15, 17))  # starts 5 after A finishes
    assert cpm.project_duration == pytest.approx(17)
    assert s["A"].total_float == pytest.approx(0)
    assert s["B"].total_float == pytest.approx(10)
    assert s["C"].total_float == pytest.approx(5)
    assert cpm.critical_path == ["A", "D"]


def test_ff_link_cancels_successor_duration_in_path_variance():
    # B must finish 0 days after A finishes and B is short, so B's finish
    # equals A's finish: only A's uncertainty drives the project duration.
    project = parse_project(
        {
            "target_duration": 20,
            "activities": [
                {"id": "A", "optimistic": 10, "most_likely": 20, "pessimistic": 30},
                {"id": "B", "optimistic": 1, "most_likely": 2, "pessimistic": 9,
                 "predecessors": [{"id": "A", "type": "FF", "lag": 0}]},
            ],
        }
    )
    cpm = compute_cpm(project)
    pert = pert_probability(project, cpm, 20)
    assert cpm.project_duration == pytest.approx(20)
    assert pert.variance == pytest.approx(((30 - 10) / 6) ** 2)
    assert pert.probability == pytest.approx(0.5)


def serial_chain():
    return parse_project(
        {
            "activities": [
                {"id": f"S{i}", "optimistic": 8, "most_likely": 10, "pessimistic": 18,
                 "predecessors": [f"S{i - 1}"] if i else []}
                for i in range(12)
            ]
        }
    )


def test_analytic_pert_probability():
    project = serial_chain()
    cpm = compute_cpm(project)
    mean = 12 * (8 + 40 + 18) / 6
    std = math.sqrt(12 * ((18 - 8) / 6) ** 2)
    at_mean = pert_probability(project, cpm, mean)
    assert at_mean.mean == pytest.approx(mean)
    assert at_mean.std == pytest.approx(std)
    assert at_mean.probability == pytest.approx(0.5)
    plus_one_sigma = pert_probability(project, cpm, mean + std)
    assert plus_one_sigma.z == pytest.approx(1.0)
    assert plus_one_sigma.probability == pytest.approx(0.841345, abs=1e-5)


def test_monte_carlo_agrees_with_analytic_on_serial_chain():
    project = serial_chain()
    cpm = compute_cpm(project)
    target = cpm.project_duration + 5
    sim = simulate(project, iterations=20000, seed=7, target=target)
    analytic = pert_probability(project, cpm, target)
    assert sim.mean == pytest.approx(cpm.project_duration, rel=0.005)
    assert sim.prob_meet_target == pytest.approx(analytic.probability, abs=0.03)
    assert sim.p50 <= sim.p80 <= sim.p90
    assert all(ci == pytest.approx(1.0) for ci in sim.criticality_index.values())


def test_monte_carlo_is_seeded_and_deterministic_network_is_exact():
    project = load_project(EXAMPLE)
    first = simulate(project, iterations=500, seed=3)
    second = simulate(project, iterations=500, seed=3)
    other = simulate(project, iterations=500, seed=4)
    assert np.array_equal(first.durations, second.durations)
    assert not np.array_equal(first.durations, other.durations)
    assert 0.0 <= first.prob_meet_target <= 1.0

    fixed = simulate(hand_network(), iterations=50, seed=0, target=13)
    assert np.allclose(fixed.durations, 13.0)
    assert fixed.prob_meet_target == 1.0
    assert fixed.criticality_index == {"A": 1.0, "B": 1.0, "C": 0.0, "D": 1.0, "E": 0.0, "F": 1.0}


def test_beta_pert_sampling_bounds_and_mean():
    rng = np.random.default_rng(11)
    draws = sample_beta_pert(rng, 10, 20, 60, 200000)
    assert draws.min() >= 10 and draws.max() <= 60
    assert draws.mean() == pytest.approx((10 + 4 * 20 + 60) / 6, rel=0.005)
    assert np.all(sample_beta_pert(rng, 5, 5, 5, 10) == 5)


def test_milestone_readiness_index_and_blockers():
    project = parse_project(
        {
            "status_day": 6,
            "activities": [
                act("P", 4, percent_complete=100),
                act("Q", 6, ["P"], percent_complete=50),
                act("R", 10, ["Q"]),
                act("Z", 99, percent_complete=0),  # not a prerequisite
            ],
            "milestones": [{"id": "M", "name": "Ready", "requires": ["R"]}],
        }
    )
    cpm = compute_cpm(project)
    (m,) = milestone_readiness(project, cpm, project.status_day)
    # duration-weighted: (4*1 + 6*0.5 + 10*0) / 20
    assert m.readiness == pytest.approx(0.35)
    # planned at day 6: P done, Q planned 2/6 complete, R not started
    assert m.planned_readiness == pytest.approx((4 + 6 * (2 / 6)) / 20)
    assert m.prerequisites == 3 and m.complete == 1
    assert m.early_finish == pytest.approx(20)
    statuses = {b.id: b.status for b in m.blockers}
    assert statuses == {"Q": "in progress", "R": "waiting on predecessors"}
    assert {b.id: b.behind_plan for b in m.blockers} == {"Q": False, "R": False}


def test_aggregation_by_agency():
    project = parse_project(
        {
            "activities": [
                act("A", 3, agency="Authority X", category="permit"),
                act("B", 4, ["A"], agency="Contractor Y", category="road"),
                act("C", 2, ["A"], agency="Authority X", category="permit"),
                act("D", 6, ["B", "C"], agency="Contractor Y", category="road"),
            ]
        }
    )
    cpm = compute_cpm(project)
    sim = simulate(project, iterations=10, seed=0)
    groups = {g.key: g for g in aggregate(project, cpm, sim, "agency")}
    x, y = groups["Authority X"], groups["Contractor Y"]
    assert (x.activities, x.critical_activities) == (2, 1)
    assert x.min_total_float == pytest.approx(0) and x.mean_total_float == pytest.approx(1.0)
    assert x.expected_critical_days == pytest.approx(3.0)  # only A is critical
    assert (y.activities, y.critical_activities) == (2, 2)
    assert y.expected_critical_days == pytest.approx(10.0)
    assert aggregate(project, cpm, sim, "agency")[0].key == "Contractor Y"


@pytest.mark.parametrize(
    "data, fragment",
    [
        ({"activities": []}, "non-empty"),
        ({"activities": [act("A", 1), act("A", 2)]}, "Duplicate"),
        ({"activities": [act("A", 1, ["NOPE"])]}, "unknown predecessor"),
        ({"activities": [{"id": "A", "optimistic": 5, "most_likely": 3, "pessimistic": 9}]},
         "optimistic <= most_likely"),
        ({"activities": [act("A", -1)]}, ">= 0"),
        ({"activities": [act("A", 1, [{"id": "A2", "type": "SF"}]), act("A2", 1)]}, "not supported"),
        ({"activities": [act("A", 1, percent_complete=120)]}, "0-100"),
        ({"activities": [act("A", 1)], "milestones": [{"id": "M", "requires": ["B"]}]},
         "unknown activity"),
        ({"activities": [act("A", 1)], "target_date": "2027-01-01"}, "start_date"),
    ],
)
def test_validation_errors_are_helpful(data, fragment):
    with pytest.raises(ValidationError) as info:
        parse_project(data)
    assert fragment in str(info.value)


def test_example_analysis_is_consistent():
    analysis = run_analysis(load_project(EXAMPLE), target=540, iterations=2000, seed=1)
    cpm = analysis.cpm
    for s in cpm.schedule.values():
        assert s.total_float >= -1e-9
        assert -1e-9 <= s.free_float <= s.total_float + 1e-9
        assert s.ef <= cpm.project_duration + 1e-9
    # the driving path is made of critical activities and spans the project
    assert all(cpm.schedule[a].critical for a in cpm.critical_path)
    assert cpm.schedule[cpm.critical_path[-1]].ef == pytest.approx(cpm.project_duration)
    # Monte Carlo mean cannot be below the single-path PERT mean by much (merge bias is >= 0)
    assert analysis.simulation.mean > cpm.project_duration - 3.0
    assert all(0.0 <= m.readiness <= 1.0 for m in analysis.milestones)


def test_cli_text_and_json_output(tmp_path, capsys):
    out_file = tmp_path / "out.json"
    code = main(["analyze", str(EXAMPLE), "--target", "540", "--iterations", "300",
                 "--seed", "1", "--json", str(out_file)])
    assert code == 0
    text = capsys.readouterr().out
    assert "Critical path:" in text and "GANTT CHART" in text and "MONTE CARLO" in text
    exported = json.loads(out_file.read_text(encoding="utf-8"))
    assert exported["project"]["target_duration"] == 540
    assert len(exported["cpm"]["activities"]) == 24
    assert exported["simulation"]["iterations"] == 300
    assert {m["id"] for m in exported["milestones"]} == {"M1", "M2", "M3", "M4"}


def test_cli_reports_errors_without_traceback(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"activities": [act("A", 1, ["B"]), act("B", 1, ["A"])]}))
    assert main(["analyze", str(bad)]) == 2
    assert "cycle" in capsys.readouterr().err
    assert main(["analyze", str(tmp_path / "missing.json")]) == 2
