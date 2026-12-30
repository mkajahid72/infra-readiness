"""Plain-text report (with ASCII Gantt chart) and JSON export."""

from __future__ import annotations

import json
from pathlib import Path

from .analysis import Analysis, GroupSummary


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "~"


def _pct(value: float | None) -> str:
    return "   n/a" if value is None else f"{100.0 * value:5.1f}%"


def gantt(analysis: Analysis, width: int = 60) -> str:
    """Render the early schedule as an ASCII Gantt chart.

    ``#`` marks critical work, ``=`` non-critical work and ``.`` total float
    (the bar can slip that far without delaying the project).  ``T`` on the
    axis marks the target duration when it falls inside the chart.
    """
    width = max(20, int(width))
    cpm, project = analysis.cpm, analysis.project
    horizon = max(cpm.project_duration, 1e-9)
    if analysis.target is not None:
        horizon = max(horizon, analysis.target)
    scale = width / horizon

    def col(day: float) -> int:
        return min(width, max(0, int(round(day * scale))))

    lines = []
    ordered = sorted(cpm.order, key=lambda a: (cpm.schedule[a].es, cpm.schedule[a].ef, a))
    for a in ordered:
        s = cpm.schedule[a]
        start, end = col(s.es), col(s.ef)
        if end <= start:
            end = min(width, start + 1)
            start = end - 1
        row = [" "] * width
        for k in range(start, end):
            row[k] = "#" if s.critical else "="
        for k in range(end, col(s.lf)):
            row[k] = "."
        label = _clip(f"{a} {project.activities[a].name}", 30)
        lines.append(f"{label:<30} |{''.join(row)}|")

    axis = ["-"] * width
    if analysis.target is not None:
        axis[min(width - 1, col(analysis.target))] = "T"
    lines.append(f"{'':<30} +{''.join(axis)}+")
    left, right = "0", f"{horizon:.0f} {project.time_unit}"
    lines.append(f"{'':<30}  {left}{' ' * max(1, width - len(left) - len(right))}{right}")
    lines.append(f"{'':<30}  # critical   = non-critical   . float   T target")
    return "\n".join(lines)


def _group_table(title: str, groups: list[GroupSummary]) -> list[str]:
    lines = [
        title,
        f"  {'Group':<28}{'Acts':>5}{'Crit':>5}{'MinTF':>8}{'AvgTF':>8}{'MaxCI':>8}{'CritDays':>10}",
    ]
    for g in groups:
        ci = "     n/a" if g.max_criticality is None else f"{g.max_criticality:8.2f}"
        days = (
            "       n/a" if g.expected_critical_days is None else f"{g.expected_critical_days:10.1f}"
        )
        lines.append(
            f"  {_clip(g.key, 27):<28}{g.activities:>5}{g.critical_activities:>5}"
            f"{g.min_total_float:8.1f}{g.mean_total_float:8.1f}{ci}{days}"
        )
    return lines


def format_report(analysis: Analysis, width: int = 60) -> str:
    """Format the full text report."""
    project, cpm, pert, sim = analysis.project, analysis.cpm, analysis.pert, analysis.simulation
    unit = project.time_unit
    n_links = sum(len(a.predecessors) for a in project.activities.values())
    out: list[str] = []
    rule = "=" * 100
    out += [rule, "INFRASTRUCTURE READINESS AND APPROVALS CRITICAL-PATH ANALYSIS", rule]
    out.append(f"Project : {project.name}")
    if project.note:
        out.append(f"Note    : {project.note}")
    out.append(
        f"Network : {len(project.activities)} activities, {n_links} relationships, "
        f"{len(project.milestones)} milestones (time unit: {unit})"
    )
    if project.start_date:
        out.append(f"Start   : {project.start_date.isoformat()}")
    if analysis.target is not None:
        cal = analysis.calendar(analysis.target)
        out.append(f"Target  : {analysis.target:.0f} {unit}" + (f" ({cal})" if cal else ""))

    out += ["", "1. SCHEDULE - CPM on PERT expected durations", "-" * 100]
    out.append(
        f"{'ID':<5}{'Activity':<36}{'Agency':<22}{'Dur':>6}{'ES':>7}{'EF':>7}{'LS':>7}{'LF':>7}"
        f"{'TF':>7}{'FF':>7} Crit"
    )
    for a in cpm.order:
        act, s = project.activities[a], cpm.schedule[a]
        out.append(
            f"{_clip(a, 4):<5}{_clip(act.name, 35):<36}{_clip(act.agency, 21):<22}"
            f"{s.duration:6.1f}{s.es:7.1f}{s.ef:7.1f}{s.ls:7.1f}{s.lf:7.1f}"
            f"{s.total_float:7.1f}{s.free_float:7.1f} {'*' if s.critical else ''}"
        )
    cal = analysis.calendar(cpm.project_duration)
    out.append("")
    out.append(
        f"Expected project duration: {cpm.project_duration:.1f} {unit}" + (f" ({cal})" if cal else "")
    )
    out.append("Critical path: " + " -> ".join(cpm.critical_path))

    out += ["", "2. PERT - analytic, normal approximation along the critical path", "-" * 100]
    out.append(f"Mean {pert.mean:.1f}   variance {pert.variance:.1f}   std dev {pert.std:.1f} {unit}")
    if pert.target is not None:
        z = "n/a" if pert.z is None else f"{pert.z:.2f}"
        out.append(
            f"P(finish <= {pert.target:.0f}) = {100.0 * (pert.probability or 0.0):.1f}%   (z = {z})"
        )
    else:
        out.append("No target duration given - probability not computed.")

    if sim is not None:
        seed = "none" if sim.seed is None else str(sim.seed)
        out += ["", f"3. MONTE CARLO - {sim.iterations} iterations, beta-PERT sampling, seed {seed}",
                "-" * 100]
        out.append(
            f"Mean {sim.mean:.1f}   std dev {sim.std:.1f}   P10 {sim.p10:.1f}   P50 {sim.p50:.1f}   "
            f"P80 {sim.p80:.1f}   P90 {sim.p90:.1f} {unit}"
        )
        if sim.prob_meet_target is not None:
            out.append(f"P(finish <= {sim.target:.0f}) = {100.0 * sim.prob_meet_target:.1f}%")
        out.append("")
        out.append("Criticality index (share of iterations on the critical path), top 10:")
        ranked = sorted(sim.criticality_index.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        for a, ci in ranked:
            act = project.activities[a]
            out.append(f"  {_clip(a, 4):<5}{_clip(act.name, 35):<36}{_clip(act.agency, 21):<22}{_pct(ci)}")

    out += ["", "4. COORDINATION BOTTLENECKS", "-" * 100]
    out += _group_table("By responsible agency / party:", analysis.by_agency)
    out.append("")
    out += _group_table("By category:", analysis.by_category)
    out.append("")
    out.append(
        "  MinTF/AvgTF = minimum/mean total float; MaxCI = highest criticality index;"
    )
    out.append(
        "  CritDays = sum of (criticality index x expected duration), i.e. expected critical activity-days."
    )

    out += ["", "5. MILESTONE READINESS"
            + (f" at status day {analysis.status_day:.0f}" if analysis.status_day is not None else ""),
            "-" * 100]
    if not analysis.milestones:
        out.append("No milestones defined.")
    for m in analysis.milestones:
        out.append(f"{m.id}  {m.name}")
        line = (
            f"    readiness {100.0 * m.readiness:.1f}%  "
            f"({m.complete}/{m.prerequisites} prerequisite activities complete)"
        )
        if m.planned_readiness is not None:
            line += f"; planned at status day {100.0 * m.planned_readiness:.1f}%"
        out.append(line)
        cal = analysis.calendar(m.early_finish)
        line = f"    expected finish day {m.early_finish:.1f}" + (f" ({cal})" if cal else "")
        if sim is not None:
            stats = sim.milestones[m.id]
            line += f"; simulated P50 {stats['p50']:.1f}, P80 {stats['p80']:.1f}"
            if stats["prob_meet_target"] is not None:
                line += f"; P(on target) {100.0 * stats['prob_meet_target']:.1f}%"
        out.append(line)
        if not m.blockers:
            out.append("    no blocking activities - milestone achieved")
            continue
        out.append(f"    blocking activities ({len(m.blockers)}), least float first:")
        for b in m.blockers[:5]:
            flag = "  BEHIND PLAN" if b.behind_plan else ""
            out.append(
                f"      {_clip(b.id, 4):<5}{_clip(b.name, 35):<36}{_clip(b.agency, 21):<22}"
                f"{b.percent_complete:4.0f}%  TF {b.total_float:6.1f}  {b.status}{flag}"
            )
        if len(m.blockers) > 5:
            out.append(f"      ... and {len(m.blockers) - 5} more")

    out += ["", "6. GANTT CHART - early schedule", "-" * 100, gantt(analysis, width), ""]
    return "\n".join(out)


def write_json(analysis: Analysis, path: str | Path) -> None:
    """Write the analysis to ``path`` as indented JSON."""
    Path(path).write_text(json.dumps(analysis.to_dict(), indent=2) + "\n", encoding="utf-8")
