"""infraready - infrastructure-readiness and approvals critical-path analysis.

Typical use::

    from infraready import load_project, run_analysis, format_report

    project = load_project("examples/industrial_site.json")
    analysis = run_analysis(project, target=540, iterations=10000, seed=1)
    print(format_report(analysis))
"""

from .analysis import (
    Analysis,
    aggregate,
    milestone_readiness,
    normal_cdf,
    pert_probability,
    run_analysis,
)
from .cpm import ActivitySchedule, CPMResult, compute_cpm
from .model import (
    Activity,
    CycleError,
    Link,
    Milestone,
    Project,
    ValidationError,
    load_project,
    parse_project,
)
from .report import format_report, gantt, write_json
from .simulate import SimulationResult, sample_beta_pert, simulate

__version__ = "0.1.0"

__all__ = [
    "Activity",
    "ActivitySchedule",
    "Analysis",
    "CPMResult",
    "CycleError",
    "Link",
    "Milestone",
    "Project",
    "SimulationResult",
    "ValidationError",
    "__version__",
    "aggregate",
    "compute_cpm",
    "format_report",
    "gantt",
    "load_project",
    "milestone_readiness",
    "normal_cdf",
    "parse_project",
    "pert_probability",
    "run_analysis",
    "sample_beta_pert",
    "simulate",
    "write_json",
]
