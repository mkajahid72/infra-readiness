"""Command-line interface: ``infraready analyze <project.json>``."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from . import __version__
from .analysis import run_analysis
from .model import ValidationError, load_project
from .report import format_report, write_json


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="infraready",
        description="Infrastructure-readiness and approvals critical-path analyzer.",
    )
    parser.add_argument("--version", action="version", version=f"infraready {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="analyse a project JSON file")
    analyze.add_argument("project", help="path to the project JSON file")
    analyze.add_argument("--target", type=float, default=None,
                         help="target project duration (overrides the file)")
    analyze.add_argument("--iterations", type=int, default=10000,
                         help="Monte Carlo iterations; 0 skips the simulation (default 10000)")
    analyze.add_argument("--seed", type=int, default=None, help="random seed for the simulation")
    analyze.add_argument("--status-day", type=float, default=None,
                         help="status day for milestone readiness (overrides the file)")
    analyze.add_argument("--width", type=int, default=60, help="Gantt chart width in characters")
    analyze.add_argument("--json", metavar="FILE", default=None,
                         help="also write the full results to FILE as JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; returns the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        if args.iterations < 0:
            raise ValidationError("--iterations must be >= 0.")
        project = load_project(args.project)
        analysis = run_analysis(
            project,
            target=args.target,
            iterations=args.iterations,
            seed=args.seed,
            status_day=args.status_day,
        )
        print(format_report(analysis, width=args.width))
        if args.json:
            write_json(analysis, args.json)
            print(f"JSON results written to {args.json}")
    except ValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
