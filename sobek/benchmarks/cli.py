"""Single command-line interface for Sobek benchmark tooling."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sys

from sobek.benchmarks.cases import DEFAULT_PASS_TYPES, suite_names
from sobek.kernels import CodegenConfig, DEFAULT_CODEGEN_CONFIG


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    args = parser.parse_args(raw_argv)

    if args.command == "plot":
        from sobek.benchmarks.reporting.plots import run_plot

        return run_plot(args, parser)
    if args.command == "policy-census":
        from sobek.benchmarks.reporting.policy_census import (
            write_policy_census,
        )

        return write_policy_census(
            args.input, args.output, sm_count=args.sm_count
        )
    if args.command == "curves":
        from sobek.benchmarks.protocols.curves import run_curves

        if args.output is not None:
            from sobek.benchmarks.reporting.progress import (
                benchmark_output_path,
            )

            args.output = benchmark_output_path(args.output)
        return run_curves(args, _codegen_config(args))
    if args.command == "_curve-worker":
        from sobek.benchmarks.protocols.curves import run_curve_worker

        return run_curve_worker(args)

    from sobek.benchmarks.protocols import execution

    if args.command == "list":
        return execution.list_cases(args)
    codegen_config = _codegen_config(args)
    execution.configure_codegen(codegen_config)
    if args.command == "run":
        return execution.run_suite(args, raw_argv)
    if args.command == "matched":
        return execution.run_matched(args)
    if args.command == "profile":
        return execution.run_profile(args)
    if args.command == "replay":
        return execution.run_replay(args)
    if args.command in (
        "_memory-worker",
        "_cold-worker",
        "_validation-worker",
        "_capacity-worker",
    ):
        return execution.run_worker(args)
    parser.error("A command is required.")
    return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sobek TPConv benchmark framework"
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="{list,run,matched,curves,profile,plot}",
    )

    list_parser = subparsers.add_parser(
        "list", help="List cases in a benchmark suite"
    )
    list_parser.add_argument("--suite", choices=suite_names(), required=True)
    list_parser.add_argument(
        "--include-e3nn",
        action="store_true",
        help="Include e3nn timing-baseline cases.",
    )

    run_parser = subparsers.add_parser(
        "run", help="Validate and benchmark a conventional suite"
    )
    _add_suite_selection(run_parser, suite_required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--device", default="cuda")
    run_parser.add_argument(
        "--include-e3nn",
        action="store_true",
        help="Include e3nn when no explicit implementation filter is set.",
    )
    run_parser.add_argument("--memory", action="store_true")
    run_parser.add_argument("--cold", action="store_true")
    run_parser.add_argument("--no-resume", action="store_true")
    run_parser.add_argument(
        "--precompile-only",
        action="store_true",
        help="Compile and execute one synchronized call per selected case.",
    )
    run_parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Time selected cases without reference validation.",
    )
    run_parser.add_argument(
        "--allow-validation-failures",
        action="store_true",
        help="Retain timings after a failed validation gate.",
    )
    run_parser.add_argument(
        "--measure-isolated-gradients",
        action="store_true",
        help="Also time individual first-backward gradient components.",
    )
    run_parser.add_argument(
        "--validation-reference",
        choices=("peer", "torch"),
        default="peer",
    )
    _add_measurement_options(run_parser)
    _add_codegen_options(run_parser)

    matched_parser = subparsers.add_parser(
        "matched",
        help="Measure both backends at OpenEquivariance's exact capacity",
    )
    matched_parser.add_argument(
        "--suite",
        choices=("throughput", "uvu-throughput"),
        default="throughput",
    )
    matched_parser.add_argument("--output", type=Path, required=True)
    matched_parser.add_argument("--device", default="cuda")
    matched_parser.add_argument("--workloads")
    matched_parser.add_argument("--implementations", default="sobek,openeq")
    matched_parser.add_argument(
        "--modes", default=",".join(DEFAULT_PASS_TYPES)
    )
    matched_parser.add_argument("--no-resume", action="store_true")
    matched_phase = matched_parser.add_mutually_exclusive_group()
    matched_phase.add_argument("--capacity-only", action="store_true")
    matched_phase.add_argument(
        "--memory-only",
        action="store_true",
        help="Add fresh-process peak memory to an existing matched artifact.",
    )
    matched_phase.add_argument(
        "--precompile-only",
        action="store_true",
        help="Warm exact cases from an existing capacity artifact.",
    )
    matched_parser.add_argument(
        "--capacity-results", type=Path, action="append"
    )
    matched_parser.add_argument("--max-graphs", type=int, default=65_536)
    matched_parser.add_argument(
        "--capacity-probe-timeout-seconds", type=float, default=120.0
    )
    matched_parser.add_argument(
        "--capacity-probe-protocol",
        choices=("execution", "sustained-timing"),
        default="sustained-timing",
        help=(
            "Use three synchronized executions per capacity candidate, or the "
            "complete timing protocol required by the final measurement."
        ),
    )
    matched_parser.add_argument(
        "--confirmation-attempts",
        "--capacity-confirmations",
        dest="confirmation_attempts",
        type=int,
        default=2,
    )
    matched_parser.add_argument(
        "--capacity-cache",
        type=Path,
        default=Path("benchmark_results/throughput_capacity_cache.json"),
    )
    matched_parser.add_argument("--vram-budget-gb", type=float)
    matched_parser.add_argument("--refresh-capacity", action="store_true")
    _add_measurement_options(matched_parser)
    _add_codegen_options(matched_parser)

    from sobek.benchmarks.protocols.curves import (
        CURVE_SUITES,
        DEFAULT_DENSITY_DEGREES,
        DEFAULT_GRAPH_COUNTS,
    )

    curves_parser = subparsers.add_parser(
        "curves", help="Measure density, batch, or capacity-fraction curves"
    )
    curves_parser.add_argument("--output", type=Path)
    curves_parser.add_argument("--device", default="cuda")
    curves_parser.add_argument(
        "--suite", choices=CURVE_SUITES, default="scaling"
    )
    curves_parser.add_argument("--implementations", default="sobek,openeq")
    curves_parser.add_argument("--modes", default="forward,backward")
    curves_parser.add_argument(
        "--curve-kinds", choices=("density", "batch", "both"), default="both"
    )
    curves_parser.add_argument("--workloads")
    curves_parser.add_argument(
        "--graph-counts", default=",".join(map(str, DEFAULT_GRAPH_COUNTS))
    )
    curves_parser.add_argument(
        "--capacity-results",
        type=Path,
        action="append",
        help="Use successful OE capacities as curve endpoints.",
    )
    curves_parser.add_argument("--capacity-log-points", type=int)
    curves_parser.add_argument(
        "--density-degrees",
        default=",".join(map(str, DEFAULT_DENSITY_DEGREES)),
    )
    curves_parser.add_argument("--double-backward", action="store_true")
    curves_parser.add_argument("--no-resume", action="store_true")
    curves_parser.add_argument("--oom-confirmations", type=int, default=2)
    curves_parser.add_argument(
        "--worker-timeout-seconds", type=float, default=600.0
    )
    curves_parser.add_argument("--dry-run", action="store_true")
    curves_parser.add_argument("--prepare-topologies", action="store_true")
    curves_parser.add_argument(
        "--precompile-only",
        action="store_true",
        help="Compile one warm call for every selected curve point.",
    )
    _add_measurement_options(curves_parser)
    _add_codegen_options(curves_parser)

    profile_parser = subparsers.add_parser(
        "profile", help="Write a Torch, nsys, or ncu profile"
    )
    profile_parser.add_argument("--suite", choices=suite_names(), required=True)
    profile_parser.add_argument("--case", required=True)
    profile_parser.add_argument("--device", default="cuda")
    profile_parser.add_argument("--output", type=Path, required=True)
    profile_parser.add_argument(
        "--level", choices=("torch", "nsys", "ncu"), default="torch"
    )
    _add_codegen_options(profile_parser)

    plot_parser = subparsers.add_parser(
        "plot", help="Generate publication figures or LaTeX tables"
    )
    plot_parser.add_argument("input", type=Path, nargs="?")
    plot_parser.add_argument("--capacity-table", type=Path, metavar="OUTPUT")
    plot_parser.add_argument(
        "--density-summary-table", type=Path, metavar="OUTPUT"
    )
    plot_parser.add_argument("--include-double-backward", action="store_true")
    plot_parser.add_argument("--require-capacity-memory", action="store_true")
    plot_parser.add_argument(
        "--current",
        action="store_true",
        help="Regenerate figures from current_best artifacts.",
    )
    plot_parser.add_argument(
        "--paper",
        action="store_true",
        help="Generate the primary paper figures from current_best artifacts.",
    )
    plot_parser.add_argument("--formats", default="pdf,png")
    plot_parser.add_argument("--dpi", type=int, default=240)
    plot_parser.add_argument("--gpu-memory-gib", type=float)

    census_parser = subparsers.add_parser(
        "policy-census",
        help="Resolve generated-kernel routes recorded in artifacts",
    )
    census_parser.add_argument("input", type=Path, nargs="+")
    census_parser.add_argument("--output", type=Path)
    census_parser.add_argument("--sm-count", type=int)

    replay_parser = subparsers.add_parser("replay", help=argparse.SUPPRESS)
    subparsers._choices_actions.pop()
    replay_parser.add_argument("--suite", choices=suite_names(), required=True)
    replay_parser.add_argument("--case", required=True)
    replay_parser.add_argument("--device", default="cuda")
    _add_codegen_options(replay_parser)

    for worker_name in (
        "_memory-worker",
        "_cold-worker",
        "_validation-worker",
        "_capacity-worker",
    ):
        worker = subparsers.add_parser(worker_name, help=argparse.SUPPRESS)
        subparsers._choices_actions.pop()
        worker.add_argument("--case-json", required=True)
        worker.add_argument("--device", required=True)
        if worker_name == "_validation-worker":
            worker.add_argument(
                "--reference", choices=("peer", "torch"), required=True
            )
        if worker_name == "_capacity-worker":
            worker.add_argument(
                "--operation",
                choices=("probe", "timing", "memory", "compile"),
                required=True,
            )
            worker.add_argument("--vram-budget-bytes", type=int, required=True)
            worker.add_argument("--measurement-json")

    curve_worker = subparsers.add_parser(
        "_curve-worker", help=argparse.SUPPRESS
    )
    subparsers._choices_actions.pop()
    curve_worker.add_argument("--device", required=True)
    curve_worker.add_argument("--worker-case-json", required=True)
    curve_worker.add_argument("--worker-measurement-json", required=True)
    curve_worker.add_argument("--worker-precompile", action="store_true")
    return parser


def _add_suite_selection(
    parser: argparse.ArgumentParser, *, suite_required: bool
) -> None:
    parser.add_argument(
        "--suite", choices=suite_names(), required=suite_required
    )
    parser.add_argument("--implementations")
    parser.add_argument("--modes")
    parser.add_argument("--dtypes")
    parser.add_argument("--workloads")


def _add_measurement_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--warmup-iterations", type=int, default=10)
    parser.add_argument("--warmup-ms", type=float, default=100.0)
    parser.add_argument("--min-samples", type=int, default=20)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--min-sample-ms", type=float, default=1000.0)


def _add_codegen_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--codegen-option",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override a CodegenConfig field; repeat for multiple fields.",
    )


def _codegen_config(args) -> CodegenConfig:
    if not hasattr(args, "codegen_option"):
        raw = os.environ.get("SOBEK_CODEGEN_CONFIG")
        return (
            DEFAULT_CODEGEN_CONFIG
            if raw is None
            else CodegenConfig(**json.loads(raw))
        )
    values = asdict(DEFAULT_CODEGEN_CONFIG)
    overrides = {}
    for option in args.codegen_option:
        try:
            name, raw = option.split("=", 1)
            default = values[name]
        except (KeyError, ValueError) as exc:
            raise SystemExit(f"Invalid --codegen-option '{option}'.") from exc
        if isinstance(default, bool):
            if raw not in ("true", "false"):
                raise SystemExit(
                    f"Boolean CodegenConfig option '{name}' requires true or false."
                )
            value = raw == "true"
        elif isinstance(default, int):
            value = int(raw)
        elif isinstance(default, float):
            value = float(raw)
        else:
            value = raw
        overrides[name] = value
    return replace(DEFAULT_CODEGEN_CONFIG, **overrides)


if __name__ == "__main__":
    raise SystemExit(main())
