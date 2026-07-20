from __future__ import annotations

import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from sobek.benchmarks.cases import MODE_ORDER, BenchmarkCase, suite_names

BENCHMARK_RESULTS_DIR = Path(__file__).resolve().parents[3] / "benchmark_results"
CSV_MODE_ORDER = (
    "forward",
    "backward",
    "backward_no_sh",
)
MODE_LABELS = {
    "forward": "fw",
    "backward_no_sh": "no_sh",
    "backward": "bw",
}
CSV_MODE_LABELS = {
    "forward": "fw",
    "backward_no_sh": "bw_no_sh",
    "backward": "bw",
}


def benchmark_output_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    if path.parts[:1] == (BENCHMARK_RESULTS_DIR.name,):
        return BENCHMARK_RESULTS_DIR.parent / path
    return BENCHMARK_RESULTS_DIR / path


def status_csv_path(output: Path) -> Path:
    return output.with_suffix(".csv")


def write_status_csv(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    rows, fieldnames = _status_csv_rows(value)
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def case_summary(case: BenchmarkCase) -> dict:
    workload = case.workload
    return {
        "case_id": case.case_id,
        "workload": workload.name,
        "implementation": case.implementation,
        "mode": case.mode,
        "dtype": case.dtype,
        "node_irreps": workload.node_irreps,
        "sh_irreps": workload.sh_irreps,
        "graph_count": workload.graph_count,
        "nodes_per_graph": workload.nodes_per_graph,
        "node_count": workload.node_count,
        "edge_count": workload.edge_count,
        "average_degree": workload.edge_count / workload.node_count,
        "phi_dim": workload.phi_dim,
        "graph_mode": workload.graph_mode,
    }


def render_status(value: dict) -> str:
    completed = value.get("completed", 0)
    total = value.get("total", 0)
    fraction = completed / total if total else 0.0
    width = 36
    filled = min(width, round(width * fraction))
    bar = "#" * filled + "-" * (width - filled)
    elapsed = value.get("elapsed_seconds", 0.0)
    if not value.get("finished") and value.get("started_epoch") is not None:
        elapsed = time.time() - value["started_epoch"]
    rate = completed / elapsed if completed and elapsed else 0.0
    remaining = total - completed
    eta = remaining / rate if rate else None
    current = value.get("current") or {}
    comparisons = value.get("comparisons") or []
    counts = value.get("status_counts") or {}
    lines = [
        f"[{bar}] {completed}/{total} ({fraction:.1%})",
        f"stage={value.get('stage', 'waiting')} elapsed={_duration(elapsed)} "
        f"eta={_duration(eta)} rate={rate:.3f} cases/s",
        "status " + " ".join(f"{key}={count}" for key, count in sorted(counts.items())),
    ]
    lines.append("")
    lines.append("CURRENT")
    lines.append("-" * 78)
    if current:
        lines.extend(_parameter_lines(current))
    else:
        lines.append("No active case")
    lines.append("")
    lines.append("RECENT CONFIGURATION COMPARISONS")
    lines.append("-" * 78)
    comparison_lines = _comparison_table_lines(value, comparisons)
    if comparison_lines:
        lines.extend(comparison_lines)
    else:
        lines.append("No completed configurations")
    return "\n".join(lines) + "\n"


def render_progressbar(value: dict, *, width: int = 30) -> str:
    completed = value.get("completed", 0)
    total = value.get("total", 0)
    fraction = completed / total if total else 0.0
    filled = min(width, round(width * fraction))
    bar = "#" * filled + "-" * (width - filled)
    elapsed = value.get("elapsed_seconds", 0.0)
    if not value.get("finished") and value.get("started_epoch") is not None:
        elapsed = time.time() - value["started_epoch"]
    rate = completed / elapsed if completed and elapsed else 0.0
    current = value.get("current") or {}
    config = "idle"
    if current:
        config = (
            f"{_configuration_name(current['workload'])} "
            f"{current['implementation']} {current['mode']}"
        )
    return (
        f"\r[{bar}] {completed}/{total} {fraction:.1%} "
        f"stage={value.get('stage', 'waiting')} rate={rate:.3f}/s {config}"
    )


def _parameter_lines(value: dict) -> list[str]:
    return [
        f"{value['implementation']} | {value['mode']} | {value['dtype']} | {value['workload']}",
        f"irreps: {value['node_irreps']} | sh: {value['sh_irreps']}",
        f"graph: {value['graph_mode']} graphs={value['graph_count']} nodes/graph={value['nodes_per_graph']} "
        f"nodes={value['node_count']} edges={value['edge_count']} "
        f"degree={value['average_degree']:.3g} K={value['phi_dim']}",
    ]


def _comparison_table_lines(value: dict, comparisons: list[dict]) -> list[str]:
    include_e3nn = _comparison_includes_e3nn(value, comparisons)
    required = ("sobek", "openeq") + (("e3nn",) if include_e3nn else ())
    modes = _comparison_modes(value)
    rows = [
        _comparison_row(comparison, required, modes, include_e3nn)
        for comparison in comparisons[:64]
    ]
    rows = [row for row in rows if row is not None]
    if not rows:
        return []
    fields = [f"{'configuration':<52}", f"{'status':<6}"]
    for mode in modes:
        label = _mode_label(mode)
        fields.extend((f"{'sobek ' + label:>11}", f"{'oe ' + label:>11}"))
        if include_e3nn:
            fields.append(f"{'e3nn ' + label:>11}")
    for mode in modes:
        fields.append(f"{_mode_label(mode) + ' ratio':>10}")
    header = " | ".join(fields)
    return [header, "-" * len(header), *rows]


def _comparison_includes_e3nn(value: dict, comparisons: list[dict]) -> bool:
    implementations = value.get("comparison_implementations")
    if implementations is not None:
        return "e3nn" in implementations
    return any("e3nn" in comparison.get("results", {}) for comparison in comparisons)


def _comparison_modes(value: dict) -> tuple[str, ...]:
    modes = value.get("comparison_modes")
    if modes is None:
        modes = ("forward", "backward")
    return tuple(
        mode for mode in MODE_ORDER if mode in modes
    )


def _comparison_row(
    comparison: dict,
    required: tuple[str, ...],
    modes: tuple[str, ...],
    include_e3nn: bool,
) -> str | None:
    results = comparison.get("results", {})
    selected = {}
    for implementation in required:
        implementation_results = results.get(implementation, {})
        mode_results = {}
        for mode in modes:
            result = implementation_results.get(mode)
            if result is None:
                return None
            mode_results[mode] = result
        selected[implementation] = mode_results
    fields = [
        f"{_configuration_name(comparison['workload']):<52}",
        f"{_comparison_status(selected):<6}",
    ]
    for mode in modes:
        fields.extend(
            (
                f"{_timing(selected['sobek'][mode], 'median_ms'):>11}",
                f"{_timing(selected['openeq'][mode], 'median_ms'):>11}",
            )
        )
        if include_e3nn:
            fields.append(f"{_timing(selected['e3nn'][mode], 'median_ms'):>11}")
    for mode in modes:
        fields.append(
            f"{_ratio(selected['sobek'][mode], selected['openeq'][mode]):>10}"
        )
    return " | ".join(fields)


def _comparison_status(selected: dict[str, dict[str, dict]]) -> str:
    statuses = [
        result["status"]
        for mode_results in selected.values()
        for result in mode_results.values()
    ]
    if any(status == "oom" for status in statuses):
        return "OOM"
    return "ok" if all(status == "ok" for status in statuses) else "fail"


def _configuration_name(workload: str) -> str:
    for suite_name in suite_names():
        prefix = f"{suite_name}_"
        if workload.startswith(prefix):
            return workload[len(prefix) :]
    return workload


def _timing(result: dict | None, field: str) -> str:
    value = _timing_value(result, field)
    return "--" if value is None else f"{value:.4f}"


def _mode_label(mode: str) -> str:
    return MODE_LABELS[mode]


def _ratio(numerator: dict | None, denominator: dict | None) -> str:
    return _format_ratio(
        _timing_value(numerator, "median_ms"),
        _timing_value(denominator, "median_ms"),
        missing="--",
        precision=".4f",
    )


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "--"
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _status_csv_rows(value: dict) -> tuple[list[dict], list[str]]:
    implementations = tuple(value.get("comparison_implementations") or ("sobek", "openeq"))
    configured_modes = _comparison_modes(value)
    modes = tuple(
        mode for mode in CSV_MODE_ORDER if mode in configured_modes
    )
    fieldnames = ["workload_key", "status", "updated_utc"]
    for implementation in implementations:
        for mode in modes:
            fieldnames.append(f"{implementation}_{_csv_mode_label(mode)}")
    ratio_backends = tuple(
        implementation
        for implementation in implementations
        if implementation != "sobek"
    )
    for implementation in ratio_backends:
        for mode in modes:
            fieldnames.append(f"sobek_over_{implementation}_{_csv_mode_label(mode)}")

    rows = []
    updated_utc = datetime.now(timezone.utc).isoformat()
    for comparison in value.get("comparisons") or []:
        results = comparison.get("results", {})
        row = {
            "workload_key": _configuration_name(comparison["workload"]),
            "status": _csv_status(results, implementations, modes),
            "updated_utc": updated_utc,
        }
        for implementation in implementations:
            implementation_results = results.get(implementation, {})
            for mode in modes:
                result = implementation_results.get(mode)
                row[f"{implementation}_{_csv_mode_label(mode)}"] = _csv_timing(result)
        for implementation in ratio_backends:
            other_results = results.get(implementation, {})
            sobek_results = results.get("sobek", {})
            for mode in modes:
                row[f"sobek_over_{implementation}_{_csv_mode_label(mode)}"] = _csv_ratio(
                    sobek_results.get(mode),
                    other_results.get(mode),
                )
        rows.append(row)
    return rows, fieldnames


def _csv_status(
    results: dict,
    implementations: tuple[str, ...],
    modes: tuple[str, ...],
) -> str:
    statuses = []
    for implementation in implementations:
        for mode in modes:
            result = results.get(implementation, {}).get(mode)
            if result is None:
                return "partial"
            statuses.append(result["status"])
    if any(status == "oom" for status in statuses):
        return "oom"
    return "ok" if all(status == "ok" for status in statuses) else "fail"


def _csv_timing(result: dict | None) -> str:
    value = _timing_value(result, "median_ms")
    return "" if value is None else f"{value:.6g}"


def _csv_mode_label(mode: str) -> str:
    return CSV_MODE_LABELS[mode]


def _csv_ratio(numerator: dict | None, denominator: dict | None) -> str:
    return _format_ratio(
        _timing_value(numerator, "median_ms"),
        _timing_value(denominator, "median_ms"),
        missing="",
        precision=".6g",
    )


def _timing_value(result: dict | None, field: str) -> float | None:
    return ((result or {}).get("timing") or {}).get(field)


def _format_ratio(
    numerator_value: float | None,
    denominator_value: float | None,
    *,
    missing: str,
    precision: str,
) -> str:
    if numerator_value is None or denominator_value in (None, 0):
        return missing
    return f"{numerator_value / denominator_value:{precision}}"
