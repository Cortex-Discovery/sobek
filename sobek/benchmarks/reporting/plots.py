from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import (
    FixedLocator,
    LogFormatterMathtext,
    LogLocator,
    MultipleLocator,
    NullFormatter,
    StrMethodFormatter,
)

from sobek.benchmarks.reporting.artifacts import read_records


_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CURRENT_BEST = _REPOSITORY_ROOT / "current_best"
PAPER_FIGURES = _REPOSITORY_ROOT / "paper" / "figures"
_BACKEND_COLORS = {"sobek": "#0072B2", "openeq": "#D55E00"}
_MODE_LABELS = {
    "forward": "forward()",
    "backward_no_sh": r"Backward, fixed $Y$",
    "backward": "backward()",
    "double_backward": "double backward()",
}
_PLOTTED_MODES = ("forward", "backward")
_CURVE_MODE_ORDER = ("forward", "backward", "double_backward")
_CAPACITY_TABLE_MODES = ("forward", "backward", "double_backward")
_PRIMARY_SCALING_MULTIPLICITIES = {
    (128, 64),
    (128, 64, 64),
    (128, 64, 64, 64),
}
_PROFILE_MARKERS = {1: "o", 2: "s", 3: "^"}
_MODE_MARKERS = {"forward": "o", "backward": "s", "double_backward": "D"}
_BACKEND_LINESTYLES = {"sobek": "-", "openeq": "--"}
_PROFILE_COLORS = {1: "#0072B2", 2: "#E69F00", 3: "#009E73"}
_SOBEK_RANGE_COLOR = "#7B61A8"


@dataclass(frozen=True)
class _PaperPlotStyle:
    font_family: str = "STIX Two Text"
    math_fontset: str = "stix"
    width_per_panel: float = 2.45
    height_per_row: float = 2.15
    primary_linewidth: float = 1.2
    secondary_linewidth: float = 0.75
    primary_markersize: float = 2.4
    secondary_markersize: float = 1.8
    markevery: int = 1
    grid_color: str = "0.86"
    grid_alpha: float = 0.15
    grid_linewidth: float = 0.5
    axis_linewidth: float = 0.8
    tick_direction: str = "out"
    tick_length: float = 3.0
    tick_width: float = 0.8
    tick_labelsize: float = 7.5
    labelsize: float = 8.5
    titlesize: float = 8.5
    panel_legend_fontsize: float = 6.5
    memory_legend_anchor_y: float = 0.88
    memory_zero_padding_gib: float = 0.75
    throughput_zero_padding_fraction: float = 0.025
    oom_text_y_fraction: float = 0.075
    sobek_color: str = _BACKEND_COLORS["sobek"]
    openeq_color: str = _BACKEND_COLORS["openeq"]


_PAPER_STYLE = _PaperPlotStyle()


def generate_paper_plots(
    records: Iterable[dict],
    output_dir: Path | str = PAPER_FIGURES,
    *,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 240,
    gpu_memory_gib: float = 32.0,
    include_double_backward: bool = False,
    merge_double_backward: bool = False,
) -> list[Path]:
    records = list(records)
    if include_double_backward and merge_double_backward:
        raise ValueError(
            "Double backward cannot be both merged into the paper figure "
            "and emitted as a suffixed variant."
        )
    plotted_modes = (
        _CURVE_MODE_ORDER if include_double_backward else _PLOTTED_MODES
    )
    available_modes = (
        _CURVE_MODE_ORDER
        if include_double_backward or merge_double_backward
        else _PLOTTED_MODES
    )
    name_suffix = "_db" if include_double_backward else ""
    density = [
        record
        for record in records
        if _is_curve_record(record)
        and record["case"]["workload"]["graph_mode"] == "radius"
        and _curve_kind(record) == "density"
        and _curve_profile_kind(record) == "tap"
        and record["case"]["mode"] in available_modes
    ]
    if not density:
        raise ValueError("The artifact contains no primary radius-density curves.")
    batch = [
        record
        for record in records
        if _is_curve_record(record)
        and record["case"]["workload"]["graph_mode"] == "radius"
        and _curve_kind(record) == "batch"
        and _curve_profile_kind(record) == "tap"
        and record["case"]["mode"] in available_modes
    ]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    rc_params = {
        "font.family": "serif",
        "font.serif": [_PAPER_STYLE.font_family],
        "font.size": 9,
        "mathtext.fontset": _PAPER_STYLE.math_fontset,
    }
    with matplotlib.rc_context(rc_params):
        for metric, name in (
            ("memory", "density_peak_memory"),
            ("throughput", "density_throughput"),
        ):
            metric_modes = (
                _CURVE_MODE_ORDER
                if merge_double_backward
                else plotted_modes
            )
            metric_density = [
                record
                for record in density
                if record["case"]["mode"] in metric_modes
            ]
            if metric == "throughput":
                figures = [
                    (
                        "",
                        _throughput_profile_pass_grid_figure(
                            metric_density
                            + [
                                record
                                for record in batch
                                if record["case"]["mode"] in metric_modes
                            ],
                            y_scale="log",
                            share_y=False,
                        ),
                    )
                ]
            else:
                memory_records = metric_density + [
                    record
                    for record in batch
                    if record["case"]["mode"] in metric_modes
                ]
                figures = [
                    (
                        "",
                        _memory_split_grid_figure(
                            memory_records,
                            gpu_memory_gib=gpu_memory_gib,
                            y_scale="linear",
                        ),
                    ),
                    (
                        "_logy",
                        _memory_split_grid_figure(
                            memory_records,
                            gpu_memory_gib=gpu_memory_gib,
                            y_scale="log",
                        ),
                    ),
                ]
            for scale_suffix, figure in figures:
                written.extend(
                    _save_figure(
                        figure,
                        output_dir / f"{name}{name_suffix}{scale_suffix}",
                        formats,
                        dpi,
                    )
                )
        return written


def generate_scaling_layout_tests(
    records: Iterable[dict],
    output_dir: Path | str,
    *,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 240,
    gpu_memory_gib: float = 32.0,
    scratch_memory_mib: float = 128.0,
) -> list[Path]:
    records = list(records)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    rc_params = {
        "font.family": "serif",
        "font.serif": [_PAPER_STYLE.font_family],
        "font.size": 9,
        "mathtext.fontset": _PAPER_STYLE.math_fontset,
    }
    with matplotlib.rc_context(rc_params):
        for metric in ("memory", "throughput"):
            for columns in ("pass", "profile"):
                for share_y in (True, False):
                    figure = _scaling_grid_figure(
                        records,
                        metric=metric,
                        columns=columns,
                        share_y=share_y,
                        gpu_memory_gib=gpu_memory_gib,
                        scratch_memory_mib=scratch_memory_mib,
                    )
                    y_layout = "matched_y" if share_y else "independent_y"
                    written.extend(
                        _save_figure(
                            figure,
                            output_dir
                            / f"{metric}_{columns}_columns_{y_layout}",
                            formats,
                            dpi,
                        )
                    )
    return written


def generate_throughput_prototypes(
    records: Iterable[dict],
    output_dir: Path | str,
    *,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 240,
) -> list[Path]:
    records = list(records)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    rc_params = {
        "font.family": "serif",
        "font.serif": [_PAPER_STYLE.font_family],
        "font.size": 9,
        "mathtext.fontset": _PAPER_STYLE.math_fontset,
    }
    with matplotlib.rc_context(rc_params):
        for y_scale in ("log", "linear"):
            for direct_labels in (False, True):
                figure = _throughput_paired_figure(
                    records,
                    y_scale=y_scale,
                    direct_labels=direct_labels,
                )
                label_style = "direct" if direct_labels else "legend"
                written.extend(
                    _save_figure(
                        figure,
                        output_dir / f"paired_{label_style}_{y_scale}_y",
                        formats,
                        dpi,
                    )
                )
            for mode in _CURVE_MODE_ORDER:
                figure = _throughput_faceted_figure(
                    records,
                    mode=mode,
                    y_scale=y_scale,
                )
                written.extend(
                    _save_figure(
                        figure,
                        output_dir / f"faceted_{mode}_{y_scale}_y",
                        formats,
                        dpi,
                    )
                )
        for name, y_scale, share_y in (
            ("paired_3x3_combined_log_y", "log", True),
            ("paired_3x3_combined_independent_log_y", "log", False),
            ("paired_3x3_combined_independent_linear_y", "linear", False),
        ):
            figure = _throughput_profile_pass_grid_figure(
                records,
                y_scale=y_scale,
                share_y=share_y,
            )
            written.extend(
                _save_figure(
                    figure,
                    output_dir / name,
                    formats,
                    dpi,
                )
            )
    return written


def generate_memory_prototypes(
    records: Iterable[dict],
    output_dir: Path | str,
    *,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 240,
    gpu_memory_gib: float = 32.0,
    scratch_memory_mib: float = 128.0,
) -> list[Path]:
    records = list(records)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rc_params = {
        "font.family": "serif",
        "font.serif": [_PAPER_STYLE.font_family],
        "font.size": 9,
        "mathtext.fontset": _PAPER_STYLE.math_fontset,
    }
    with matplotlib.rc_context(rc_params):
        written = []
        for y_scale, suffix in (("linear", ""), ("log", "_log_y")):
            figure = _memory_split_grid_figure(
                records,
                gpu_memory_gib=gpu_memory_gib,
                scratch_memory_mib=scratch_memory_mib,
                y_scale=y_scale,
            )
            written.extend(
                _save_figure(
                    figure,
                    output_dir / f"split_backend_profile_bands{suffix}",
                    formats,
                    dpi,
                )
            )
        return written


def generate_capacity_latex_table(
    records: Iterable[dict],
    *,
    include_double_backward: bool = False,
    require_memory: bool = False,
) -> str:
    measurements: dict[tuple[str, str], dict[str, dict]] = {}
    weight_counts: dict[str, set[int]] = {}
    profiles: set[str] = set()
    connection_modes: set[str] = set()
    for record in records:
        if not _is_throughput_record(record):
            continue
        case = record["case"]
        mode = record.get("pass_type", case["mode"])
        if mode not in _CAPACITY_TABLE_MODES:
            continue
        backend = record.get("backend", case["implementation"])
        profile = record.get(
            "irreps_in",
            case["workload"]["node_irreps"],
        )
        key = profile, mode
        if backend in measurements.setdefault(key, {}):
            raise ValueError(
                "Capacity artifact contains duplicate successful records for "
                f"{profile}, {mode}, {backend}."
            )
        measurements[key][backend] = record
        profiles.add(profile)
        connection_mode = record.get("connection_mode")
        if connection_mode is None:
            connection_mode = (case.get("plot_metadata") or {}).get(
                "connection_mode"
            )
        if connection_mode is not None:
            connection_modes.add(connection_mode)
        weight_count = record.get("N_w")
        if weight_count is None:
            weight_count = (case.get("plot_metadata") or {}).get("N_w")
        if weight_count is not None:
            weight_counts.setdefault(profile, set()).add(int(weight_count))
    if not profiles:
        raise ValueError(
            "The artifact contains no successful capacity-throughput records."
        )

    table_modes = list(_CAPACITY_TABLE_MODES[:2])
    if include_double_backward:
        table_modes.append("double_backward")
    if require_memory:
        for profile in profiles:
            for mode in table_modes:
                paired = measurements.get((profile, mode), {})
                missing_backends = [
                    backend
                    for backend in ("sobek", "openeq")
                    if backend not in paired
                ]
                if missing_backends:
                    raise ValueError(
                        "Capacity table requires complete peak-memory pairs; "
                        f"missing {', '.join(missing_backends)} for "
                        f"'{profile}', {mode}."
                    )
                missing_memory = [
                    backend
                    for backend in ("sobek", "openeq")
                    if _peak_allocated_bytes(paired[backend]) is None
                ]
                if missing_memory:
                    raise ValueError(
                        "Capacity table requires peak allocated memory; "
                        f"missing {', '.join(missing_memory)} for "
                        f"'{profile}', {mode}."
                    )

    grouped: dict[int, list[str]] = {}
    for profile in profiles:
        multiplicities = _profile_multiplicities(profile)
        grouped.setdefault(max(multiplicities), []).append(profile)

    column_spec = "@{}lr" + "rrrr" * len(table_modes) + "@{}"
    mode_headers = " & ".join(
        rf"\multicolumn{{4}}{{c}}{{\texttt{{{_MODE_LABELS[mode]}}}}}"
        for mode in table_modes
    )
    rules = "".join(
        rf"\cmidrule(lr){{{3 + 4 * index}-{6 + 4 * index}}}"
        for index in range(len(table_modes))
    )
    metric_headers = " & ".join(
        "Graphs & Peak GiB & M edges/s & Ratio" for _ in table_modes
    )
    order_headers = " & ".join(
        r"$B_{\mathrm{oeq}}$ & S $|$ oeq & S $|$ oeq & S/oeq"
        for _ in table_modes
    )
    resize = len(table_modes) > 2
    if connection_modes == {"uvu"}:
        caption_subject = r"Native channelwise \texttt{uvu} capacity-matched results"
        table_label = "tab:uvu_capacity_matched"
        profile_note = ""
    elif connection_modes == {"uvw"}:
        caption_subject = r"Capacity-matched \texttt{uvw} results"
        table_label = "tab:capacity_matched"
        profile_note = (
            " Bold profiles are those used in the scaling-law figures."
        )
    else:
        caption_subject = "Capacity-matched results"
        table_label = "tab:capacity_matched"
        profile_note = ""
    caption = (
        rf"{caption_subject} on the fixed 128-node, degree-32 graph. "
        r"Each pass uses OpenEquivariance's largest graph count "
        r"$B_{\mathrm{oeq}}$."
        + profile_note
        + r" Paired Peak GiB and M edges/s cells use S $|$ oeq order. "
        r"Peak GiB is peak allocated CUDA memory. Profiles list "
        r"multiplicities; $N_{\mathrm w}$ is the radial-weight count."
    )
    lines = [
        r"\begin{table}[!htbp]",
        r"  \centering",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{table_label}}}",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{2.7pt}",
        r"  \renewcommand{\arraystretch}{1.08}",
    ]
    if resize:
        lines.append(r"  \resizebox{\linewidth}{!}{%")
    lines.extend(
        [
            rf"  \begin{{tabular}}{{{column_spec}}}",
            r"    \toprule",
            rf"    Profile & $N_{{\mathrm w}}$ & {mode_headers} \\",
            f"    {rules}",
            rf"    & & {metric_headers} \\",
            rf"    & & {order_headers} \\",
            r"    \midrule",
        ]
    )
    first_group = True
    for group_profiles in (grouped[key] for key in sorted(grouped)):
        if not first_group:
            lines.append(r"    \specialrule{0.25pt}{2pt}{2pt}")
        first_group = False
        for profile in sorted(group_profiles, key=_profile_sort_key):
            counts = weight_counts.get(profile, set())
            if len(counts) > 1:
                raise ValueError(
                    "Capacity artifact contains inconsistent N_w values for "
                    f"'{profile}': {sorted(counts)}."
                )
            weight_count = "--" if not counts else f"{next(iter(counts)):,}"
            label = _compact_profile_label(profile)
            multiplicities = _profile_multiplicities(profile)
            if (
                connection_modes == {"uvw"}
                and multiplicities in _PRIMARY_SCALING_MULTIPLICITIES
            ):
                label = r"\textbf{" + "/".join(map(str, multiplicities)) + "}"
            cells = [label, weight_count]
            for mode in table_modes:
                cells.extend(
                    _capacity_table_cells(measurements.get((profile, mode), {}))
                )
            lines.append("    " + " & ".join(cells) + r" \\")
    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
        ]
    )
    if resize:
        lines.append(r"  }")
    lines.extend([r"\end{table}", ""])
    return "\n".join(lines)


def generate_density_summary_latex_table(records: Iterable[dict]) -> str:
    selected = [
        record
        for record in records
        if _is_curve_record(record)
        and record["case"]["workload"]["graph_mode"] == "radius"
        and _curve_kind(record) == "density"
        and _curve_profile_kind(record) == "tap"
        and record["case"]["mode"] in _CAPACITY_TABLE_MODES[:2]
    ]
    profiles = {
        record.get(
            "irreps_in",
            record["case"]["workload"]["node_irreps"],
        )
        for record in selected
    }
    if not profiles:
        raise ValueError(
            "The artifact contains no primary radius-density records."
        )

    lines = [
        r"\begin{table}[!htbp]",
        r"  \centering",
        r"  \caption{Degree-sweep throughput at the largest edge count "
        r"completed "
        r"by both backends. Paired throughput cells use S $|$ oeq order and "
        r"report millions of directed edges per second; Ratio is \sobek/oeq "
        r"and uses the unrounded measurements. Edge counts are rounded to two "
        r"significant figures. Profile entries list multiplicities in "
        r"ascending angular order; $N_{\mathrm w}$ is the number of radial "
        r"weights.}",
        r"  \label{tab:density_summary}",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{2.7pt}",
        r"  \renewcommand{\arraystretch}{1.08}",
        r"  \begin{tabular}{@{}lrrrrrrrrr@{}}",
        r"    \toprule",
        r"    Profile & $N_{\mathrm w}$ & "
        r"\multicolumn{4}{c}{\texttt{forward()}} & "
        r"\multicolumn{4}{c}{\texttt{backward()}} \\",
        r"    \cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        r"    & & Common $|\E|$ & M edges/s & Ratio & oeq OOM $|\E|$ "
        r"& Common $|\E|$ & M edges/s & Ratio & oeq OOM $|\E|$ \\",
        r"    & & & S $|$ oeq & S/oeq & & & S $|$ oeq & S/oeq & \\",
        r"    \midrule",
    ]
    for profile in sorted(profiles, key=_profile_sort_key):
        profile_records = [
            record
            for record in selected
            if record.get(
                "irreps_in",
                record["case"]["workload"]["node_irreps"],
            )
            == profile
        ]
        weight_counts = {
            int(record["N_w"])
            for record in profile_records
            if record.get("N_w") is not None
        }
        if len(weight_counts) > 1:
            raise ValueError(
                "Density artifact contains inconsistent N_w values for "
                f"'{profile}': {sorted(weight_counts)}."
            )
        weight_count = (
            "--" if not weight_counts else f"{next(iter(weight_counts)):,}"
        )
        cells = [
            _compact_profile_label(profile),
            weight_count,
        ]
        for mode in _CAPACITY_TABLE_MODES[:2]:
            cells.extend(
                _density_summary_cells(
                    [
                        record
                        for record in profile_records
                        if record["case"]["mode"] == mode
                    ]
                )
            )
        lines.append("    " + " & ".join(cells) + r" \\")
    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def _density_summary_cells(records: list[dict]) -> list[str]:
    successful: dict[str, dict[int, dict]] = {"sobek": {}, "openeq": {}}
    for record in records:
        if record.get("status") != "ok":
            continue
        backend = record["case"]["implementation"]
        edge_count = _curve_edge_count(record)
        if edge_count in successful[backend]:
            raise ValueError(
                "Density artifact contains duplicate successful records for "
                f"{backend} at {edge_count} edges."
            )
        successful[backend][edge_count] = record
    common = set(successful["sobek"]) & set(successful["openeq"])
    if not common:
        return ["--", "-- | --", "--", "--"]

    common_edge_count = max(common)
    sobek_throughput = _curve_success_value(
        successful["sobek"][common_edge_count],
        "throughput",
    )
    openeq_throughput = _curve_success_value(
        successful["openeq"][common_edge_count],
        "throughput",
    )
    assert sobek_throughput is not None
    assert openeq_throughput is not None
    ratio = sobek_throughput / openeq_throughput
    confirmed_ooms = [
        _curve_edge_count(record)
        for record in records
        if record.get("status") == "oom"
        and record.get("oom_confirmed") is True
        and record["case"]["implementation"] == "openeq"
    ]
    return [
        _format_scientific_count(common_edge_count),
        f"{sobek_throughput / 1e6:.1f} | {openeq_throughput / 1e6:.1f}",
        _format_ratio_cell(ratio),
        (
            _format_scientific_count(min(confirmed_ooms))
            if confirmed_ooms
            else "--"
        ),
    ]


def _format_scientific_count(value: int) -> str:
    if value == 0:
        return "0"
    exponent = math.floor(math.log10(abs(value)))
    coefficient = round(value / 10**exponent, 1)
    if coefficient >= 10:
        coefficient /= 10
        exponent += 1
    return rf"\scinum{{{coefficient:.1f}}}{{{exponent}}}"


def _profile_multiplicities(profile: str) -> tuple[int, ...]:
    terms = re.findall(r"(\d+)x(\d+)[eo]", profile.replace(" ", ""))
    if not terms:
        raise ValueError(f"Cannot parse capacity-table profile '{profile}'.")
    angular_orders = [int(angular_order) for _, angular_order in terms]
    expected = list(range(max(angular_orders) + 1))
    if angular_orders != expected:
        raise ValueError(
            "Capacity-table profiles must contain one term for every angular "
            f"order from zero: '{profile}'."
        )
    return tuple(int(multiplicity) for multiplicity, _ in terms)


def _compact_profile_label(profile: str) -> str:
    return "$" + "/".join(
        str(value) for value in _profile_multiplicities(profile)
    ) + "$"


def _plot_profile_label(profile: str) -> str:
    multiplicities = "/".join(
        str(value) for value in _profile_multiplicities(profile)
    )
    return rf"$\mathtt{{{multiplicities}}}$"


def _curve_profile_labels(records: Iterable[dict]) -> dict[int, str]:
    labels = {}
    for record in records:
        if record.get("status") != "ok":
            continue
        angular_order = record["L_max"]
        label = _plot_profile_label(
            record["case"]["workload"]["node_irreps"]
        )
        previous = labels.setdefault(angular_order, label)
        if previous != label:
            raise ValueError(
                f"Multiple profiles found for angular order {angular_order}: "
                f"{previous} and {label}."
            )
    return labels


def _profile_sort_key(profile: str) -> tuple[int, bool, tuple[int, ...]]:
    multiplicities = _profile_multiplicities(profile)
    balanced = len(set(multiplicities)) == 1
    return len(multiplicities), balanced, multiplicities


def _capacity_table_cells(records: dict[str, dict]) -> list[str]:
    if "sobek" not in records or "openeq" not in records:
        return ["--", "-- | --", "-- | --", "--"]
    sobek = records["sobek"]
    openeq = records["openeq"]
    sobek_graphs = _capacity_graph_count(sobek)
    openeq_graphs = _capacity_graph_count(openeq)
    if sobek_graphs != openeq_graphs:
        raise ValueError(
            "Capacity-table backend pair was not measured at the same graph "
            f"count: sobek={sobek_graphs}, openeq={openeq_graphs}."
        )
    sobek_throughput = _capacity_edges_per_second(sobek)
    openeq_throughput = _capacity_edges_per_second(openeq)
    memory = " | ".join(
        _format_peak_gib(record) for record in (sobek, openeq)
    )
    throughput = (
        f"{sobek_throughput / 1e6:.1f} | {openeq_throughput / 1e6:.1f}"
    )
    ratio = sobek_throughput / openeq_throughput
    graph_count = str(openeq_graphs)
    if openeq.get("capacity_censored") is True:
        graph_count += r"$^\dagger$"
    return [graph_count, memory, throughput, _format_ratio_cell(ratio)]


def _capacity_graph_count(record: dict) -> int:
    value = record.get("graph_count")
    if value is None:
        value = record.get("maximum_graph_count")
    if value is None:
        value = record["case"]["workload"].get("graph_count")
    if value is None:
        raise ValueError("Capacity record is missing graph count.")
    return int(value)


def _capacity_edges_per_second(record: dict) -> float:
    value = record.get("realized_edges_per_second")
    if value is None:
        graph_count = _capacity_graph_count(record)
        edges_per_graph = record["case"]["workload"].get("edge_count")
        graphs_per_second = record.get("graphs_per_second")
        if edges_per_graph is None or graphs_per_second is None:
            raise ValueError("Capacity record is missing edge throughput.")
        value = (float(edges_per_graph) / graph_count) * float(graphs_per_second)
    return float(value)


def _format_peak_gib(record: dict) -> str:
    value = _peak_allocated_bytes(record)
    return "--" if value is None else f"{float(value) / 2**30:.1f}"


def _peak_allocated_bytes(record: dict):
    value = record.get("peak_allocated_bytes")
    if value is None:
        value = (record.get("memory") or {}).get("peak_allocated_bytes")
    return value


def _format_ratio_cell(ratio: float) -> str:
    if ratio < 1.0:
        color = "openeqorange!18"
    elif ratio < 2.0:
        color = "sobekblue!8"
    elif ratio < 4.0:
        color = "sobekblue!14"
    elif ratio < 8.0:
        color = "sobekblue!22"
    elif ratio < 16.0:
        color = "sobekblue!30"
    else:
        color = "sobekblue!38"
    return rf"\cellcolor{{{color}}}\textbf{{{ratio:.2f}$\times$}}"


def _is_throughput_record(record: dict) -> bool:
    return (
        record.get("status") == "ok"
        and (record.get("protocol") or {}).get("benchmark")
        == "capacity_constrained_throughput"
        and record.get("case", {}).get("implementation") in _BACKEND_COLORS
    )


def _is_curve_record(record: dict) -> bool:
    protocol = record.get("protocol") or {}
    return (
        protocol.get("benchmark") == "throughput_curves"
        and record.get("case", {}).get("implementation") in _BACKEND_COLORS
        and record.get("case", {}).get("mode") in _CURVE_MODE_ORDER
        and record.get("status") in ("ok", "oom")
    )


def _curve_kind(record: dict) -> str:
    value = record.get("curve_kind")
    if value is None:
        value = record["case"]["workload"]["graph_parameter"].get(
            "curve_kind",
            "batch",
        )
    return value


def _throughput_paired_figure(
    records: list[dict],
    *,
    y_scale: str,
    direct_labels: bool,
):
    records = _throughput_prototype_records(records)
    modes = [
        mode
        for mode in _CURVE_MODE_ORDER
        if any(record["case"]["mode"] == mode for record in records)
    ]
    angular_orders = sorted({record["L_max"] for record in records})
    profile_labels = _curve_profile_labels(records)
    figure, axes = plt.subplots(
        2,
        len(modes),
        figsize=(
            _PAPER_STYLE.width_per_panel * len(modes),
            _PAPER_STYLE.height_per_row * 2 + 0.8,
        ),
        squeeze=False,
        sharex=True,
        sharey="col",
        constrained_layout=False,
    )
    for row, curve_kind in enumerate(("density", "batch")):
        for column, mode in enumerate(modes):
            axis = axes[row, column]
            panel = [
                record
                for record in records
                if _curve_kind(record) == curve_kind
                and record["case"]["mode"] == mode
            ]
            _plot_throughput_panel(
                axis,
                panel,
                angular_orders=angular_orders,
                pair_by_profile=True,
                direct_labels=direct_labels,
            )
            _style_throughput_prototype_axis(axis, y_scale)
            if row == 0:
                axis.set_title(_MODE_LABELS[mode], fontsize=_PAPER_STYLE.titlesize)
            if column == 0:
                row_label = "Degree scaling" if curve_kind == "density" else "Batch scaling"
                axis.set_ylabel(
                    f"{row_label}\nThroughput (M edges/s)",
                    fontsize=_PAPER_STYLE.labelsize,
                )
    if y_scale == "linear":
        for column_axes in axes.T:
            upper = max(axis.dataLim.ymax for axis in column_axes)
            column_axes[0].set_ylim(0, upper * 1.08)
    figure.subplots_adjust(
        left=0.12,
        right=0.99,
        top=0.93,
        bottom=0.2,
        hspace=0.08,
        wspace=0.14,
    )
    figure.supxlabel(
        r"Directed edges $|\mathcal{E}|$",
        y=0.105,
        fontsize=_PAPER_STYLE.labelsize,
    )
    handles = [
        plt.Line2D(
            [],
            [],
            color="0.2",
            linestyle=_BACKEND_LINESTYLES[backend],
            linewidth=1.5 if backend == "sobek" else 1.15,
            label="Sobek" if backend == "sobek" else "OpenEquivariance",
        )
        for backend in ("sobek", "openeq")
    ]
    if not direct_labels:
        handles.extend(
            plt.Line2D(
                [],
                [],
                color=_PROFILE_COLORS[angular_order],
                linewidth=1.5,
                label=profile_labels[angular_order],
            )
            for angular_order in angular_orders
        )
    handles.append(
        plt.Line2D(
            [],
            [],
            color="0.2",
            linestyle="None",
            marker="x",
            markersize=7.0,
            markeredgewidth=1.8,
            label="Confirmed OOM",
        )
    )
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=len(handles),
        frameon=False,
        fontsize=_PAPER_STYLE.panel_legend_fontsize,
        handlelength=2.2,
        columnspacing=1.1,
    )
    return figure


def _throughput_faceted_figure(
    records: list[dict],
    *,
    mode: str,
    y_scale: str,
):
    records = [
        record
        for record in _throughput_prototype_records(records)
        if record["case"]["mode"] == mode
    ]
    if not records:
        raise ValueError(f"No throughput records for {mode}.")
    angular_orders = sorted({record["L_max"] for record in records})
    profile_labels = _curve_profile_labels(records)
    figure, axes = plt.subplots(
        2,
        len(angular_orders),
        figsize=(
            _PAPER_STYLE.width_per_panel * len(angular_orders),
            _PAPER_STYLE.height_per_row * 2 + 0.8,
        ),
        squeeze=False,
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    for row, curve_kind in enumerate(("density", "batch")):
        for column, angular_order in enumerate(angular_orders):
            axis = axes[row, column]
            panel = [
                record
                for record in records
                if _curve_kind(record) == curve_kind
                and record["L_max"] == angular_order
            ]
            _plot_throughput_panel(
                axis,
                panel,
                angular_orders=(angular_order,),
                pair_by_profile=False,
                direct_labels=False,
            )
            _style_throughput_prototype_axis(axis, y_scale)
            if row == 0:
                axis.set_title(
                    profile_labels[angular_order],
                    fontsize=_PAPER_STYLE.titlesize,
                )
            if column == 0:
                row_label = "Degree scaling" if curve_kind == "density" else "Batch scaling"
                axis.set_ylabel(
                    f"{row_label}\nThroughput (M edges/s)",
                    fontsize=_PAPER_STYLE.labelsize,
                )
    if y_scale == "linear":
        upper = max(axis.dataLim.ymax for axis in axes.flat)
        axes[0, 0].set_ylim(0, upper * 1.08)
    figure.suptitle(_MODE_LABELS[mode], y=0.975, fontsize=_PAPER_STYLE.titlesize)
    figure.subplots_adjust(
        left=0.12,
        right=0.99,
        top=0.9,
        bottom=0.2,
        hspace=0.08,
        wspace=0.14,
    )
    figure.supxlabel(
        r"Directed edges $|\mathcal{E}|$",
        y=0.105,
        fontsize=_PAPER_STYLE.labelsize,
    )
    handles = [
        plt.Line2D(
            [],
            [],
            color=_BACKEND_COLORS[backend],
            linestyle=_BACKEND_LINESTYLES[backend],
            linewidth=1.5 if backend == "sobek" else 1.15,
            label="Sobek" if backend == "sobek" else "OpenEquivariance",
        )
        for backend in ("sobek", "openeq")
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            color="#B2182B",
            linestyle="None",
            marker="x",
            markersize=7.0,
            markeredgewidth=1.8,
            label="Confirmed OOM",
        )
    )
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=len(handles),
        frameon=False,
        fontsize=_PAPER_STYLE.panel_legend_fontsize,
        handlelength=2.2,
        columnspacing=1.1,
    )
    return figure


def _throughput_profile_pass_grid_figure(
    records: list[dict],
    *,
    y_scale: str = "log",
    share_y: bool = True,
):
    if y_scale not in ("log", "linear"):
        raise ValueError("Combined throughput y scale must be 'log' or 'linear'.")
    records = _throughput_prototype_records(records)
    curve_kinds = {_curve_kind(record) for record in records}
    if curve_kinds != {"density", "batch"}:
        raise ValueError("Combined throughput grid requires density and batch curves.")
    angular_orders = sorted({record["L_max"] for record in records})
    profile_labels = _curve_profile_labels(records)
    modes = [
        mode
        for mode in _CURVE_MODE_ORDER
        if any(record["case"]["mode"] == mode for record in records)
    ]
    figure, axes = plt.subplots(
        len(angular_orders),
        len(modes),
        figsize=(
            _PAPER_STYLE.width_per_panel * len(modes) * 0.92,
            (
                _PAPER_STYLE.height_per_row
                * len(angular_orders)
                * 0.9
                + 0.25
            )
            * 0.55,
        ),
        squeeze=False,
        sharex=True,
        sharey=share_y,
        constrained_layout=False,
    )
    throughput_divisor = 1e6 if y_scale == "linear" else 1.0
    for row, angular_order in enumerate(angular_orders):
        for column, mode in enumerate(modes):
            axis = axes[row, column]
            panel = [
                record
                for record in records
                if record["L_max"] == angular_order
                and record["case"]["mode"] == mode
            ]
            _plot_throughput_profile_pass_panel(
                axis,
                panel,
                throughput_divisor=throughput_divisor,
            )
            _style_throughput_prototype_axis(axis, y_scale)
            axis.set_box_aspect(0.5)
            if y_scale == "linear":
                axis.set_ylim(bottom=0)
                axis.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            elif not share_y:
                axis.yaxis.set_major_locator(LogLocator(base=10))
                axis.yaxis.set_major_formatter(
                    LogFormatterMathtext(base=10, labelOnlyBase=True)
                )
                axis.yaxis.set_minor_formatter(NullFormatter())
            if row == 0:
                axis.set_title(_MODE_LABELS[mode], fontsize=_PAPER_STYLE.titlesize)
            axis.text(
                0.97,
                0.04,
                profile_labels[angular_order],
                transform=axis.transAxes,
                color="0.3",
                fontsize=5.8,
                ha="right",
                va="bottom",
                zorder=8,
            )
    headroom_axes = (axes[0, 0],) if share_y else tuple(axes.flat)
    for axis in headroom_axes:
        lower, upper = axis.get_ylim()
        if y_scale == "log":
            upper *= math.exp(0.15 * math.log(upper / lower))
        else:
            upper += 0.15 * (upper - lower)
        axis.set_ylim(lower, upper)
    figure.subplots_adjust(
        left=0.095,
        right=0.99,
        top=0.97,
        bottom=0.2,
        hspace=0.055,
        wspace=0.22 if not share_y else 0.1,
    )
    figure.supxlabel(
        r"Directed edges $|\mathcal{E}|$",
        y=0.018,
        fontsize=_PAPER_STYLE.labelsize,
    )
    figure.supylabel(
        (
            r"Throughput ($10^6$ edges/s)"
            if y_scale == "linear"
            else "Throughput (edges/s)"
        ),
        x=0.03,
        fontsize=_PAPER_STYLE.labelsize,
    )
    handles = [
        plt.Line2D(
            [],
            [],
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            marker=marker,
            markersize=markersize,
            label=label,
        )
        for color, linestyle, linewidth, marker, markersize, label in (
            (_BACKEND_COLORS["sobek"], "-", 1.5, "o", 2.2, "Sobek, batch"),
            (_BACKEND_COLORS["sobek"], "--", 0.9, "o", 1.1, "Sobek, degree"),
            (
                _BACKEND_COLORS["openeq"],
                "-",
                1.15,
                "o",
                2.2,
                "OpenEquivariance, batch",
            ),
        )
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            color="#B2182B",
            linestyle="None",
            marker="x",
            markeredgewidth=1.8,
            markersize=5.5,
            label="Confirmed OOM",
        )
    )
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.052),
        ncol=len(handles),
        frameon=False,
        fontsize=_PAPER_STYLE.panel_legend_fontsize,
        handlelength=1.8,
        handletextpad=0.45,
        columnspacing=1.15,
    )
    return figure


def _plot_throughput_profile_pass_panel(
    axis,
    panel: list[dict],
    *,
    throughput_divisor: float,
) -> None:
    for backend, curve_kind, linestyle, linewidth, marker, markersize in (
        ("sobek", "batch", "-", 1.5, "o", 2.2),
        ("sobek", "density", "--", 0.9, "o", 1.1),
        ("openeq", "batch", "-", 1.15, "o", 2.2),
    ):
        series = sorted(
            (
                record
                for record in panel
                if record.get("status") == "ok"
                and record["case"]["implementation"] == backend
                and _curve_kind(record) == curve_kind
                and _curve_success_value(record, "throughput") is not None
            ),
            key=_curve_edge_count,
        )
        if not series:
            continue
        axis.plot(
            [_curve_edge_count(record) for record in series],
            [
                _curve_success_value(record, "throughput")
                / throughput_divisor
                for record in series
            ],
            color=_BACKEND_COLORS[backend],
            linestyle=linestyle,
            linewidth=linewidth,
            marker=marker,
            markersize=markersize,
            markevery=1,
            alpha=0.95,
            zorder=3,
        )
    confirmed_ooms = [
        record
        for record in panel
        if record.get("status") == "oom"
        and record.get("oom_confirmed") is True
        and record["case"]["implementation"] == "openeq"
        and _curve_kind(record) == "batch"
    ]
    if not confirmed_ooms:
        return
    oom_edge_count = min(_curve_edge_count(record) for record in confirmed_ooms)
    preceding = [
        record
        for record in panel
        if record.get("status") == "ok"
        and record["case"]["implementation"] == "openeq"
        and _curve_kind(record) == "batch"
        and _curve_edge_count(record) < oom_edge_count
        and _curve_success_value(record, "throughput") is not None
    ]
    if not preceding:
        return
    last_success = max(preceding, key=_curve_edge_count)
    last_success_edge_count = _curve_edge_count(last_success)
    oom_value = (
        _curve_success_value(last_success, "throughput") / throughput_divisor
    )
    axis.axvspan(
        last_success_edge_count,
        oom_edge_count,
        color=_BACKEND_COLORS["openeq"],
        alpha=0.06,
        linewidth=0,
        zorder=1,
    )
    axis.plot(
        [last_success_edge_count, oom_edge_count],
        [oom_value, oom_value],
        color=_BACKEND_COLORS["openeq"],
        linestyle=":",
        linewidth=0.9,
        alpha=0.9,
        zorder=4,
    )
    axis.scatter(
        [oom_edge_count],
        [oom_value],
        marker="x",
        color="#B2182B",
        linewidths=1.8,
        s=54,
        clip_on=False,
        zorder=6,
    )
    axis.annotate(
        "OOM",
        (oom_edge_count, oom_value),
        xytext=(5, 0),
        textcoords="offset points",
        color="#B2182B",
        fontsize=_PAPER_STYLE.panel_legend_fontsize,
        ha="left",
        va="center",
        clip_on=False,
        zorder=7,
    )


def _throughput_prototype_records(records: list[dict]) -> list[dict]:
    selected = [
        record
        for record in records
        if _is_curve_record(record)
        and record["case"]["workload"]["graph_mode"] == "radius"
        and _curve_kind(record) in ("density", "batch")
        and _curve_profile_kind(record) == "tap"
    ]
    if not any(record.get("status") == "ok" for record in selected):
        raise ValueError("No successful radius-scaling throughput records.")
    return selected


def _plot_throughput_panel(
    axis,
    panel: list[dict],
    *,
    angular_orders: Sequence[int],
    pair_by_profile: bool,
    direct_labels: bool,
) -> None:
    for angular_order in angular_orders:
        group = [record for record in panel if record["L_max"] == angular_order]
        for backend in ("sobek", "openeq"):
            series = sorted(
                (
                    record
                    for record in group
                    if record.get("status") == "ok"
                    and record["case"]["implementation"] == backend
                    and _curve_success_value(record, "throughput") is not None
                ),
                key=_curve_edge_count,
            )
            if not series:
                continue
            color = (
                _PROFILE_COLORS[angular_order]
                if pair_by_profile
                else _BACKEND_COLORS[backend]
            )
            axis.plot(
                [_curve_edge_count(record) for record in series],
                [
                    _curve_success_value(record, "throughput") / 1e6
                    for record in series
                ],
                color=color,
                linestyle=_BACKEND_LINESTYLES[backend],
                linewidth=1.5 if backend == "sobek" else 1.15,
                alpha=0.95,
                zorder=3,
            )
            if direct_labels and backend == "sobek":
                endpoint = series[-1]
                axis.annotate(
                    _plot_profile_label(
                        endpoint["case"]["workload"]["node_irreps"]
                    ),
                    (
                        _curve_edge_count(endpoint),
                        _curve_success_value(endpoint, "throughput") / 1e6,
                    ),
                    xytext=(5, {1: 4, 2: 0, 3: -4}[angular_order]),
                    textcoords="offset points",
                    color=color,
                    fontsize=_PAPER_STYLE.panel_legend_fontsize,
                    ha="left",
                    va="center",
                    clip_on=False,
                    zorder=7,
                )
        confirmed_ooms = [
            record
            for record in group
            if record.get("status") == "oom"
            and record.get("oom_confirmed") is True
            and record["case"]["implementation"] == "openeq"
        ]
        if not confirmed_ooms:
            continue
        oom_edge_count = min(
            _curve_edge_count(record) for record in confirmed_ooms
        )
        preceding = [
            record
            for record in group
            if record.get("status") == "ok"
            and record["case"]["implementation"] == "openeq"
            and _curve_edge_count(record) < oom_edge_count
            and _curve_success_value(record, "throughput") is not None
        ]
        if not preceding:
            continue
        last_success = max(preceding, key=_curve_edge_count)
        axis.scatter(
            [oom_edge_count],
            [_curve_success_value(last_success, "throughput") / 1e6],
            marker="x",
            color=(
                _PROFILE_COLORS[angular_order]
                if pair_by_profile
                else "#B2182B"
            ),
            linewidths=1.8,
            s=54,
            clip_on=False,
            zorder=6,
        )


def _style_throughput_prototype_axis(axis, y_scale: str) -> None:
    if y_scale not in ("log", "linear"):
        raise ValueError("Throughput prototype y scale must be 'log' or 'linear'.")
    axis.set_xscale("log")
    axis.set_yscale(y_scale)
    axis.margins(x=0.08, y=0.08)
    axis.set_axisbelow(True)
    major_grid_alpha = 0.36 if y_scale == "log" else 0.24
    minor_grid_alpha = 0.18 if y_scale == "log" else 0.1
    axis.grid(
        True,
        which="major",
        color=_PAPER_STYLE.grid_color,
        alpha=major_grid_alpha,
        linewidth=_PAPER_STYLE.grid_linewidth,
    )
    axis.grid(
        True,
        which="minor",
        color=_PAPER_STYLE.grid_color,
        alpha=minor_grid_alpha,
        linewidth=_PAPER_STYLE.grid_linewidth * 0.7,
    )
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_linewidth(_PAPER_STYLE.axis_linewidth)
    axis.tick_params(
        labelsize=_PAPER_STYLE.tick_labelsize,
        direction=_PAPER_STYLE.tick_direction,
        length=_PAPER_STYLE.tick_length,
        width=_PAPER_STYLE.tick_width,
    )


def _memory_split_grid_figure(
    records: list[dict],
    *,
    gpu_memory_gib: float = 32.0,
    scratch_memory_mib: float = 128.0,
    y_scale: str = "linear",
):
    if y_scale not in ("linear", "log"):
        raise ValueError("Memory split-grid y scale must be 'linear' or 'log'.")
    records = _throughput_prototype_records(records)
    successful = [
        record
        for record in records
        if _curve_success_value(record, "memory") is not None
    ]
    if not successful:
        raise ValueError("No successful memory-scaling records.")
    angular_orders = sorted({record["L_max"] for record in successful})
    profile_labels = _curve_profile_labels(successful)
    modes = [
        mode
        for mode in _CURVE_MODE_ORDER
        if any(record["case"]["mode"] == mode for record in successful)
    ]
    openeq_upper = 96.0 if y_scale == "log" else 60.0
    sobek_upper = {"batch": 4.65, "density": 2.25}
    openeq_height = 0.56
    sobek_height = 0.56
    figure_height_scale = (openeq_height + sobek_height) / (
        1.0 + sobek_height
    )

    figure = plt.figure(
        figsize=(
            _PAPER_STYLE.width_per_panel * len(modes) * 0.98,
            (_PAPER_STYLE.height_per_row * 2.55 + 0.55)
            * figure_height_scale,
        ),
        constrained_layout=False,
    )
    outer = figure.add_gridspec(
        2,
        len(modes),
        left=0.105,
        right=0.99,
        top=0.945,
        bottom=0.135,
        hspace=0.07,
        wspace=0.18,
    )
    shared_x = None
    shared_openeq_y = None
    shared_sobek_y = {"batch": None, "density": None}
    row_backend_axes = {"batch": {}, "density": {}}
    panel_axes = {}
    for outer_row, curve_kind in enumerate(("batch", "density")):
        for column, mode in enumerate(modes):
            inner = outer[outer_row, column].subgridspec(
                2,
                1,
                height_ratios=(openeq_height, sobek_height),
                hspace=0.045,
            )
            for backend_row, backend in enumerate(("openeq", "sobek")):
                shared_y = (
                    shared_openeq_y
                    if backend == "openeq"
                    else shared_sobek_y[curve_kind]
                )
                axis = figure.add_subplot(
                    inner[backend_row, 0],
                    sharex=shared_x,
                    sharey=shared_y,
                )
                if shared_x is None:
                    shared_x = axis
                if backend == "openeq" and shared_openeq_y is None:
                    shared_openeq_y = axis
                if backend == "sobek" and shared_sobek_y[curve_kind] is None:
                    shared_sobek_y[curve_kind] = axis
                if column == 0:
                    row_backend_axes[curve_kind][backend] = axis
                panel_axes[curve_kind, backend, column] = axis
                panel = [
                    record
                    for record in records
                    if _curve_kind(record) == curve_kind
                    and record["case"]["mode"] == mode
                ]
                for angular_order in angular_orders:
                    group = [
                        record
                        for record in panel
                        if record["L_max"] == angular_order
                    ]
                    series = sorted(
                        (
                            record
                            for record in group
                            if record.get("status") == "ok"
                            and record["case"]["implementation"] == backend
                            and _curve_success_value(record, "memory") is not None
                        ),
                        key=_curve_edge_count,
                    )
                    if not series:
                        continue
                    edge_counts = [_curve_edge_count(record) for record in series]
                    values = [
                        _curve_success_value(record, "memory") for record in series
                    ]
                    color = _PROFILE_COLORS[angular_order]
                    axis.plot(
                        edge_counts,
                        values,
                        color=color,
                        linewidth=1.15,
                        marker="o",
                        markersize=2.2,
                        markevery=1,
                        zorder=3,
                    )
                    if backend == "openeq":
                        reference_by_edges = {
                            _curve_edge_count(record): record
                            for record in group
                            if record.get("status") == "ok"
                        }
                        if reference_by_edges:
                            reference = [
                                reference_by_edges[edge_count]
                                for edge_count in sorted(reference_by_edges)
                            ]
                            theoretical_scale = 1.0
                            if mode in ("backward", "double_backward"):
                                anchor = series[-1]
                                theoretical_scale = (
                                    _curve_success_value(anchor, "memory")
                                    / _curve_weight_gib(anchor)
                                )
                            axis.plot(
                                [
                                    _curve_edge_count(record)
                                    for record in reference
                                ],
                                [
                                    theoretical_scale * _curve_weight_gib(record)
                                    for record in reference
                                ],
                                color=color,
                                linestyle=":",
                                linewidth=0.85,
                                alpha=0.85,
                                zorder=1,
                            )
                        _plot_memory_oom(
                            axis,
                            group,
                            profile_color=color,
                            y_max=openeq_upper,
                        )
                sobek_by_edges: dict[int, list[float]] = {}
                for record in panel:
                    value = _curve_success_value(record, "memory")
                    if (
                        record.get("status") == "ok"
                        and record["case"]["implementation"] == "sobek"
                        and value is not None
                    ):
                        sobek_by_edges.setdefault(
                            _curve_edge_count(record), []
                        ).append(value)
                range_edges = sorted(
                    edge_count
                    for edge_count, values in sobek_by_edges.items()
                    if len(values) == len(angular_orders)
                )
                range_lower = [
                    min(sobek_by_edges[edge_count])
                    for edge_count in range_edges
                ]
                range_upper = [
                    max(sobek_by_edges[edge_count])
                    for edge_count in range_edges
                ]
                axis.fill_between(
                    range_edges,
                    range_lower,
                    range_upper,
                    color=_SOBEK_RANGE_COLOR,
                    alpha=0.18,
                    linewidth=0,
                    zorder=2,
                )
                if backend == "openeq":
                    for boundary in (range_lower, range_upper):
                        axis.plot(
                            range_edges,
                            boundary,
                            color=_SOBEK_RANGE_COLOR,
                            linestyle="-",
                            linewidth=0.4,
                            zorder=2,
                        )
                axis.set_xscale("log")
                axis.set_yscale(y_scale)
                axis.set_ylim(
                    ((0 if y_scale == "linear" else 0.0625), openeq_upper)
                    if backend == "openeq"
                    else (
                        (0 if y_scale == "linear" else 0.0625),
                        sobek_upper[curve_kind],
                    )
                )
                if backend == "openeq":
                    axis.set_yticks(
                        (0.5, 2, 16, 64)
                        if y_scale == "log"
                        else (4, 16, 32, 48)
                    )
                    axis.yaxis.set_minor_locator(
                        FixedLocator((4, 8, 12, 20, 24, 28))
                        if y_scale == "log"
                        else MultipleLocator(4)
                    )
                else:
                    axis.set_yticks(
                        (
                            (0.25, 1, 4)
                            if curve_kind == "batch"
                            else (0.25, 0.5, 1, 2)
                        )
                        if y_scale == "log"
                        else (
                            (1, 2, 3, 4)
                            if curve_kind == "batch"
                            else (1, 2)
                        )
                    )
                    axis.yaxis.set_minor_locator(
                        MultipleLocator(0.5 if curve_kind == "batch" else 0.25)
                    )
                axis.yaxis.set_minor_formatter(NullFormatter())
                axis.margins(x=0.04)
                axis.set_axisbelow(True)
                axis.grid(
                    True,
                    which="major",
                    color=_PAPER_STYLE.grid_color,
                    alpha=0.3,
                    linewidth=_PAPER_STYLE.grid_linewidth,
                )
                axis.grid(
                    True,
                    which="minor",
                    axis="x",
                    color=_PAPER_STYLE.grid_color,
                    alpha=0.14,
                    linewidth=_PAPER_STYLE.grid_linewidth * 0.7,
                )
                axis.spines[["top", "right"]].set_visible(False)
                axis.spines[["left", "bottom"]].set_linewidth(
                    _PAPER_STYLE.axis_linewidth
                )
                axis.tick_params(
                    labelsize=_PAPER_STYLE.tick_labelsize,
                    direction=_PAPER_STYLE.tick_direction,
                    length=_PAPER_STYLE.tick_length,
                    width=_PAPER_STYLE.tick_width,
                    labelbottom=outer_row == 1 and backend == "sobek",
                    labelleft=column == 0,
                )
                axis.tick_params(
                    which="minor",
                    direction=_PAPER_STYLE.tick_direction,
                    length=_PAPER_STYLE.tick_length * 0.65,
                    width=_PAPER_STYLE.tick_width * 0.8,
                )
                if backend == "openeq":
                    axis.axhline(
                        gpu_memory_gib,
                        color="0.45",
                        linestyle="--",
                        linewidth=0.8,
                        clip_on=False,
                        zorder=1,
                    )
                    axis.text(
                        0.98,
                        gpu_memory_gib - 0.7,
                        "RTX5090 VRAM",
                        transform=axis.get_yaxis_transform(),
                        color="0.4",
                        fontsize=5.2,
                        ha="right",
                        va="top",
                        zorder=7,
                    )
                if outer_row == 0 and backend == "openeq":
                    axis.set_title(
                        _MODE_LABELS[mode],
                        fontsize=_PAPER_STYLE.titlesize,
                    )

    for curve_kind in ("batch", "density"):
        for backend in ("openeq", "sobek"):
            axis = row_backend_axes[curve_kind][backend]
            axis.set_yticks(
                axis.get_yticks(),
                labels=[
                    (
                        f"{tick * 1024:g} MiB"
                        if y_scale == "log" and tick < 1
                        else f"{tick:g} GiB"
                    )
                    for tick in axis.get_yticks()
                ],
            )
    for curve_kind, label in (
        ("batch", "Batch scaling"),
        ("density", "Degree scaling"),
    ):
        openeq_position = row_backend_axes[curve_kind]["openeq"].get_position()
        sobek_position = row_backend_axes[curve_kind]["sobek"].get_position()
        backend_boundary = (openeq_position.y0 + sobek_position.y1) / 2
        figure.text(
            0.025,
            backend_boundary,
            label,
            rotation=90,
            fontsize=_PAPER_STYLE.labelsize,
            ha="center",
            va="center",
        )
    for curve_kind in ("batch", "density"):
        for left_column in range(len(modes) - 1):
            for backend in ("openeq", "sobek"):
                left_position = panel_axes[
                    curve_kind, backend, left_column
                ].get_position()
                right_position = panel_axes[
                    curve_kind, backend, left_column + 1
                ].get_position()
                figure.text(
                    (left_position.x1 + right_position.x0) / 2,
                    (left_position.y0 + left_position.y1) / 2,
                    "OpenEquivariance" if backend == "openeq" else "Sobek",
                    rotation=90,
                    color="0.35",
                    fontsize=5.8,
                    ha="center",
                    va="center",
                )
    figure.supxlabel(
        r"Directed edges $|\mathcal{E}|$",
        y=0.023,
        fontsize=_PAPER_STYLE.labelsize,
    )
    legend_handles = [
        plt.Line2D(
            [],
            [],
            color=_PROFILE_COLORS[angular_order],
            linewidth=1.4,
            marker="o",
            markersize=2.2,
            label=profile_labels[angular_order],
        )
        for angular_order in angular_orders
    ]
    legend_handles.append(
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=_SOBEK_RANGE_COLOR,
            edgecolor=_SOBEK_RANGE_COLOR,
            alpha=0.28,
            linestyle="-",
            linewidth=0.4,
            label="Sobek range",
        )
    )
    legend_handles.append(
        plt.Line2D(
            [],
            [],
            color="#B2182B",
            linestyle="None",
            marker="x",
            markeredgewidth=1.5,
            markersize=5.5,
            label="Confirmed OOM",
        )
    )
    figure.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.043),
        ncol=len(legend_handles),
        frameon=False,
        fontsize=_PAPER_STYLE.panel_legend_fontsize,
        handlelength=1.8,
        handletextpad=0.45,
        columnspacing=0.9,
    )
    return figure


def _plot_memory_oom(
    axis,
    group: list[dict],
    *,
    profile_color: str,
    y_max: float,
) -> None:
    confirmed_ooms = [
        record
        for record in group
        if record.get("status") == "oom"
        and record.get("oom_confirmed") is True
        and record["case"]["implementation"] == "openeq"
    ]
    if not confirmed_ooms:
        return
    oom_record = min(confirmed_ooms, key=_curve_edge_count)
    oom_edge_count = _curve_edge_count(oom_record)
    preceding = [
        record
        for record in group
        if record.get("status") == "ok"
        and record["case"]["implementation"] == "openeq"
        and _curve_edge_count(record) < oom_edge_count
        and _curve_success_value(record, "memory") is not None
    ]
    if not preceding:
        return
    last_success = max(preceding, key=_curve_edge_count)
    last_edge_count = _curve_edge_count(last_success)
    last_success_value = _curve_success_value(last_success, "memory")
    memory_scale = last_success_value / _curve_weight_gib(last_success)
    oom_value = memory_scale * _curve_weight_gib(oom_record)
    displayed_oom_value = min(oom_value, y_max - 0.7)
    axis.axvspan(
        last_edge_count,
        oom_edge_count,
        color=profile_color,
        alpha=0.08,
        linewidth=0,
        zorder=0,
    )
    axis.scatter(
        [oom_edge_count],
        [displayed_oom_value],
        marker="x",
        color="#B2182B",
        linewidths=1.5,
        s=42,
        clip_on=True,
        zorder=6,
    )
    if oom_value > y_max:
        axis.annotate(
            rf"$\uparrow\,{oom_value:.1f}$",
            (oom_edge_count, displayed_oom_value),
            xytext=(0, -6),
            textcoords="offset points",
            color="#B2182B",
            fontsize=4.8,
            ha="center",
            va="top",
            zorder=7,
        )


def _scaling_grid_figure(
    records: list[dict],
    *,
    metric: str,
    columns: str,
    share_y: bool,
    gpu_memory_gib: float = 32.0,
    scratch_memory_mib: float = 128.0,
):
    if columns not in ("pass", "profile"):
        raise ValueError("Scaling-grid columns must be 'pass' or 'profile'.")
    successful = [
        record
        for record in records
        if _is_curve_record(record)
        and record["case"]["workload"]["graph_mode"] == "radius"
        and _curve_kind(record) in ("density", "batch")
        and _curve_profile_kind(record) == "tap"
        and _curve_success_value(record, metric) is not None
    ]
    if not successful:
        raise ValueError(f"No successful radius-scaling {metric} records.")
    angular_orders = sorted({record["L_max"] for record in successful})
    profile_labels = _curve_profile_labels(successful)
    modes = [
        mode
        for mode in _CURVE_MODE_ORDER
        if any(record["case"]["mode"] == mode for record in successful)
    ]
    column_values = modes if columns == "pass" else angular_orders
    varying_values = angular_orders if columns == "pass" else modes
    marker_map = _PROFILE_MARKERS if columns == "pass" else _MODE_MARKERS
    figure, axes = plt.subplots(
        2,
        len(column_values),
        figsize=(
            _PAPER_STYLE.width_per_panel * len(column_values),
            _PAPER_STYLE.height_per_row * 2 + 0.8,
        ),
        squeeze=False,
        sharex=True,
        sharey=share_y,
        constrained_layout=False,
    )
    metric_label = (
        "Peak allocated memory (GiB)"
        if metric == "memory"
        else "Throughput (M edges/s)"
    )
    row_labels = {"density": "Degree scaling", "batch": "Batch scaling"}
    scratch_memory_gib = scratch_memory_mib / 1024.0
    for row, curve_kind in enumerate(("density", "batch")):
        for column, column_value in enumerate(column_values):
            axis = axes[row, column]
            panel = [
                record
                for record in records
                if _is_curve_record(record)
                and record["case"]["workload"]["graph_mode"] == "radius"
                and _curve_kind(record) == curve_kind
                and _curve_profile_kind(record) == "tap"
                and (
                    record["case"]["mode"] == column_value
                    if columns == "pass"
                    else record["L_max"] == column_value
                )
            ]
            for varying_value in varying_values:
                group = [
                    record
                    for record in panel
                    if (
                        record["L_max"] == varying_value
                        if columns == "pass"
                        else record["case"]["mode"] == varying_value
                    )
                ]
                for backend in ("sobek", "openeq"):
                    series = sorted(
                        (
                            record
                            for record in group
                            if record.get("status") == "ok"
                            and record["case"]["implementation"] == backend
                            and _curve_success_value(record, metric) is not None
                        ),
                        key=_curve_edge_count,
                    )
                    if not series:
                        continue
                    values = [
                        _curve_success_value(record, metric) for record in series
                    ]
                    if metric == "throughput":
                        values = [value / 1e6 for value in values]
                    axis.plot(
                        [_curve_edge_count(record) for record in series],
                        values,
                        color=_BACKEND_COLORS[backend],
                        linestyle=_BACKEND_LINESTYLES[backend],
                        linewidth=1.1,
                        marker=marker_map[varying_value],
                        markersize=3.0,
                        markevery=1,
                        alpha=0.92,
                        zorder=3,
                    )
                confirmed_ooms = [
                    record
                    for record in group
                    if record.get("status") == "oom"
                    and record.get("oom_confirmed") is True
                    and record["case"]["implementation"] == "openeq"
                ]
                if confirmed_ooms:
                    oom_edge_count = min(
                        _curve_edge_count(record) for record in confirmed_ooms
                    )
                    preceding = [
                        record
                        for record in group
                        if record.get("status") == "ok"
                        and record["case"]["implementation"] == "openeq"
                        and _curve_edge_count(record) < oom_edge_count
                        and _curve_success_value(record, metric) is not None
                    ]
                    if preceding:
                        last_success = max(preceding, key=_curve_edge_count)
                        oom_value = _curve_success_value(last_success, metric)
                        if metric == "throughput":
                            oom_value /= 1e6
                        axis.scatter(
                            [oom_edge_count],
                            [oom_value],
                            marker="x",
                            color="#B2182B",
                            linewidths=1.8,
                            s=54,
                            clip_on=False,
                            zorder=6,
                        )
            if metric == "memory":
                panel_profiles = sorted(
                    {
                        record["L_max"]
                        for record in panel
                        if record.get("status") == "ok"
                    }
                )
                for angular_order in panel_profiles:
                    reference_by_edges = {
                        _curve_edge_count(record): record
                        for record in panel
                        if record.get("status") == "ok"
                        and record["case"]["implementation"] == "sobek"
                        and record["L_max"] == angular_order
                        and _curve_weight_gib(record) <= gpu_memory_gib * 2.0
                    }
                    if reference_by_edges:
                        reference = [
                            reference_by_edges[edge_count]
                            for edge_count in sorted(reference_by_edges)
                        ]
                        axis.plot(
                            [_curve_edge_count(record) for record in reference],
                            [_curve_weight_gib(record) for record in reference],
                            color="0.45",
                            linestyle=":",
                            linewidth=0.8,
                            alpha=0.7,
                            zorder=1,
                        )
                axis.axhline(
                    gpu_memory_gib,
                    color="0.45",
                    linestyle="--",
                    linewidth=0.9,
                    zorder=1,
                )
                axis.axhline(
                    scratch_memory_gib,
                    color="#6A3D9A",
                    linestyle="-.",
                    linewidth=0.7,
                    alpha=0.8,
                    zorder=1,
                )
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.margins(x=0.03, y=0.08)
            axis.set_axisbelow(True)
            axis.grid(
                True,
                which="major",
                color=_PAPER_STYLE.grid_color,
                alpha=0.24,
                linewidth=_PAPER_STYLE.grid_linewidth,
            )
            axis.grid(
                True,
                which="minor",
                color=_PAPER_STYLE.grid_color,
                alpha=0.1,
                linewidth=_PAPER_STYLE.grid_linewidth * 0.7,
            )
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_linewidth(
                _PAPER_STYLE.axis_linewidth
            )
            axis.tick_params(
                labelsize=_PAPER_STYLE.tick_labelsize,
                direction=_PAPER_STYLE.tick_direction,
                length=_PAPER_STYLE.tick_length,
                width=_PAPER_STYLE.tick_width,
            )
            if row == 0:
                title = (
                    _MODE_LABELS[column_value]
                    if columns == "pass"
                    else profile_labels[column_value]
                )
                axis.set_title(title, fontsize=_PAPER_STYLE.titlesize)
            if column == 0:
                axis.set_ylabel(
                    f"{row_labels[curve_kind]}\n{metric_label}",
                    fontsize=_PAPER_STYLE.labelsize,
                )
    figure.subplots_adjust(
        left=0.12,
        right=0.99,
        top=0.93,
        bottom=0.22,
        hspace=0.08,
        wspace=0.14,
    )
    figure.supxlabel(
        r"Directed edges $|\mathcal{E}|$",
        y=0.12,
        fontsize=_PAPER_STYLE.labelsize,
    )
    legend_handles = [
        plt.Line2D(
            [],
            [],
            color=_BACKEND_COLORS[backend],
            linestyle=_BACKEND_LINESTYLES[backend],
            linewidth=1.2,
            label="Sobek" if backend == "sobek" else "OpenEquivariance",
        )
        for backend in ("sobek", "openeq")
    ]
    legend_handles.extend(
        plt.Line2D(
            [],
            [],
            color="0.25",
            linestyle="None",
            marker=marker_map[value],
            markersize=4.5,
            label=(
                profile_labels[value]
                if columns == "pass"
                else _MODE_LABELS[value]
            ),
        )
        for value in varying_values
    )
    if metric == "memory":
        legend_handles.extend(
            [
                plt.Line2D(
                    [],
                    [],
                    color="0.45",
                    linestyle=":",
                    linewidth=0.8,
                    label=r"$M_W$",
                ),
                plt.Line2D(
                    [],
                    [],
                    color="#6A3D9A",
                    linestyle="-.",
                    linewidth=0.7,
                    label=f"{scratch_memory_mib:g} MiB scratch",
                ),
                plt.Line2D(
                    [],
                    [],
                    color="0.45",
                    linestyle="--",
                    linewidth=0.9,
                    label=f"{gpu_memory_gib:g} GiB device",
                ),
            ]
        )
    legend_handles.append(
        plt.Line2D(
            [],
            [],
            color="#B2182B",
            linestyle="None",
            marker="x",
            markersize=7.0,
            markeredgewidth=1.8,
            label="Confirmed OOM",
        )
    )
    figure.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=min(5 if metric == "memory" else 6, len(legend_handles)),
        frameon=False,
        fontsize=_PAPER_STYLE.panel_legend_fontsize,
        handlelength=2.2,
        columnspacing=1.0,
    )
    return figure


def _paper_density_figure(
    records: list[dict],
    *,
    metric: str,
    gpu_memory_gib: float = 32.0,
    secondary_records: list[dict] | None = None,
):
    style = _PAPER_STYLE
    backend_colors = {
        "sobek": style.sobek_color,
        "openeq": style.openeq_color,
    }
    secondary_records = secondary_records or []
    successful = [
        record
        for record in records
        if _curve_success_value(record, metric) is not None
        and _curve_profile_kind(record) == "tap"
    ]
    if not successful:
        raise ValueError(f"No successful primary density {metric} records.")
    primary_sobek_endpoint = max(
        _curve_edge_count(record)
        for record in successful
        if record["case"]["implementation"] == "sobek"
    )
    angular_orders = sorted({record["L_max"] for record in successful})
    profile_labels = _curve_profile_labels(successful)
    modes = [
        mode
        for mode in _CURVE_MODE_ORDER
        if any(record["case"]["mode"] == mode for record in successful)
    ]
    metric_label = (
        "Peak allocated (GiB)"
        if metric == "memory"
        else "Throughput (M edges/s)"
    )
    figure, axes = plt.subplots(
        len(modes),
        len(angular_orders),
        figsize=(
            style.width_per_panel * len(angular_orders),
            style.height_per_row * len(modes),
        ),
        squeeze=False,
        sharex=True,
        sharey=metric == "memory",
        constrained_layout=True,
    )
    plotted_backends: set[str] = set()
    for row, mode in enumerate(modes):
        for column, angular_order in enumerate(angular_orders):
            axis = axes[row, column]
            panel = [
                record
                for record in records
                if record["case"]["mode"] == mode
                and record["L_max"] == angular_order
                and _curve_profile_kind(record) == "tap"
            ]
            secondary_panel = [
                record
                for record in secondary_records
                if record["case"]["mode"] == mode
                and record["L_max"] == angular_order
                and _curve_profile_kind(record) == "tap"
            ]
            if not any(record.get("status") == "ok" for record in panel):
                axis.remove()
                continue
            regimes = [
                (
                    panel,
                    "-",
                    style.primary_linewidth,
                    1.0,
                    style.primary_markersize,
                    False,
                ),
            ]
            if metric == "throughput" and secondary_panel:
                regimes.append(
                    (
                        secondary_panel,
                        "--",
                        style.secondary_linewidth,
                        0.5,
                        style.secondary_markersize,
                        True,
                    )
                )
            for (
                regime,
                linestyle,
                linewidth,
                alpha,
                markersize,
                is_secondary,
            ) in regimes:
                backends = ("sobek",) if is_secondary else ("sobek", "openeq")
                for backend in backends:
                    series = sorted(
                        (
                            record
                            for record in regime
                            if record.get("status") == "ok"
                            and record["case"]["implementation"] == backend
                            and _curve_success_value(record, metric) is not None
                        ),
                        key=_curve_edge_count,
                    )
                    if is_secondary:
                        series = [
                            record
                            for record in series
                            if record["case"]["workload"]["graph_count"] != 1
                        ]
                    if not series:
                        continue
                    plotted_backends.add(backend)
                    values = [
                        _curve_success_value(record, metric)
                        for record in series
                    ]
                    if metric == "throughput":
                        values = [value / 1e6 for value in values]
                    axis.plot(
                        [_curve_edge_count(record) for record in series],
                        values,
                        color=backend_colors[backend],
                        linestyle=linestyle,
                        linewidth=linewidth,
                        marker="o",
                        markersize=markersize,
                        markevery=style.markevery,
                        alpha=alpha,
                    )
            confirmed_ooms = [
                record
                for record in panel
                if record.get("status") == "oom"
                and record.get("oom_confirmed") is True
                and record["case"]["implementation"] == "openeq"
            ]
            if confirmed_ooms:
                oom_edge_count = min(
                    _curve_edge_count(record) for record in confirmed_ooms
                )
                preceding_successes = [
                    record
                    for record in panel
                    if record.get("status") == "ok"
                    and record["case"]["implementation"] == "openeq"
                    and _curve_edge_count(record) < oom_edge_count
                    and _curve_success_value(record, metric) is not None
                ]
                if preceding_successes:
                    last_success = max(
                        preceding_successes,
                        key=_curve_edge_count,
                    )
                    last_success_edge_count = _curve_edge_count(last_success)
                    oom_y = _curve_success_value(last_success, metric)
                    if metric == "throughput":
                        oom_y /= 1e6
                    axis.axvspan(
                        last_success_edge_count,
                        oom_edge_count,
                        color=backend_colors["openeq"],
                        alpha=0.06,
                        linewidth=0,
                        zorder=1,
                    )
                    axis.plot(
                        [last_success_edge_count, oom_edge_count],
                        [oom_y, oom_y],
                        color=backend_colors["openeq"],
                        linestyle=":",
                        linewidth=0.8,
                        alpha=0.85,
                        zorder=3,
                    )
                else:
                    oom_y = 0.0
                axis.axvline(
                    oom_edge_count,
                    color=backend_colors["openeq"],
                    linestyle=":",
                    linewidth=1.0,
                    alpha=0.85,
                    zorder=2,
                )
                axis.scatter(
                    [oom_edge_count],
                    [oom_y],
                    marker="x",
                    color="#B2182B",
                    linewidths=1.0,
                    s=14,
                    clip_on=False,
                    zorder=6,
                )
                axis.text(
                    oom_edge_count * 1.25,
                    style.oom_text_y_fraction,
                    "OOM",
                    transform=axis.get_xaxis_transform(),
                    rotation=90,
                    color=backend_colors["openeq"],
                    fontsize=5.0,
                    ha="left",
                    va="bottom",
                )
            if metric == "memory":
                reference = sorted(
                    (
                        record
                        for record in panel
                        if record.get("status") == "ok"
                        and record["case"]["implementation"] == "sobek"
                    ),
                    key=_curve_edge_count,
                )
                if reference:
                    axis.plot(
                        [_curve_edge_count(record) for record in reference],
                        [_curve_weight_gib(record) for record in reference],
                        color="0.3",
                        linestyle=":",
                        linewidth=1.15,
                    )
                axis.axhline(
                    gpu_memory_gib,
                    color="0.55",
                    linestyle="--",
                    linewidth=0.9,
                )
                axis.set_ylim(
                    -style.memory_zero_padding_gib,
                    gpu_memory_gib * 1.08,
                )
                if column == 0:
                    axis.text(
                        0.02,
                        gpu_memory_gib + 0.25,
                        f"{gpu_memory_gib:g} GiB",
                        transform=axis.get_yaxis_transform(),
                        color="0.4",
                        fontsize=7,
                        ha="left",
                        va="bottom",
                    )
            else:
                axis.set_ylim(bottom=0)
                if style.throughput_zero_padding_fraction:
                    upper = axis.get_ylim()[1]
                    axis.set_ylim(
                        -upper * style.throughput_zero_padding_fraction,
                        upper,
                    )
                axis.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            axis.set_xscale("log")
            axis.set_axisbelow(True)
            axis.grid(
                True,
                which="major",
                color=style.grid_color,
                alpha=style.grid_alpha,
                linewidth=style.grid_linewidth,
            )
            axis.grid(
                True,
                which="minor",
                axis="x",
                color=style.grid_color,
                alpha=style.grid_alpha * 0.55,
                linewidth=style.grid_linewidth * 0.7,
            )
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_linewidth(style.axis_linewidth)
            axis.tick_params(
                labelsize=style.tick_labelsize,
                direction=style.tick_direction,
                length=style.tick_length,
                width=style.tick_width,
            )
            axis.text(
                0.96,
                0.05,
                profile_labels[angular_order],
                transform=axis.transAxes,
                color="0.25",
                fontsize=style.titlesize,
                ha="right",
                va="bottom",
                zorder=8,
            )
            if column == 0:
                axis.set_ylabel(_MODE_LABELS[mode], fontsize=style.labelsize)
    figure.supxlabel("Directed edges", fontsize=style.labelsize)
    figure.supylabel(metric_label, fontsize=style.labelsize)
    handles = [
        plt.Line2D(
            [],
            [],
            color=backend_colors[backend],
            linewidth=style.primary_linewidth,
            marker="o",
            markersize=style.primary_markersize,
            label="sobek" if backend == "sobek" else "oeq",
        )
        for backend in ("sobek", "openeq")
        if backend in plotted_backends
    ]
    if metric == "memory":
        handles.append(
            plt.Line2D(
                [],
                [],
                color="0.3",
                linestyle=":",
                linewidth=1.15,
                label=r"$M_W$",
            )
        )
    if metric == "throughput" and secondary_records:
        handles.extend(
            [
                plt.Line2D(
                    [],
                    [],
                    color="0.25",
                    linewidth=style.primary_linewidth,
                    label="degree",
                ),
                plt.Line2D(
                    [],
                    [],
                    color="0.25",
                    linestyle="--",
                    linewidth=style.secondary_linewidth,
                    alpha=0.5,
                    label="graph count",
                ),
            ]
        )
    axes[0, 0].legend(
        handles=handles,
        loc="upper left" if metric == "throughput" else "upper right",
        bbox_to_anchor=(
            None
            if metric == "throughput"
            else (0.98, style.memory_legend_anchor_y)
        ),
        ncol=1,
        frameon=False,
        fontsize=style.panel_legend_fontsize,
        borderaxespad=0.45,
        handlelength=2.4,
        handletextpad=0.6,
        labelspacing=0.25,
    )
    if metric == "throughput" and secondary_records:
        for axis in figure.axes:
            axis.set_xlim(right=primary_sobek_endpoint)
    figure.align_ylabels()
    return figure


def _curve_success_value(record: dict, metric: str) -> float | None:
    if record.get("status") != "ok":
        return None
    if metric == "throughput":
        value = record.get("realized_edges_per_second")
        if value is None:
            edge_count = _curve_edge_count(record)
            median_ms = (record.get("timing") or {}).get("median_ms")
            if median_ms is None or median_ms <= 0:
                return None
            value = edge_count / (median_ms / 1000.0)
        return float(value)
    if metric == "memory":
        value = (record.get("memory") or {}).get("peak_allocated_bytes")
        return None if value is None else float(value) / 2**30
    raise ValueError(f"Unknown curve metric '{metric}'.")


def _curve_edge_count(record: dict) -> int:
    value = record.get("realized_edge_count")
    if value is None:
        value = record["case"]["workload"].get("edge_count")
    if value is None:
        raise ValueError("Throughput-curve record is missing realized edge count.")
    return int(value)


def _curve_weight_gib(record: dict) -> float:
    value = record.get("M_W_bytes")
    if value is None:
        value = (record.get("memory") or {}).get("M_W_bytes")
    if value is None:
        raise ValueError("Throughput-curve record is missing M_W_bytes.")
    return float(value) / 2**30


def _curve_profile_kind(record: dict) -> str:
    irreps = record["case"]["workload"]["node_irreps"]
    multiplicities = [
        int(value)
        for value in re.findall(
            r"(\d+)x\d+[eo]",
            irreps.replace(" ", ""),
        )
    ]
    if not multiplicities:
        raise ValueError(f"Cannot classify curve profile '{irreps}'.")
    return "bal" if len(set(multiplicities)) == 1 else "tap"


def _save_figure(
    figure, stem: Path, formats: Sequence[str], dpi: int
) -> list[Path]:
    paths = []
    for extension in formats:
        path = stem.with_suffix("." + extension)
        figure.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(path)
    plt.close(figure)
    return paths


def run_plot(args, parser) -> int:
    formats = tuple(value.strip() for value in args.formats.split(",") if value.strip())
    if not formats:
        parser.error("--formats must contain at least one output format.")
    if args.include_double_backward and args.capacity_table is None:
        parser.error("--include-double-backward requires --capacity-table.")
    if args.require_capacity_memory and args.capacity_table is None:
        parser.error("--require-capacity-memory requires --capacity-table.")
    if args.capacity_table is not None:
        if (
            args.current
            or args.paper
            or args.density_summary_table is not None
        ):
            parser.error(
                "--capacity-table cannot be combined with --current, --paper, "
                "or --density-summary-table."
            )
        if args.input is None:
            parser.error("input is required with --capacity-table.")
        args.capacity_table.parent.mkdir(parents=True, exist_ok=True)
        args.capacity_table.write_text(
            generate_capacity_latex_table(
                read_records((args.input,)),
                include_double_backward=args.include_double_backward,
                require_memory=args.require_capacity_memory,
            ),
            encoding="utf-8",
        )
        print(args.capacity_table)
        return 0
    if args.density_summary_table is not None:
        if args.current or args.paper:
            parser.error(
                "--density-summary-table cannot be combined with --current, "
                "or --paper."
            )
        if args.input is None:
            parser.error("input is required with --density-summary-table.")
        args.density_summary_table.parent.mkdir(parents=True, exist_ok=True)
        args.density_summary_table.write_text(
            generate_density_summary_latex_table(
                read_records((args.input,)),
            ),
            encoding="utf-8",
        )
        print(args.density_summary_table)
        return 0
    if args.paper:
        if (
            args.current
            or args.input is not None
        ):
            parser.error(
                "--paper cannot be combined with --current or input."
            )
        density = CURRENT_BEST / "density.jsonl"
        if not density.exists():
            parser.error("current_best/density.jsonl does not exist.")
        inputs = [density]
        batch = CURRENT_BEST / "batch.jsonl"
        if batch.exists():
            inputs.append(batch)
        paths = generate_paper_plots(
            read_records(inputs),
            PAPER_FIGURES,
            formats=formats,
            dpi=args.dpi,
            gpu_memory_gib=(
                32.0 if args.gpu_memory_gib is None else args.gpu_memory_gib
            ),
            merge_double_backward=True,
        )
        for path in paths:
            print(path)
        return 0
    if args.current:
        if args.input is not None:
            parser.error("--current cannot be combined with input.")
        density = CURRENT_BEST / "density.jsonl"
        if not density.exists():
            parser.error("current_best/density.jsonl does not exist.")
        inputs = [density]
        batch = CURRENT_BEST / "batch.jsonl"
        if batch.exists():
            inputs.append(batch)
        records = read_records(inputs)
        paths = generate_paper_plots(
            records,
            CURRENT_BEST,
            formats=formats,
            dpi=args.dpi,
            gpu_memory_gib=(
                32.0 if args.gpu_memory_gib is None else args.gpu_memory_gib
            ),
        )
        paths.extend(
            generate_paper_plots(
                records,
                CURRENT_BEST,
                formats=formats,
                dpi=args.dpi,
                gpu_memory_gib=(
                    32.0
                    if args.gpu_memory_gib is None
                    else args.gpu_memory_gib
                ),
                include_double_backward=True,
            )
        )
        for path in paths:
            print(path)
        return 0
    parser.error(
        "one of --current, --paper, --capacity-table, "
        "or --density-summary-table is required."
    )
    return 2
