from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

import pytest

import sobek.benchmarks.reporting.plots as plots_module
from sobek.benchmarks.reporting.plots import (
    _memory_split_grid_figure,
    _paper_density_figure,
    _scaling_grid_figure,
    _throughput_faceted_figure,
    _throughput_paired_figure,
    _throughput_profile_pass_grid_figure,
    generate_capacity_latex_table,
    generate_density_summary_latex_table,
    generate_memory_prototypes,
    generate_paper_plots,
    generate_scaling_layout_tests,
    generate_throughput_prototypes,
)
from sobek.benchmarks.cli import main as benchmark_main


_PRIMARY_PROFILE_LABELS = [
    r"$\mathtt{256/128}$",
    r"$\mathtt{128/64/32}$",
    r"$\mathtt{64/32/16/8}$",
]


def main(argv: list[str]) -> int:
    return benchmark_main(["plot", *argv])


def _record(
    implementation: str,
    mode: str,
    *,
    throughput: bool = False,
    status: str = "ok",
) -> dict:
    workload = {
        "name": "throughput_l1_64_64_radius_b1_n128_d32_K16",
        "graph_mode": "radius",
        "graph_count": 4 if throughput else 1,
        "nodes_per_graph": 128,
        "node_irreps": "64x0e + 64x1o",
        "graph_parameter": {"target_degree": 32},
        "edge_count": 8_192 if throughput else 2_048,
    }
    record = {
        "schema_version": 1,
        "status": status,
        "case": {
            "implementation": implementation,
            "mode": mode,
            "workload": workload,
        },
        "protocol": {},
        "validation": {"passed": True},
        "timing": {"median_ms": 2.0 if implementation == "sobek" else 4.0},
        "memory": {
            "incremental_peak_allocated_bytes": (
                2 * 2**30 if implementation == "sobek" else 4 * 2**30
            ),
            "M_W_bytes": 3 * 2**30,
        },
        "M_W_bytes": 3 * 2**30,
    }
    if throughput:
        record.update(
            {
                "protocol": {"benchmark": "capacity_constrained_throughput"},
                "validation": {"passed": False},
                "base_workload_name": (
                    "throughput_l1_64_64_radius_b1_n128_d32_K16"
                ),
                "maximum_graph_count": 4 if implementation == "sobek" else 2,
                "graphs_per_second": 2_000 if implementation == "sobek" else 1_000,
            }
        )
    return record


def _curve_record(
    implementation: str,
    mode: str,
    edge_count: int,
    *,
    status: str = "ok",
) -> dict:
    return {
        "schema_version": 1,
        "status": status,
        "case": {
            "implementation": implementation,
            "mode": mode,
            "workload": {
                "name": "scaling_l1_128_128_radius_b1_n128_K16",
                "graph_mode": "radius",
                "graph_count": max(1, edge_count // 2048),
                "nodes_per_graph": 128,
                "node_irreps": "128x0e + 128x1o",
                "graph_parameter": {"target_degree": 16},
                "edge_count": edge_count,
            },
        },
        "protocol": {"benchmark": "throughput_curves"},
        "validation": {"passed": False},
        "timing": {"median_ms": 2.0},
        "memory": {
            "peak_allocated_bytes": 2 * 2**30,
            "M_W_bytes": edge_count * 65_536 * 4,
        },
        "M_W_bytes": edge_count * 65_536 * 4,
        "L_max": 1,
        "N_w": 65_536,
        "realized_edge_count": edge_count,
        "realized_edges_per_second": edge_count / 0.002,
        "oom_confirmed": status == "oom",
    }


def _primary_density_records() -> list[dict]:
    profiles = {
        1: ("256x0e + 128x1o", 147_456),
        2: ("128x0e + 64x1o + 32x2e", 55_296),
        3: ("64x0e + 32x1o + 16x2e + 8x3o", 17_024),
    }
    records = []
    for angular_order, (irreps, weight_numel) in profiles.items():
        edge_count = angular_order * 8_192
        for mode in ("forward", "backward"):
            for implementation in ("sobek", "openeq"):
                record = _curve_record(
                    implementation,
                    mode,
                    edge_count,
                )
                record["curve_kind"] = "density"
                record["case"]["workload"]["nodes_per_graph"] = 2_048
                record["case"]["workload"]["node_irreps"] = irreps
                record["L_max"] = angular_order
                record["N_w"] = weight_numel
                record["M_W_bytes"] = edge_count * weight_numel * 4
                record["memory"]["M_W_bytes"] = record["M_W_bytes"]
                record["memory"]["peak_allocated_bytes"] = (
                    (angular_order + (implementation == "openeq")) * 2**30
                )
                records.append(record)
            oom = _curve_record(
                "openeq",
                mode,
                edge_count * 2,
                status="oom",
            )
            oom["curve_kind"] = "density"
            oom["case"]["workload"]["nodes_per_graph"] = 2_048
            oom["case"]["workload"]["node_irreps"] = irreps
            oom["L_max"] = angular_order
            oom["N_w"] = weight_numel
            oom["M_W_bytes"] = edge_count * 2 * weight_numel * 4
            records.append(oom)
    return records


def _two_axis_scaling_records() -> list[dict]:
    density = _primary_density_records()
    double_backward = []
    for record in density:
        if record["case"]["mode"] != "backward":
            continue
        record = deepcopy(record)
        record["case"]["mode"] = "double_backward"
        if record["status"] == "ok":
            record["realized_edges_per_second"] /= 4
        double_backward.append(record)
    density.extend(double_backward)
    batch = []
    for record in density:
        record = deepcopy(record)
        record["curve_kind"] = "batch"
        record["case"]["workload"]["graph_count"] = max(
            2, record["realized_edge_count"] // 4_096
        )
        if record["status"] == "ok":
            record["realized_edges_per_second"] *= 1.5
        batch.append(record)
    return density + batch


def test_scaling_grid_uses_equal_rows_log_axes_and_large_oom_crosses() -> None:
    records = _two_axis_scaling_records()
    figure = _scaling_grid_figure(
        records,
        metric="throughput",
        columns="pass",
        share_y=True,
    )

    assert len(figure.axes) == 6
    assert [axis.get_title() for axis in figure.axes[:3]] == [
        "forward()",
        "backward()",
        "double backward()",
    ]
    assert all(axis.get_xscale() == "log" for axis in figure.axes)
    assert all(axis.get_yscale() == "log" for axis in figure.axes)
    assert all(
        figure.axes[0].get_shared_y_axes().joined(figure.axes[0], axis)
        for axis in figure.axes[1:]
    )
    assert figure.axes[0].get_ylabel().startswith("Degree scaling")
    assert figure.axes[3].get_ylabel().startswith("Batch scaling")
    assert all(not axis.patches for axis in figure.axes)
    assert all("OOM" not in [text.get_text() for text in axis.texts] for axis in figure.axes)
    assert all(len(axis.collections) == 3 for axis in figure.axes)
    assert all(
        collection.get_sizes()[0] == pytest.approx(54)
        for axis in figure.axes
        for collection in axis.collections
    )


def test_scaling_grid_supports_profile_columns_and_independent_y() -> None:
    figure = _scaling_grid_figure(
        _two_axis_scaling_records(),
        metric="throughput",
        columns="profile",
        share_y=False,
    )

    assert [axis.get_title() for axis in figure.axes[:3]] == _PRIMARY_PROFILE_LABELS
    assert not figure.axes[0].get_shared_y_axes().joined(
        figure.axes[0], figure.axes[1]
    )
    data_markers = {
        line.get_marker()
        for line in figure.axes[0].lines
        if line.get_color() in ("#0072B2", "#D55E00")
    }
    assert data_markers == {"o", "s", "D"}


def test_scaling_memory_grid_adds_device_and_scratch_references() -> None:
    figure = _scaling_grid_figure(
        _two_axis_scaling_records(),
        metric="memory",
        columns="pass",
        share_y=True,
        gpu_memory_gib=32.0,
        scratch_memory_mib=128.0,
    )

    for axis in figure.axes:
        horizontal_values = {
            float(line.get_ydata()[0])
            for line in axis.lines
            if len(line.get_ydata()) == 2
            and line.get_ydata()[0] == line.get_ydata()[-1]
        }
        assert 32.0 in horizontal_values
        assert 0.125 in horizontal_values
        assert all(
            not (
                len(line.get_xdata()) == 2
                and line.get_xdata()[0] == line.get_xdata()[-1]
            )
            for line in axis.lines
        )


def test_memory_split_grid_uses_backend_axes_and_profile_lines() -> None:
    records = _two_axis_scaling_records()
    figure = _memory_split_grid_figure(records)

    assert len(figure.axes) == 12
    openeq_axes = figure.axes[0::2]
    sobek_axes = figure.axes[1::2]
    assert [axis.get_title() for axis in openeq_axes[:3]] == [
        "forward()",
        "backward()",
        "double backward()",
    ]
    assert all(axis.get_xscale() == "log" for axis in figure.axes)
    assert all(axis.get_yscale() == "linear" for axis in figure.axes)
    assert all(axis.get_ylim() == pytest.approx((0, 60)) for axis in openeq_axes)
    assert all(
        axis.get_ylim() == pytest.approx((0, 4.65))
        for axis in sobek_axes[:3]
    )
    assert all(
        axis.get_ylim() == pytest.approx((0, 2.25))
        for axis in sobek_axes[3:]
    )
    assert all(
        axis.get_yticks() == pytest.approx([4, 16, 32, 48])
        for axis in openeq_axes
    )
    assert all(
        axis.get_yticks() == pytest.approx([1, 2, 3, 4])
        for axis in sobek_axes[:3]
    )
    assert all(
        axis.get_yticks() == pytest.approx([1, 2])
        for axis in sobek_axes[3:]
    )
    for axis in (openeq_axes[0], sobek_axes[0], openeq_axes[3], sobek_axes[3]):
        assert all(
            label.get_text().endswith(" GiB")
            for label in axis.get_yticklabels()
        )
    assert all(
        [tick for tick in axis.yaxis.get_minorticklocs() if 0 < tick < 60]
        == pytest.approx([8, 12, 20, 24, 28, 36, 40, 44, 52, 56])
        for axis in openeq_axes
    )
    assert all(
        [tick for tick in axis.yaxis.get_minorticklocs() if 0 < tick < 4.65]
        == pytest.approx([0.5, 1.5, 2.5, 3.5, 4.5])
        for axis in sobek_axes[:3]
    )
    assert all(
        [tick for tick in axis.yaxis.get_minorticklocs() if 0 < tick < 2.25]
        == pytest.approx([0.25, 0.5, 0.75, 1.25, 1.5, 1.75])
        for axis in sobek_axes[3:]
    )
    for row in range(2):
        for column in range(3):
            for axis in (
                openeq_axes[row * 3 + column],
                sobek_axes[row * 3 + column],
            ):
                labels = [label.get_text() for label in axis.get_yticklabels()]
                if column == 0:
                    assert labels
                    assert all(label.endswith(" GiB") for label in labels)
                else:
                    assert not labels
    assert all(
        openeq_axes[0].get_shared_y_axes().joined(openeq_axes[0], axis)
        for axis in openeq_axes[1:]
    )
    assert all(
        sobek_axes[0].get_shared_y_axes().joined(sobek_axes[0], axis)
        for axis in sobek_axes[1:3]
    )
    assert all(
        sobek_axes[3].get_shared_y_axes().joined(sobek_axes[3], axis)
        for axis in sobek_axes[4:]
    )
    assert not sobek_axes[0].get_shared_y_axes().joined(
        sobek_axes[0], sobek_axes[3]
    )
    assert not openeq_axes[0].get_shared_y_axes().joined(
        openeq_axes[0], sobek_axes[0]
    )
    backend_texts = [
        text
        for text in figure.texts
        if text.get_text() in {"OpenEquivariance", "Sobek"}
    ]
    assert [text.get_text() for text in backend_texts] == [
        "OpenEquivariance",
        "Sobek",
        "OpenEquivariance",
        "Sobek",
        "OpenEquivariance",
        "Sobek",
        "OpenEquivariance",
        "Sobek",
    ]
    for text, curve_kind, backend, left_column in zip(
        backend_texts,
        (
            "batch",
            "batch",
            "batch",
            "batch",
            "density",
            "density",
            "density",
            "density",
        ),
        ("openeq", "sobek", "openeq", "sobek") * 2,
        (0, 0, 1, 1) * 2,
        strict=True,
    ):
        row_offset = 0 if curve_kind == "batch" else 3
        left_axis = (
            openeq_axes[row_offset + left_column]
            if backend == "openeq"
            else sobek_axes[row_offset + left_column]
        )
        right_axis = (
            openeq_axes[row_offset + left_column + 1]
            if backend == "openeq"
            else sobek_axes[row_offset + left_column + 1]
        )
        left_position = left_axis.get_position()
        right_position = right_axis.get_position()
        assert text.get_position() == pytest.approx(
            (
                (left_position.x1 + right_position.x0) / 2,
                (left_position.y0 + left_position.y1) / 2,
            )
        )
        assert text.get_rotation() == pytest.approx(90)
        assert text.get_fontfamily() == left_axis.title.get_fontfamily()
    assert not any(
        text.get_text() in {"OpenEquivariance", "Sobek"}
        for axis in figure.axes
        for text in axis.texts
    )
    for axis in (*openeq_axes[1:3], *openeq_axes[4:6]):
        for color in ("#0072B2", "#E69F00", "#009E73"):
            measured = next(
                line
                for line in axis.lines
                if line.get_color() == color and line.get_marker() == "o"
            )
            theoretical = next(
                line
                for line in axis.lines
                if line.get_color() == color and line.get_linestyle() == ":"
            )
            assert theoretical.get_ydata()[-1] == pytest.approx(
                measured.get_ydata()[-1]
            )
    for axis in figure.axes:
        assert not any(
            line.get_linewidth() == pytest.approx(5.0)
            for line in axis.lines
        )
        assert len(
            [
                line
                for line in axis.lines
                if line.get_color() in {"#0072B2", "#E69F00", "#009E73"}
                and line.get_marker() == "o"
            ]
        ) == 3
    assert all(len(axis.collections) == 4 for axis in openeq_axes)
    assert all(
        axis.collections[-1].get_alpha() == pytest.approx(0.18)
        for axis in openeq_axes
    )
    in_range_panel = [
        record
        for record in records
        if record["curve_kind"] == "density"
        and record["case"]["mode"] == "backward"
    ]
    expected_oom_values = []
    for angular_order in (1, 2, 3):
        group = [
            record
            for record in in_range_panel
            if record["L_max"] == angular_order
        ]
        last_success = next(
            record
            for record in group
            if record.get("status") == "ok"
            and record["case"]["implementation"] == "openeq"
        )
        oom = next(record for record in group if record.get("status") == "oom")
        expected_oom_values.append(
            plots_module._curve_success_value(last_success, "memory")
            / plots_module._curve_weight_gib(last_success)
            * plots_module._curve_weight_gib(oom)
        )
    assert [
        collection.get_offsets()[0][1]
        for collection in openeq_axes[4].collections[:3]
    ] == pytest.approx(expected_oom_values)
    expected_colors = sorted(
        [
            (0 / 255, 114 / 255, 178 / 255),
            (230 / 255, 159 / 255, 0 / 255),
            (0 / 255, 158 / 255, 115 / 255),
        ]
    )
    for axis in openeq_axes:
        assert sorted(
            tuple(patch.get_facecolor()[:3]) for patch in axis.patches
        ) == pytest.approx(expected_colors)
    assert all(
        not any(
            line.get_color() in {"#0072B2", "#E69F00", "#009E73"}
            and line.get_linestyle() == "-"
            and line.get_marker() in (None, "None")
            for line in axis.lines
        )
        for axis in openeq_axes
    )
    assert all(
        "RTX5090 VRAM" in [text.get_text() for text in axis.texts]
        for axis in openeq_axes
    )
    for axis in openeq_axes:
        range_lines = [
            line
            for line in axis.lines
            if line.get_color() == "#7B61A8" and line.get_linestyle() == "-"
        ]
        assert len(range_lines) == 2
        assert all(
            line.get_linewidth() == pytest.approx(0.4)
            for line in range_lines
        )
    assert all(len(axis.collections) == 1 for axis in sobek_axes)
    assert all(
        axis.collections[0].get_alpha() == pytest.approx(0.18)
        for axis in sobek_axes
    )
    assert all(
        not any(line.get_color() == "#7B61A8" for line in axis.lines)
        for axis in sobek_axes
    )
    assert all(
        not any(
            len(line.get_ydata()) == 2
            and line.get_ydata()[0] == pytest.approx(0.125)
            and line.get_ydata()[-1] == pytest.approx(0.125)
            for line in axis.lines
        )
        for axis in sobek_axes
    )
    assert {text.get_text() for text in figure.texts} >= {
        "Batch scaling",
        "Degree scaling",
    }
    assert figure._suptitle is None
    assert figure.get_figheight() == pytest.approx(
        (plots_module._PAPER_STYLE.height_per_row * 2.55 + 0.55)
        * (1.12 / 1.56)
    )
    for row, label in enumerate(("Batch scaling", "Degree scaling")):
        row_label = next(text for text in figure.texts if text.get_text() == label)
        openeq_position = openeq_axes[row * 3].get_position()
        sobek_position = sobek_axes[row * 3].get_position()
        assert sobek_position.height / openeq_position.height == pytest.approx(
            1.0
        )
        assert row_label.get_position() == pytest.approx(
            (0.025, (openeq_position.y0 + sobek_position.y1) / 2)
        )
    assert not figure.artists
    assert [text.get_text() for text in figure.legends[0].texts] == [
        *_PRIMARY_PROFILE_LABELS,
        "Sobek range",
        "Confirmed OOM",
    ]
    assert figure.legends[0].get_bbox_to_anchor()._bbox.y0 == pytest.approx(
        0.043
    )


def test_generate_memory_prototypes_writes_split_grid(tmp_path: Path) -> None:
    paths = generate_memory_prototypes(
        _two_axis_scaling_records(),
        tmp_path,
        formats=("png",),
        dpi=72,
    )

    assert [path.name for path in paths] == [
        "split_backend_profile_bands.png",
        "split_backend_profile_bands_log_y.png",
    ]
    assert all(path.stat().st_size > 0 for path in paths)


def test_memory_split_grid_supports_log_y_with_fixed_ticks() -> None:
    figure = _memory_split_grid_figure(
        _two_axis_scaling_records(),
        y_scale="log",
    )

    openeq_axes = figure.axes[0::2]
    sobek_axes = figure.axes[1::2]
    assert all(axis.get_yscale() == "log" for axis in figure.axes)
    assert all(
        axis.get_ylim() == pytest.approx((0.0625, 96))
        for axis in openeq_axes
    )
    assert all(
        axis.get_yticks() == pytest.approx([0.5, 2, 16, 64])
        for axis in openeq_axes
    )
    assert all(
        axis.yaxis.get_minorticklocs()
        == pytest.approx([4, 8, 12, 20, 24, 28])
        for axis in openeq_axes
    )
    assert all(
        axis.get_yticks() == pytest.approx([0.25, 1, 4])
        for axis in sobek_axes[:3]
    )
    assert all(
        axis.get_yticks() == pytest.approx([0.25, 0.5, 1, 2])
        for axis in sobek_axes[3:]
    )
    assert [label.get_text() for label in openeq_axes[0].get_yticklabels()] == [
        "512 MiB",
        "2 GiB",
        "16 GiB",
        "64 GiB",
    ]
    assert [label.get_text() for label in sobek_axes[0].get_yticklabels()] == [
        "256 MiB",
        "1 GiB",
        "4 GiB",
    ]
    assert [label.get_text() for label in sobek_axes[3].get_yticklabels()] == [
        "256 MiB",
        "512 MiB",
        "1 GiB",
        "2 GiB",
    ]


def test_generate_scaling_layout_tests_writes_all_combinations(
    tmp_path: Path,
) -> None:
    paths = generate_scaling_layout_tests(
        _two_axis_scaling_records(),
        tmp_path,
        formats=("png",),
        dpi=72,
    )

    assert {path.name for path in paths} == {
        f"{metric}_{columns}_columns_{y_layout}.png"
        for metric in ("memory", "throughput")
        for columns in ("pass", "profile")
        for y_layout in ("matched_y", "independent_y")
    }
    assert all(path.stat().st_size > 0 for path in paths)


@pytest.mark.parametrize("y_scale", ["log", "linear"])
def test_throughput_paired_prototype_pairs_backends_by_profile_color(
    y_scale: str,
) -> None:
    figure = _throughput_paired_figure(
        _two_axis_scaling_records(),
        y_scale=y_scale,
        direct_labels=False,
    )

    assert len(figure.axes) == 6
    assert all(axis.get_xscale() == "log" for axis in figure.axes)
    assert all(axis.get_yscale() == y_scale for axis in figure.axes)
    assert figure.axes[0].get_shared_y_axes().joined(
        figure.axes[0], figure.axes[3]
    )
    assert not figure.axes[0].get_shared_y_axes().joined(
        figure.axes[0], figure.axes[1]
    )
    for axis in figure.axes:
        assert len(axis.lines) == 6
        assert {line.get_color() for line in axis.lines} == {
            "#0072B2",
            "#E69F00",
            "#009E73",
        }
        assert all(line.get_marker() == "None" for line in axis.lines)
        for color in ("#0072B2", "#E69F00", "#009E73"):
            paired = [line for line in axis.lines if line.get_color() == color]
            assert {line.get_linestyle() for line in paired} == {"-", "--"}


def test_throughput_direct_prototype_labels_sobek_endpoints() -> None:
    figure = _throughput_paired_figure(
        _two_axis_scaling_records(),
        y_scale="log",
        direct_labels=True,
    )

    for axis in figure.axes:
        assert {text.get_text() for text in axis.texts} == set(
            _PRIMARY_PROFILE_LABELS
        )


def test_throughput_faceted_prototype_leaves_two_curves_per_panel() -> None:
    figure = _throughput_faceted_figure(
        _two_axis_scaling_records(),
        mode="double_backward",
        y_scale="linear",
    )

    assert len(figure.axes) == 6
    assert [axis.get_title() for axis in figure.axes[:3]] == _PRIMARY_PROFILE_LABELS
    assert all(axis.get_yscale() == "linear" for axis in figure.axes)
    assert all(len(axis.lines) == 2 for axis in figure.axes)
    assert all(
        {line.get_color() for line in axis.lines} == {"#0072B2", "#D55E00"}
        for axis in figure.axes
    )


def test_throughput_profile_pass_grid_combines_degree_and_batch_curves() -> None:
    figure = _throughput_profile_pass_grid_figure(_two_axis_scaling_records())

    assert len(figure.axes) == 9
    assert [axis.get_title() for axis in figure.axes[:3]] == [
        "forward()",
        "backward()",
        "double backward()",
    ]
    assert all(axis.get_ylabel() == "" for axis in figure.axes)
    for row, profile_label in enumerate(_PRIMARY_PROFILE_LABELS):
        for axis in figure.axes[row * 3 : row * 3 + 3]:
            label = next(
                text for text in axis.texts if text.get_text() == profile_label
            )
            assert label.get_position() == pytest.approx((0.97, 0.04))
            assert label.get_fontsize() == pytest.approx(5.8)
    assert all(axis.get_xscale() == "log" for axis in figure.axes)
    assert all(axis.get_yscale() == "log" for axis in figure.axes)
    for axis in figure.axes:
        solid_lines = [line for line in axis.lines if line.get_linestyle() == "-"]
        assert len(solid_lines) == 2
        assert {line.get_color() for line in solid_lines} == {
            "#0072B2",
            "#D55E00",
        }
        degree_sobek = next(
            line
            for line in axis.lines
            if line.get_linestyle() == "--" and line.get_color() == "#0072B2"
        )
        assert all(line.get_marker() == "o" for line in solid_lines)
        assert all(
            line.get_markersize() == pytest.approx(2.2)
            for line in solid_lines
        )
        assert degree_sobek.get_marker() == "o"
        assert degree_sobek.get_markersize() == pytest.approx(1.1)
        assert degree_sobek.get_linewidth() == pytest.approx(0.9)
        assert max(solid_lines[0].get_ydata()) > 1e6
        connector = next(
            line for line in axis.lines if line.get_linestyle() == ":"
        )
        assert connector.get_color() == "#D55E00"
        assert len(axis.patches) == 1
        assert axis.patches[0].get_alpha() == pytest.approx(0.06)
        assert len(axis.collections) == 1
        assert axis.collections[0].get_sizes()[0] == pytest.approx(54)
        assert tuple(axis.collections[0].get_edgecolors()[0][:3]) == pytest.approx(
            (178 / 255, 24 / 255, 43 / 255)
        )
        oom_text = next(text for text in axis.texts if text.get_text() == "OOM")
        assert oom_text.xy == pytest.approx(
            axis.collections[0].get_offsets()[0]
        )
        assert oom_text.get_color() == "#B2182B"
    assert all(
        figure.axes[0].get_shared_y_axes().joined(figure.axes[0], axis)
        for axis in figure.axes[1:]
    )
    assert len(figure.legends) == 1
    legend = figure.legends[0]
    assert [
        text.get_text() for text in legend.texts
    ] == [
        "Sobek, batch",
        "Sobek, degree",
        "OpenEquivariance, batch",
        "Confirmed OOM",
    ]
    assert legend._ncols == 4
    assert all(axis.get_legend() is None for axis in figure.axes)
    figure.canvas.draw()
    figure_width, figure_height = figure.get_size_inches()
    for axis in figure.axes:
        position = axis.get_position()
        assert (position.width * figure_width) / (
            position.height * figure_height
        ) == pytest.approx(2.0)
    renderer = figure.canvas.get_renderer()
    legend_top = legend.get_window_extent(renderer).y1
    tick_label_bottom = min(
        label.get_window_extent(renderer).y0
        for axis in figure.axes[-3:]
        for label in axis.get_xticklabels()
        if label.get_visible() and label.get_text()
    )
    assert legend_top < tick_label_bottom
    assert figure._supxlabel.get_position()[1] == pytest.approx(0.018)
    assert figure._supylabel.get_text() == "Throughput (edges/s)"
    assert figure._supylabel.get_position()[0] == pytest.approx(0.03)


@pytest.mark.parametrize(
    ("y_scale", "expected_label"),
    [
        ("log", "Throughput (edges/s)"),
        ("linear", r"Throughput ($10^6$ edges/s)"),
    ],
)
def test_throughput_profile_pass_grid_supports_independent_y_scales(
    y_scale: str,
    expected_label: str,
) -> None:
    figure = _throughput_profile_pass_grid_figure(
        _two_axis_scaling_records(),
        y_scale=y_scale,
        share_y=False,
    )

    assert all(axis.get_yscale() == y_scale for axis in figure.axes)
    assert not figure.axes[0].get_shared_y_axes().joined(
        figure.axes[0], figure.axes[1]
    )
    assert figure._supylabel.get_text() == expected_label
    assert figure.get_figheight() == pytest.approx(
        (
            plots_module._PAPER_STYLE.height_per_row
            * len(_PRIMARY_PROFILE_LABELS)
            * 0.9
            + 0.25
        )
        * 0.55
    )
    maximum_value = max(
        float(value)
        for axis in figure.axes
        for line in axis.lines
        if line.get_linestyle() in ("-", "--")
        for value in line.get_ydata()
    )
    if y_scale == "linear":
        assert maximum_value < 1_000
        assert all(axis.get_ylim()[0] == pytest.approx(0) for axis in figure.axes)
    else:
        assert maximum_value > 1e6
        assert all(
            gridline.get_alpha() == pytest.approx(0.36)
            for gridline in figure.axes[0].get_xgridlines()
        )
    for axis in figure.axes:
        lower, upper = axis.get_ylim()
        data_upper = axis.dataLim.ymax
        if y_scale == "log":
            occupied_fraction = math.log(data_upper / lower) / math.log(
                upper / lower
            )
        else:
            occupied_fraction = (data_upper - lower) / (upper - lower)
        assert occupied_fraction < 0.9


def test_generate_throughput_prototypes_writes_log_and_linear_families(
    tmp_path: Path,
) -> None:
    paths = generate_throughput_prototypes(
        _two_axis_scaling_records(),
        tmp_path,
        formats=("png",),
        dpi=72,
    )

    assert {path.name for path in paths} == {
        "paired_legend_log_y.png",
        "paired_direct_log_y.png",
        "paired_legend_linear_y.png",
        "paired_direct_linear_y.png",
        *{
            f"faceted_{mode}_{y_scale}_y.png"
            for mode in ("forward", "backward", "double_backward")
            for y_scale in ("log", "linear")
        },
        "paired_3x3_combined_log_y.png",
        "paired_3x3_combined_independent_log_y.png",
        "paired_3x3_combined_independent_linear_y.png",
    }


def test_paper_throughput_ticks_omit_trailing_decimal_zero() -> None:
    figure = _paper_density_figure(
        _primary_density_records(), metric="throughput"
    )
    formatter = figure.axes[3].yaxis.get_major_formatter()

    assert formatter(5.0) == "5"
    assert formatter(2.5) == "2.5"


def test_combined_throughput_stops_at_primary_sobek_endpoint() -> None:
    records = _primary_density_records()
    secondary_records = []
    for record in records:
        if record["status"] == "ok":
            smaller = deepcopy(record)
            smaller["realized_edge_count"] //= 2
            smaller["case"]["workload"]["edge_count"] //= 2
            smaller["case"]["workload"]["graph_count"] = 1
            smaller["realized_edges_per_second"] /= 2
            secondary_records.append(smaller)
            record = deepcopy(record)
            record["case"]["workload"]["graph_count"] = 2
        else:
            record = deepcopy(record)
            record["realized_edge_count"] *= 10
            record["case"]["workload"]["edge_count"] *= 10
        secondary_records.append(deepcopy(record))
    figure = _paper_density_figure(
        records,
        metric="throughput",
        secondary_records=secondary_records,
    )
    endpoint = max(
        record["realized_edge_count"]
        for record in records
        if record["status"] == "ok"
        and record["case"]["implementation"] == "sobek"
    )

    assert all(axis.get_xlim()[1] == pytest.approx(endpoint) for axis in figure.axes)
    assert not figure.legends
    assert [text.get_text() for text in figure.axes[0].get_legend().texts] == [
        "sobek",
        "oeq",
        "degree",
        "graph count",
    ]
    for index, axis in enumerate(figure.axes):
        angular_order = index % 3 + 1
        mode = "forward" if index < 3 else "backward"
        expected_oom_x = min(
            record["realized_edge_count"]
            for record in records
            if record["status"] == "oom"
            and record["L_max"] == angular_order
            and record["case"]["mode"] == mode
        )
        boundary = next(
            line
            for line in axis.lines
            if line.get_linestyle() == ":"
            and line.get_xdata()[0] == line.get_xdata()[-1]
        )
        oom_connector = next(
            line
            for line in axis.lines
            if line.get_linestyle() == ":"
            and line.get_xdata()[0] != line.get_xdata()[-1]
        )
        batch_sobek = next(
            line
            for line in axis.lines
            if line.get_linestyle() == "--" and line.get_color() == "#0072B2"
        )
        radius_openeq = next(
            line
            for line in axis.lines
            if line.get_linestyle() == "-" and line.get_color() == "#D55E00"
        )
        assert not any(
            line.get_linestyle() == "--" and line.get_color() == "#D55E00"
            for line in axis.lines
        )
        cross_x, cross_y = axis.collections[-1].get_offsets()[0]

        assert cross_x == pytest.approx(boundary.get_xdata()[0])
        assert cross_x == pytest.approx(expected_oom_x)
        assert cross_y == pytest.approx(radius_openeq.get_ydata()[-1])
        assert len(batch_sobek.get_xdata()) == 1
        oom_text = next(text for text in axis.texts if text.get_text() == "OOM")
        assert oom_text.get_position()[0] == pytest.approx(
            boundary.get_xdata()[0] * 1.25
        )
        assert oom_text.get_position()[1] == pytest.approx(0.075)
        band = axis.patches[-1]
        assert band.get_x() == pytest.approx(radius_openeq.get_xdata()[-1])
        assert band.get_x() + band.get_width() == pytest.approx(
            boundary.get_xdata()[0]
        )
        assert band.get_alpha() == pytest.approx(0.06)
        assert oom_connector.get_xdata()[0] == pytest.approx(band.get_x())
        assert oom_connector.get_xdata()[-1] == pytest.approx(cross_x)
        assert all(y == pytest.approx(cross_y) for y in oom_connector.get_ydata())


def test_capacity_latex_table_preserves_profiles_and_missing_passes() -> None:
    records = []
    for implementation in ("sobek", "openeq"):
        forward = _record(implementation, "forward", throughput=True)
        forward["irreps_in"] = "32x0e + 16x1o"
        forward["backend"] = implementation
        forward["pass_type"] = "forward"
        forward["graph_count"] = 2
        forward["maximum_graph_count"] = 2
        forward["N_w"] = 2_304
        forward["peak_allocated_bytes"] = (
            2 * 2**30 if implementation == "sobek" else 4 * 2**30
        )
        forward["realized_edges_per_second"] = (
            8_000_000.0 if implementation == "sobek" else 2_000_000.0
        )
        if implementation == "openeq":
            forward["capacity_censored"] = True
        records.append(forward)
    missing_backward = _record("sobek", "forward", throughput=True)
    missing_backward["irreps_in"] = "64x0e + 32x1o + 32x2e"
    missing_backward["backend"] = "sobek"
    missing_backward["pass_type"] = "forward"
    missing_backward["graph_count"] = 2
    missing_backward["maximum_graph_count"] = 2
    missing_backward["N_w"] = 20_736
    missing_backward["realized_edges_per_second"] = 3_000_000.0
    records.append(missing_backward)
    missing_backward = deepcopy(missing_backward)
    missing_backward["backend"] = "openeq"
    missing_backward["case"]["implementation"] = "openeq"
    missing_backward["realized_edges_per_second"] = 1_000_000.0
    records.append(missing_backward)

    latex = generate_capacity_latex_table(records)

    assert r"\textbf{M32}" not in latex
    assert "$32/16$" in latex
    assert "2,304" in latex
    assert r"\specialrule{0.25pt}{2pt}{2pt}" in latex
    assert "8.0 | 2.0" in latex
    assert "2.0 | 4.0" in latex
    assert "Peak GiB is peak allocated CUDA memory" in latex
    assert "S $|$ oeq" in latex
    assert r"2$^\dagger$" in latex
    assert "confirmed lower bound" not in latex
    assert "unavailable measurements" not in latex
    assert r"\cellcolor{sobekblue!22}\textbf{4.00$\times$}" in latex
    assert "$64/32/32$" in latex
    assert "-- | --" in latex
    assert "Ratio shading" not in latex
    assert r"\texttt{double backward()}" not in latex


def test_capacity_latex_table_double_backward_is_opt_in() -> None:
    records = []
    for mode in ("forward", "double_backward"):
        for implementation in ("sobek", "openeq"):
            record = _record(implementation, mode, throughput=True)
            record["irreps_in"] = "32x0e + 16x1o"
            record["backend"] = implementation
            record["pass_type"] = mode
            record["graph_count"] = 2
            record["maximum_graph_count"] = 2
            record["N_w"] = 2_304
            record["realized_edges_per_second"] = (
                8_000_000.0 if implementation == "sobek" else 2_000_000.0
            )
            records.append(record)

    default_latex = generate_capacity_latex_table(records)
    latex = generate_capacity_latex_table(
        records,
        include_double_backward=True,
    )

    assert r"\texttt{double backward()}" not in default_latex
    assert r"\texttt{double backward()}" in latex
    assert r"\resizebox{\linewidth}{!}{%" in latex
    assert r"\cmidrule(lr){11-14}" in latex


def test_capacity_latex_table_labels_native_uvu_results() -> None:
    records = []
    for implementation in ("sobek", "openeq"):
        record = _record(implementation, "forward", throughput=True)
        record["connection_mode"] = "uvu"
        record["maximum_graph_count"] = 2
        records.append(record)

    latex = generate_capacity_latex_table(records)

    assert r"Native channelwise \texttt{uvu} capacity-matched results" in latex
    assert r"\label{tab:uvu_capacity_matched}" in latex


def test_capacity_latex_table_bolds_primary_scaling_profiles() -> None:
    records = []
    for implementation in ("sobek", "openeq"):
        record = _record(implementation, "forward", throughput=True)
        record["connection_mode"] = "uvw"
        record["irreps_in"] = "128x0e + 64x1o"
        record["maximum_graph_count"] = 2
        records.append(record)

    latex = generate_capacity_latex_table(records)

    assert r"\textbf{128/64}" in latex
    assert "Bold profiles are those used in the scaling-law figures" in latex


def test_capacity_latex_table_can_require_complete_memory() -> None:
    records = []
    for mode in ("forward", "backward"):
        for implementation in ("sobek", "openeq"):
            record = _record(implementation, mode, throughput=True)
            record["irreps_in"] = "32x0e + 16x1o"
            record["backend"] = implementation
            record["pass_type"] = mode
            record["graph_count"] = 2
            record["maximum_graph_count"] = 2
            record["N_w"] = 2_304
            record["realized_edges_per_second"] = 1_000_000.0
            record["memory"] = {"peak_allocated_bytes": 2 * 2**30}
            records.append(record)

    latex = generate_capacity_latex_table(records, require_memory=True)

    assert "2.0 | 2.0" in latex
    records[-1]["memory"] = None
    with pytest.raises(ValueError, match="requires peak allocated memory"):
        generate_capacity_latex_table(records, require_memory=True)


def test_capacity_table_cli_writes_latex(tmp_path: Path, capsys) -> None:
    artifact = tmp_path / "artifact.jsonl"
    records = [
        _record(implementation, "forward", throughput=True)
        for implementation in ("sobek", "openeq")
    ]
    records[0]["case"]["workload"]["graph_count"] = 2
    records[0]["maximum_graph_count"] = 2
    artifact.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    output = tmp_path / "generated" / "capacity.tex"

    assert (
        main(
            [
                str(artifact),
                "--capacity-table",
                str(output),
                "--include-double-backward",
            ]
        )
        == 0
    )
    assert output.exists()
    latex = output.read_text(encoding="utf-8")
    assert r"\begin{table}[!htbp]" in latex
    assert r"\texttt{double backward()}" in latex
    assert str(output) in capsys.readouterr().out


def test_capacity_table_cli_can_require_memory(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.jsonl"
    records = []
    for mode in ("forward", "backward"):
        for implementation in ("sobek", "openeq"):
            record = _record(implementation, mode, throughput=True)
            record["maximum_graph_count"] = 2
            record["case"]["workload"]["graph_count"] = 2
            record["peak_allocated_bytes"] = 2**30
            records.append(record)
    artifact.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    assert (
        main(
            [
                str(artifact),
                "--capacity-table",
                str(tmp_path / "capacity.tex"),
                "--require-capacity-memory",
            ]
        )
        == 0
    )


def test_density_summary_latex_table_uses_last_common_points() -> None:
    latex = generate_density_summary_latex_table(_primary_density_records())

    assert r"\label{tab:density_summary}" in latex
    assert "$256/128$" in latex
    assert "147,456" in latex
    assert r"\texttt{forward()}" in latex
    assert r"\texttt{backward()}" in latex
    assert r"\scinum{8.2}{3}" in latex
    assert r"\scinum{1.6}{4}" in latex
    assert r"\cellcolor{sobekblue!8}\textbf{1.00$\times$}" in latex


def test_density_summary_table_cli_writes_latex(tmp_path: Path, capsys) -> None:
    artifact = tmp_path / "density.jsonl"
    artifact.write_text(
        "".join(
            json.dumps(record) + "\n"
            for record in _primary_density_records()
        ),
        encoding="utf-8",
    )
    output = tmp_path / "generated" / "density_summary.tex"

    assert (
        main(
            [
                str(artifact),
                "--density-summary-table",
                str(output),
            ]
        )
        == 0
    )
    assert r"\label{tab:density_summary}" in output.read_text(encoding="utf-8")
    assert str(output) in capsys.readouterr().out


def test_current_plot_cli_writes_figures_in_place(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    current_best = tmp_path / "current_best"
    current_best.mkdir()
    batch = _curve_record("sobek", "forward", 2_048)
    batch["curve_kind"] = "batch"
    batch["case"]["workload"]["node_irreps"] = "128x0e + 64x1o"
    density = _curve_record("sobek", "forward", 8_192)
    density["curve_kind"] = "density"
    density["case"]["workload"]["nodes_per_graph"] = 2_048
    density["case"]["workload"]["node_irreps"] = "128x0e + 64x1o"
    density_db = deepcopy(density)
    density_db["case"]["mode"] = "double_backward"
    (current_best / "batch.jsonl").write_text(
        json.dumps(batch) + "\n", encoding="utf-8"
    )
    (current_best / "density.jsonl").write_text(
        json.dumps(density) + "\n" + json.dumps(density_db) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(plots_module, "CURRENT_BEST", current_best)

    assert main(["--current", "--formats", "png", "--dpi", "72"]) == 0

    assert {path.name for path in current_best.glob("*.png")} == {
        "density_peak_memory.png",
        "density_peak_memory_logy.png",
        "density_peak_memory_db.png",
        "density_peak_memory_db_logy.png",
        "density_throughput.png",
        "density_throughput_db.png",
    }
    assert "current_best" in capsys.readouterr().out


def test_paper_density_layout_uses_profile_columns_and_linear_y() -> None:
    records = _primary_density_records()

    throughput = _paper_density_figure(records, metric="throughput")
    memory = _paper_density_figure(
        records,
        metric="memory",
        gpu_memory_gib=32.0,
    )

    assert len(throughput.axes) == 6
    assert all(axis.get_title() == "" for axis in throughput.axes)
    assert [
        next(
            text.get_text()
            for text in axis.texts
            if text.get_text() in _PRIMARY_PROFILE_LABELS
        )
        for axis in throughput.axes[:3]
    ] == _PRIMARY_PROFILE_LABELS
    assert all(axis.get_xscale() == "log" for axis in throughput.axes)
    assert all(axis.get_yscale() == "linear" for axis in throughput.axes)
    assert all(axis.get_ylim()[0] < 0.0 for axis in throughput.axes)
    assert all(axis.get_yscale() == "linear" for axis in memory.axes)
    assert all(axis.get_ylim()[0] == pytest.approx(-0.75) for axis in memory.axes)
    assert len({axis.get_ylim()[1] for axis in throughput.axes[:3]}) == 3
    assert throughput.axes[3].get_ylabel() == "backward()"
    assert not throughput.legends
    assert [text.get_text() for text in memory.axes[0].get_legend().texts] == [
        "sobek",
        "oeq",
        r"$M_W$",
    ]


def test_generate_paper_plots_writes_density_figure_pair(
    tmp_path: Path,
) -> None:
    records = _two_axis_scaling_records()
    paths = generate_paper_plots(
        records,
        tmp_path,
        formats=("png",),
        dpi=72,
    )

    assert {path.name for path in paths} == {
        "density_peak_memory.png",
        "density_peak_memory_logy.png",
        "density_throughput.png",
    }
    assert all(path.stat().st_size > 0 for path in paths)


def test_generate_paper_plots_writes_double_backward_variants(
    tmp_path: Path,
) -> None:
    records = _two_axis_scaling_records()
    paths = generate_paper_plots(
        records,
        tmp_path,
        formats=("png",),
        dpi=72,
        include_double_backward=True,
    )

    assert {path.name for path in paths} == {
        "density_peak_memory_db.png",
        "density_peak_memory_db_logy.png",
        "density_throughput_db.png",
    }
    assert all(path.stat().st_size > 0 for path in paths)


def test_generate_paper_plots_merges_double_backward_into_throughput(
    tmp_path: Path,
    monkeypatch,
) -> None:
    records = _two_axis_scaling_records()

    captured = []
    captured_memory = []
    original = plots_module._throughput_profile_pass_grid_figure
    original_memory = plots_module._memory_split_grid_figure

    def capture_modes(records, **kwargs):
        captured.append(
            ({record["case"]["mode"] for record in records}, kwargs)
        )
        return original(records, **kwargs)

    monkeypatch.setattr(
        plots_module,
        "_throughput_profile_pass_grid_figure",
        capture_modes,
    )

    def capture_memory_modes(records, **kwargs):
        captured_memory.append(
            ({record["case"]["mode"] for record in records}, kwargs)
        )
        return original_memory(records, **kwargs)

    monkeypatch.setattr(
        plots_module,
        "_memory_split_grid_figure",
        capture_memory_modes,
    )
    paths = generate_paper_plots(
        records,
        tmp_path,
        formats=("png",),
        dpi=72,
        merge_double_backward=True,
    )

    assert {path.name for path in paths} == {
        "density_peak_memory.png",
        "density_peak_memory_logy.png",
        "density_throughput.png",
    }
    assert all(path.stat().st_size > 0 for path in paths)
    assert captured == [
        (
            {"forward", "backward", "double_backward"},
            {"y_scale": "log", "share_y": False},
        )
    ]
    assert captured_memory == [
        (
            {"forward", "backward", "double_backward"},
            {"gpu_memory_gib": 32.0, "y_scale": "linear"},
        ),
        (
            {"forward", "backward", "double_backward"},
            {"gpu_memory_gib": 32.0, "y_scale": "log"},
        ),
    ]


def test_paper_density_layout_includes_available_double_backward() -> None:
    records = _primary_density_records()
    double_backward = []
    for record in records:
        if record["case"]["mode"] != "backward":
            continue
        record = deepcopy(record)
        record["case"]["mode"] = "double_backward"
        double_backward.append(record)

    figure = _paper_density_figure(
        records + double_backward,
        metric="throughput",
    )

    assert len(figure.axes) == 9
    assert figure.axes[0].get_ylabel() == "forward()"
    assert figure.axes[3].get_ylabel() == "backward()"
    assert figure.axes[6].get_ylabel() == "double backward()"


def test_paper_layout_uses_inset_legend_and_profile_labels() -> None:
    records = _primary_density_records()
    figure = _paper_density_figure(
        records,
        metric="throughput",
        secondary_records=records,
    )

    assert not figure.legends
    assert [text.get_text() for text in figure.axes[0].get_legend().texts] == [
        "sobek",
        "oeq",
        "degree",
        "graph count",
    ]
    assert figure._supxlabel.get_text() == "Directed edges"
    assert figure._supylabel.get_text() == "Throughput (M edges/s)"
    assert figure.axes[0].get_ylabel() == "forward()"
    assert figure.axes[3].get_ylabel() == "backward()"
    assert all(axis.get_xlabel() == "" for axis in figure.axes)
    assert all(
        axis.get_ylim()[0] == pytest.approx(-axis.get_ylim()[1] * 0.025)
        for axis in figure.axes
    )
    assert all(
        line.get_markevery() == 1
        for axis in figure.axes
        for line in axis.lines
        if line.get_marker() == "o"
    )
    assert all(axis.get_title() == "" for axis in figure.axes)
    for index, axis in enumerate(figure.axes):
        angular_order = index % 3 + 1
        assert _PRIMARY_PROFILE_LABELS[angular_order - 1] in [
            text.get_text() for text in axis.texts
        ]
        oom_text = next(
            text for text in axis.texts if text.get_text() == "OOM"
        )
        assert oom_text.get_position()[1] == pytest.approx(0.075)

    memory = _paper_density_figure(
        records,
        metric="memory",
    )
    assert memory._supxlabel.get_text() == "Directed edges"
    assert memory._supylabel.get_text() == "Peak allocated (GiB)"
    assert memory.axes[0].get_ylabel() == "forward()"
    assert memory.axes[3].get_ylabel() == "backward()"
    assert all(axis.get_ylim()[0] == pytest.approx(-0.75) for axis in memory.axes)
    assert not memory.legends
    assert [text.get_text() for text in memory.axes[0].get_legend().texts] == [
        "sobek",
        "oeq",
        r"$M_W$",
    ]
    first_memory_axis = memory.axes[0]
    openeq_line = next(
        line
        for line in first_memory_axis.lines
        if line.get_linestyle() == "-" and line.get_color() == "#D55E00"
    )
    oom_boundary = next(
        line
        for line in first_memory_axis.lines
        if line.get_linestyle() == ":"
        and line.get_xdata()[0] == line.get_xdata()[-1]
    )
    oom_connector = next(
        line
        for line in first_memory_axis.lines
        if line.get_linestyle() == ":"
        and len(line.get_ydata()) == 2
        and line.get_ydata()[0] == line.get_ydata()[-1]
    )
    cross_x, cross_y = first_memory_axis.collections[-1].get_offsets()[0]
    assert cross_x == pytest.approx(oom_boundary.get_xdata()[0])
    assert cross_y == pytest.approx(openeq_line.get_ydata()[-1])
    assert oom_connector.get_xdata()[0] == pytest.approx(
        openeq_line.get_xdata()[-1]
    )
    assert oom_connector.get_xdata()[-1] == pytest.approx(cross_x)
    assert "OOM" in [text.get_text() for text in first_memory_axis.texts]
    memory_oom_text = next(
        text
        for text in first_memory_axis.texts
        if text.get_text() == "OOM"
    )
    assert memory_oom_text.get_position()[1] == pytest.approx(0.075)


def test_paper_cli_includes_optional_batch_artifact(
    tmp_path: Path,
    monkeypatch,
) -> None:
    current_best = tmp_path / "current_best"
    current_best.mkdir()
    paper_figures = tmp_path / "paper" / "figures"
    density = _curve_record("sobek", "forward", 8_192)
    density["curve_kind"] = "density"
    batch = _curve_record("sobek", "forward", 16_384)
    batch["curve_kind"] = "batch"
    (current_best / "density.jsonl").write_text(
        json.dumps(density) + "\n",
        encoding="utf-8",
    )
    (current_best / "batch.jsonl").write_text(
        json.dumps(batch) + "\n",
        encoding="utf-8",
    )
    captured = {}

    def capture(records, output_dir, **kwargs):
        captured["records"] = records
        captured["output_dir"] = output_dir
        return []

    monkeypatch.setattr(plots_module, "CURRENT_BEST", current_best)
    monkeypatch.setattr(plots_module, "PAPER_FIGURES", paper_figures)
    monkeypatch.setattr(plots_module, "generate_paper_plots", capture)

    assert main(["--paper", "--formats", "png", "--dpi", "72"]) == 0
    assert {record["curve_kind"] for record in captured["records"]} == {
        "density",
        "batch",
    }
    assert captured["output_dir"] == paper_figures
