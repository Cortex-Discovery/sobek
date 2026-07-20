"""Resolve source-kernel ownership shared by UVW derivative generators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from sobek.kernels.uvw.spec import (
    ReceiverGroup,
    SourceInputGroup,
    source_input_groups,
    uvw_shape,
)


SourceExecutor = Literal["warp", "subwarp", "cta_shared"]


@dataclass(frozen=True)
class LaunchGeometry:
    blocks_per_sm: int
    threads: int


@dataclass(frozen=True)
class SourceInputPlan:
    channel_tile: int
    edge_width: int
    executor: SourceExecutor
    reassociate_angular: bool
    common_phi_loop: bool


@dataclass(frozen=True)
class SourceArchitecture:
    low_dim_channel_tile: int
    subwarp_max_dim: int
    high_dim_subwarp_width: int
    reassociate_angular: bool
    uniform_subgroups: bool
    cta_shared: bool

    @classmethod
    def resolve(
        cls,
        groups: tuple[ReceiverGroup, ...],
        phi_dim: int,
    ) -> SourceArchitecture:
        shape = uvw_shape(groups)
        if shape.group_count == 2:
            low_dim_channel_tile = 32
        elif shape.group_count == 4 and len(shape.input_multiplicities) > 1:
            low_dim_channel_tile = 16
        else:
            low_dim_channel_tile = 4

        subwarp_max_dim = (
            3
            if shape.group_count == 4 and low_dim_channel_tile == 16
            else 0
        )
        high_dim_subwarp_width = 8 if subwarp_max_dim == 3 else 0
        uniform_subgroups = (
            shape.group_count == 4
            and len(shape.input_multiplicities) == 1
        )
        reassociate_angular = any(
            (
                uniform_subgroups
                and min(
                    input_group.in_channels,
                    cls.channel_tile(
                        input_group.dim_in, low_dim_channel_tile
                    ),
                )
                == 4
            )
            or (
                input_group.dim_in <= subwarp_max_dim
                and min(
                    input_group.in_channels,
                    cls.channel_tile(
                        input_group.dim_in, low_dim_channel_tile
                    ),
                )
                == 16
            )
            or (
                input_group.dim_in > 3
                and high_dim_subwarp_width != 0
                and min(
                    input_group.in_channels,
                    cls.channel_tile(
                        input_group.dim_in, low_dim_channel_tile
                    ),
                )
                == 4
            )
            for input_group in source_input_groups(groups)
        )
        cta_shared = (
            reassociate_angular
            and uniform_subgroups
            and cls.cta_shared_bytes(groups, phi_dim) <= 24 * 1024
            and all(
                input_group.in_channels % 32 == 0
                for input_group in source_input_groups(groups)
            )
        )
        return cls(
            low_dim_channel_tile=low_dim_channel_tile,
            subwarp_max_dim=subwarp_max_dim,
            high_dim_subwarp_width=high_dim_subwarp_width,
            reassociate_angular=reassociate_angular,
            uniform_subgroups=uniform_subgroups,
            cta_shared=cta_shared,
        )

    @staticmethod
    def angular_work(
        groups: tuple[ReceiverGroup, ...],
        phi_dim: int,
    ) -> tuple[int, int]:
        shape = uvw_shape(groups)
        direct = phi_dim * shape.angular_matrix_entries
        reassociated = (
            phi_dim * shape.angular_output_states
            + shape.angular_matrix_entries
        )
        return direct, reassociated

    @staticmethod
    def cta_shared_bytes(
        groups: tuple[ReceiverGroup, ...],
        phi_dim: int,
    ) -> int:
        max_angular_entries = max(
            input_shape.angular_matrix_entries
            for input_shape in uvw_shape(groups).source_inputs
        )
        return 4 * 32 * (phi_dim + max_angular_entries) + 8 * 32

    @staticmethod
    def channel_tile(dim_in: int, low_dim_tile: int = 4) -> int:
        if dim_in <= 3:
            return low_dim_tile
        if dim_in <= 7:
            return 4
        return 1

    def input_plan(self, input_group: SourceInputGroup) -> SourceInputPlan:
        channel_tile = min(
            input_group.in_channels,
            self.channel_tile(
                input_group.dim_in,
                self.low_dim_channel_tile,
            ),
        )
        edge_width = 0
        if self.uniform_subgroups and channel_tile == 4:
            edge_width = 8
        elif (
            input_group.dim_in <= self.subwarp_max_dim
            and channel_tile == 16
        ):
            edge_width = 8
        elif input_group.dim_in > 3 and channel_tile == 4:
            edge_width = self.high_dim_subwarp_width

        if edge_width and self.reassociate_angular:
            executor: SourceExecutor = (
                "cta_shared" if self.cta_shared else "subwarp"
            )
            common_phi_loop = self.uniform_subgroups or (
                input_group.dim_in > 3
                and channel_tile == 4
                and edge_width == 8
            )
        else:
            executor = "warp"
            edge_width = 32
            common_phi_loop = False
        return SourceInputPlan(
            channel_tile=channel_tile,
            edge_width=edge_width,
            executor=executor,
            reassociate_angular=self.reassociate_angular,
            common_phi_loop=common_phi_loop,
        )

    def input_plans(
        self,
        groups: tuple[ReceiverGroup, ...],
    ) -> tuple[SourceInputPlan, ...]:
        return tuple(
            self.input_plan(input_group)
            for input_group in source_input_groups(groups)
        )

    @staticmethod
    def launch_for(
        source_inputs: tuple[SourceInputPlan, ...],
    ) -> LaunchGeometry:
        wide_subwarp = any(
            plan.executor != "warp"
            and plan.channel_tile == 16
            and plan.edge_width == 8
            for plan in source_inputs
        )
        return LaunchGeometry(8, 128) if wide_subwarp else LaunchGeometry(4, 256)

    @property
    def double_backward_uses_subwarps(self) -> bool:
        return (
            self.subwarp_max_dim == 3
            and self.high_dim_subwarp_width == 8
            and self.reassociate_angular
        )


__all__ = ["LaunchGeometry", "SourceArchitecture", "SourceInputPlan"]
