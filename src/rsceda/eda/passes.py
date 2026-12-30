"""Composable post-routing optimization and audit passes for 3D Redstone EDA flows."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from rsceda.eda.glass_opt import GlassOptStats, optimize_glass_supports
from rsceda.hdl.abutment import DensityReport, measure_occupancy
from rsceda.hdl.module import Module
from rsceda.sim.types import Vec3


@dataclass
class PostOptContext:
    """Shared metadata and metrics passed across post-routing optimization passes."""

    protected_glass: set[Vec3] = field(default_factory=set)
    segment_map: dict[Vec3, tuple[str, int]] = field(default_factory=dict)
    metrics: dict[str, object] = field(default_factory=dict)


class PostOptPass(Protocol):
    """Protocol for an in-place post-routing optimization or audit pass."""

    name: str

    def __call__(self, module: Module, ctx: PostOptContext) -> None: ...


@dataclass(frozen=True)
class GlassOptPass:
    """Prune orphan GLASS supports and downgrade electrically safe GLASS to SOLID."""

    name: str = "glass_opt"

    def __call__(self, module: Module, ctx: PostOptContext) -> None:
        stats: GlassOptStats = optimize_glass_supports(
            module,
            protected_glass=ctx.protected_glass or None,
            segment_map=ctx.segment_map or None,
        )
        ctx.metrics[self.name] = stats


@dataclass(frozen=True)
class DensityAuditPass:
    """Measure bounding-box volume, block count, glass count, and voxel occupancy."""

    name: str = "density_audit"

    def __call__(self, module: Module, ctx: PostOptContext) -> None:
        report: DensityReport = measure_occupancy(module)
        ctx.metrics[self.name] = report


__all__ = [
    "DensityAuditPass",
    "GlassOptPass",
    "PostOptContext",
    "PostOptPass",
]
