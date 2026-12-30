"""Adaptive margin retry, 3D macro routing, post-processing, and density audit flow."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from rsceda.eda.config import MacroFlowConfig, MarginSpec
from rsceda.eda.macro_router import MacroNet, route_macros_3d
from rsceda.eda.passes import PostOptContext
from rsceda.hdl.abutment import DensityReport, measure_occupancy
from rsceda.hdl.module import Module
from rsceda.sim.types import Vec3


@dataclass(frozen=True)
class MacroFlowResult:
    """Outcome of a ``run_macro_flow`` macro-routing and post-optimization run."""

    success: bool
    module: Module
    margin: MarginSpec | None
    iterations: int
    total_wire_blocks: int
    failed_nets: list[str]
    crosstalk_issues: int
    box_size: Vec3
    density: DensityReport
    metrics: dict[str, object] = field(default_factory=dict)


def run_macro_flow(
    base_module: Module,
    nets: Sequence[MacroNet],
    *,
    config: MacroFlowConfig | None = None,
    keepout: set[Vec3] | None = None,
) -> MacroFlowResult:
    """Route ``nets`` over ``base_module`` using clean clone-and-retry margins and passes.

    ``base_module`` is never mutated. Each margin trial clones ``base_module`` so
    inserted pin-isolation or pitch-stagger repeaters from failed attempts never leak
    into subsequent retries.
    """
    cfg = config if config is not None else MacroFlowConfig.dense()
    if cfg.placer != "manual":
        raise ValueError(
            f"Unsupported macro placer {cfg.placer!r} in run_macro_flow (expected 'manual')"
        )
    if cfg.route.strategy != "pathfinder_3d":
        raise ValueError(
            f"Unsupported macro routing strategy {cfg.route.strategy!r} "
            "(expected 'pathfinder_3d')"
        )
    if not cfg.margin_schedule:
        raise ValueError("MacroFlowConfig.margin_schedule must contain at least one margin")

    if not nets:
        trial = base_module.clone()
        ctx = PostOptContext(protected_glass=set(trial._blocks.keys()))
        for opt_pass in cfg.effective_post_passes():
            opt_pass(trial, ctx)
        if cfg.verify_crosstalk:
            trial.to_world(validate=True, verify_crosstalk=True)
        density = ctx.metrics.get("density_audit")
        if not isinstance(density, DensityReport):
            density = measure_occupancy(trial)
        return MacroFlowResult(
            success=True,
            module=trial,
            margin=None,
            iterations=0,
            total_wire_blocks=0,
            failed_nets=[],
            crosstalk_issues=0,
            box_size=density.size,
            density=density,
            metrics=dict(ctx.metrics),
        )

    last_res = None
    for margin in cfg.margin_schedule:
        mx, my, mz, bottom = margin
        trial = base_module.clone()
        ctx = PostOptContext()
        res = route_macros_3d(
            trial,
            nets,
            margin_x=mx,
            margin_y=my,
            margin_z=mz,
            margin_y_bottom=bottom,
            max_iters=cfg.route.max_iters,
            max_expansions=cfg.route.max_expansions,
            optimize_glass=False,
            extra_reserved_air=keepout,
            driver_pin_only=cfg.route.driver_pin_only,
            repair_congestion=cfg.route.repair_congestion,
            post_context=ctx,
        )
        last_res = res
        if not res.success:
            continue

        for opt_pass in cfg.effective_post_passes():
            opt_pass(trial, ctx)
        if cfg.verify_crosstalk:
            trial.to_world(validate=True, verify_crosstalk=True)

        density = ctx.metrics.get("density_audit")
        if not isinstance(density, DensityReport):
            density = measure_occupancy(trial)
        return MacroFlowResult(
            success=True,
            module=trial,
            margin=margin,
            iterations=res.iterations,
            total_wire_blocks=res.total_wire_blocks,
            failed_nets=[],
            crosstalk_issues=0,
            box_size=res.box_size,
            density=density,
            metrics=dict(ctx.metrics),
        )

    assert last_res is not None
    fallback = base_module.clone()
    return MacroFlowResult(
        success=False,
        module=fallback,
        margin=None,
        iterations=last_res.iterations,
        total_wire_blocks=last_res.total_wire_blocks,
        failed_nets=list(last_res.failed_nets),
        crosstalk_issues=last_res.crosstalk_issues,
        box_size=last_res.box_size,
        density=measure_occupancy(fallback),
        metrics={},
    )


__all__ = [
    "MacroFlowResult",
    "run_macro_flow",
]
