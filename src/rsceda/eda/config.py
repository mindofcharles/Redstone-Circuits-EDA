"""Structured immutable configuration objects for 3D Redstone EDA synthesis flows."""

from __future__ import annotations

from dataclasses import dataclass

from rsceda.eda.passes import GlassOptPass, PostOptPass

MarginSpec = tuple[int, int, int, int]

DEFAULT_MACRO_MARGINS: tuple[MarginSpec, ...] = (
    (0, 0, 0, 1),
    (1, 0, 0, 1),
    (2, 1, 1, 2),
    (3, 2, 2, 2),
    (4, 1, 2, 2),
)

DEFAULT_AUTO_MACRO_MARGINS: tuple[MarginSpec, ...] = (
    (2, 2, 2, 2),
    (3, 2, 3, 2),
    (4, 3, 4, 2),
)


def _resolve_post_passes(
    optimize_glass: bool,
    post_passes: tuple[PostOptPass, ...],
) -> tuple[PostOptPass, ...]:
    passes: list[PostOptPass] = []
    has_glass = any(isinstance(p, GlassOptPass) for p in post_passes)
    if optimize_glass and not has_glass:
        passes.append(GlassOptPass())
    passes.extend(post_passes)
    return tuple(passes)


@dataclass(frozen=True)
class PlaceConfig:
    """Placement parameters for 3D standard-cell simulated annealing."""

    io_layout: str = "free_6face"
    sa_steps: int = 750
    spread_weight: float = 3.5
    min_cell_gap_x: int = 0
    min_cell_gap_z: int = 0
    seed: int = 42


@dataclass(frozen=True)
class RouteConfig:
    """Routing parameters for 3D PathFinder negotiated-congestion wiring."""

    strategy: str = "pathfinder_3d"
    max_iters: int = 120
    max_expansions: int = 200_000
    driver_pin_only: bool = True
    repair_congestion: bool = True


@dataclass(frozen=True)
class CellFlowConfig:
    """End-to-end configuration for standard-cell 3D synthesis (``compile_netlist_3d``)."""

    box: tuple[int, int, int] | None = None
    place: PlaceConfig = PlaceConfig()
    route: RouteConfig = RouteConfig(
        max_iters=55,
        max_expansions=55_000,
        driver_pin_only=False,
        repair_congestion=False,
    )
    max_attempts: int = 12
    tighten: bool = False
    tighten_rounds: int = 3
    optimize_glass: bool = True
    post_passes: tuple[PostOptPass, ...] = ()

    def effective_post_passes(self) -> tuple[PostOptPass, ...]:
        """Return ordered post-routing passes including default glass optimization."""
        return _resolve_post_passes(self.optimize_glass, self.post_passes)

    @classmethod
    def dense(
        cls,
        *,
        box: tuple[int, int, int] | None = None,
        tighten: bool = True,
        tighten_rounds: int = 3,
        seed: int = 42,
    ) -> CellFlowConfig:
        """Preset tuned for compact bounding volume with post-route tightening."""
        return cls(
            box=box,
            place=PlaceConfig(seed=seed),
            tighten=tighten,
            tighten_rounds=tighten_rounds,
        )

    @classmethod
    def fast(
        cls,
        *,
        box: tuple[int, int, int] | None = None,
        seed: int = 42,
    ) -> CellFlowConfig:
        """Preset tuned for quick iteration and unit verification."""
        return cls(
            box=box,
            place=PlaceConfig(sa_steps=350, seed=seed),
            route=RouteConfig(
                max_iters=35,
                max_expansions=35_000,
                driver_pin_only=False,
                repair_congestion=False,
            ),
            max_attempts=8,
            tighten=False,
            tighten_rounds=0,
        )


@dataclass(frozen=True)
class MacroFlowConfig:
    """End-to-end configuration for hierarchical 3D macro assembly and routing."""

    placer: str = "manual"
    macro_gap: tuple[int, int, int] = (5, 3, 5)
    margin_schedule: tuple[MarginSpec, ...] = DEFAULT_MACRO_MARGINS
    route: RouteConfig = RouteConfig()
    optimize_glass: bool = True
    verify_crosstalk: bool = True
    post_passes: tuple[PostOptPass, ...] = ()

    def effective_post_passes(self) -> tuple[PostOptPass, ...]:
        """Return ordered post-routing passes including default glass optimization."""
        return _resolve_post_passes(self.optimize_glass, self.post_passes)

    @classmethod
    def dense(
        cls,
        *,
        margin_schedule: tuple[MarginSpec, ...] = DEFAULT_MACRO_MARGINS,
        max_iters: int = 120,
        max_expansions: int = 200_000,
        post_passes: tuple[PostOptPass, ...] = (),
    ) -> MacroFlowConfig:
        """Default high-density macro flow starting from tight routing margins."""
        return cls(
            margin_schedule=margin_schedule,
            route=RouteConfig(
                max_iters=max_iters,
                max_expansions=max_expansions,
                driver_pin_only=True,
                repair_congestion=True,
            ),
            optimize_glass=True,
            verify_crosstalk=True,
            post_passes=post_passes,
        )

    @classmethod
    def fast(
        cls,
        *,
        margin_schedule: tuple[MarginSpec, ...] = ((2, 1, 1, 2), (3, 2, 2, 2)),
        max_iters: int = 50,
        max_expansions: int = 100_000,
        post_passes: tuple[PostOptPass, ...] = (),
    ) -> MacroFlowConfig:
        """Faster macro flow skipping the tightest zero-margin attempts."""
        return cls(
            margin_schedule=margin_schedule,
            route=RouteConfig(
                max_iters=max_iters,
                max_expansions=max_expansions,
                driver_pin_only=True,
                repair_congestion=True,
            ),
            optimize_glass=True,
            verify_crosstalk=True,
            post_passes=post_passes,
        )

    @classmethod
    def auto_dense(
        cls,
        *,
        macro_gap: tuple[int, int, int] = (5, 3, 5),
        margin_schedule: tuple[MarginSpec, ...] = DEFAULT_AUTO_MACRO_MARGINS,
        max_iters: int = 90,
        max_expansions: int = 160_000,
        post_passes: tuple[PostOptPass, ...] = (),
    ) -> MacroFlowConfig:
        """Auto-placed high-density macro flow for coordinate-free ``Design`` builds."""
        return cls(
            placer="auto_3d_pack",
            macro_gap=macro_gap,
            margin_schedule=margin_schedule,
            route=RouteConfig(
                max_iters=max_iters,
                max_expansions=max_expansions,
                driver_pin_only=True,
                repair_congestion=True,
            ),
            optimize_glass=True,
            verify_crosstalk=True,
            post_passes=post_passes,
        )

    @classmethod
    def auto_fast(
        cls,
        *,
        macro_gap: tuple[int, int, int] = (6, 3, 6),
        margin_schedule: tuple[MarginSpec, ...] = ((3, 2, 3, 2), (4, 3, 4, 2)),
        max_iters: int = 60,
        max_expansions: int = 100_000,
        post_passes: tuple[PostOptPass, ...] = (),
    ) -> MacroFlowConfig:
        """Faster auto-placed macro flow with generous routing corridors."""
        return cls(
            placer="auto_3d_pack",
            macro_gap=macro_gap,
            margin_schedule=margin_schedule,
            route=RouteConfig(
                max_iters=max_iters,
                max_expansions=max_expansions,
                driver_pin_only=True,
                repair_congestion=True,
            ),
            optimize_glass=True,
            verify_crosstalk=True,
            post_passes=post_passes,
        )

    @classmethod
    def fixed_margin(
        cls,
        margin_x: int,
        margin_y: int,
        margin_z: int,
        *,
        margin_y_bottom: int = 2,
        max_iters: int = 50,
        max_expansions: int = 100_000,
        optimize_glass: bool = True,
        verify_crosstalk: bool = True,
        post_passes: tuple[PostOptPass, ...] = (),
    ) -> MacroFlowConfig:
        """Single-attempt macro flow with one explicit bounding-box margin."""
        return cls(
            margin_schedule=((margin_x, margin_y, margin_z, margin_y_bottom),),
            route=RouteConfig(
                max_iters=max_iters,
                max_expansions=max_expansions,
                driver_pin_only=True,
                repair_congestion=True,
            ),
            optimize_glass=optimize_glass,
            verify_crosstalk=verify_crosstalk,
            post_passes=post_passes,
        )


__all__ = [
    "CellFlowConfig",
    "DEFAULT_AUTO_MACRO_MARGINS",
    "DEFAULT_MACRO_MARGINS",
    "MacroFlowConfig",
    "MarginSpec",
    "PlaceConfig",
    "RouteConfig",
]
