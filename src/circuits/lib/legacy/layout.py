"""Configurable layout density profiles for 3D Minecraft Redstone circuits."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LayoutConfig:
    """Spatial density parameters shared across circuit library modules and CPUs.

    The default ``LayoutConfig.compact()`` maximizes three-dimensional density and
    minimizes bounding volume while preserving zero-crosstalk deterministic rules.
    ``LayoutConfig.spacious()`` widens lane pitches, unfolds shifter and collector
    stages, and flattens backplane routing for visual inspection inside Minecraft.
    """

    crossbar_col_pitch: int = 5
    crossbar_pack: bool = True
    mux2_slice_pitch: int = 4
    adder_slice_pitch: int = 4
    alu_slice_pitch: int = 4
    alu_unified_core: bool = True
    alu_folded_shifter: bool = True
    alu_compact_collector: bool = True
    register_slice_pitch: int = 4
    mem_row_pitch: int = 8
    mem_col_pitch: int = 14
    backplane_col_clearance: int = 2
    backplane_return_pitch: int = 2
    cpu8_backplane_floors: int = 8
    rv32i_backplane_floors: int = 9
    dual_sided_floorplan: bool = False

    @classmethod
    def compact(cls) -> LayoutConfig:
        """Return the default ultra-compact three-dimensional layout profile."""
        return cls()

    @classmethod
    def spacious(cls) -> LayoutConfig:
        """Return a spread-out layout profile suited to in-game visual inspection."""
        return cls(
            crossbar_col_pitch=6,
            crossbar_pack=False,
            mux2_slice_pitch=8,
            adder_slice_pitch=12,
            alu_slice_pitch=12,
            alu_unified_core=False,
            alu_folded_shifter=False,
            alu_compact_collector=False,
            register_slice_pitch=8,
            mem_row_pitch=12,
            mem_col_pitch=18,
            backplane_col_clearance=3,
            backplane_return_pitch=3,
            cpu8_backplane_floors=1,
            rv32i_backplane_floors=1,
        )


DEFAULT_LAYOUT = LayoutConfig.compact()


def resolve_layout(layout: LayoutConfig | str | None = None) -> LayoutConfig:
    """Resolve a layout profile name or instance to a concrete ``LayoutConfig``."""
    if layout is None:
        return DEFAULT_LAYOUT
    if isinstance(layout, LayoutConfig):
        return layout
    if isinstance(layout, str):
        key = layout.strip().lower()
        if key == "compact":
            return LayoutConfig.compact()
        if key == "spacious":
            return LayoutConfig.spacious()
        raise ValueError(f"Unknown layout profile {layout!r}; expected 'compact' or 'spacious'")
    raise TypeError(f"Expected LayoutConfig, str, or None; got {type(layout).__name__}")
