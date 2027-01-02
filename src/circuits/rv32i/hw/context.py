"""Layout metadata for the unified dense 3D Redstone RV32I processor."""

from __future__ import annotations

from dataclasses import dataclass

from rsceda.hdl.module import PlacedInstance


@dataclass(frozen=True)
class Rv32iLayoutInfo:
    """Metadata describing the placed subsystems of a built 3D Redstone RV32I CPU."""

    rom_words: int
    drom_words: int
    ram_words: int
    has_rodata: bool
    density: str
    front_end_inst: PlacedInstance
    datapath_inst: PlacedInstance


__all__ = ["Rv32iLayoutInfo"]
