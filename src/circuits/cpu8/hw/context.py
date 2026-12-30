"""Shared layout metadata for assembled RedCore-8 hardware modules."""

from __future__ import annotations

from dataclasses import dataclass

from rsceda.hdl.module import PlacedInstance


@dataclass(frozen=True)
class Cpu8LayoutInfo:
    """Metadata describing the placed sub-modules of a built RedCore-8 CPU."""

    rom_words: int
    ram_words: int
    rom_addr_bits: int
    ram_addr_bits: int
    pc_inst: PlacedInstance
    rom_inst: PlacedInstance
    ctrl_inst: PlacedInstance
    rf_inst: PlacedInstance
    alu_inst: PlacedInstance
    ram_inst: PlacedInstance
    out_inst: PlacedInstance


__all__ = ["Cpu8LayoutInfo"]
