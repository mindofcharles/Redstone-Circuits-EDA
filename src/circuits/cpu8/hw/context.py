"""Shared layout metadata for assembled RedCore-8 hardware modules."""

from __future__ import annotations

from dataclasses import dataclass

from rsceda.hdl.module import Module, PlacedInstance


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
    instruction_inst: PlacedInstance
    writeback_inst: PlacedInstance
    writeback_return_inst: PlacedInstance | None
    writeback_link_inst: PlacedInstance | None
    increment_inst: PlacedInstance


@dataclass(frozen=True)
class Cpu8Parts:
    """Reusable circuit modules for each placement attempt."""

    rom: Module
    ram: Module
    rf: Module
    control_rom: Module
    write_control: Module
    branch_control: Module
    alu: Module
    adder: Module
    mux3: Module
    mux4: Module
    register: Module
    instruction_latch: Module
    writeback_latch: Module


__all__ = ["Cpu8LayoutInfo"]
