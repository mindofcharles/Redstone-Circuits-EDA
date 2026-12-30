"""Transitional v1 circuit implementations kept exclusively until RV32I moves to DenseTech."""

from circuits.lib.legacy.arithmetic import (
    AluOp,
    build_alu,
    build_alu_control_pla,
    build_barrel_shifter,
    build_compact_3d_alu,
    build_compact_shifter_3d,
    build_full_adder,
    build_half_adder,
    build_lateral_adder,
    build_ripple_carry_adder,
    build_unified_alu_core,
)
from circuits.lib.legacy.layout import DEFAULT_LAYOUT, LayoutConfig, resolve_layout
from circuits.lib.legacy.memory import (
    build_compact_dff,
    build_d_flip_flop,
    build_d_latch,
    build_ram,
    build_register,
    build_register_file,
    build_rom,
)
from circuits.lib.legacy.mux import (
    build_bus_mux,
    build_bus_mux2,
    build_decoder,
    build_mux2,
)
from circuits.lib.legacy.mux_tree import build_bus_mux3, build_bus_mux4

__all__ = [
    "AluOp",
    "DEFAULT_LAYOUT",
    "LayoutConfig",
    "build_alu",
    "build_alu_control_pla",
    "build_barrel_shifter",
    "build_bus_mux",
    "build_bus_mux2",
    "build_bus_mux3",
    "build_bus_mux4",
    "build_compact_3d_alu",
    "build_compact_dff",
    "build_compact_shifter_3d",
    "build_d_flip_flop",
    "build_d_latch",
    "build_decoder",
    "build_full_adder",
    "build_half_adder",
    "build_lateral_adder",
    "build_mux2",
    "build_ram",
    "build_register",
    "build_register_file",
    "build_ripple_carry_adder",
    "build_rom",
    "build_unified_alu_core",
    "resolve_layout",
]
