"""Arithmetic circuits subpackage: adders, barrel shifters, and 3D ALUs."""

from circuits.lib.arithmetic.adder_lateral import build_lateral_adder
from circuits.lib.arithmetic.adders import (
    build_full_adder,
    build_half_adder,
    build_ripple_carry_adder,
)
from circuits.lib.arithmetic.alu_compact import build_compact_3d_alu
from circuits.lib.arithmetic.alu_control import build_alu_control_pla
from circuits.lib.arithmetic.alu_core import build_unified_alu_core
from circuits.lib.arithmetic.alu_spacious import build_alu
from circuits.lib.arithmetic.dense_adder import build_dense_adder, build_dense_alu_core
from circuits.lib.arithmetic.dense_alu import build_dense_alu
from circuits.lib.arithmetic.ops import AluOp
from circuits.lib.arithmetic.shifter_compact import build_compact_shifter_3d
from circuits.lib.arithmetic.shifter_planar import build_barrel_shifter

__all__ = [
    "AluOp",
    "build_alu",
    "build_alu_control_pla",
    "build_barrel_shifter",
    "build_compact_3d_alu",
    "build_compact_shifter_3d",
    "build_dense_adder",
    "build_dense_alu",
    "build_dense_alu_core",
    "build_full_adder",
    "build_half_adder",
    "build_lateral_adder",
    "build_ripple_carry_adder",
    "build_unified_alu_core",
]
