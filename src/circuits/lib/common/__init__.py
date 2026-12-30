"""Shared utility circuits: clocks, primitive gates, and crossbar interconnect."""

from circuits.lib.common.clock import build_clock_generator
from circuits.lib.common.gates import (
    build_and_gate,
    build_buffer,
    build_nand_gate,
    build_nor_gate,
    build_not_gate,
    build_or_gate,
    build_xnor_gate,
    build_xor_gate,
)
from circuits.lib.common.interconnect import CrossbarResult, build_crossbar

__all__ = [
    "CrossbarResult",
    "build_and_gate",
    "build_buffer",
    "build_clock_generator",
    "build_crossbar",
    "build_nand_gate",
    "build_nor_gate",
    "build_not_gate",
    "build_or_gate",
    "build_xnor_gate",
    "build_xor_gate",
]
