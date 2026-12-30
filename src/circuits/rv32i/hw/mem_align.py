"""Compact 3D vertical bit-slice RV32I StoreAlign and LoadAlign re-exports."""

from __future__ import annotations

from circuits.lib.legacy.memory import build_rom
from circuits.rv32i.hw.load_align import build_rv32i_load_align
from circuits.rv32i.hw.slice_mux import (
    SliceGate,
    SliceShift,
    attach_aligned_enable_rom,
    build_vertical_gate_and_merge,
    build_vertical_input_stage,
)
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Direction


def build_rv32i_store_align() -> Module:
    """Build compact 3D 32-bit StoreAlign mapping ``rs2`` into 4 byte-bank write buses.

    Inputs:
    - ``rs2`` (32-bit bus, ``signal_dir=EAST``)
    - ``funct3_lo`` (2-bit bus, ``signal_dir=SOUTH``): ``0=SB, 1=SH, 2=SW``

    Outputs (four 8-bit buses, ``signal_dir=EAST``):
    - ``bank0``, ``bank1``, ``bank2``, ``bank3``
    """
    m = Module("rv32i_store_align")

    en_words: list[int] = []
    for f3 in range(4):
        is_sb = f3 == 0
        is_sh = f3 == 1
        is_sw = f3 >= 2
        active = [is_sb, is_sh or is_sw, is_sb or is_sh, is_sw, is_sh]
        bits = 0
        for r, on in enumerate(active):
            if on:
                bits |= 1 << r
        en_words.append(bits)

    shifts: list[SliceShift] = []
    for b in range(8):
        shifts.append(SliceShift(1, b, (8 + b, 16 + b, 24 + b), f"sa_b0_{b}"))
    for b in range(8):
        shifts.append(SliceShift(2, 8 + b, (24 + b,), f"sa_b1_{b}"))

    in_pos, f_nets, x_shift_end = build_vertical_input_stage(
        m,
        input_slices=list(range(32)),
        floor0_slices=set(range(32)),
        shifts=shifts,
        prefix="sa",
        pitch=4,
    )

    gates: list[SliceGate] = []
    for b in range(8):
        gates.append(SliceGate(0, b, f_nets[(0, b)], None))
    for b in range(8):
        gates.append(SliceGate(0, 8 + b, f_nets[(0, 8 + b)], 1))
        gates.append(SliceGate(1, 8 + b, f_nets[(1, 8 + b)], 0))
    for b in range(8):
        gates.append(SliceGate(0, 16 + b, f_nets[(0, 16 + b)], 3))
        gates.append(SliceGate(1, 16 + b, f_nets[(1, 16 + b)], 2))
    for b in range(8):
        gates.append(SliceGate(0, 24 + b, f_nets[(0, 24 + b)], 3))
        gates.append(SliceGate(1, 24 + b, f_nets[(1, 24 + b)], 0))
        gates.append(SliceGate(2, 24 + b, f_nets[(2, 24 + b)], 4))

    en_col_xs, out_positions, _ = build_vertical_gate_and_merge(
        m,
        x_in=x_shift_end,
        num_slices=32,
        gates=gates,
        num_dis_cols=5,
        prefix="sa",
        pitch=4,
    )

    rom_unit = build_rom(en_words, width=5, col_pitch=4)
    rom_addr = attach_aligned_enable_rom(
        m,
        rom_unit=rom_unit,
        en_col_xs=en_col_xs,
        prefix="sa",
        rom_name="sa_rom",
        z_rom_out=-10,
    )

    m.add_bus("rs2", in_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("funct3_lo", rom_addr, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("bank0", out_positions[0:8], PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_bus("bank1", out_positions[8:16], PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_bus("bank2", out_positions[16:24], PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_bus("bank3", out_positions[24:32], PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


__all__ = ["build_rv32i_load_align", "build_rv32i_store_align"]
