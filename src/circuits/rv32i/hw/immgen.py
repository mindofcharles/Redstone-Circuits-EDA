"""Compact 3D vertical bit-slice RV32I 5-format immediate generator."""

from __future__ import annotations

from circuits.lib.legacy.memory import build_rom
from circuits.rv32i.hw.slice_mux import (
    SliceGate,
    SliceShift,
    attach_aligned_enable_rom,
    build_vertical_gate_and_merge,
    build_vertical_input_stage,
)
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Direction

# Format codes for imm_fmt[2:0]:
IMM_FMT_I = 0
IMM_FMT_S = 1
IMM_FMT_B = 2
IMM_FMT_U = 3
IMM_FMT_J = 4

# 11 active-HIGH enable columns for the 5 RISC-V immediate formats:
_COL_UJ = 0
_COL_U = 1
_COL_S = 2
_COL_SB = 3
_COL_IS = 4
_COL_ISB = 5
_COL_NOT_U = 6
_COL_I = 7
_COL_IJ = 8
_COL_J = 9
_COL_B = 10
_NUM_COLS = 11


def _build_enable_rom_words() -> list[int]:
    """8-entry ROM indexed by imm_fmt[2:0] outputting active-HIGH enable bits for 11 groups."""
    words: list[int] = []
    for fmt in range(8):
        active = {
            _COL_UJ: fmt in (IMM_FMT_U, IMM_FMT_J),
            _COL_U: fmt == IMM_FMT_U,
            _COL_S: fmt == IMM_FMT_S,
            _COL_SB: fmt in (IMM_FMT_S, IMM_FMT_B),
            _COL_IS: fmt in (IMM_FMT_I, IMM_FMT_S),
            _COL_ISB: fmt in (IMM_FMT_I, IMM_FMT_S, IMM_FMT_B),
            _COL_NOT_U: fmt in (IMM_FMT_I, IMM_FMT_S, IMM_FMT_B, IMM_FMT_J),
            _COL_I: fmt == IMM_FMT_I,
            _COL_IJ: fmt in (IMM_FMT_I, IMM_FMT_J),
            _COL_J: fmt == IMM_FMT_J,
            _COL_B: fmt == IMM_FMT_B,
        }
        bits = 0
        for col, is_on in active.items():
            if is_on:
                bits |= 1 << col
        words.append(bits)
    return words


def build_rv32i_immgen() -> Module:
    """Build compact 3D Redstone RV32I 5-format immediate generator.

    Inputs:
    - ``inst_hi`` (25-bit bus, ``signal_dir=EAST``): ``inst[7..31]`` (``inst_hi[0] == inst[7]``)
    - ``imm_fmt`` (3-bit bus, ``signal_dir=SOUTH``): ``0=I, 1=S, 2=B, 3=U, 4=J``

    Output:
    - ``imm`` (32-bit bus, ``signal_dir=EAST``): sign-extended 32-bit immediate
    """
    m = Module("rv32i_immgen")

    # Place inst_hi[0..24] (= inst[7..31]) directly at slice indices 7..31 so inst[12..31]
    # align with imm[12..31] on Floor 0 with ZERO Z-shift!
    shifts: list[SliceShift] = []

    # Floor 1 (y = 5):
    # - inst[7..11] -> imm[0..4] (S/SB)
    # - inst[31]    -> imm[11..30] (IS / ISB / notU sign extension)
    for k in range(5):
        shifts.append(SliceShift(1, 7 + k, (k,), f"ig_f1_s{k}"))
    shifts.append(SliceShift(1, 31, tuple(range(11, 31)), "ig_f1_sign"))

    # Floor 2 (y = 9):
    # - inst[20]     -> imm[0] (I) and imm[11] (J)
    # - inst[21..30] -> imm[1..10] (IJ / notU)
    shifts.append(SliceShift(2, 20, (0, 11), "ig_f2_i0"))
    for k in range(1, 11):
        shifts.append(SliceShift(2, 20 + k, (k,), f"ig_f2_i{k}"))

    # Floor 3 (y = 13):
    # - inst[7] -> imm[11] (B)
    shifts.append(SliceShift(3, 7, (11,), "ig_f3_b11"))

    in_pos, f_nets, x_shift_end = build_vertical_input_stage(
        m,
        input_slices=list(range(7, 32)),
        floor0_slices=set(range(12, 32)),
        shifts=shifts,
        prefix="ig",
        pitch=4,
    )

    gates: list[SliceGate] = []
    # Bit 0: I (Floor 2, inst[20]) or S (Floor 1, inst[7])
    gates.append(SliceGate(1, 0, f_nets[(1, 0)], _COL_S))
    gates.append(SliceGate(2, 0, f_nets[(2, 0)], _COL_I))
    # Bits 1..4: SB (Floor 1, inst[8..11]) or IJ (Floor 2, inst[21..24])
    for k in range(1, 5):
        gates.append(SliceGate(1, k, f_nets[(1, k)], _COL_SB))
        gates.append(SliceGate(2, k, f_nets[(2, k)], _COL_IJ))
    # Bits 5..10: notU (Floor 2, inst[25..30])
    for k in range(5, 11):
        gates.append(SliceGate(2, k, f_nets[(2, k)], _COL_NOT_U))
    # Bit 11: IS (Floor 1, inst[31]), J (Floor 2, inst[20]), B (Floor 3, inst[7])
    gates.append(SliceGate(1, 11, f_nets[(1, 11)], _COL_IS))
    gates.append(SliceGate(2, 11, f_nets[(2, 11)], _COL_J))
    gates.append(SliceGate(3, 11, f_nets[(3, 11)], _COL_B))
    # Bits 12..19: UJ (Floor 0, inst[k]) or ISB (Floor 1, inst[31])
    for k in range(12, 20):
        gates.append(SliceGate(0, k, f_nets[(0, k)], _COL_UJ))
        gates.append(SliceGate(1, k, f_nets[(1, k)], _COL_ISB))
    # Bits 20..30: U (Floor 0, inst[k]) or notU (Floor 1, inst[31])
    for k in range(20, 31):
        gates.append(SliceGate(0, k, f_nets[(0, k)], _COL_U))
        gates.append(SliceGate(1, k, f_nets[(1, k)], _COL_NOT_U))
    # Bit 31: always inst[31] (Floor 0, ungated)
    gates.append(SliceGate(0, 31, f_nets[(0, 31)], None))

    en_col_xs, out_positions, _ = build_vertical_gate_and_merge(
        m,
        x_in=x_shift_end,
        num_slices=32,
        gates=gates,
        num_dis_cols=_NUM_COLS,
        prefix="ig",
        pitch=4,
    )

    rom_unit = build_rom(_build_enable_rom_words(), width=_NUM_COLS, col_pitch=4)
    rom_addr = attach_aligned_enable_rom(
        m,
        rom_unit=rom_unit,
        en_col_xs=en_col_xs,
        prefix="ig",
        rom_name="fmt_rom",
        z_rom_out=-10,
    )

    m.add_bus("inst_hi", in_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("imm_fmt", rom_addr, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("imm", out_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
