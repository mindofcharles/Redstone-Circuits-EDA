"""Micro-ROM truth tables for the RV32I hardware control unit."""

from __future__ import annotations

from circuits.rv32i.hw.immgen import IMM_FMT_B, IMM_FMT_I, IMM_FMT_J, IMM_FMT_S, IMM_FMT_U

_OP5_LOAD = 0b00000
_OP5_OP_IMM = 0b00100
_OP5_AUIPC = 0b00101
_OP5_STORE = 0b01000
_OP5_OP = 0b01100
_OP5_LUI = 0b01101
_OP5_BRANCH = 0b11000
_OP5_JALR = 0b11001
_OP5_JAL = 0b11011
_OP5_SYSTEM = 0b11100


def _build_op_rom_words() -> list[int]:
    """32-entry ROM indexed by opcode5 = inst[6:2] (18 columns)."""
    words: list[int] = []
    for op5 in range(32):
        bits = 0

        def sb(idx: int, cond: bool) -> None:
            nonlocal bits
            if cond:
                bits |= 1 << idx

        is_load = op5 == _OP5_LOAD
        is_opi = op5 == _OP5_OP_IMM
        is_auipc = op5 == _OP5_AUIPC
        is_store = op5 == _OP5_STORE
        is_op = op5 == _OP5_OP
        is_lui = op5 == _OP5_LUI
        is_br = op5 == _OP5_BRANCH
        is_jalr = op5 == _OP5_JALR
        is_jal = op5 == _OP5_JAL
        is_sys = op5 == _OP5_SYSTEM

        if is_store:
            fmt = IMM_FMT_S
        elif is_br:
            fmt = IMM_FMT_B
        elif is_lui or is_auipc:
            fmt = IMM_FMT_U
        elif is_jal:
            fmt = IMM_FMT_J
        else:
            fmt = IMM_FMT_I

        # 0: rf_we_raw
        sb(0, is_load or is_opi or is_auipc or is_op or is_lui or is_jalr or is_jal)
        # 1..2: alu_a_sel[0..1] (0=rs1, 1=PC for AUIPC, 2=0 for LUI)
        sb(1, is_auipc)
        sb(2, is_lui)
        # 3: alu_b_sel (1=imm, 0=rs2)
        sb(3, is_load or is_opi or is_auipc or is_store or is_lui or is_jalr)
        # 4..5: wb_sel[0..1] (0=alu, 1=load, 2=pc+4)
        sb(4, is_load)
        sb(5, is_jal or is_jalr)
        # 6..8: imm_fmt[0..2]
        sb(6, bool(fmt & 1))
        sb(7, bool(fmt & 2))
        sb(8, bool(fmt & 4))
        # 9: next_pc_sel[1] (JALR -> 2)
        sb(9, is_jalr)
        # 10: is_jal (OR'd into next_pc_sel[0])
        sb(10, is_jal)
        # 11: ~is_op_alu (active-LOW disable for OP/OP_IMM funct3 -> alu_op[0..2])
        sb(11, not (is_op or is_opi))
        # 12: ~is_branch (active-LOW disable for branch alu_op & branch_taken)
        sb(12, not is_br)
        # 13: is_op_reg (for alu_op[3] = is_op_reg & inst30)
        sb(13, is_op)
        # 14: is_op_imm (for alu_op[3] = is_op_imm & is_sr & inst30)
        sb(14, is_opi)
        # 15: is_system (OR'd into halt_trigger)
        sb(15, is_sys)
        # 16: ~is_store (active-LOW disable for bank_we, io_we, and finisher halt)
        sb(16, not is_store)
        words.append(bits)
    return words


def _build_f3_rom_words() -> list[int]:
    """8-entry ROM indexed by funct3 = inst[14:12] (12 columns)."""
    words: list[int] = []
    for f3 in range(8):
        bits = 0

        def sb(idx: int, cond: bool) -> None:
            nonlocal bits
            if cond:
                bits |= 1 << idx

        # 0..2: raw funct3 bits (for OP/OP_IMM -> alu_op[0..2])
        sb(0, bool(f3 & 1))
        sb(1, bool(f3 & 2))
        sb(2, bool(f3 & 4))
        # 3..5: branch alu_op bits (SUB=1000 for 0,1; SLT=0010 for 4,5; SLTU=0011 for 6,7)
        sb(3, f3 in (6, 7))      # br_alu_op0
        sb(4, f3 in (4, 5, 6, 7))  # br_alu_op1
        sb(5, f3 in (0, 1))      # br_alu_op3
        # 6: ~is_sr (active-LOW disable: 0 iff f3 == 5, i.e., SRLI/SRAI)
        sb(6, f3 != 5)
        # 7..10: branch condition selectors
        sb(7, f3 == 0)           # is_beq
        sb(8, f3 == 1)           # is_bne
        sb(9, f3 in (4, 6))      # is_lt (BLT or BLTU -> alu_res0 == 1)
        sb(10, f3 in (5, 7))     # is_ge (BGE or BGEU -> alu_res0 == 0)
        words.append(bits)
    return words


def _build_mem_rom_words() -> list[int]:
    """32-entry ROM indexed by addr_hi = {addr[15], addr[16], addr[20], addr[28], addr[31]} (4 cols).

    Bit order of input bus ``addr_hi``:
    - addr_hi[0] = addr[31]
    - addr_hi[1] = addr[28]
    - addr_hi[2] = addr[20]
    - addr_hi[3] = addr[16]
    - addr_hi[4] = addr[15]
    """
    words: list[int] = []
    for key in range(32):
        a31 = (key >> 0) & 1
        a28 = (key >> 1) & 1
        a20 = (key >> 2) & 1
        a16 = (key >> 3) & 1
        a15 = (key >> 4) & 1
        is_ram = bool(a31 and a16)
        is_rodata = bool(a31 and (not a16) and a15)
        is_uart = bool((not a31) and a28)
        is_finisher = bool((not a31) and (not a28) and a20)
        bits = 0
        # 0: ~is_ram (active-LOW disable for bank_we)
        if not is_ram:
            bits |= 1 << 0
        # 1: is_rodata (direct output rodata_sel!)
        if is_rodata:
            bits |= 1 << 1
        # 2: is_uart (gated by ~is_store, ~stop_wr -> io_we!)
        if is_uart:
            bits |= 1 << 2
        # 3: is_finisher (gated by ~is_store -> OR into halt_trigger!)
        if is_finisher:
            bits |= 1 << 3
        words.append(bits)
    return words


def _build_bmask_rom_words() -> list[int]:
    """16-entry ROM indexed by bmask_key = {funct3[1:0], addr[1:0]} outputting raw bank_we[3:0].

    Input bits: [addr[0], addr[1], funct3[0], funct3[1]].
    """
    words: list[int] = []
    for key in range(16):
        bo = key & 0x3
        f3_lo = (key >> 2) & 0x3
        if f3_lo == 0:  # SB
            mask = 1 << bo
        elif f3_lo == 1:  # SH
            mask = 0b1100 if (bo & 2) else 0b0011
        else:  # SW
            mask = 0b1111
        words.append(mask)
    return words
