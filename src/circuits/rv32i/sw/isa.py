"""Complete RV32I base integer instruction decoder and golden architectural reference model."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

from circuits.lib.arithmetic import AluOp

TEXT_BASE = 0x80000000
RODATA_BASE = 0x80008000
RAM_BASE = 0x80010000
MMIO_UART_ADDR = 0x10000000
MMIO_FINISHER_ADDR = 0x00100000


class RvOpcode(IntEnum):
    """Seven-bit RV32I primary opcodes (inst[6:0])."""

    LOAD = 0b0000011
    MISC_MEM = 0b0001111
    OP_IMM = 0b0010011
    AUIPC = 0b0010111
    STORE = 0b0100011
    OP = 0b0110011
    LUI = 0b0110111
    BRANCH = 0b1100011
    JALR = 0b1100111
    JAL = 0b1101111
    SYSTEM = 0b1110011


def _sext(val: int, bits: int) -> int:
    """Sign-extend a ``bits``-wide unsigned integer to a 32-bit unsigned integer."""
    mask = (1 << bits) - 1
    v = val & mask
    sign = 1 << (bits - 1)
    if v & sign:
        return (v - (1 << bits)) & 0xFFFFFFFF
    return v


def to_signed32(val: int) -> int:
    """Interpret a 32-bit unsigned integer as a signed Python integer."""
    v = val & 0xFFFFFFFF
    return v - 0x100000000 if (v & 0x80000000) else v


@dataclass(frozen=True)
class RvDecoded:
    """All decoded fields and immediates of a 32-bit RV32I instruction."""

    word: int
    opcode: int
    rd: int
    funct3: int
    rs1: int
    rs2: int
    funct7: int
    imm_i: int
    imm_s: int
    imm_b: int
    imm_u: int
    imm_j: int


def decode_rv32i(word: int) -> RvDecoded:
    """Decode a 32-bit RV32I instruction word into fields and all five immediates."""
    w = word & 0xFFFFFFFF
    imm_i = _sext((w >> 20) & 0xFFF, 12)
    imm_s = _sext((((w >> 25) & 0x7F) << 5) | ((w >> 7) & 0x1F), 12)
    imm_b_raw = (
        (((w >> 31) & 1) << 12)
        | (((w >> 7) & 1) << 11)
        | (((w >> 25) & 0x3F) << 5)
        | (((w >> 8) & 0xF) << 1)
    )
    imm_b = _sext(imm_b_raw, 13)
    imm_u = w & 0xFFFFF000
    imm_j_raw = (
        (((w >> 31) & 1) << 20)
        | (((w >> 12) & 0xFF) << 12)
        | (((w >> 20) & 1) << 11)
        | (((w >> 21) & 0x3FF) << 1)
    )
    imm_j = _sext(imm_j_raw, 21)
    return RvDecoded(
        word=w,
        opcode=w & 0x7F,
        rd=(w >> 7) & 0x1F,
        funct3=(w >> 12) & 0x7,
        rs1=(w >> 15) & 0x1F,
        rs2=(w >> 20) & 0x1F,
        funct7=(w >> 25) & 0x7F,
        imm_i=imm_i,
        imm_s=imm_s,
        imm_b=imm_b,
        imm_u=imm_u,
        imm_j=imm_j,
    )


def eval_alu32(a: int, b: int, op: int) -> tuple[int, bool]:
    """Evaluate the 32-bit ALU matching circuits.lib.arithmetic.build_alu(32)."""
    ua = a & 0xFFFFFFFF
    ub = b & 0xFFFFFFFF
    sh = ub & 0x1F
    if op == AluOp.ADD:
        res = (ua + ub) & 0xFFFFFFFF
    elif op == AluOp.SUB:
        res = (ua - ub) & 0xFFFFFFFF
    elif op == AluOp.AND:
        res = ua & ub
    elif op == AluOp.OR:
        res = ua | ub
    elif op == AluOp.XOR:
        res = ua ^ ub
    elif op == AluOp.SLL:
        res = (ua << sh) & 0xFFFFFFFF
    elif op == AluOp.SRL:
        res = ua >> sh
    elif op == AluOp.SRA:
        res = (to_signed32(ua) >> sh) & 0xFFFFFFFF
    elif op == AluOp.SLT:
        res = 1 if to_signed32(ua) < to_signed32(ub) else 0
    elif op == AluOp.SLTU:
        res = 1 if ua < ub else 0
    else:
        res = 0
    return res, (res == 0)


def align_load_word(raw_word: int, byte_off: int, funct3: int) -> int:
    """Extract and sign/zero-extend a byte, halfword, or word for LB/LBU/LH/LHU/LW."""
    bo = byte_off & 0x3
    b0 = (raw_word >> (8 * bo)) & 0xFF
    h_shift = 16 if (bo & 2) else 0
    h0 = (raw_word >> h_shift) & 0xFFFF
    if funct3 == 0:  # LB
        return _sext(b0, 8)
    if funct3 == 1:  # LH
        return _sext(h0, 16)
    if funct3 == 2:  # LW
        return raw_word & 0xFFFFFFFF
    if funct3 == 4:  # LBU
        return b0
    if funct3 == 5:  # LHU
        return h0
    return raw_word & 0xFFFFFFFF


@dataclass(frozen=True)
class Rv32iSnapshot:
    """Observable architectural state after a clock edge."""

    cycle: int
    pc: int
    inst: int
    io_out: int
    io_we: bool
    halted: bool


@dataclass
class Rv32iReferenceModel:
    """Cycle-accurate golden architectural simulator matching the 3D Redstone RV32I CPU."""

    text_words: list[int]
    rodata_words: list[int] = field(default_factory=list)
    ram_words: int = 32
    rom_words: int | None = None
    drom_words: int | None = None
    pc: int = TEXT_BASE
    regs: list[int] = field(default_factory=lambda: [0] * 32)
    ram: list[int] = field(init=False)
    irom: list[int] = field(init=False)
    drom: list[int] = field(init=False)
    io_out: int = 0
    io_we_last: bool = False
    halted: bool = False
    cycle: int = 0
    io_history: list[int] = field(default_factory=list)
    uart_bytes: bytearray = field(default_factory=bytearray)

    def __post_init__(self) -> None:
        if self.ram_words < 2 or (self.ram_words & (self.ram_words - 1)) != 0:
            raise ValueError("ram_words must be a power of two >= 2")
        tsize = 2
        while tsize < max(1, len(self.text_words)):
            tsize <<= 1
        if self.rom_words is not None:
            if self.rom_words < len(self.text_words) or (self.rom_words & (self.rom_words - 1)) != 0:
                raise ValueError("rom_words must be a power of two >= len(text_words)")
            tsize = self.rom_words
        self.irom = [w & 0xFFFFFFFF for w in self.text_words] + [0] * (tsize - len(self.text_words))

        if self.rodata_words or self.drom_words is not None:
            dsize = 2
            while dsize < max(1, len(self.rodata_words)):
                dsize <<= 1
            if self.drom_words is not None:
                dsize = self.drom_words
            self.drom = [w & 0xFFFFFFFF for w in self.rodata_words] + [0] * (dsize - len(self.rodata_words))
        else:
            self.drom = [0, 0]

        self.ram = [0] * self.ram_words
        self.regs = [0] * 32
        self.pc = TEXT_BASE

    @property
    def current_inst(self) -> int:
        idx = (self.pc >> 2) & (len(self.irom) - 1)
        return self.irom[idx]

    def reset(self) -> Rv32iSnapshot:
        """Apply synchronous reset: PC=0x80000000, io_out=0, halted=False."""
        self.pc = TEXT_BASE
        self.io_out = 0
        self.io_we_last = False
        self.halted = False
        self.cycle += 1
        return self.snapshot()

    def snapshot(self) -> Rv32iSnapshot:
        return Rv32iSnapshot(
            cycle=self.cycle,
            pc=self.pc,
            inst=self.current_inst,
            io_out=self.io_out,
            io_we=self.io_we_last,
            halted=self.halted,
        )

    def _read_word_at(self, addr: int) -> int:
        is_high = (addr >> 31) & 1
        is_ram = is_high and ((addr >> 16) & 1)
        is_rodata = is_high and (not ((addr >> 16) & 1)) and ((addr >> 15) & 1)
        widx = addr >> 2
        if is_ram:
            return self.ram[widx & (self.ram_words - 1)]
        if is_rodata:
            return self.drom[widx & (len(self.drom) - 1)]
        return 0

    def _write_ram(self, addr: int, val: int, funct3: int) -> None:
        widx = (addr >> 2) & (self.ram_words - 1)
        bo = addr & 0x3
        cur = self.ram[widx]
        if funct3 == 0:  # SB
            shift = 8 * bo
            cur = (cur & ~(0xFF << shift)) | ((val & 0xFF) << shift)
        elif funct3 == 1:  # SH
            shift = 16 if (bo & 2) else 0
            cur = (cur & ~(0xFFFF << shift)) | ((val & 0xFFFF) << shift)
        else:  # SW
            cur = val & 0xFFFFFFFF
        self.ram[widx] = cur

    def step(self) -> Rv32iSnapshot:
        """Execute one single-cycle clock tick."""
        if self.halted:
            self.io_we_last = False
            self.cycle += 1
            return self.snapshot()

        d = decode_rv32i(self.current_inst)
        op = d.opcode
        r1 = self.regs[d.rs1]
        r2 = self.regs[d.rs2]
        pc_plus_4 = (self.pc + 4) & 0xFFFFFFFF
        next_pc = pc_plus_4
        wb_val: int | None = None
        self.io_we_last = False

        if op == RvOpcode.LUI:
            wb_val = d.imm_u
        elif op == RvOpcode.AUIPC:
            wb_val = (self.pc + d.imm_u) & 0xFFFFFFFF
        elif op == RvOpcode.JAL:
            wb_val = pc_plus_4
            next_pc = (self.pc + d.imm_j) & 0xFFFFFFFF
        elif op == RvOpcode.JALR:
            wb_val = pc_plus_4
            next_pc = (r1 + d.imm_i) & 0xFFFFFFFE
        elif op == RvOpcode.BRANCH:
            f3 = d.funct3
            taken = False
            if f3 == 0:  # BEQ
                taken = r1 == r2
            elif f3 == 1:  # BNE
                taken = r1 != r2
            elif f3 == 4:  # BLT
                taken = to_signed32(r1) < to_signed32(r2)
            elif f3 == 5:  # BGE
                taken = to_signed32(r1) >= to_signed32(r2)
            elif f3 == 6:  # BLTU
                taken = r1 < r2
            elif f3 == 7:  # BGEU
                taken = r1 >= r2
            if taken:
                next_pc = (self.pc + d.imm_b) & 0xFFFFFFFF
        elif op == RvOpcode.LOAD:
            addr = (r1 + d.imm_i) & 0xFFFFFFFF
            raw = self._read_word_at(addr)
            wb_val = align_load_word(raw, addr & 0x3, d.funct3)
        elif op == RvOpcode.STORE:
            addr = (r1 + d.imm_s) & 0xFFFFFFFF
            is_high = (addr >> 31) & 1
            is_ram = is_high and ((addr >> 16) & 1)
            is_uart = (not is_high) and ((addr >> 28) & 1)
            is_finisher = (not is_high) and (not ((addr >> 28) & 1)) and ((addr >> 20) & 1)
            if is_ram:
                self._write_ram(addr, r2, d.funct3)
            elif is_uart:
                self.io_out = r2 & 0xFFFFFFFF
                self.io_we_last = True
                self.io_history.append(self.io_out)
                self.uart_bytes.append(r2 & 0xFF)
            elif is_finisher:
                self.halted = True
                next_pc = self.pc
        elif op == RvOpcode.OP_IMM:
            alt = 1 if (d.funct3 == 5 and ((d.word >> 30) & 1)) else 0
            alu_op = (alt << 3) | d.funct3
            res, _ = eval_alu32(r1, d.imm_i, alu_op)
            wb_val = res
        elif op == RvOpcode.OP:
            alt = (d.word >> 30) & 1
            alu_op = (alt << 3) | d.funct3
            res, _ = eval_alu32(r1, r2, alu_op)
            wb_val = res
        elif op == RvOpcode.MISC_MEM:
            pass  # FENCE = NOP
        elif op == RvOpcode.SYSTEM:
            # ECALL / EBREAK halt cleanly
            self.halted = True
            next_pc = self.pc

        if wb_val is not None and d.rd != 0:
            self.regs[d.rd] = wb_val & 0xFFFFFFFF
        self.regs[0] = 0
        self.pc = next_pc
        self.cycle += 1
        return self.snapshot()

    def run(self, max_cycles: int = 2_000) -> list[Rv32iSnapshot]:
        """Run until halted or max_cycles elapse."""
        trace: list[Rv32iSnapshot] = []
        for _ in range(max_cycles):
            if self.halted:
                break
            trace.append(self.step())
        return trace
