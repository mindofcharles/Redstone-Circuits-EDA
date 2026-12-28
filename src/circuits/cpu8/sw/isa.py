"""RedCore-8 instruction set architecture, binary codec, and golden reference model."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

from circuits.lib.arithmetic import AluOp


class Opcode(IntEnum):
    """Four-bit primary opcodes in inst[15:12]."""

    ALU0 = 0x0
    ALU1 = 0x1
    LDI = 0x2
    ADDI = 0x3
    LD = 0x4
    ST = 0x5
    BEQ = 0x6
    BNE = 0x7
    BLT = 0x8
    BLTU = 0x9
    BGE = 0xA
    JAL = 0xB
    JALR = 0xC
    OUT = 0xD
    RESERVED = 0xE
    HALT = 0xF


# Valid R-type ALU mnemonics mapped to (opcode, func3, AluOp).
ALU_MNEMONICS: dict[str, tuple[Opcode, int, AluOp]] = {
    "ADD": (Opcode.ALU0, 0, AluOp.ADD),
    "SLL": (Opcode.ALU0, 1, AluOp.SLL),
    "SLT": (Opcode.ALU0, 2, AluOp.SLT),
    "SLTU": (Opcode.ALU0, 3, AluOp.SLTU),
    "XOR": (Opcode.ALU0, 4, AluOp.XOR),
    "SRL": (Opcode.ALU0, 5, AluOp.SRL),
    "OR": (Opcode.ALU0, 6, AluOp.OR),
    "AND": (Opcode.ALU0, 7, AluOp.AND),
    "SUB": (Opcode.ALU1, 0, AluOp.SUB),
    "SRA": (Opcode.ALU1, 5, AluOp.SRA),
}

ALU_BY_OPCODE_FUNC: dict[tuple[int, int], str] = {
    (int(op), fn): name for name, (op, fn, _) in ALU_MNEMONICS.items()
}


def sext6(raw6: int) -> int:
    """Sign-extend a 6-bit two's-complement integer to an 8-bit unsigned byte (0..255)."""
    v = raw6 & 0x3F
    if v & 0x20:
        return v | 0xC0
    return v


def to_signed8(val: int) -> int:
    """Interpret an 8-bit unsigned integer as a signed Python integer (-128..127)."""
    v = val & 0xFF
    return v - 256 if v & 0x80 else v


def to_signed6(raw6: int) -> int:
    """Interpret a 6-bit unsigned integer as a signed Python integer (-32..31)."""
    v = raw6 & 0x3F
    return v - 64 if v & 0x20 else v


def _check_reg(reg: int, label: str) -> int:
    if not (0 <= reg <= 7):
        raise ValueError(f"{label} register index must be in 0..7, got {reg}")
    return reg


def _check_imm6(imm: int) -> int:
    if not (-32 <= imm <= 31):
        raise ValueError(f"6-bit signed immediate must be in -32..31, got {imm}")
    return imm & 0x3F


def _check_imm8(imm: int) -> int:
    if not (-128 <= imm <= 255):
        raise ValueError(f"8-bit immediate must be in -128..255, got {imm}")
    return imm & 0xFF


def encode_alu(mnemonic: str, rd: int, rs1: int, rs2: int) -> int:
    """Encode an R-type ALU instruction."""
    key = mnemonic.upper()
    if key not in ALU_MNEMONICS:
        raise ValueError(f"Unknown ALU mnemonic: {mnemonic!r}")
    op, fn, _ = ALU_MNEMONICS[key]
    return (
        (int(op) << 12)
        | (_check_reg(rd, "rd") << 9)
        | (_check_reg(rs1, "rs1") << 6)
        | (_check_reg(rs2, "rs2") << 3)
        | (fn & 0x7)
    )


def encode_u8(opcode: Opcode, rd: int, imm8: int) -> int:
    """Encode an 8-bit immediate instruction (LDI or JAL)."""
    if opcode not in (Opcode.LDI, Opcode.JAL):
        raise ValueError(f"Opcode {opcode.name} does not use U8 format")
    return (int(opcode) << 12) | (_check_reg(rd, "rd") << 9) | _check_imm8(imm8)


def encode_i6(opcode: Opcode, rd: int, rs1: int, imm6: int) -> int:
    """Encode an I-type 6-bit immediate instruction (ADDI, LD, JALR)."""
    if opcode not in (Opcode.ADDI, Opcode.LD, Opcode.JALR):
        raise ValueError(f"Opcode {opcode.name} does not use I6 format")
    return (
        (int(opcode) << 12)
        | (_check_reg(rd, "rd") << 9)
        | (_check_reg(rs1, "rs1") << 6)
        | _check_imm6(imm6)
    )


def encode_s6(opcode: Opcode, rs1: int, rs2: int, imm6: int) -> int:
    """Encode an S/B-type split 6-bit immediate instruction (ST, BEQ, BNE, BLT, BLTU, BGE)."""
    if opcode not in (
        Opcode.ST,
        Opcode.BEQ,
        Opcode.BNE,
        Opcode.BLT,
        Opcode.BLTU,
        Opcode.BGE,
    ):
        raise ValueError(f"Opcode {opcode.name} does not use S6 format")
    raw = _check_imm6(imm6)
    hi = (raw >> 3) & 0x7
    lo = raw & 0x7
    return (
        (int(opcode) << 12)
        | (hi << 9)
        | (_check_reg(rs1, "rs1") << 6)
        | (_check_reg(rs2, "rs2") << 3)
        | lo
    )


def encode_out(rs1: int) -> int:
    """Encode an OUT rs1 instruction."""
    return (int(Opcode.OUT) << 12) | (_check_reg(rs1, "rs1") << 6)


def encode_halt() -> int:
    """Encode a HALT instruction."""
    return int(Opcode.HALT) << 12


@dataclass(frozen=True)
class DecodedInst:
    """Decoded fields of a 16-bit RedCore-8 instruction word."""

    word: int
    opcode: Opcode
    rd: int
    rs1: int
    rs2: int
    func: int
    imm8: int
    imm_i_u8: int
    imm_s_u8: int
    imm_i_s: int
    imm_s_s: int


def decode_inst(word: int) -> DecodedInst:
    """Decode a 16-bit RedCore-8 machine word into all architectural fields."""
    w = word & 0xFFFF
    raw_i6 = w & 0x3F
    raw_s6 = ((w >> 6) & 0x38) | (w & 0x07)
    return DecodedInst(
        word=w,
        opcode=Opcode((w >> 12) & 0xF),
        rd=(w >> 9) & 0x7,
        rs1=(w >> 6) & 0x7,
        rs2=(w >> 3) & 0x7,
        func=w & 0x7,
        imm8=w & 0xFF,
        imm_i_u8=sext6(raw_i6),
        imm_s_u8=sext6(raw_s6),
        imm_i_s=to_signed6(raw_i6),
        imm_s_s=to_signed6(raw_s6),
    )


def eval_alu8(a: int, b: int, op: int) -> tuple[int, bool]:
    """Evaluate the 8-bit ALU matching circuits.lib.arithmetic.build_alu(8).

    Returns ``(result_u8, zero_flag)``.
    """
    ua = a & 0xFF
    ub = b & 0xFF
    sh = ub & 0x7
    if op == AluOp.ADD:
        res = (ua + ub) & 0xFF
    elif op == AluOp.SUB:
        res = (ua - ub) & 0xFF
    elif op == AluOp.AND:
        res = ua & ub
    elif op == AluOp.OR:
        res = ua | ub
    elif op == AluOp.XOR:
        res = ua ^ ub
    elif op == AluOp.SLL:
        res = (ua << sh) & 0xFF
    elif op == AluOp.SRL:
        res = ua >> sh
    elif op == AluOp.SRA:
        res = (to_signed8(ua) >> sh) & 0xFF
    elif op == AluOp.SLT:
        res = 1 if to_signed8(ua) < to_signed8(ub) else 0
    elif op == AluOp.SLTU:
        res = 1 if ua < ub else 0
    else:
        res = 0
    return res, (res == 0)


@dataclass
class Cpu8Snapshot:
    """Observable architectural state after a clock edge."""

    cycle: int
    pc: int
    inst: int
    io_out: int
    halted: bool
    regs: tuple[int, ...]
    ram: tuple[int, ...]


@dataclass
class Cpu8ReferenceModel:
    """Cycle-accurate golden architectural simulator for RedCore-8."""

    program: list[int]
    ram_words: int = 16
    rom_words: int | None = None
    pc: int = 0
    regs: list[int] = field(default_factory=lambda: [0] * 8)
    ram: list[int] = field(init=False)
    rom: list[int] = field(init=False)
    io_out: int = 0
    cycle: int = 0
    io_history: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.ram_words < 2 or (self.ram_words & (self.ram_words - 1)) != 0:
            raise ValueError("ram_words must be a power of two >= 2")
        size = 2
        while size < len(self.program):
            size <<= 1
        if self.rom_words is not None:
            if self.rom_words < len(self.program) or (self.rom_words & (self.rom_words - 1)) != 0:
                raise ValueError("rom_words must be a power of two >= len(program)")
            size = self.rom_words
        if size > 256:
            raise ValueError("RedCore-8 supports at most 256 instructions")
        self.rom = [w & 0xFFFF for w in self.program] + [0] * (size - len(self.program))
        self.ram = [0] * self.ram_words
        self.regs = [0] * 8

    @property
    def current_inst(self) -> int:
        return self.rom[self.pc & (len(self.rom) - 1)]

    @property
    def halted(self) -> bool:
        return Opcode((self.current_inst >> 12) & 0xF) is Opcode.HALT

    def reset(self) -> Cpu8Snapshot:
        """Apply a synchronous reset cycle (clears PC and OUT; suppresses writes)."""
        self.pc = 0
        self.io_out = 0
        self.cycle += 1
        return self.snapshot()

    def snapshot(self) -> Cpu8Snapshot:
        return Cpu8Snapshot(
            cycle=self.cycle,
            pc=self.pc,
            inst=self.current_inst,
            io_out=self.io_out,
            halted=self.halted,
            regs=tuple(self.regs),
            ram=tuple(self.ram),
        )

    def step(self) -> Cpu8Snapshot:
        """Execute one clock cycle on the current instruction at PC."""
        dec = decode_inst(self.current_inst)
        op = dec.opcode
        r1 = self.regs[dec.rs1]
        r2 = self.regs[dec.rs2]
        pc_plus_1 = (self.pc + 1) & 0xFF
        pc_branch = (self.pc + dec.imm_s_u8) & 0xFF
        ram_mask = self.ram_words - 1

        next_pc = pc_plus_1
        wb_val: int | None = None

        if op in (Opcode.ALU0, Opcode.ALU1):
            alu_op = ((int(op) & 1) << 3) | dec.func
            res, _ = eval_alu8(r1, r2, alu_op)
            wb_val = res
        elif op is Opcode.LDI:
            wb_val = dec.imm8
        elif op is Opcode.ADDI:
            wb_val = (r1 + dec.imm_i_u8) & 0xFF
        elif op is Opcode.LD:
            addr = (r1 + dec.imm_i_u8) & ram_mask
            wb_val = self.ram[addr]
        elif op is Opcode.ST:
            addr = (r1 + dec.imm_s_u8) & ram_mask
            self.ram[addr] = r2
        elif op is Opcode.BEQ:
            if r1 == r2:
                next_pc = pc_branch
        elif op is Opcode.BNE:
            if r1 != r2:
                next_pc = pc_branch
        elif op is Opcode.BLT:
            if to_signed8(r1) < to_signed8(r2):
                next_pc = pc_branch
        elif op is Opcode.BLTU:
            if r1 < r2:
                next_pc = pc_branch
        elif op is Opcode.BGE:
            if to_signed8(r1) >= to_signed8(r2):
                next_pc = pc_branch
        elif op is Opcode.JAL:
            wb_val = pc_plus_1
            next_pc = dec.imm8
        elif op is Opcode.JALR:
            wb_val = pc_plus_1
            next_pc = (r1 + dec.imm_i_u8) & 0xFF
        elif op is Opcode.OUT:
            self.io_out = r1
            self.io_history.append(self.io_out)
        elif op is Opcode.HALT:
            next_pc = self.pc

        if wb_val is not None and dec.rd != 0:
            self.regs[dec.rd] = wb_val & 0xFF
        self.regs[0] = 0
        self.pc = next_pc
        self.cycle += 1
        return self.snapshot()

    def run(self, max_cycles: int = 500) -> list[Cpu8Snapshot]:
        """Step until HALT is reached (or max_cycles elapse)."""
        trace: list[Cpu8Snapshot] = []
        for _ in range(max_cycles):
            if self.halted:
                break
            trace.append(self.step())
        return trace
