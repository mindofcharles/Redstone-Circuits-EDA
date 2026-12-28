"""Two-pass assembler and disassembler for RedCore-8 assembly language."""

from __future__ import annotations

import re

from circuits.cpu8.sw.isa import (
    ALU_BY_OPCODE_FUNC,
    ALU_MNEMONICS,
    Opcode,
    decode_inst,
    encode_alu,
    encode_halt,
    encode_i6,
    encode_out,
    encode_s6,
    encode_u8,
)

_REG_ALIASES: dict[str, int] = {
    "R0": 0,
    "ZERO": 0,
    "R1": 1,
    "R2": 2,
    "R3": 3,
    "R4": 4,
    "R5": 5,
    "R6": 6,
    "RA": 6,
    "R7": 7,
    "SP": 7,
}

_MEM_RE = re.compile(r"^\[\s*([A-Za-z0-9_]+)\s*(?:([+-])\s*([^]]+?))?\s*\]$")
_MEM_OFFSET_BASE_RE = re.compile(r"^([^()]+)\(\s*([A-Za-z0-9_]+)\s*\)$")


class AssemblyError(ValueError):
    """Raised when RedCore-8 assembly source contains a syntax or range error."""


def _parse_reg(token: str, lineno: int) -> int:
    key = token.strip().upper()
    if key not in _REG_ALIASES:
        raise AssemblyError(f"Line {lineno}: invalid register {token!r}")
    return _REG_ALIASES[key]


def _parse_int(token: str, lineno: int) -> int:
    s = token.strip()
    try:
        return int(s, 0)
    except ValueError as exc:
        raise AssemblyError(f"Line {lineno}: invalid integer literal {token!r}") from exc


def _parse_mem_operand(token: str, lineno: int) -> tuple[int, int]:
    """Parse ``[rs1]``, ``[rs1 + off]``, ``[rs1 - off]``, or ``off(rs1)``."""
    s = token.strip()
    m = _MEM_RE.match(s)
    if m:
        base = _parse_reg(m.group(1), lineno)
        if m.group(2) is None:
            return base, 0
        sign = -1 if m.group(2) == "-" else 1
        offset = sign * _parse_int(m.group(3), lineno)
        return base, offset
    m2 = _MEM_OFFSET_BASE_RE.match(s)
    if m2:
        offset = _parse_int(m2.group(1), lineno)
        base = _parse_reg(m2.group(2), lineno)
        return base, offset
    raise AssemblyError(
        f"Line {lineno}: expected memory operand like [R1 + 2] or 2(R1), got {token!r}"
    )


def _split_operands(rest: str) -> list[str]:
    if not rest.strip():
        return []
    return [part.strip() for part in rest.split(",")]


def _resolve_target(
    token: str,
    labels: dict[str, int],
    *,
    pc: int,
    relative: bool,
    lineno: int,
) -> int:
    s = token.strip()
    if s in labels:
        addr = labels[s]
        return (addr - pc) if relative else addr
    return _parse_int(s, lineno)


def assemble(source: str) -> list[int]:
    """Assemble RedCore-8 assembly source into a list of 16-bit machine words."""
    # Pass 1: strip comments, record labels, collect instruction lines.
    labels: dict[str, int] = {}
    parsed_lines: list[tuple[int, str, list[str]]] = []

    for lineno, raw_line in enumerate(source.splitlines(), start=1):
        # Strip ';' or '#' comments.
        line = re.split(r"[;#]", raw_line, maxsplit=1)[0].strip()
        if not line:
            continue

        # Support one or more leading labels on the same line (e.g. "loop: ADD ...").
        while ":" in line:
            before, after = line.split(":", 1)
            label = before.strip()
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", label):
                raise AssemblyError(f"Line {lineno}: invalid label name {label!r}")
            if label in labels:
                raise AssemblyError(f"Line {lineno}: duplicate label {label!r}")
            labels[label] = len(parsed_lines)
            line = after.strip()
            if not line:
                break

        if not line:
            continue

        parts = line.split(None, 1)
        mnemonic = parts[0].upper()
        operands = _split_operands(parts[1] if len(parts) > 1 else "")
        parsed_lines.append((lineno, mnemonic, operands))

    # Pass 2: encode each instruction word.
    words: list[int] = []
    for pc, (lineno, mnem, ops) in enumerate(parsed_lines):
        try:
            word = _encode_line(mnem, ops, labels, pc, lineno)
        except ValueError as exc:
            if isinstance(exc, AssemblyError):
                raise
            raise AssemblyError(f"Line {lineno} ({mnem}): {exc}") from exc
        words.append(word)
    return words


def _require_arity(mnem: str, ops: list[str], count: int, lineno: int) -> None:
    if len(ops) != count:
        raise AssemblyError(
            f"Line {lineno}: {mnem} expects {count} operand(s), got {len(ops)}"
        )


def _encode_line(
    mnem: str,
    ops: list[str],
    labels: dict[str, int],
    pc: int,
    lineno: int,
) -> int:
    # Pseudo-instructions
    if mnem == "NOP":
        _require_arity(mnem, ops, 0, lineno)
        return encode_alu("ADD", 0, 0, 0)
    if mnem == "MOV":
        _require_arity(mnem, ops, 2, lineno)
        return encode_i6(Opcode.ADDI, _parse_reg(ops[0], lineno), _parse_reg(ops[1], lineno), 0)
    if mnem == "JMP":
        _require_arity(mnem, ops, 1, lineno)
        target = _resolve_target(ops[0], labels, pc=pc, relative=False, lineno=lineno)
        return encode_u8(Opcode.JAL, 0, target)
    if mnem == "CALL":
        _require_arity(mnem, ops, 1, lineno)
        target = _resolve_target(ops[0], labels, pc=pc, relative=False, lineno=lineno)
        return encode_u8(Opcode.JAL, 6, target)
    if mnem == "RET":
        _require_arity(mnem, ops, 0, lineno)
        return encode_i6(Opcode.JALR, 0, 6, 0)
    if mnem == "BGT":
        _require_arity(mnem, ops, 3, lineno)
        off = _resolve_target(ops[2], labels, pc=pc, relative=True, lineno=lineno)
        return encode_s6(Opcode.BLT, _parse_reg(ops[1], lineno), _parse_reg(ops[0], lineno), off)
    if mnem == "BLE":
        _require_arity(mnem, ops, 3, lineno)
        off = _resolve_target(ops[2], labels, pc=pc, relative=True, lineno=lineno)
        return encode_s6(Opcode.BGE, _parse_reg(ops[1], lineno), _parse_reg(ops[0], lineno), off)

    # Canonical instructions
    if mnem in ALU_MNEMONICS:
        _require_arity(mnem, ops, 3, lineno)
        return encode_alu(
            mnem,
            _parse_reg(ops[0], lineno),
            _parse_reg(ops[1], lineno),
            _parse_reg(ops[2], lineno),
        )
    if mnem == "LDI":
        _require_arity(mnem, ops, 2, lineno)
        val = _resolve_target(ops[1], labels, pc=pc, relative=False, lineno=lineno)
        return encode_u8(Opcode.LDI, _parse_reg(ops[0], lineno), val)
    if mnem == "ADDI":
        _require_arity(mnem, ops, 3, lineno)
        return encode_i6(
            Opcode.ADDI,
            _parse_reg(ops[0], lineno),
            _parse_reg(ops[1], lineno),
            _parse_int(ops[2], lineno),
        )
    if mnem == "LD":
        _require_arity(mnem, ops, 2, lineno)
        rd = _parse_reg(ops[0], lineno)
        base, off = _parse_mem_operand(ops[1], lineno)
        return encode_i6(Opcode.LD, rd, base, off)
    if mnem == "ST":
        _require_arity(mnem, ops, 2, lineno)
        base, off = _parse_mem_operand(ops[0], lineno)
        rs2 = _parse_reg(ops[1], lineno)
        return encode_s6(Opcode.ST, base, rs2, off)
    if mnem in ("BEQ", "BNE", "BLT", "BLTU", "BGE"):
        _require_arity(mnem, ops, 3, lineno)
        off = _resolve_target(ops[2], labels, pc=pc, relative=True, lineno=lineno)
        return encode_s6(
            Opcode[mnem],
            _parse_reg(ops[0], lineno),
            _parse_reg(ops[1], lineno),
            off,
        )
    if mnem == "JAL":
        _require_arity(mnem, ops, 2, lineno)
        target = _resolve_target(ops[1], labels, pc=pc, relative=False, lineno=lineno)
        return encode_u8(Opcode.JAL, _parse_reg(ops[0], lineno), target)
    if mnem == "JALR":
        if len(ops) == 2:
            return encode_i6(
                Opcode.JALR, _parse_reg(ops[0], lineno), _parse_reg(ops[1], lineno), 0
            )
        _require_arity(mnem, ops, 3, lineno)
        return encode_i6(
            Opcode.JALR,
            _parse_reg(ops[0], lineno),
            _parse_reg(ops[1], lineno),
            _parse_int(ops[2], lineno),
        )
    if mnem == "OUT":
        _require_arity(mnem, ops, 1, lineno)
        return encode_out(_parse_reg(ops[0], lineno))
    if mnem == "HALT":
        _require_arity(mnem, ops, 0, lineno)
        return encode_halt()

    raise AssemblyError(f"Line {lineno}: unknown mnemonic {mnem!r}")


def disassemble_word(word: int) -> str:
    """Format a single 16-bit machine word as a readable RedCore-8 instruction."""
    d = decode_inst(word)
    op = d.opcode
    if op in (Opcode.ALU0, Opcode.ALU1):
        name = ALU_BY_OPCODE_FUNC.get((int(op), d.func), f"ALU?({int(op)},{d.func})")
        return f"{name} R{d.rd}, R{d.rs1}, R{d.rs2}"
    if op is Opcode.LDI:
        return f"LDI R{d.rd}, {d.imm8}"
    if op is Opcode.ADDI:
        return f"ADDI R{d.rd}, R{d.rs1}, {d.imm_i_s}"
    if op is Opcode.LD:
        off = f" + {d.imm_i_s}" if d.imm_i_s >= 0 else f" - {-d.imm_i_s}"
        return f"LD R{d.rd}, [R{d.rs1}{off}]"
    if op is Opcode.ST:
        off = f" + {d.imm_s_s}" if d.imm_s_s >= 0 else f" - {-d.imm_s_s}"
        return f"ST [R{d.rs1}{off}], R{d.rs2}"
    if op in (Opcode.BEQ, Opcode.BNE, Opcode.BLT, Opcode.BLTU, Opcode.BGE):
        return f"{op.name} R{d.rs1}, R{d.rs2}, {d.imm_s_s}"
    if op is Opcode.JAL:
        return f"JAL R{d.rd}, {d.imm8}"
    if op is Opcode.JALR:
        return f"JALR R{d.rd}, R{d.rs1}, {d.imm_i_s}"
    if op is Opcode.OUT:
        return f"OUT R{d.rs1}"
    if op is Opcode.HALT:
        return "HALT"
    return f"WORD 0x{d.word:04X}"


def disassemble(words: list[int] | tuple[int, ...]) -> str:
    """Disassemble a sequence of 16-bit machine words with PC addresses."""
    return "\n".join(f"{pc:03d}: {disassemble_word(w)}" for pc, w in enumerate(words))
