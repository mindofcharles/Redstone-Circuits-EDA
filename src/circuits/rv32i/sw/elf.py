"""Zero-dependency ELF32 little-endian RISC-V binary parser."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

from circuits.rv32i.sw.isa import RAM_BASE, RODATA_BASE, TEXT_BASE

_ELF_MAGIC = b"\x7fELF"
_ELFCLASS32 = 1
_ELFDATA2LSB = 1
_EM_RISCV = 243
_SHT_NOBITS = 8
_SHF_ALLOC = 0x2


class ElfError(ValueError):
    """Raised when an input file is not a valid RV32 little-endian ELF32 image."""


@dataclass(frozen=True)
class ElfImage:
    """Extracted memory sections from a bare-metal RV32I ELF32 binary."""

    entry: int
    text_words: tuple[int, ...]
    rodata_words: tuple[int, ...]
    text_base: int = TEXT_BASE
    rodata_base: int = RODATA_BASE
    ram_base: int = RAM_BASE


def _bytes_to_words_le(buf: bytearray | bytes) -> tuple[int, ...]:
    if not buf:
        return ()
    rem = len(buf) % 4
    padded = bytes(buf) + (b"\x00" * ((4 - rem) % 4))
    return tuple(
        struct.unpack_from("<I", padded, off)[0] for off in range(0, len(padded), 4)
    )


def load_elf32(path: str | Path) -> ElfImage:
    """Parse a little-endian RISC-V ELF32 file into instruction and rodata word arrays."""
    raw = Path(path).read_bytes()
    if len(raw) < 52 or raw[:4] != _ELF_MAGIC:
        raise ElfError("Not a valid ELF binary")
    if raw[4] != _ELFCLASS32 or raw[5] != _ELFDATA2LSB:
        raise ElfError("Expected 32-bit little-endian ELF32 binary")

    (
        _e_type,
        e_machine,
        _e_version,
        e_entry,
        _e_phoff,
        e_shoff,
        _e_flags,
        _e_ehsize,
        _e_phentsize,
        _e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = struct.unpack_from("<HHIIIIIHHHHHH", raw, 16)

    if e_machine != _EM_RISCV:
        raise ElfError(f"Expected EM_RISCV (243), got e_machine={e_machine}")

    # Collect allocated non-NOBITS sections by address range (TEXT vs RODATA).
    text_bytes: dict[int, int] = {}
    rodata_bytes: dict[int, int] = {}

    if e_shoff and e_shnum:
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            (
                _sh_name,
                sh_type,
                sh_flags,
                sh_addr,
                sh_offset,
                sh_size,
                _sh_link,
                _sh_info,
                _sh_addralign,
                _sh_entsize,
            ) = struct.unpack_from("<IIIIIIIIII", raw, off)
            if not (sh_flags & _SHF_ALLOC) or sh_type == _SHT_NOBITS or sh_size == 0:
                continue
            chunk = raw[sh_offset : sh_offset + sh_size]
            if TEXT_BASE <= sh_addr < RODATA_BASE:
                rel = sh_addr - TEXT_BASE
                for idx, byte in enumerate(chunk):
                    text_bytes[rel + idx] = byte
            elif RODATA_BASE <= sh_addr < RAM_BASE:
                rel = sh_addr - RODATA_BASE
                for idx, byte in enumerate(chunk):
                    rodata_bytes[rel + idx] = byte
            elif sh_addr >= RAM_BASE:
                # Initialized .data sections placed in RAM are expected to be loaded via LMA
                # inside RODATA by _start if non-empty; check if any unexpected section landed here.
                pass

    if not text_bytes:
        raise ElfError("ELF image contains no allocated .text bytes at 0x80000000")

    text_buf = bytearray(max(text_bytes) + 1)
    for k, v in text_bytes.items():
        text_buf[k] = v

    rodata_buf = bytearray(max(rodata_bytes) + 1) if rodata_bytes else bytearray()
    for k, v in rodata_bytes.items():
        rodata_buf[k] = v

    return ElfImage(
        entry=e_entry,
        text_words=_bytes_to_words_le(text_buf),
        rodata_words=_bytes_to_words_le(rodata_buf),
    )
