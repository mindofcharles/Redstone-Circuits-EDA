"""RV32I software reference model, ELF32 loader, and Clang toolchain."""

from circuits.rv32i.sw.elf import ElfError, ElfImage, load_elf32
from circuits.rv32i.sw.isa import (
    MMIO_FINISHER_ADDR,
    MMIO_UART_ADDR,
    RAM_BASE,
    RODATA_BASE,
    TEXT_BASE,
    RvDecoded,
    RvOpcode,
    Rv32iReferenceModel,
    Rv32iSnapshot,
    align_load_word,
    decode_rv32i,
    eval_alu32,
    to_signed32,
)
from circuits.rv32i.sw.toolchain import (
    RV32I_MMIO_HEADER,
    ToolchainError,
    ToolchainPaths,
    compile_asm_to_elf,
    compile_c_to_elf,
    find_toolchain,
    run_elf_on_qemu,
)

__all__ = [
    "ElfError",
    "ElfImage",
    "MMIO_FINISHER_ADDR",
    "MMIO_UART_ADDR",
    "RAM_BASE",
    "RODATA_BASE",
    "RV32I_MMIO_HEADER",
    "Rv32iReferenceModel",
    "Rv32iSnapshot",
    "RvDecoded",
    "RvOpcode",
    "TEXT_BASE",
    "ToolchainError",
    "ToolchainPaths",
    "align_load_word",
    "compile_asm_to_elf",
    "compile_c_to_elf",
    "decode_rv32i",
    "eval_alu32",
    "find_toolchain",
    "load_elf32",
    "run_elf_on_qemu",
    "to_signed32",
]
