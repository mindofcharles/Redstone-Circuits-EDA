"""Local Clang, LLD, and QEMU bare-metal RV32I toolchain wrapper."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from circuits.rv32i.sw.elf import ElfImage, load_elf32
from circuits.rv32i.sw.isa import MMIO_FINISHER_ADDR, MMIO_UART_ADDR, RAM_BASE, RODATA_BASE, TEXT_BASE


class ToolchainError(RuntimeError):
    """Raised when Clang, LLD, or QEMU fails or is unavailable."""


@dataclass(frozen=True)
class ToolchainPaths:
    """Resolved absolute paths to local LLVM and QEMU binaries."""

    clang: str
    ld_lld: str
    qemu_system_riscv32: str | None


def find_toolchain() -> ToolchainPaths:
    """Locate local clang, ld.lld, and optional qemu-system-riscv32 binaries."""
    search_dirs = ["/opt/homebrew/opt/llvm/bin", "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"]

    def locate(name: str) -> str | None:
        found = shutil.which(name)
        if found:
            return found
        for d in search_dirs:
            cand = Path(d) / name
            if cand.is_file():
                return str(cand)
        return None

    clang = locate("clang")
    ld_lld = locate("ld.lld")
    if not clang or not ld_lld:
        raise ToolchainError(
            f"Missing LLVM RV32I toolchain (clang={clang!r}, ld.lld={ld_lld!r})"
        )
    return ToolchainPaths(
        clang=clang,
        ld_lld=ld_lld,
        qemu_system_riscv32=locate("qemu-system-riscv32"),
    )


def _make_linker_script() -> str:
    return f"""ENTRY(_start)
SECTIONS {{
  . = 0x{TEXT_BASE:08X};
  .text : {{
    *(.text.start)
    *(.text*)
  }}
  . = 0x{RODATA_BASE:08X};
  .rodata : {{
    *(.rodata*)
    *(.srodata*)
  }}
  . = 0x{RAM_BASE:08X};
  .data : {{
    *(.data*)
    *(.sdata*)
  }}
  .bss : {{
    *(.bss*)
    *(.sbss*)
    *(COMMON)
  }}
}}
"""


def _make_crt0_asm(ram_bytes: int) -> str:
    sp_top = RAM_BASE + ram_bytes
    return f""".section .text.start,"ax",@progbits
.globl _start
_start:
    li sp, 0x{sp_top:08X}
    call main
    li t0, 0x{MMIO_FINISHER_ADDR:08X}
    li t1, 0x5555
    sw t1, 0(t0)
1:
    j 1b

.section .text.__mulsi3,"ax",@progbits
.globl __mulsi3
__mulsi3:
    mv t0, a0
    mv t1, a1
    li a0, 0
1:
    beqz t1, 2f
    andi t2, t1, 1
    beqz t2, 3f
    add a0, a0, t0
3:
    slli t0, t0, 1
    srli t1, t1, 1
    j 1b
2:
    ret
"""


RV32I_MMIO_HEADER = f"""#ifndef REDSTONE_RV32I_H
#define REDSTONE_RV32I_H

#include <stdint.h>

#define UART0_BYTE ((volatile uint8_t *)0x{MMIO_UART_ADDR:08X}U)
#define UART0_WORD ((volatile uint32_t *)0x{MMIO_UART_ADDR:08X}U)
#define TEST_FINISHER ((volatile uint32_t *)0x{MMIO_FINISHER_ADDR:08X}U)

static inline void uart_putc(char c) {{
    *UART0_BYTE = (uint8_t)c;
}}

static inline void uart_puts(const char *s) {{
    while (*s) {{
        uart_putc(*s++);
    }}
}}

static inline void uart_puthex32(uint32_t v) {{
    static const char hex[16] = "0123456789ABCDEF";
    for (int i = 28; i >= 0; i -= 4) {{
        uart_putc(hex[(v >> i) & 0xFU]);
    }}
    uart_putc('\\n');
}}

#endif
"""


def _run_cmd(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[bytes]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace")
        raise ToolchainError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{stderr}")
    return proc


def compile_c_to_elf(
    c_source: str,
    work_dir: str | Path,
    *,
    ram_bytes: int = 256,
    opt_level: str = "O2",
    include_crt0: bool = True,
) -> tuple[Path, ElfImage]:
    """Compile a freestanding C source string into a bare-metal RV32I ELF32 binary."""
    tools = find_toolchain()
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)

    (wd / "redstone_rv32i.h").write_text(RV32I_MMIO_HEADER, encoding="utf-8")
    ld_path = wd / "link.ld"
    ld_path.write_text(_make_linker_script(), encoding="utf-8")

    c_path = wd / "prog.c"
    c_path.write_text(c_source, encoding="utf-8")
    c_obj = wd / "prog.o"

    _run_cmd(
        [
            tools.clang,
            "--target=riscv32",
            "-march=rv32i",
            "-mabi=ilp32",
            f"-{opt_level}",
            "-ffreestanding",
            "-nostdlib",
            "-fno-builtin",
            "-fno-pic",
            "-ffunction-sections",
            "-fdata-sections",
            "-I",
            str(wd),
            "-c",
            str(c_path),
            "-o",
            str(c_obj),
        ]
    )

    objs = [str(c_obj)]
    if include_crt0:
        crt_path = wd / "crt0.S"
        crt_path.write_text(_make_crt0_asm(ram_bytes), encoding="utf-8")
        crt_obj = wd / "crt0.o"
        _run_cmd(
            [
                tools.clang,
                "--target=riscv32",
                "-march=rv32i",
                "-mabi=ilp32",
                "-c",
                str(crt_path),
                "-o",
                str(crt_obj),
            ]
        )
        objs.insert(0, str(crt_obj))

    elf_path = wd / "prog.elf"
    _run_cmd([tools.ld_lld, "--gc-sections", "-T", str(ld_path), *objs, "-o", str(elf_path)])
    return elf_path, load_elf32(elf_path)


def compile_asm_to_elf(
    asm_source: str,
    work_dir: str | Path,
) -> tuple[Path, ElfImage]:
    """Assemble RV32I GNU/LLVM assembly source into a bare-metal ELF32 binary."""
    tools = find_toolchain()
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)

    ld_path = wd / "link.ld"
    ld_path.write_text(_make_linker_script(), encoding="utf-8")
    s_path = wd / "prog.S"
    s_path.write_text(asm_source, encoding="utf-8")
    obj_path = wd / "prog.o"
    elf_path = wd / "prog.elf"

    _run_cmd(
        [
            tools.clang,
            "--target=riscv32",
            "-march=rv32i",
            "-mabi=ilp32",
            "-c",
            str(s_path),
            "-o",
            str(obj_path),
        ]
    )
    _run_cmd([tools.ld_lld, "-T", str(ld_path), str(obj_path), "-o", str(elf_path)])
    return elf_path, load_elf32(elf_path)


def run_elf_on_qemu(elf_path: str | Path, *, timeout_sec: float = 5.0) -> bytes:
    """Execute a bare-metal RV32I ELF binary on qemu-system-riscv32 and return UART output."""
    tools = find_toolchain()
    if not tools.qemu_system_riscv32:
        raise ToolchainError("qemu-system-riscv32 not found on PATH")
    proc = subprocess.run(
        [
            tools.qemu_system_riscv32,
            "-machine",
            "virt",
            "-bios",
            "none",
            "-nographic",
            "-kernel",
            str(elf_path),
        ],
        capture_output=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace")
        raise ToolchainError(f"QEMU exited with code {proc.returncode}: {stderr}")
    return proc.stdout
