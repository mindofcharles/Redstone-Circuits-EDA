# Running Custom Programs on RedCore-8 and RV32I

This guide describes how to assemble, simulate, cross-verify, and export custom programs on the built-in eight-bit `RedCore-8` (`circuits.cpu8`) and thirty-two-bit `RV32I` (`circuits.rv32i`) processors.

## Custom Assembly on `RedCore-8`

`RedCore-8` executes sixteen-bit instructions assembled by `circuits.cpu8.assemble()` and simulated cycle by cycle through `Cpu8Runner`.

Each `step_cycle()` call drives one rising and falling clock edge on the three-dimensional Redstone processor and asserts that `pc`, `io_out`, and `halted` match `Cpu8ReferenceModel`.

Both `build_cpu8()` and `Cpu8Runner` support `density="dense"` (default, `~31%` occupancy) and `density="spacious"` (wider inter-macro aisles for visual inspection), as well as `tech=DenseTech().with_overrides(...)` for swapping memory implementations.

```python
from circuits.cpu8 import Cpu8Runner, assemble, build_cpu8
from rsceda.export import export_world_to_anvil, wrap_module_for_minecraft

# Compute the sum 1 + 2 + ... + 10 = 55 and write it to io_out.
asm_source = """
    LDI R1, 10
    LDI R2, 0
loop:
    ADD R2, R2, R1
    ADDI R1, R1, -1
    BNE R1, R0, loop
    OUT R2
    HALT
"""

runner = Cpu8Runner(asm_source, ram_words=8, density="dense")
res = runner.run_until_halt(max_cycles=60, verify_against_ref=True)
assert res.halted
assert res.io_outputs == (55,)
print(f"Halted in {res.cycles} cycles ({res.total_game_ticks} gt), io_outputs={res.io_outputs}")

# Export the same custom program burned into Instruction ROM.
words = assemble(asm_source)
cpu_mod, _ = build_cpu8(words, ram_words=8, density="dense")
wrapped = wrap_module_for_minecraft(cpu_mod, attach_input_levers=True, attach_output_lamps=True)
export_world_to_anvil(
    wrapped,
    "./exports/Custom_RedCore8_Sum10",
    level_name="RSCEDA RedCore-8 Sum10",
    overwrite=True,
)
```

You can also simulate or export a custom RedCore-8 assembly file directly from the command line:

```bash
./venv/bin/python -m cli run cpu8 --asm path/to/program.asm --words 16
./venv/bin/python -m cli export cpu8 --asm path/to/program.asm --density spacious --out ./exports/RSCEDA_Custom8
```

For autonomous self-clocked hardware without manual clock toggling, pass the assembly source to `build_clocked_cpu8(asm_source, half_period_rt=..., ram_words=8)`, which attaches an internal `ClockGenerator` controlled by `enable` and `rst`.

Refer to [docs/cpu8_isa.md](../cpu8_isa.md) for the full instruction table, register conventions, and pseudo-instructions.

## Custom Bare-Metal C on `RV32I`

The thirty-two-bit `RV32I` processor uses a `qemu-system-riscv32` `virt`-compatible memory map (`IROM` at `0x80000000`, `DROM` at `0x80008000`, `RAM` at `0x80010000`, `UART` at `0x10000000`, and `TEST_FINISHER` at `0x00100000`).

`compile_c_to_elf()` generates `redstone_rv32i.h` automatically in the build directory, providing three memory-mapped output helpers:

- `uart_putc(char c)`: Writes one byte to `0x10000000`.
- `uart_puts(const char *s)`: Writes a NUL-terminated string byte by byte to `0x10000000`.
- `uart_puthex32(uint32_t v)`: Writes eight uppercase hexadecimal digits followed by `\n`.

Returning from `main()` writes `0x5555` to `TEST_FINISHER` (`0x00100000`), which terminates QEMU and asserts the hardware `halted` latch on the Redstone processor.

### Compiling, Verifying Against QEMU, and Simulating in 3D Redstone

```python
import tempfile

from circuits.rv32i import (
    Rv32iReferenceModel,
    Rv32iRunner,
    compile_c_to_elf,
    run_elf_on_qemu,
)

c_source = """
#include "redstone_rv32i.h"

int main(void) {
    volatile int total = 0;
    for (int i = 1; i <= 5; i++) {
        total += i * i;
    }
    uart_puthex32((uint32_t)total);
    return 0;
}
"""

with tempfile.TemporaryDirectory() as td:
    elf_path, image = compile_c_to_elf(c_source, td, ram_bytes=128)

    # 1. Cross-check against the software reference model (fast).
    ref = Rv32iReferenceModel(image.text_words, rodata_words=image.rodata_words, ram_words=32)
    ref.run(max_cycles=500)
    assert bytes(ref.uart_bytes) == b"00000037\n"

    # 2. Cross-check against qemu-system-riscv32 (if installed).
    qemu_out = run_elf_on_qemu(elf_path)
    assert qemu_out == b"00000037\n"

    # 3. Execute on the 3D Redstone RV32I processor and check every cycle against ref.
    runner = Rv32iRunner(image, ram_words=32)
    res = runner.run_until_halt(max_cycles=500, verify_against_ref=True)
    assert res.halted
    assert res.uart_bytes == b"00000037\n"
    print(f"RV32I halted in {res.cycles} cycles, uart={res.uart_bytes!r}")
```

### Running or Exporting a Custom C File or ELF Directly via CLI

Once a bare-metal C file or ELF32 binary is ready, the unified `rsceda` CLI simulates it or exports a Minecraft Java Edition `1.21.1` world save:

```bash
./venv/bin/python -m cli run rv32i --c-file path/to/program.c --words 32
./venv/bin/python -m cli export rv32i --c-file path/to/program.c --words 32 --out ./exports/RSCEDA_CustomC
./venv/bin/python -m cli export rv32i --elf path/to/program.elf --words 32 --out ./exports/RSCEDA_CustomELF
```

Pass `--words` (or `--ram-words`) with a power-of-two depth matching the stack and data size required by the program (default `32` words, or `128` bytes).

Refer to [docs/rv32i_arch.md](../rv32i_arch.md) and [docs/minecraft_export.md](../minecraft_export.md) for memory-map details and additional CLI flags.
