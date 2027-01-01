# RV32I Three-Dimensional Redstone Processor Architecture

This document specifies the architecture, memory map, instruction coverage, hardware organization, and bare-metal toolchain integration of the thirty-two-bit RISC-V (`RV32I`) processor in `circuits.rv32i`.

The processor implements the unprivileged thirty-two-bit base integer instruction set (`RV32I`) and memory-mapped input/output compatible with the `qemu-system-riscv32` `virt` machine so ELF32 binaries compiled by `clang` and `ld.lld` execute identically on QEMU and the three-dimensional Redstone simulator.

## Supported Instruction Set

The hardware executes the complete thirty-two-bit base integer compute, branch, jump, and byte-addressable load/store instruction set.

- **Upper Immediate and Jump Instructions**: `LUI`, `AUIPC`, `JAL`, and `JALR`.
- **Conditional Branch Instructions**: `BEQ`, `BNE`, `BLT`, `BGE`, `BLTU`, and `BGEU`.
- **Integer Register-Immediate Instructions**: `ADDI`, `SLTI`, `SLTIU`, `XORI`, `ORI`, `ANDI`, `SLLI`, `SRLI`, and `SRAI`.
- **Integer Register-Register Instructions**: `ADD`, `SUB`, `SLL`, `SLT`, `SLTU`, `XOR`, `SRL`, `SRA`, `OR`, and `AND`.
- **Byte, Halfword, and Word Memory Instructions**: `LB`, `LBU`, `LH`, `LHU`, `LW`, `SB`, `SH`, and `SW`.
- **System and Ordering Instructions**: `FENCE` executes as a no-operation; `ECALL` and `EBREAK` assert the hardware `halted` latch until synchronous reset.

## QEMU-Compatible Bare-Metal Memory Map

To allow identical bare-metal ELF binaries to run on both `qemu-system-riscv32 -machine virt -bios none -nographic` and the three-dimensional Redstone processor, address decoding uses five upper address bits (`addr[31]`, `addr[28]`, `addr[20]`, `addr[16]`, and `addr[15]`) to partition four memory regions.

| Address Range | Region | Purpose |
| :--- | :--- | :--- |
| `0x80000000` | Instruction Read-Only Memory (`IROM`) | Stores `.text` machine code; `PC` powers on and resets synchronously to `0x80000000` |
| `0x80008000` | Data Read-Only Memory (`DROM`, optional) | Stores `.rodata` string literals and constant lookup tables readable by `LB`, `LH`, and `LW` |
| `0x80010000` | Data Random-Access Memory (`RAM`) | Stores `.data`, `.bss`, and the C stack across four parallel byte-wide memory banks |
| `0x10000000` | Output Register (`MMIO_UART`) | Matches QEMU `virt` UART0; `SB`, `SH`, or `SW` latches the written value into `io_out` and raises `io_we` |
| `0x00100000` | Halt Register (`MMIO_FINISHER`) | Matches QEMU `virt` SiFive Test Finisher; writing `0x5555` (or any word) latches `halted = 1` and freezes `PC` |

## Hardware Microarchitecture

The processor package separates pure software tooling (`circuits.rv32i.sw`: ISA reference model, ELF32 loader, Clang/LLD/QEMU driver), three-dimensional hardware builders (`circuits.rv32i.hw`), and the cycle-accurate verification runner (`circuits.rv32i.runner`).

The processor uses a single-cycle Harvard datapath built from reusable modules in `circuits.lib` interconnected through shared three-dimensional floorplanning helpers (`rsceda.hdl.floorplan`, including four-deck `route_stacked_return`, direct `build_bus_mux3` writeback/next-PC stages, and optional dual-sided North/South placement) and a configurable `BackplaneRouter` (`track_floors = 9`, `col_clearance = 2`, `y_dst = 40` under the default `LayoutConfig.compact()`, or a flattened single-floor backplane under `LayoutConfig.spacious()`).

- **Program Counter (`PC`, `circuits.rv32i.hw.pc_stage`)**: A thirty-two-bit synchronous two-deck `Register` whose most significant bit (`bit 31`) is inverted at both input and output so power-on and synchronous reset yield `0x80000000`.
- **Instruction Fetch and Latch Barrier**: A multi-deck instruction `ROM` (`col_pitch = 4` in compact mode) feeds a thirty-two-bit active-high-lock repeater latch bank (`IR_latch`) locked directly by `clk == 1`, holding decoded instruction and write-enable lines stable during clock-gated writes to `RegisterFile`, `RAM`, and memory-mapped output registers.
- **Immediate Generator (`circuits.rv32i.hw.immgen`, `circuits.rv32i.hw.slice_mux`)**: Reconstructs all five RISC-V immediate formats (`I`, `S`, `B`, `U`, and `J`) in parallel using four-floor vertical bit-slice multiplexers (`slice_pitch = 4`) with Left-Edge packed Z-shifts that exploit fixed RISC-V bit alignments.
- **Control Unit (`circuits.rv32i.hw.control`)**: Multi-deck micro-ROMs (`col_pitch = 4`) indexed by `inst[6:2]`, `funct3`, upper address bits, and byte-mask keys, combined with `inst[30]`, Arithmetic Logic Unit branch flags (`zero`, `result[0]`), reset gating, and memory-mapped address decoding.
- **Register File and Arithmetic Logic Unit**: Directly reuses vertically stacked four-deck `build_register_file(32, 32, zero_reg=True, layout=...)` (`408 x 48 x 86` in compact mode, enforcing `x0 == 0` in hardware) and `build_alu(32, layout=...)` (`107 x 50 x 151` in compact mode with a unified nine-block-tall seven-operation core, two-tier glass-diode control PLA, hold-bypass three-floor S-folded unidirectional shifters, and a seven-block-wide switchback output shaft, supporting all ten RISC-V operations).
- **Byte-Addressable Data Memory (`circuits.rv32i.hw.mem_align`, `circuits.rv32i.hw.load_align`)**: Uses four parallel vertically stacked eight-bit `RAM` banks (`Bank0` through `Bank3`) sharing word address `addr[..:2]` with per-bank write enables generated from `addr[1:0]` and `funct3`, paired with four-floor vertical bit-slice `StoreAlign` byte replication and `LoadAlign` byte/halfword extraction and sign/zero extension.

## Dense Datapath Stages

`build_rv32i_dense_execute` assembles the 32-register file, operand selectors, folded arithmetic logic unit, and writeback selector into a clocked register-to-register loop.

The two operand words use separate parallel tracks over the register-file roof and descend beside the four arithmetic banks.

The writeback selector captures an arithmetic, load, or link value on `lock`, then releases a write edge from its final lock tap.

The stage also exposes the arithmetic result, zero flag, and raw second-register value for address generation, branch evaluation, and stores.

`build_rv32i_dense_memory_map` uses the same upper address bits as the complete processor to select RAM, optional read-only data, UART stores, and finisher stores.

The word address and byte offset enter on separate buses, and `funct3` controls both byte writes and load alignment.

RAM and read-only data share one load aligner, and `io_we` and `halt_set` feed the processor's output and halt registers.

`build_rv32i_dense_datapath` sends the ALU address and second register value to memory and returns the aligned load word to writeback.

The compact placement overlaps the load-aligner end of the memory module with the execution footprint.

Parallel launch lanes carry the load word across the memory face, and a raised connector leaves the neighboring link address accessible.

The integration test drives the selectors and RAM and register commit edges directly. It executes a word store, a word reload, a signed byte load, and a load from read-only data.

| Stage | Dimensions in blocks | Placed blocks |
| --- | ---: | ---: |
| Dense execution and writeback | 136 x 97 x 181 | 202,019 |
| Dense memory map with 32 RAM words and four read-only words | 240 x 102 x 188 | 102,207 |
| Joined datapath with the same RAM and read-only data | 351 x 103 x 190 | 340,783 |

The stage tests exercise cross-byte carry, shifts, register zero, byte and halfword writes, signed loads, and memory-mapped store selection.

Integration with instruction fetch, program-counter sequencing, and processor control is tracked in the dense migration roadmap.
