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

To allow identical bare-metal ELF binaries to run on both `qemu-system-riscv32 -machine virt -bios none -nographic` and the three-dimensional Redstone processor, address decoding uses five upper address bits (`addr[31]`, `addr[28]`, `addr[20]`, `addr[16]`, and `addr[15]`) to partition five memory regions.

| Address Range | Region | Purpose |
| :--- | :--- | :--- |
| `0x80000000` | Instruction Read-Only Memory (`IROM`) | Stores `.text` machine code; `PC` powers on and resets synchronously to `0x80000000` |
| `0x80008000` | Data Read-Only Memory (`DROM`, optional) | Stores `.rodata` string literals and constant lookup tables readable by `LB`, `LH`, and `LW` |
| `0x80010000` | Data Random-Access Memory (`RAM`) | Stores `.data`, `.bss`, and the C stack across four parallel byte-wide memory banks |
| `0x10000000` | Output Register (`MMIO_UART`) | Matches QEMU `virt` UART0; `SB`, `SH`, or `SW` latches the written value into `io_out` and raises `io_we` |
| `0x00100000` | Halt Register (`MMIO_FINISHER`) | Matches QEMU `virt` SiFive Test Finisher; writing `0x5555` (or any word) latches `halted = 1` and freezes `PC` |

## Hardware Microarchitecture

The processor package separates pure software tooling (`circuits.rv32i.sw`: ISA reference model, ELF32 loader, Clang/LLD/QEMU driver), three-dimensional hardware builders (`circuits.rv32i.hw`), and the cycle-accurate verification runner (`circuits.rv32i.runner`).

The processor is assembled hierarchically on the unified `DenseTech + MacroFlow` architecture (`circuits.rv32i.hw.cpu.build_rv32i_cpu`) with configurable `density="dense" | "spacious"` spacing, optional `tech: CircuitTech` overrides, and optional `flow: MacroFlowConfig` routing overrides.

The top-level floorplan places the unified front-end stage (`build_rv32i_dense_front_end`) directly North of the unified datapath stage (`build_rv32i_dense_datapath`), exposing `clk`, `rst`, and `pc[31:0]` on the West seam while straight North-South glass highways carry `result`, `link_data`, `pc`, and `immediate` over the open execution roof.

### Front-End Stage (`dense_fetch`, `immgen`, `dense_control`, `dense_front_end`)

- **Fetch and Program Counter (`circuits.rv32i.hw.dense_fetch`)**: Pairs a multi-bank vertical-stack `DenseTech.rom(..., 32)` instruction memory (`IROM`) with a 32-bit folded repeater-locking instruction register (`IR_latch`, `build_dense_binary_latch(32, expose_locked=True)`), a 32-bit synchronous reset `PC` register (`DenseTech.register(32, has_reset=True)`) with bit-31 input/output inverters yielding `0x80000000` on reset, a 30-bit folded `PC + 4` incrementer (`build_folded_incrementer(30)`), a 32-bit folded `PC + imm` adder (`DenseTech.adder(32)` / `build_folded_adder32`), and a lockable 3:1 `NextPC` multiplexer (`build_latched_writeback_mux`).
- **Immediate Generator (`circuits.rv32i.hw.immgen`, `circuits.rv32i.hw.slice_mux`)**: Reconstructs all five RISC-V immediate formats (`I`, `S`, `B`, `U`, and `J`) using four-floor vertical bit-slice multiplexers backed by dense binary enable ROMs (`build_dense_binary_rom`) and rotated 90 degrees clockwise so `imm[31:0]` exits straight South aligned with the execution datapath.
- **Control Unit (`circuits.rv32i.hw.dense_control`)**: Combines two compact dense binary ROMs (`op_rom` indexed by `inst[6:2]` and `f3_rom` indexed by `funct3`) with three synthesized 3D standard-cell gating cubes (`alu_op`, branch evaluator, and write-enable/reset/halt gating) whose outputs are diode-buffered with directional repeaters.
- **Front-End Alignment (`circuits.rv32i.hw.dense_front_end`)**: South-aligns `pc_dp`, `immgen`, `control`, and the 1-bit `halt_reg` with `ir_latch` so instruction, immediate, and control routes remain short regardless of `IROM` depth (`8` to `256+` words), extending `pc`, `pc_plus4`, `imm`, and instruction fields flush to the South seam.

### Execution, Memory, and Datapath Stage (`dense_execute`, `dense_writeback`, `dense_memory_map`, `dense_datapath`)

- **Execution and Writeback (`circuits.rv32i.hw.dense_execute`, `circuits.rv32i.hw.dense_writeback`)**: Connects the 32x32 vertical-stack dual-read `RegisterFile` (`x0` hardwired to zero), operand multiplexers, 32-bit folded 10-operation ALU (`build_dense_alu(32)`), and lockable 3:1 writeback multiplexer (`build_latched_writeback_mux`) whose final lock tap releases the `commit` clock edge.
- **Byte-Addressable Memory Map (`circuits.rv32i.hw.dense_memory`, `circuits.rv32i.hw.dense_memory_map`, `circuits.rv32i.hw.mem_align`, `circuits.rv32i.hw.load_align`)**: Connects the four-lane byte-masked `build_dense_word_ram`, optional dense binary `.rodata` ROM (`DROM`), upper-address and byte-mask decoders, store byte replicator (`StoreAlign`), and load byte/halfword extractor with sign/zero extension (`LoadAlign`), exposing `io_we` and `halt_set` strobes.
- **Integrated Datapath and MMIO Output (`circuits.rv32i.hw.dense_datapath`)**: Overlaps the load-aligner end of the memory stage with the execution footprint, mounts the 32-bit `io_out` MMIO output register beside `store_data` on the shared `commit` edge, and exposes straight North roof highways (`result`, `link_data`, `pc`, `immediate`) for top-level assembly.

### Sequential Timing and Latch Barrier

Clocking uses a torch-free two-stage latch-then-commit repeater daisy chain with zero one-tick monostable pulses:

`clk` -> `ir_latch.lock` -> `ir_latch.locked` -> `npc_mux.lock` -> `npc_mux.commit` (`npc_locked`) -> `wb_mux.lock` -> `wb_mux.commit` (`commit`) -> `rf.clk`, `word_ram.clk`, `io_out.clk`, `pc.clk`, and `halt_reg.clk`.

Because `ir_latch`, `npc_mux`, and `wb_mux` lock strictly before any state register receives a rising clock edge, every RV32I instruction—including self-referencing jumps such as `jalr x1, 0(x1)`—executes deterministically without combinational writeback races.

## Measured Hardware Benchmarks

The tables below report measured geometry and verification metrics for individual dense stages and complete unified `RV32I` processor builds.

### Subsystem Stages

| Stage | Dimensions (`W x H x D`) | Bounding Volume | Placed Blocks |
| :--- | ---: | ---: | ---: |
| Dense execution and writeback (`32 x 32` RF + 32-bit ALU) | `136 x 97 x 181` | `2,387,752` | `202,019` |
| Dense memory map (`32 x 32` RAM + `4`-word DROM) | `233 x 102 x 187` | `4,444,242` | `102,207` |
| Joined datapath (`32 x 32` RAM + `4`-word DROM) | `351 x 103 x 190` | `6,869,070` | `340,783` |

### Complete Unified `RV32I` Processor

| Configuration | Dimensions (`W x H x D`) | Bounding Volume | Placed Blocks | Occupancy | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| ASM smoke (`8`-word IROM, `32`-word RAM, `dense`) | `357 x 108 x 360` | `13,880,160` | `543,297` | `3.91%` | `4.97x` smaller than retired v1 compact RV32I (`~69.0M` voxels) |
| ASM smoke (`8`-word IROM, `32`-word RAM, `spacious`) | `357 x 107 x 376` | `14,362,824` | `548,906` | `3.82%` | Widened inter-stage corridors for visual inspection |
| Full Clang/LLD C suite (`256`-word IROM, `8`-word DROM, `32`-word RAM, `dense`) | `357 x 115 x 428` | `17,571,540` | `644,987` | `3.67%` | `451` cycles (`1,001,576` gt), exact match against `qemu-system-riscv32` |

The full bare-metal C suite exercises `.rodata` strings and hex lookup tables, iterative Fibonacci, recursive stack frames (`JAL`/`JALR`/`SW`/`LW`), signed byte and unsigned halfword stack arrays (`LB`/`SB`/`LHU`/`SH`), `__mulsi3` soft-multiply, MMIO UART output, MMIO finisher halt freeze, and synchronous reset back to `0x80000000`.
