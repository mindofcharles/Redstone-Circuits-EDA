# RedCore-8 Instruction Set and Microarchitecture Specification

This document specifies the instruction set architecture, binary encoding, datapath organization, timing behavior, and layout benchmarks of `RedCore-8`, an eight-bit processor implemented in three-dimensional Minecraft Redstone (`circuits.cpu8`).

`RedCore-8` uses a single-cycle Harvard RISC microarchitecture assembled from `DenseTech` vertical-stack binary macros and 3D-synthesized control gates routed by `rsceda.eda.run_macro_flow`.

## Architectural State

The processor exposes the following architectural state elements.

- **Program Counter (`PC`)**: An eight-bit register indexing up to `256` instructions in instruction memory, reset synchronously to `0x00`.
- **General-Purpose Registers (`R0` through `R7`)**: Eight eight-bit registers with `R0` hardwired to zero; writes targeting `R0` are ignored and reads from `R0` always return `0x00`.
- **Instruction Memory (`ROM`)**: Read-only sixteen-bit-wide instruction store addressed by the low bits of `PC`.
- **Data Memory (`RAM`)**: Read/write eight-bit-wide static memory addressed by the low bits of the Arithmetic Logic Unit (ALU) effective address, supporting direct and register-indirect addressing.
- **Output Register (`OUT`)**: An eight-bit synchronous register driving the external `io_out` port whenever an `OUT` instruction executes, reset synchronously to `0x00`.
- **Halt Flag (`halted`)**: A combinational output asserted when the current instruction is `HALT`, freezing `PC` and suppressing all state writes until synchronous reset.

Software assembly conventions designate `R6` (`RA`) as the subroutine return-address register and `R7` (`SP`) as the stack pointer, although the hardware treats `R1` through `R7` identically.

## Instruction Encoding

Every instruction is a fixed-width sixteen-bit word (`inst[15:0]`).

Register address fields never move across instruction formats so the register file read and write ports connect directly without address multiplexers.

- `opcode = inst[15:12]` selects the primary instruction class.
- `rd = inst[11:9]` selects the destination register (`waddr`).
- `rs1 = inst[8:6]` selects the first source register (`raddr1`).
- `rs2 = inst[5:3]` selects the second source register (`raddr2`).
- `func = inst[2:0]` selects the low three bits of the four-bit `AluOp` code for register-register ALU instructions.
- `imm8 = inst[7:0]` provides an unsigned eight-bit constant or jump target.
- `imm_i = sext6(inst[5:0])` provides a sign-extended six-bit immediate in the range `-32` to `+31`.
- `imm_s = sext6({inst[11:9], inst[2:0]})` provides a sign-extended six-bit split immediate in the range `-32` to `+31` for stores and branches, keeping `rs1` and `rs2` in fixed positions.

## Opcode Table

| Opcode | Mnemonic | Format | Operation |
| :--- | :--- | :--- | :--- |
| `0x0` | `ALU0` | `rd, rs1, rs2, func` | `R[rd] = alu(R[rs1], R[rs2], {0, func})` (`ADD=0, SLL=1, SLT=2, SLTU=3, XOR=4, SRL=5, OR=6, AND=7`) |
| `0x1` | `ALU1` | `rd, rs1, rs2, func` | `R[rd] = alu(R[rs1], R[rs2], {1, func})` (`SUB=0`, `SRA=5`) |
| `0x2` | `LDI` | `rd, imm8` | `R[rd] = imm8` |
| `0x3` | `ADDI` | `rd, rs1, imm_i` | `R[rd] = (R[rs1] + imm_i) & 0xFF` |
| `0x4` | `LD` | `rd, [rs1 + imm_i]` | `R[rd] = RAM[(R[rs1] + imm_i) & (ram_words - 1)]` |
| `0x5` | `ST` | `[rs1 + imm_s], rs2` | `RAM[(R[rs1] + imm_s) & (ram_words - 1)] = R[rs2]` |
| `0x6` | `BEQ` | `rs1, rs2, imm_s` | If `R[rs1] == R[rs2]`, `PC = (PC + imm_s) & 0xFF` |
| `0x7` | `BNE` | `rs1, rs2, imm_s` | If `R[rs1] != R[rs2]`, `PC = (PC + imm_s) & 0xFF` |
| `0x8` | `BLT` | `rs1, rs2, imm_s` | If `signed(R[rs1]) < signed(R[rs2])`, `PC = (PC + imm_s) & 0xFF` |
| `0x9` | `BLTU` | `rs1, rs2, imm_s` | If `unsigned(R[rs1]) < unsigned(R[rs2])`, `PC = (PC + imm_s) & 0xFF` |
| `0xA` | `BGE` | `rs1, rs2, imm_s` | If `signed(R[rs1]) >= signed(R[rs2])`, `PC = (PC + imm_s) & 0xFF` |
| `0xB` | `JAL` | `rd, imm8` | `R[rd] = (PC + 1) & 0xFF; PC = imm8` |
| `0xC` | `JALR` | `rd, rs1, imm_i` | `R[rd] = (PC + 1) & 0xFF; PC = (R[rs1] + imm_i) & 0xFF` |
| `0xD` | `OUT` | `rs1` | `io_out = R[rs1]` |
| `0xE` | Reserved | — | Treated as a no-operation |
| `0xF` | `HALT` | — | Freeze `PC`, suppress all writes, and assert `halted = 1` |

## Assembler Pseudo-Instructions

The two-pass assembler in `circuits.cpu8.sw.asm` (re-exported from `circuits.cpu8`) expands common pseudo-instructions into canonical encodings.

- `NOP` expands to `ADD R0, R0, R0` (`0x0000`).
- `MOV rd, rs` expands to `ADDI rd, rs, 0`.
- `JMP label` expands to `JAL R0, label`.
- `CALL label` expands to `JAL R6, label`.
- `RET` expands to `JALR R0, R6, 0`.
- `BGT rs1, rs2, label` expands to `BLT rs2, rs1, label`.
- `BLE rs1, rs2, label` expands to `BGE rs2, rs1, label`.

## Configurable Density, Technology, and Timing

`build_cpu8()` and `Cpu8Runner` expose three orthogonal configuration hooks:

- `density="dense" | "spacious"` controls the subsystem spacing. The dense profile is the default. The spacious profile widens inter-macro corridors and routing margins for visual inspection in Minecraft.
- `tech=DenseTech(...)`: Allows replacing individual subsystems (for example, swapping single-bank RAM for banked RAM via `DenseTech().with_overrides(ram=...)`) while dynamically recomputing neighboring positions from placed module bounds.
- `flow=MacroFlowConfig(...)`: Overrides PathFinder margin schedules, iteration budgets, or post-routing passes.

All storage arrays (`Register`, `RegisterFile`, and `RAM`) use rising-edge master-slave flip-flops with clock gating (`word_clk = clk AND we AND select`).

The standard dense layout with 16 words each of program and data memory aligns the eight RAM read outputs with the writeback multiplexer and connects them in parallel across a four-block seam.

The first register-file read row meets the operand A inputs of the arithmetic logic unit face to face.

The second read row passes above the register file into the operand B multiplexer, whose eight selected bits travel through matching repeater lanes to the arithmetic logic unit.

The store data taps branch before the multiplexer and follow the register-file roof toward the data memory.

The first operand's output-register taps rise above the second operand's lanes.

Inside the arithmetic logic unit, the second and third shift stages use repeated crossovers and share a regular result row with the arithmetic core.

The writeback multiplexer locks its own output repeaters so the selected value stays stable during register writes. A dedicated vertical incrementer produces `PC + 1`.

The next-PC multiplexer faces the ALU and receives its indirect-jump input over eight parallel roof lanes.

The same ALU outputs provide buffered taps for writeback and the RAM address, and bit zero has a fixed branch to the comparison control.

The incrementer splits each sequential address bit toward the next-PC and link-address inputs, while the branch adder runs its eight sums along a shared face toward the selector.

The paired return connects all eight locked outputs to the register file before PathFinder runs. Each pair shares the same two staggered tracks, with matched repeater delay through the four-block lateral jog. The register file receives the data through four-deep folded descents with 18 blocks of vertical drop. The high bits of sign-extended operands share local tap rows or a vertical glass ladder.

The instruction latch's lock line drives the writeback latch. The final writeback lock tap then releases the storage clock to the program counter, register file, Random-Access Memory, and output register. The register-file clock occupies its own folded lane beside the eight data lanes. Glass transitions keep these clock connections quiet during power-up.

When a program congests the result lanes, the assembler can fall back to the paired operand layout.

When the operand links also require more space, the assembler can route the operands individually and keep the paired writeback return.

The assembler can also keep the folded descent and route its upper connections when the program's routing congestion requires more space at the writeback seam.

The general floorplan uses a separate writeback latch. The external clock locks both latches and a delayed commit line drives the storage blocks.

Asserting synchronous reset (`rst == 1`) on a rising clock edge resets `PC` and `OUT` to `0x00` and suppresses `rf_we` and `ram_we` so reset never corrupts registers or data memory, even when recovering from `HALT`.

The autonomous clock wrapper uses a subtracting comparator and delayed feedback to hold the clock output low while `enable` is low, including at cold start.

## Physical Layout Benchmark

The table below compares the current unified `DenseTech + MacroFlow` architecture (`density="dense"`) against the two retired historical `RedCore-8` generations (`v1` planar backplane and `v2` bit-sliced four-deck Hex storage) on the Fibonacci program (`16` instruction words, `16` data words).

Routing is fully deterministic across `PYTHONHASHSEED` values.

Each entry lists **bounding-box volume / placed blocks / occupancy** before attaching demonstration levers and lamps.

The whole-processor row includes all inter-module wiring; subsystem rows count the blocks owned by each instantiated component.

| Subsystem | Historical v1 | Historical v2 | Current (`density="dense"`) |
| --- | ---: | ---: | ---: |
| Whole processor | 13,410,756 / 266,166 / 1.98% | 4,372,128 / 187,365 / 4.29% | **171,810 / 49,934 / 29.06%** |
| Program counter | 3,472 / 605 / 17.43% | 6,930 / 743 / 10.72% | 900 / 311 / 34.56% |
| Instruction ROM | 36,480 / 6,827 / 18.71% | 26,880 / 4,612 / 17.16% | 11,137 / 3,258 / 29.25% |
| Control | 75,816 / 11,084 / 14.62% | 108,072 / 8,520 / 7.88% | 88,752 / 4,028 / 4.54% |
| Register file | 171,072 / 16,353 / 9.56% | 57,024 / 7,366 / 12.92% | 15,972 / 5,475 / 34.28% |
| Arithmetic Logic Unit | 198,000 / 15,251 / 7.70% | 565,110 / 17,643 / 3.12% | 45,570 / 9,690 / 21.26% |
| Data RAM | 216,384 / 24,252 / 11.21% | 43,264 / 7,855 / 18.16% | 8,120 / 5,068 / 62.41% |
| Output register | 3,472 / 605 / 17.43% | 6,930 / 743 / 10.72% | 900 / 311 / 34.56% |

The default dense processor measures **45 x 46 x 83** blocks along X, Y, and Z.

The result assembly reduces the preceding layout's bounding volume from 179,446 to 171,810 and its PathFinder additions from 16,047 to 15,804.

The fixed lanes increase the total block count from 49,647 to 49,934.

On the benchmark clock edge, the writeback lock arrives at game tick 72 and the register-file clock arrives at game tick 132, with 60 game ticks between them.

Program contents, bank counts, and `density="spacious"` change available routing space and resulting dimensions.
