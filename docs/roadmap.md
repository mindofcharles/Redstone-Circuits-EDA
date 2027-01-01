# Planned Enhancements and Roadmap

This document tracks planned engineering enhancements for the `rsceda` simulator, digital circuit library, and processor implementations.

## RedCore-8 Datapath Layout

- The dense writeback assembly uses paired tracks from the latched multiplexer and a common folded descent for the data and register-file clock. The 16-word Fibonacci benchmark tracks envelope, interconnect blocks, and the interval between latching and writing.
- Use the same placement and timing checks to establish regular operand and control paths. The fixed sign-extension taps provide a starting point for shared branches.
- The eight-bit ALU uses fixed crossovers between its `1`, `2`, and `4` shift stages and exposes a regular result row.
  Its first operand attaches directly to the register-file read row and carries a fixed branch to the output register.
- The second read row and operand multiplexer share fixed lanes over the register file, including the split for RAM write data.
- The indirect-jump bus, sequential address split, and branch-adder return use fixed lanes in the result assembly.
- Shorten the remaining routed tails from the result taps to writeback and the RAM address.

## Phase 5: Dense `RV32I` Migration and `legacy/` Retirement

With `RedCore-8`, `DenseTech`, `MacroFlow`, automatic three-dimensional macro placement (`place_macros_3d`), and mixed HDL (`Design`) established, `RV32I` is the only remaining consumer of `circuits.lib.legacy`.

- **32-Bit Dense Datapath Primitives** include the ten-operation ALU, the five-stage barrel shifter, and the four-lane byte-masked word RAM.
  The arithmetic core now uses four eight-bit stacks with fixed carry links between bytes.
  The `32 x 32` dense register file passes all 1,024 simultaneous read-address combinations and accepts writes through the folded data and clock lanes.
- **Dense Execution and Writeback** connects the two register reads, operand selectors, folded ALU, and lockable writeback multiplexer in `build_rv32i_dense_execute`.
  The stage exposes the ALU result, zero flag, and raw store data for the processor interconnect.
- **Dense Memory Datapath** connects the byte-masked RAM to the RV32I store and load aligners in `build_rv32i_dense_memory`.
  The `build_rv32i_dense_memory_map` stage adds address decoding, memory-mapped store strobes, and optional read-only data behind the same load aligner.
- **Dense Load and Store Integration** uses `build_rv32i_dense_datapath` to join execution and memory.
  The integration test passes stores and loads through the complete address, data, and register writeback paths.
- **Hierarchical Dense `RV32I` Assembly**: Rebuild `circuits.rv32i.hw` on `DenseTech + MacroFlow` with `density="dense" | "spacious"` support while passing all existing Clang/LLD/QEMU bare-metal C hardware tests.
  The instruction fetch, next-PC, instruction decode, and shared commit timing still need to be integrated with the dense datapath.
- **Legacy Cleanup**: Retire `circuits/lib/legacy/` and legacy floorplanning helpers once `RV32I` runs natively on the unified dense stack.

## Static Signal-Graph Compiler Acceleration

With the event-driven tick loop accelerated in C17 (`rsceda.sim.native`), static graph compilation in `rsceda.sim.compiler.compile_world` accounts for the majority of startup time on multi-million-block circuits such as the thirty-two-bit RISC-V (`RV32I`) processor.

- **Native C17 Spatial Graph Compiler**: Implement sparse voxel indexing, Java Edition Redstone dust connectivity analysis, bounded hop-distance breadth-first search (`0` through `14` hops), and weighted-edge extraction in C17 invoked via `ctypes`, retaining the Python compiler as a reference implementation.
- **Direct Compressed Sparse Row Emission**: Emit the packed thirty-two-byte `NodeMeta` and thirty-two-bit edge tables from the C17 compiler into `NativeSimHandle` without constructing intermediate Python edge dictionaries and lists.
- **Compiler Equivalence Verification**: Check that the C17 compiler produces the same `CompiledCircuit` topology, attenuation weights, and tick-by-tick simulation output as the Python compiler and the voxel reference simulator.

## Automated Three-Dimensional EDA Logic Synthesis

Under fixed-gate placement and routing (`0%` to `2.5%` glass and `38%` to `49%` solid occupancy on arithmetic and decoder blocks), further standard-cell volume reduction requires upstream logic optimization.

- **Technology-Aware Logic Synthesis**: Apply Boolean common-subexpression elimination (CSE), multiplexer sharing and factoring, and Redstone-specific comparator/torch technology mapping before placement to reduce cell count and net count entering the router.
- **Dedicated High-Fanout Control Layers**: Allocate dedicated vertical routing decks or shared broadcast rails for high-fanout control signals instead of multi-fanout Steiner trees through datapath corridors.

## Computer Systems, Peripherals, and Architecture Roadmap

- **Interactive Peripherals and Display Subsystem**: Add memory-mapped input peripherals (keypad or serial receive register), a hardware timer, and a Redstone-lamp pixel framebuffer for graphical output and external input from bare-metal C programs.
- **Unified Writable Memory and Minimal Operating System**: Replace read-only instruction memory with writable unified memory (or bootloader-loaded program Random-Access Memory), hardware trap and interrupt handling (`TRAP`/`MRET`), and a minimal multitasking kernel or shell.
- **Instruction Set Extensions and Microarchitecture Variants**: Extend `RV32I` with hardware multiply and divide (`RV32IM`), freestanding `clang++` C++ runtime support, and an optional five-stage pipelined datapath (`IF`/`ID`/`EX`/`MEM`/`WB`) with forwarding and hazard stalling.
- **Litematica Submodule Export**: Add an optional `.litematic` exporter alongside the existing Minecraft `1.21.1` Anvil `.mca` world exporter (`rsceda.export`) for pasting individual sub-modules into existing Minecraft Redstone testing worlds.
