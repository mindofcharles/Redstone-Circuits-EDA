# Planned Enhancements and Roadmap

This document tracks planned engineering enhancements for the `rsceda` simulator, digital circuit library, and processor implementations.

## Static Signal-Graph Compiler Acceleration

With the event-driven tick loop accelerated in C17 (`rsceda.sim.native`), static graph compilation in `rsceda.sim.compiler.compile_world` accounts for the majority of startup time on multi-million-block circuits such as the thirty-two-bit RISC-V (`RV32I`) processor.

Planned items for accelerating `compile_world` are listed below.

- **Native C17 Spatial Graph Compiler**: Implement sparse voxel indexing, Java Edition Redstone dust connectivity analysis, bounded hop-distance breadth-first search (`0` through `14` hops), and weighted-edge extraction in C17 invoked via `ctypes`, retaining the Python compiler as a reference implementation.
- **Direct Compressed Sparse Row Emission**: Emit the packed thirty-two-byte `NodeMeta` and thirty-two-bit edge tables from the C17 compiler into `NativeSimHandle` without constructing intermediate Python edge dictionaries and lists.
- **Compiler Equivalence Verification**: Check that the C17 compiler produces the same `CompiledCircuit` topology, attenuation weights, and tick-by-tick simulation output as the Python compiler and the voxel reference simulator.

## Automated Three-Dimensional EDA Density and Logic Synthesis

Under fixed-gate placement and routing (`0%` to `2.5%` glass and `38%` to `49%` solid occupancy on arithmetic and decoder blocks), further volume reduction is bounded by the gate count and net topology of the input netlist.

Additional volume reductions require upstream logic synthesis, dedicated routing layers, and hybrid macro libraries.

- **Technology-Aware Logic Synthesis**: Apply Boolean common-subexpression elimination (CSE), multiplexer sharing and factoring, and Redstone-specific comparator/torch technology mapping before placement to reduce cell count and net count entering the router.
- **Dedicated High-Fanout Control Layers**: Allocate dedicated vertical routing decks or shared broadcast rails for high-fanout control signals (such as Arithmetic Logic Unit opcode selects, carry/subtract enables, and clock/write-enable lines) instead of multi-fanout Steiner trees through datapath corridors.
- **Hybrid Hand-Crafted Macro Primitives**: Use hand-laid bit-slice-tileable macros (such as full-adder slices, Arithmetic Logic Unit bit-slices, and decoder trees) for regular datapath structures while using automated three-dimensional synthesis for irregular control and glue logic.

## Computer Systems, Peripherals, and Architecture Roadmap

The following items describe planned extensions to the `RedCore-8` and `RV32I` processor systems.

- **Interactive Peripherals and Display Subsystem**: Add memory-mapped input peripherals (keypad or serial receive register), a hardware timer, and a Redstone-lamp pixel framebuffer for graphical output and external input from bare-metal C programs.
- **Unified Writable Memory and Minimal Operating System**: Replace read-only instruction memory with writable unified memory (or bootloader-loaded program Random-Access Memory), hardware trap and interrupt handling (`TRAP`/`MRET`), and a minimal multitasking kernel or shell.
- **Instruction Set Extensions and Microarchitecture Variants**: Extend `RV32I` with hardware multiply and divide (`RV32IM`), freestanding `clang++` C++ runtime support, and an optional five-stage pipelined datapath (`IF`/`ID`/`EX`/`MEM`/`WB`) with forwarding and hazard stalling.

## Additional Future Directions

- **Litematica Submodule Export**: Add an optional `.litematic` exporter alongside the existing Minecraft `1.21.1` Anvil `.mca` world exporter (`rsceda.export`) for pasting individual sub-modules into existing Minecraft Redstone testing worlds.
