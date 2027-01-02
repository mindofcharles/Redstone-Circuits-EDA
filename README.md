# Redstone Circuits EDA (`rsceda`)

Redstone Circuits EDA (`rsceda`) is a Python and C17 toolchain for modeling, simulating, synthesizing, verifying, and exporting three-dimensional Minecraft Java Edition Redstone digital circuits and processors.

Circuits are defined on an integer three-dimensional voxel grid so block placement, net isolation, and functional behavior are checked in simulation prior to Minecraft Anvil world export.

The codebase has no third-party Python dependencies and compiles optional C17 shared libraries into `build/native/` on demand.

**Many thanks to Gemini and GPT for its help!**

> [!NOTE]
> `rsceda` is under active development; internal module paths, layout parameters, and command-line flags may change between revisions.

> [!TIP]
> If you notice any issues or have suggestions, we would greatly appreciate your feedback in the Issues section. Thank you!

[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue.svg)](#requirements-and-usage)
[![Dependencies](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)](#requirements-and-usage)
[![Minecraft](https://img.shields.io/badge/minecraft-Java%201.21.1-orange.svg)](docs/minecraft_export.md)
[![Documentation](https://img.shields.io/badge/docs-specification-informational.svg)](#documentation)

## Scope

`rsceda` covers four stages of Minecraft Redstone hardware construction:

- Deterministic three-dimensional simulation of a static Minecraft Java Edition Redstone subset.
- Hierarchical Hardware Description Language construction, static crosstalk verification, multi-bank Z-tiling, and multi-floor backplane routing.
- Automated three-dimensional EDA compilation spanning standard-cell synthesis (`CellFlowConfig`), hierarchical macro routing (`MacroFlowConfig`), automatic 3D macro packing (`place_macros_3d`), and coordinate-free mixed HDL (`Design`).
- Direct serialization of circuits and processors into Minecraft Java Edition `1.21.1` (`DataVersion 3955`) Anvil world saves via a unified CLI (`rsceda list | info | run | export`).

The repository also includes a contract-verified dense circuit library (`circuits.lib`, `DenseTech`), eleven standard cells (`circuits.stdcells`), an eight-bit processor (`circuits.cpu8`), and a thirty-two-bit RISC-V processor (`circuits.rv32i`).

## Design Principles

The system is constrained by two primary rules:

- All components occupy integer three-dimensional `(x, y, z)` Minecraft coordinates and are checked against Minecraft placement rules, signal attenuation limits, and net-isolation constraints.
- The simulated Redstone subset excludes pistons, quasi-connectivity, zero-tick mechanics, and update-order-dependent behavior so wiring topology remains static after world construction.

## Design Model

<details>
<summary>Details</summary>

### Redstone Component Subset

The simulator models conductive solid blocks (`SOLID`), `TARGET` blocks, transparent non-conductive `GLASS` blocks, Redstone dust (`DUST`), floor and wall torches (`TORCH`), repeaters (`REPEATER`), comparators (`COMPARATOR`), levers (`LEVER`), buttons (`BUTTON`), Redstone lamps (`LAMP`), Redstone blocks (`REDSTONE_BLOCK`), and fixed analog container sources (`SIGNAL_SOURCE`).

Because blocks do not move during simulation, dust redirection, vertical conduction, diagonal wire cutting, and hop attenuation remain constant for a given world.

### Static Signal-Graph Compilation and Equivalence Checking

Per-tick evaluation of all dust blocks across a sparse voxel grid allocates most computation to unchanged wires and air.

Because wiring geometry is static, `rsceda.sim.compiler` compiles a world once into a directed graph of stateful components linked by hop-attenuation weights.

Three simulation implementations are maintained in parallel: a voxel-grid reference evaluator (`rsceda.sim.reference`), a Python compiled-graph simulator (`rsceda.sim.simulator`), and an on-demand C17 event-driven tick engine (`src/rsceda/sim/native/`, compiled to `build/native/_librsceda_sim.*`).

Unit tests check tick-by-tick state equality across all three engines on multi-layer circuits, oscillators, torch burnout cases, and randomized three-dimensional worlds.

### Unified Three-Dimensional EDA Stack

`rsceda.eda` provides both standard-cell synthesis and hierarchical macro assembly on a single deterministic C17 PathFinder routing core (`src/rsceda/eda/native/` compiled to `build/native/_librsceda_eda_router.*`).

- **Standard-Cell Flow (`compile_netlist_3d`, `CellFlowConfig`)**: Compiles coordinate-free structural `Netlist` descriptions using eleven `GLASS`-shielded standard cells (`BUF`, `NOT`, `OR2`, `SUB`, `NOR2`, `AND2`, `NAND2`, `DFF`, `MUX2`, `XOR2`, and `HA`), six-face Simulated Annealing placement, C17 Pareto-pruned 3D A* routing, and `GlassOptPass` support conversion (`0.0%` to `2.5%` glass, `38.8%` to `49.0%` solid occupancy on adders and decoders).
- **Hierarchical Macro Flow and Mixed HDL (`run_macro_flow`, `place_macros_3d`, `Design`, `MacroFlowConfig`)**: Combines contract-verified `DenseTech` library macros (vertical-stack binary RAM, banked RAM, 2-comparator Hex RAM, ROM, register file, adder, ALU, mux) with custom synthesized logic clusters, automatic connectivity-guided 3D placement, deterministic cross-process routing (independent of `PYTHONHASHSEED`), and composable `PostOptPass` pipelines.

### Configurable Processor Density and Technology Swaps

Both `RedCore-8` (`circuits.cpu8`) and `RV32I` (`circuits.rv32i`) are built on `DenseTech + MacroFlow` and expose `density="dense"` alongside `density="spacious"` (wider inter-macro aisles for in-game visual inspection) plus `tech=DenseTech().with_overrides(...)` and `flow=MacroFlowConfig` overrides.

`RedCore-8` achieves `45 x 47 x 82` (`54,404` blocks, `31.37%` occupancy on `16 x 16` Fibonacci), and `RV32I` achieves `357 x 108 x 360` (`13.88M` voxels on `8`-word ASM) and `357 x 115 x 428` (`17.57M` voxels, `644,987` blocks on the `256`-word Clang/LLD bare-metal C suite, `~4x` to `5x` smaller than the retired v1 floorplan).

### Sequential Timing and Latch Barriers

Both `RedCore-8` and `RV32I` implement sequential storage using repeater-locked master-slave flip-flops rather than one-tick monostable edge generators.

Active-high-lock repeater latch banks (`ir_latch` and writeback latches) hold instruction and write-enable lines stable while `clk == 1` as `PC`, registers, Random-Access Memory, and output registers commit new values.

### Sparse Anvil World Export

`rsceda.export` writes Minecraft Java Edition `1.21.1` (`DataVersion 3955`) sparse Anvil `.mca` region files and `level.dat` using only the Python standard library, omitting empty chunks.

Options include per-module concrete coloring, full-bright skylight, pre-export simulation settling, and an external West-lever and East-lamp breakout wrapper (`wrap_module_for_demo`) around six-face synthesized cores.

### Package Layering

Source packages live under `src/` and follow a one-way import order (`cli` -> `circuits` -> `rsceda`) verified by `test/test_architecture.py`.

`rsceda` has no imports from `circuits` or `cli`, `circuits.lib` and `circuits.stdcells` have no imports from processor packages, `circuits.cpu8` and `circuits.rv32i` have no cross-imports, and each processor separates `sw/` (ISA model, assembler or toolchain), `hw/` (three-dimensional hardware), and `runner.py` (simulation driver) without import cycles.

</details>

## System Invariants

- All circuits use integer three-dimensional Minecraft coordinates and are validated against physical support rules and static crosstalk checks.
- The simulated subset excludes pistons, quasi-connectivity, zero-tick mechanics, and update-order-dependent behavior.
- Core simulation, Hardware Description Language, synthesis, and Anvil export use only the Python standard library; optional C17 libraries compile into `build/native/`.
- Python and C17 compiled backends are tested for tick-by-tick equivalence against the voxel reference evaluator.
- PathFinder macro routing is deterministic across `PYTHONHASHSEED` values.
- Package dependency direction (`cli` -> `circuits` -> `rsceda`) and processor layer separation (`runner` -> `hw` -> `sw`) are checked by automated tests.

## Subsystems

### Simulation and Physics

- **[Redstone Physics Specification](docs/redstone_spec.md)**: Minecraft Java Edition `1.16` to `1.21` dust redirection, strong and weak power, `GLASS` one-way vertical conduction, repeater locking, comparator compare and subtract modes, and torch burnout detection.
- **[Static Signal-Graph Compiler and C17 Tick Engine](docs/architecture.md)**: Single-pass spatial graph extraction and event-driven scheduling via a `16`-slot timing wheel and overflow binary heap in C17 (`src/rsceda/sim/native/`), with a matching Python backend.
- **Equivalence Verification**: Tick-by-tick cross-checks between voxel reference evaluation, Python compiled simulation, and C17 simulation across deterministic and randomized worlds.

### Hardware Description Language and Automated Three-Dimensional EDA

- **[Blueprints, Crosstalk Verification, and Backplane Routing](docs/architecture.md)**: Hierarchical `Module` placement with `clone()`, ninety-degree rotation and reflection transforms, static net-isolation checking (`check_crosstalk`), terminal `io_keepout`, multi-bank Z-tiling (`tile_blades_z`), and multi-floor Left-Edge `BackplaneRouter` buses.
- **[Standard-Cell Synthesis, Macro Flow, and Mixed HDL](docs/eda_3d.md)**: Eleven `GLASS`-shielded standard cells (`src/circuits/stdcells/`), `CellFlowConfig`, `MacroFlowConfig`, `place_macros_3d`, coordinate-free mixed `Design` HDL, C17 PathFinder routing (`src/rsceda/eda/native/`), and `GlassOptPass`.
- **Single-Module Benchmarks**: Full adder `9 x 6 x 4` (`0.0%` glass, `41.7%` occupancy), three-to-eight decoder `10 x 10 x 10` (`1.4%` glass, `49.0%` occupancy), and eight-bit adder `19 x 12 x 14` (`1.2%` glass, `40.5%` occupancy).

### Digital Circuit Library and Processors

- **[Digital Circuit Library](docs/circuit_library.md)**: Contract-checked `DenseTech` vertical-stack binary memory (`RAM` at `62.4%` occupancy, banked `RAM`, `ROM`, dual-read `RegFile`, `Latch`, `Register`), 2-comparator `Hex RAM`, dense `Adder`, 10-op `ALU`, `Mux`, and primitive gates.
- **[RedCore-8 (`circuits.cpu8`)](docs/cpu8_isa.md)**: Unified single-cycle eight-bit Harvard RISC processor (`45 x 47 x 82`, `31.37%` occupancy in `dense` mode) with configurable `density="dense" | "spacious"`, `DenseTech` overrides, optional internal clock generation, and a two-pass assembler.
- **[RV32I (`circuits.rv32i`)](docs/rv32i_arch.md)**: Unified `DenseTech + MacroFlow` single-cycle thirty-two-bit unprivileged RISC-V processor (`density="dense" | "spacious"`, `357 x 115 x 428` on the `256`-word bare-metal C suite) with byte, halfword, and word memory access and a QEMU `virt`-compatible memory map (`0x80000000` `IROM`, `0x80008000` `DROM`, `0x80010000` `RAM`, `0x10000000` `UART`, `0x00100000` `FINISHER`) cross-checked against `clang`, `ld.lld`, and `qemu-system-riscv32`.

### Minecraft Export and Command-Line Interface

- **[Minecraft Java Edition `1.21.1` Anvil Exporter and `rsceda` CLI](docs/minecraft_export.md)**: Sparse `.mca` region and `level.dat` writer plus the unified `rsceda` CLI (`list`, `info`, `run`, `export`) covering `cpu8`, `rv32i`, `ram`, `rom`, `regfile`, `alu`, `adder`, `mux`, and `synth`.

## System Architecture

The diagram below shows package dependencies across the command-line layer, circuit libraries, processors, core engine, and external targets.

```mermaid
flowchart TB
    subgraph CLI["Command-Line Layer (src/cli)"]
        RscedaCLI["cli.commands / cli.targets / cli.export<br/>list, info, run, export across 9 targets"]
    end

    subgraph Circuits["Circuit and Processor Library (src/circuits)"]
        direction TB
        subgraph CPUs["Processors (hw / sw / runner)"]
            CPU8["circuits.cpu8 (RedCore-8)<br/>8-bit ISA, assembler, DenseTech + MacroFlow"]
            RV32I["circuits.rv32i (RISC-V RV32I)<br/>32-bit ISA, Clang/ELF/QEMU, DenseTech + MacroFlow"]
        end
        subgraph Blocks["Reusable Hardware Blocks"]
            Lib["circuits.lib<br/>contracts, DenseTech, memory, arithmetic, mux, common"]
            StdCells["circuits.stdcells<br/>11 GLASS-shielded cells and netlists"]
        end
        CPU8 --> Lib
        CPU8 --> StdCells
        RV32I --> Lib
        RV32I --> StdCells
    end

    subgraph Engine["Core Engine (src/rsceda)"]
        direction TB
        HDL["rsceda.hdl<br/>Module, crosstalk, keepout, abutment, BackplaneRouter, Harness"]
        EDA["rsceda.eda<br/>Design HDL, CellFlow, MacroFlow, place_macros_3d, C17 PathFinder"]
        Sim["rsceda.sim<br/>voxel physics, static compiler, Python and C17 tick engines"]
        Export["rsceda.export<br/>NBT codec, Anvil .mca writer, demo breakout"]
        Native["rsceda.native_build -> build/native/<br/>on-demand C17 shared library builder"]
        HDL --> Sim
        EDA --> HDL
        EDA --> Native
        Sim --> Native
        Export --> HDL
        Export --> Sim
    end

    subgraph Targets["External Targets and Verification"]
        MC["Minecraft Java Edition 1.21.1<br/>Anvil world saves"]
        QEMU["Clang / LLD and qemu-system-riscv32<br/>bare-metal C cross-verification"]
    end

    RscedaCLI --> CPUs
    RscedaCLI --> Blocks
    RscedaCLI --> Export
    Lib --> HDL
    Lib --> EDA
    StdCells --> EDA
    StdCells --> HDL
    Export --> MC
    RV32I -.->|ELF cross-check| QEMU

    classDef cli fill:#eceff1,stroke:#455a64,stroke-width:1.5px;
    classDef cpu fill:#e3f2fd,stroke:#1976d2,stroke-width:1.5px;
    classDef blocks fill:#e8f5e9,stroke:#388e3c,stroke-width:1.5px;
    classDef engine fill:#fffde7,stroke:#f9a825,stroke-width:1.5px;
    classDef target fill:#f3e5f5,stroke:#7b1fa2,stroke-width:1.5px;
    class RscedaCLI cli;
    class CPU8,RV32I cpu;
    class Lib,StdCells blocks;
    class HDL,EDA,Sim,Export,Native engine;
    class MC,QEMU target;
```

## Requirements and Usage

Python `3.11` or newer is required; no third-party Python packages are used.

A C17 compiler (`clang`, `cc`, or `gcc`) enables on-demand compilation of native simulation and routing libraries into `build/native/`; if unavailable, Python implementations are used.

Bare-metal C compilation and QEMU cross-verification for `RV32I` require `clang`, `ld.lld`, and `qemu-system-riscv32`.

### Tests

Run the full test suite from the repository root:

```bash
./venv/bin/python -m unittest discover -s test
```

Run architecture and hygiene checks only:

```bash
./venv/bin/python -m unittest discover -s test -p test_architecture.py -v
```

### Command-Line Toolkit

Inspect targets, simulate processors, or export Minecraft Java Edition `1.21.1` Anvil worlds via `./venv/bin/python -m cli` (or `rsceda` after editable installation):

```bash
# List all targets and inspect geometry/ports
./venv/bin/python -m cli list
./venv/bin/python -m cli info ram --kind binary --words 16 --width 8
./venv/bin/python -m cli info synth --target adder8

# Simulate RedCore-8 or RV32I in the native C17 simulator
./venv/bin/python -m cli run cpu8
./venv/bin/python -m cli run cpu8 --density spacious --asm path/to/program.asm
./venv/bin/python -m cli run rv32i --c-file path/to/program.c

# Export dense memory, arithmetic, synthesized cores, and processors
./venv/bin/python -m cli export ram --kind binary --words 16 --out ./exports/RSCEDA_RAM_Bin
./venv/bin/python -m cli export ram --kind hex --words 16 --out ./exports/RSCEDA_RAM_Hex
./venv/bin/python -m cli export alu --width 8 --out ./exports/RSCEDA_DenseALU8
./venv/bin/python -m cli export synth --target alu4 --out ./exports/RSCEDA_EDA_ALU4
./venv/bin/python -m cli export cpu8 --out ./exports/RSCEDA_RedCore8
./venv/bin/python -m cli export cpu8 --density spacious --out ./exports/RSCEDA_RedCore8_Spacious
./venv/bin/python -m cli export rv32i --out ./exports/RSCEDA_RV32I
```

See [docs/minecraft_export.md](docs/minecraft_export.md) for all subcommands and options, and [docs/user/README.md](docs/user/README.md) for step-by-step guides on building custom circuits and programs.

## Documentation

### User Guides

- [docs/user/README.md](docs/user/README.md) — Workflow selection and entry points for custom designs.
- [docs/user/quickstart_eda.md](docs/user/quickstart_eda.md) — Automated three-dimensional synthesis from a structural `Netlist` to a Minecraft world save.
- [docs/user/mixed_hdl_design.md](docs/user/mixed_hdl_design.md) — Coordinate-free mixed HDL (`Design`) combining `DenseTech` library macros, custom standard-cell logic, and selectable algorithms.
- [docs/user/hdl_and_verification.md](docs/user/hdl_and_verification.md) — Hierarchical `Module` construction, `CircuitHarness` verification, waveforms, custom `StdCell` definitions, and diagnostics.
- [docs/user/custom_programs.md](docs/user/custom_programs.md) — Writing, verifying, and exporting custom assembly and bare-metal C programs for `RedCore-8` and `RV32I`.

### Reference Specifications

- [docs/architecture.md](docs/architecture.md) — Repository layering, static signal-graph compilation, C17 tick engine, and coordinate conventions.
- [docs/redstone_spec.md](docs/redstone_spec.md) — Deterministic Minecraft Java Edition Redstone subset specification.
- [docs/circuit_library.md](docs/circuit_library.md) — Contract-checked `DenseTech` library, vertical-stack binary and Hex memories, dense arithmetic, and `AluOp` encoding.
- [docs/eda_3d.md](docs/eda_3d.md) — Standard-cell synthesis (`CellFlowConfig`), hierarchical macro flow (`MacroFlowConfig`), automatic 3D placement, mixed `Design` HDL, and C17 PathFinder router.
- [docs/cpu8_isa.md](docs/cpu8_isa.md) — `RedCore-8` instruction set, assembler pseudo-instructions, configurable density, and layout benchmarks.
- [docs/rv32i_arch.md](docs/rv32i_arch.md) — `RV32I` processor microarchitecture, memory map, and bare-metal C toolchain integration.
- [docs/minecraft_export.md](docs/minecraft_export.md) — Minecraft Java Edition `1.21.1` Anvil `.mca` exporter and unified `rsceda` CLI reference.
- [docs/roadmap.md](docs/roadmap.md) — Completed dense `RV32I` migration plus C17 graph compiler, logic synthesis, peripherals, and OS roadmap.

## 📄 License

Distributed under the Apache License 2.0. See `LICENSE.txt` for details.
