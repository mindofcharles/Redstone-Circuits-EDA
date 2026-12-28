# Redstone Circuits EDA (`rsceda`)

Redstone Circuits EDA (`rsceda`) is a Python and C17 toolchain for modeling, simulating, synthesizing, verifying, and exporting three-dimensional Minecraft Java Edition Redstone digital circuits and processors.

Circuits are defined on an integer three-dimensional voxel grid so block placement, net isolation, and functional behavior are checked in simulation prior to Minecraft Anvil world export.

The codebase has no third-party Python dependencies and compiles optional C17 shared libraries into `build/native/` on demand.

**Many thanks to Gemini for its help!**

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
- Hierarchical Hardware Description Language construction, static crosstalk verification, and multi-floor backplane routing.
- Automated placement, three-dimensional routing, and dielectric support optimization from structural logic netlists.
- Direct serialization of circuits and processors into Minecraft Java Edition `1.21.1` (`DataVersion 3955`) Anvil world saves.

The repository also includes reusable digital circuit modules (`circuits.lib`), eleven standard cells (`circuits.stdcells`), an eight-bit processor (`circuits.cpu8`), and a thirty-two-bit RISC-V processor (`circuits.rv32i`).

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

### Automated Three-Dimensional Standard-Cell Synthesis

`rsceda.eda` compiles coordinate-free structural `Netlist` descriptions using eleven `GLASS`-shielded standard cells (`BUF`, `NOT`, `OR2`, `SUB`, `NOR2`, `AND2`, `NAND2`, `DFF`, `MUX2`, `XOR2`, and `HA`).

Placement uses six-face Simulated Annealing (`rsceda.eda.placer`) and routing uses a Pareto-pruned three-dimensional A* search inside a PathFinder rip-up and reroute loop (`rsceda.eda.router`, accelerated by `src/rsceda/eda/native/` compiled to `build/native/_librsceda_eda_router.*`).

Router state transitions encode flat dust, repeaters, diagonal glass climbs, solid descents, strongly powered solid bridges, weakly powered solid repeater drops, and `1 x 1` vertical torch elevators.

After routing converges, `rsceda.eda.glass_opt` converts electrically redundant `GLASS` supports to `SOLID` blocks without altering local dust connectivity or adding cross-net coupling.

On single-module benchmarks, synthesized modules reach `0.0%` to `2.5%` glass usage and `38.8%` to `49.0%` solid voxel occupancy on adders and decoders with zero dead-end wires.

### Layout Profiles

Scalable circuit builders and processors accept a `LayoutConfig` instance (`compact` by default, or `spacious`).

`LayoutConfig.compact()` reduces bit-slice pitches, enables the unified three-dimensional Arithmetic Logic Unit core and folded barrel shifters, packs crossbar columns via Left-Edge scheduling, and stacks processor backplanes across multiple vertical floors.

`LayoutConfig.spacious()` increases bit-slice and memory pitches, disables shifter folding and crossbar packing, flattens processor backplanes to a single floor, and uses a forty-five-degree staircase for the Arithmetic Logic Unit collector.

### Sequential Timing and Instruction Latch Barrier

Both `RedCore-8` and `RV32I` implement sequential storage using repeater-locked master-slave flip-flops rather than one-tick monostable edge generators.

An active-high-lock repeater latch bank (`IR_latch`) placed after instruction Read-Only Memory locks when `clk == 1`, holding decoded instruction bits and write-enable signals constant during the clock high phase while `PC`, registers, Random-Access Memory, and memory-mapped outputs latch new values.

### Sparse Anvil World Export

Bounding-box schematic formats serialize empty air voxels, which reaches hundreds of millions of entries for a thirty-two-bit processor with less than two percent block occupancy.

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
- Synthesized cores retain six-face boundary pins; external demonstration panels are applied as an optional wrapper.
- Package dependency direction (`cli` -> `circuits` -> `rsceda`) and processor layer separation (`runner` -> `hw` -> `sw`) are checked by automated tests.

## Subsystems

### Simulation and Physics

- **[Redstone Physics Specification](docs/redstone_spec.md)**: Minecraft Java Edition `1.16` to `1.21` dust redirection, strong and weak power, `GLASS` one-way vertical conduction, repeater locking, comparator compare and subtract modes, and torch burnout detection.
- **[Static Signal-Graph Compiler and C17 Tick Engine](docs/architecture.md)**: Single-pass spatial graph extraction and event-driven scheduling via a `16`-slot timing wheel and overflow binary heap in C17 (`src/rsceda/sim/native/`), with a matching Python backend.
- **Equivalence Verification**: Tick-by-tick cross-checks between voxel reference evaluation, Python compiled simulation, and C17 simulation across deterministic and randomized worlds.

### Hardware Description Language and Automated Three-Dimensional Synthesis

- **[Blueprints, Crosstalk Verification, and Backplane Routing](docs/architecture.md)**: Hierarchical `Module` placement, ninety-degree rotation and reflection transforms, static net-isolation checking (`check_crosstalk`), shared macro floorplanning helpers, and multi-floor Left-Edge interval-packed `BackplaneRouter` buses.
- **[Standard-Cell Library and Three-Dimensional Compiler](docs/eda_3d.md)**: Eleven `GLASS`-shielded standard cells (`src/circuits/stdcells/`), six-face Simulated Annealing placement, C17 PathFinder routing (`src/rsceda/eda/native/`), dead-end wire auditing, and glass-support minimization.
- **Single-Module Benchmarks**: Full adder `9 x 6 x 4` (`0.0%` glass, `41.7%` occupancy), three-to-eight decoder `10 x 10 x 10` (`1.4%` glass, `49.0%` occupancy), and eight-bit adder `19 x 12 x 14` (`1.2%` glass, `40.5%` occupancy).

### Digital Circuit Library and Processors

- **[Digital Circuit Library](docs/circuit_library.md)**: Logic gates, multiplexers, decoders, crossbars, lateral-carry adders, ten-operation RISC-V Arithmetic Logic Units, folded barrel shifters, flip-flops, register files, Random-Access Memory, Read-Only Memory, and clock generators supporting `compact` and `spacious` profiles.
- **[RedCore-8 (`circuits.cpu8`)](docs/cpu8_isa.md)**: Single-cycle eight-bit Harvard RISC processor with eight registers (`R0` hardwired to zero), sixteen-bit instructions, indirect Random-Access Memory addressing, `JAL`/`JALR` subroutine support, optional internal clock generation, and a two-pass assembler.
- **[RV32I (`circuits.rv32i`)](docs/rv32i_arch.md)**: Single-cycle thirty-two-bit unprivileged RISC-V base integer processor with byte, halfword, and word memory access and a QEMU `virt`-compatible memory map (`0x80000000` `IROM`, `0x80008000` `DROM`, `0x80010000` `RAM`, `0x10000000` `UART`, `0x00100000` `FINISHER`) cross-checked against `clang`, `ld.lld`, and `qemu-system-riscv32`.

### Minecraft Export and Command-Line Interface

- **[Minecraft Java Edition `1.21.1` Anvil Exporter](docs/minecraft_export.md)**: Sparse `.mca` region and `level.dat` writer supporting module concrete coloring, full-bright skylight, initial signal settling, and teleport landmark output.
- **[External Demonstration Breakout Wrapper](docs/eda_3d.md)**: Wraps six-face synthesized cores with external West input lever panels and East output lamp panels; `--raw-io` exports the bare core.
- **Command-Line Presets (`cli.export`)**: Exposes `alu4`, `alu8`, `eda_fa`, `eda_dec24`, `eda_dec38`, `eda_adder4`, `eda_adder8`, `eda_alu4`, `cpu8`, and `rv32i` via `python -m cli.export` or `python -m cli export`.

## System Architecture

The diagram below shows package dependencies across the command-line layer, circuit libraries, processors, core engine, and external targets.

```mermaid
flowchart TB
    subgraph CLI["Command-Line Layer (src/cli)"]
        ExportCLI["cli.export / cli.__main__<br/>circuit and processor export presets"]
    end

    subgraph Circuits["Circuit and Processor Library (src/circuits)"]
        direction TB
        subgraph CPUs["Processors (hw / sw / runner)"]
            CPU8["circuits.cpu8 (RedCore-8)<br/>8-bit ISA, assembler, 3D hardware"]
            RV32I["circuits.rv32i (RISC-V RV32I)<br/>32-bit ISA, Clang/ELF/QEMU, 3D hardware"]
        end
        subgraph Blocks["Reusable Hardware Blocks"]
            Lib["circuits.lib<br/>gates, mux, arithmetic, memory, layout"]
            StdCells["circuits.stdcells<br/>11 GLASS-shielded cells and netlists"]
        end
        CPU8 --> Lib
        RV32I --> Lib
    end

    subgraph Engine["Core Engine (src/rsceda)"]
        direction TB
        HDL["rsceda.hdl<br/>Module, crosstalk, routing, BackplaneRouter, Harness"]
        EDA["rsceda.eda<br/>3D placer, PathFinder router, C17 A*, glass optimizer"]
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

    ExportCLI --> CPUs
    ExportCLI --> Blocks
    ExportCLI --> Export
    Lib --> HDL
    StdCells --> EDA
    StdCells --> HDL
    Export --> MC
    RV32I -.->|ELF cross-check| QEMU

    classDef cli fill:#eceff1,stroke:#455a64,stroke-width:1.5px;
    classDef cpu fill:#e3f2fd,stroke:#1976d2,stroke-width:1.5px;
    classDef blocks fill:#e8f5e9,stroke:#388e3c,stroke-width:1.5px;
    classDef engine fill:#fffde7,stroke:#f9a825,stroke-width:1.5px;
    classDef target fill:#f3e5f5,stroke:#7b1fa2,stroke-width:1.5px;
    class ExportCLI cli;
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

### World Export

Generate a Minecraft Java Edition `1.21.1` Anvil save directory and copy it into the Minecraft `saves/` directory:

```bash
# Four-bit or eight-bit Arithmetic Logic Unit (pass --layout spacious for wide pitch)
./venv/bin/python -m cli.export alu4 --out ./exports/RSCEDA_ALU4
./venv/bin/python -m cli.export alu8 --out ./exports/RSCEDA_ALU8

# Synthesized three-dimensional EDA modules (pass --raw-io to omit external panels)
./venv/bin/python -m cli.export eda_adder8 --out ./exports/RSCEDA_EDA_Adder8
./venv/bin/python -m cli.export eda_alu4 --out ./exports/RSCEDA_EDA_ALU4

# Eight-bit RedCore-8 and thirty-two-bit RV32I processors
./venv/bin/python -m cli.export cpu8 --ram-words 16 --out ./exports/RSCEDA_RedCore8
./venv/bin/python -m cli.export rv32i --out ./exports/RSCEDA_RV32I
./venv/bin/python -m cli.export rv32i --c-file path/to/program.c --out ./exports/RSCEDA_CustomC
```

See [docs/minecraft_export.md](docs/minecraft_export.md) for all command-line flags and options, and [docs/user/README.md](docs/user/README.md) for step-by-step guides on building custom circuits and programs.

## Documentation

### User Guides

- [docs/user/README.md](docs/user/README.md) — Workflow selection and entry points for custom designs.
- [docs/user/quickstart_eda.md](docs/user/quickstart_eda.md) — Automated three-dimensional synthesis from a structural `Netlist` to a Minecraft world save.
- [docs/user/hdl_and_verification.md](docs/user/hdl_and_verification.md) — Hierarchical `Module` construction, `CircuitHarness` verification, waveforms, custom `StdCell` definitions, and diagnostics.
- [docs/user/custom_programs.md](docs/user/custom_programs.md) — Writing, verifying, and exporting custom assembly and bare-metal C programs for `RedCore-8` and `RV32I`.

### Reference Specifications

- [docs/architecture.md](docs/architecture.md) — Repository layering, static signal-graph compilation, C17 tick engine, and coordinate conventions.
- [docs/redstone_spec.md](docs/redstone_spec.md) — Deterministic Minecraft Java Edition Redstone subset specification.
- [docs/circuit_library.md](docs/circuit_library.md) — Digital circuit library modules, Arithmetic Logic Unit encoding, timing constraints, and `LayoutConfig` profiles.
- [docs/eda_3d.md](docs/eda_3d.md) — Automated three-dimensional synthesis pipeline, standard cells, C17 PathFinder router, glass minimization, and benchmarks.
- [docs/cpu8_isa.md](docs/cpu8_isa.md) — `RedCore-8` instruction set, assembler pseudo-instructions, and latch-barrier timing.
- [docs/rv32i_arch.md](docs/rv32i_arch.md) — `RV32I` processor microarchitecture, memory map, and bare-metal C toolchain integration.
- [docs/minecraft_export.md](docs/minecraft_export.md) — Minecraft Java Edition `1.21.1` Anvil `.mca` exporter and `cli.export` reference.
- [docs/roadmap.md](docs/roadmap.md) — Planned compiler, synthesis, peripheral, operating-system, and microarchitecture items.

## 📄 License

Distributed under the Apache License 2.0. See `LICENSE.txt` for details.
