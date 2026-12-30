# Simulator Architecture

This document explains the architecture of the `rsceda` three-dimensional Minecraft Redstone simulator, modular hardware construction framework, and unified EDA synthesis stack.

The primary goal of `rsceda` is to construct, verify, and execute general-purpose computers in a deterministic subset of Minecraft Java Edition Redstone before exporting them to Minecraft.

## Design Principles

The simulator models integer three-dimensional Minecraft block coordinates so validated circuits map to Minecraft world formats while preserving block positions and connectivity.

The simulation subset excludes pistons, quasi-connectivity, zero-tick mechanics, and update-order-dependent behavior.

Because blocks do not move during simulation, spatial wiring geometry, dust redirection, vertical conduction rules, and signal attenuation distances remain static once a circuit is assembled.

## Repository and Layered Structure

The repository uses a `src/` layout (`src/rsceda`, `src/circuits`, `src/cli`) with a one-way dependency order (`cli` -> `circuits` -> `rsceda`) verified by `test/test_architecture.py`.

- **Core Engine (`rsceda`)**: Self-contained three-dimensional simulator, Hardware Description Language, automated Electronic Design Automation compiler (standard-cell flow, macro flow, automatic 3D macro placer, and coordinate-free mixed `Design` HDL), Anvil world exporter, and shared C17 native library builder (`rsceda.native_build`), with zero imports from `circuits` or `cli`.
- **Circuit and Processor Library (`circuits`)**: Reusable contract-verified digital building blocks (`circuits.lib` organized into `contracts`, `tech`, `arithmetic/`, `memory/`, `mux/`, `common/`, and a temporary `legacy/` quarantine for `RV32I` pending Phase 5), `GLASS`-shielded standard cells and netlists (`circuits.stdcells`), and independent processor packages (`circuits.cpu8` and `circuits.rv32i`, each divided into `hw/`, pure-software `sw/`, and a top-level `runner.py` bridge with zero cross-ISA imports).
- **Command-Line Interface (`cli`)**: Unified `rsceda` entry point (`cli.commands`, `cli.targets`, `python -m cli`, and `python -m cli.export`) exposing `list`, `info`, `run`, and `export` subcommands over orthogonal circuit and processor targets.

Within `rsceda`, the engine is organized into six decoupled subpackages.

- **Data and World Layer (`rsceda.sim.types`, `rsceda.sim.world`)**: Defines three-dimensional integer coordinates, cardinal directions, immutable block definitions, sparse voxel storage, physical placement validation, and exact Java Edition wire connectivity rules.
- **Reference Evaluator (`rsceda.sim.power_rules`, `rsceda.sim.reference`)**: Executes Redstone physics directly over the sparse three-dimensional voxel grid without graph compression.
- **Static Signal Graph Compiler (`rsceda.sim.compiler`)**: Performs a single-pass spatial analysis over the static three-dimensional world to extract weighted directed edges between stateful Redstone components, collapsing wire chains and conductive blocks into exact attenuation weights.
- **Event-Driven Tick Engine (`rsceda.sim.simulator`, `rsceda.sim.native`, `rsceda.native_build`)**: Runs deterministic Java Edition game-tick scheduling over the compiled signal graph, updating only components whose inputs change while checking for instability such as Redstone torch burnout, with an on-demand multi-file native C17 accelerator (`sim_internal.h`, `sim_queue.c`, `sim_eval.c`, `tick_engine.c`) compiled into `build/native/` (`backend="auto"`) and a pure-Python fallback (`backend="python"`).
- **Modular Hardware and Verification Layer (`rsceda.hdl.module`, `rsceda.hdl.crosstalk`, `rsceda.hdl.keepout`, `rsceda.hdl.abutment`, `rsceda.hdl.routing`, `rsceda.hdl.backplane`, `rsceda.hdl.harness`)**: Provides reusable three-dimensional blueprints with `Module.clone()`, named ports and multi-bit buses, rotation and mirroring transforms, collision and crosstalk checks, terminal keepout generation, Z-tiled multi-bank abutment (`tile_blades_z`), occupancy measurement, spaced routing helpers, a multi-floor Left-Edge `BackplaneRouter`, a circuit verification harness, layer slicers, and waveform recording.
- **Automated Three-Dimensional EDA and Minecraft Export (`rsceda.eda`, `rsceda.export`)**: Provides configurable standard-cell synthesis (`CellFlowConfig`, `rsceda.eda.placer`, `rsceda.eda.compiler`), configurable hierarchical macro assembly (`MacroFlowConfig`, `run_macro_flow`, `place_macros_3d`), coordinate-free mixed HDL (`Design`), C17-accelerated PathFinder routing (`rsceda.eda.router`, `rsceda.eda.native`), composable post-routing passes (`PostOptPass`, `GlassOptPass`, `DensityAuditPass`), and native Minecraft Java Edition `1.21.1` Anvil `.mca` / NBT serialization (`rsceda.export`).

## Static Signal-Graph Compilation

Evaluating every piece of Redstone dust across a sparse three-dimensional grid on every tick allocates most computation to unchanged wires and air blocks.

In a static Redstone world without moving blocks, signal propagation within a single game tick forms an acyclic directed graph from active stateful components through conductive blocks and Redstone dust networks into downstream component inputs.

Compiling this static propagation graph once enables the Python runtime engine to update only active stateful components whose inputs change on a given game tick.

Because the compiled graph reduces to flat component and weighted-edge tables, `rsceda.sim.native` compiles its multi-file C17 shared library (`sim_queue.c`, `sim_eval.c`, `tick_engine.c`) into `build/native/` via `rsceda.native_build` and loads it through Python's `ctypes` module without third-party dependencies.

The C17 engine packs each active node's static descriptors into a thirty-two-byte `NodeMeta` structure, encodes each incoming weighted edge in a single thirty-two-bit integer, schedules standard Redstone delays (`1` to `15` game ticks) in an `O(1)` sixteen-slot four-priority timing wheel backed by an overflow binary min-heap for longer pulses, and exposes live component state arrays to Python without copying.

## Three-Way Equivalence Verification

Compiler and native-engine optimizations can introduce semantic drift relative to voxel-grid rules.

To detect divergence, the package maintains `rsceda.sim.reference` (voxel-grid evaluation), the Python backend (`Simulator(..., backend="python")`), and the C17 backend (`Simulator(..., backend="native")`).

Unit tests check tick-by-tick state equality across all three engines on multi-layer circuits, oscillators, timing-wheel and overflow tie-breaking, torch burnout detection, and randomized three-dimensional worlds.

## Coordinate Convention

The simulator uses the Minecraft Java Edition right-handed coordinate convention.

- Positive X points East and negative X points West.
- Positive Y points Up and negative Y points Down.
- Positive Z points South and negative Z points North.

Clockwise ninety-degree rotation around the vertical Y axis maps `(x, y, z)` to `(-z, y, x)`, rotating North to East, East to South, South to West, and West to North.

For directional diode components such as repeaters and comparators, the `facing` attribute in `rsceda` denotes the signal output direction.

When exporting to Minecraft block states in `rsceda.export`, the exporter flips `facing` to match Minecraft's input-facing block state property.
