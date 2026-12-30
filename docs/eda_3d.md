# Automated Three-Dimensional Redstone Electronic Design Automation

This document describes the automated three-dimensional Redstone Electronic Design Automation synthesis pipeline implemented in `rsceda.eda` and the accompanying standard-cell library in `circuits.stdcells`.

`rsceda.eda` supports two complementary automated flows driven by the same physics-aware C17 PathFinder routing engine:

- **Standard-Cell Flow (`compile_netlist_3d`, `CellFlowConfig`)**: Compiles coordinate-free structural `Netlist` descriptions (`1` to `~40` standard cells) into compact, crosstalk-free, dead-end-free three-dimensional `Module` cores with six-face boundary pins, `< 3%` glass usage, and `35%` to `50%` solid voxel occupancy.
- **Hierarchical Macro Flow and Mixed HDL (`run_macro_flow`, `place_macros_3d`, `Design`, `MacroFlowConfig`)**: Automatically places and routes arbitrary mixtures of pre-built dense macros (`DenseTech` RAM, ROM, register files, adders, ALUs, multiplexers) and synthesized custom standard-cell logic clusters without manual wire coordinates.

## Glass Dielectric Equivalence

Starting in Minecraft Java Edition `1.14` and continuing through `1.21.1`, `GLASS` is electrically identical to top slabs for Redstone wiring.

- `GLASS` supports Redstone dust, repeaters, and comparators directly on its top face.
- `GLASS` is non-conductive, so components sitting on top of `GLASS` never inject weak or strong power into the layer directly beneath it.
- `GLASS` is transparent to diagonal Redstone dust, so a `GLASS` block never cuts an upward or downward diagonal wire passing beside it.

Using `GLASS` during placement and three-dimensional routing enables zero-air-gap `Y = 2` vertical stacking of both cells and wiring layers without introducing any new block types beyond the deterministic minimal subset.

Once routing converges, `GlassOptPass` (`rsceda.eda.optimize_glass_supports`) prunes unused glass blocks and converts every electrically redundant `GLASS` support back into an opaque conductive `SOLID` block whenever zero dust connections are lost, no cross-net or cross-segment edges are added, horizontal `WireSide` states remain invariant, and zero power leakage occurs on the remaining five faces.

## Standard-Cell Flow (`compile_netlist_3d`, `CellFlowConfig`)

The standard-cell flow consists of six stages configured via `CellFlowConfig` (`CellFlowConfig.dense()`, `CellFlowConfig.fast()`, or explicit `PlaceConfig`, `RouteConfig`, and `post_passes`).

- **Structural Netlist Intermediate Representation (`rsceda.eda.netlist`)**: Represents primary inputs, primary outputs, single-bit logical nets, and standard-cell instantiations (`Netlist`, `CellInstance`, `Net`, `PinRef`) with optional `slice_idx` hints and a combinational functional oracle (`Netlist.evaluate`).
- **Standard-Cell Framework and Library (`rsceda.eda.stdcell`, `circuits.stdcells.library`)**: Wraps self-contained `Module` definitions in `StdCell` descriptors with cached eight-way orientation transforms and exhaustive truth-table, crosstalk, glass-hygiene, and `Y = 2` vertical-stacking checks.
- **Six-Face Three-Dimensional Placer (`rsceda.eda.placer`)**: Estimates a compact bounding box (`estimate_compact_box`), places standard cells across all eight orientations with zero-gap `Y = 2` / `Y = 3` shelf alignment via constructive placement and Simulated Annealing (`place_3d_compact`), adapts to PathFinder congestion feedback before expanding the box, exposes direct single-fanout outer pins, and assigns remaining pins across all six faces (`free_6face`, `3d_grid`, or `planar`).
- **Physics-Aware Three-Dimensional A* and PathFinder Router (`rsceda.eda.router`, `rsceda.eda.native`)**: Routes multi-terminal three-dimensional Steiner trees using a seven-mode Pareto-pruned three-dimensional A* search accelerated by an on-demand C17 shared library (`src/rsceda/eda/native/` compiled into `build/native/`, ABI v3) inside an iterative PathFinder negotiated-congestion rip-up and reroute loop coupled to `World.validate()` and `check_crosstalk()`.
- **Composable Post-Routing Passes (`rsceda.eda.passes`)**: Runs ordered `PostOptPass` transformations on the routed module (`GlassOptPass` by default, optional `DensityAuditPass`, or user-supplied passes).
- **Materialization, Compaction, Auditing, and Verification (`rsceda.eda.compiler`, `rsceda.export.breakout`)**: Normalizes the routed `Module`, optionally executes greedy bounding-box compaction (`tighten=True`), verifies zero dead-end wires (`count_dead_end_wires`), checks functional equivalence in the C17 `CircuitHarness`, and optionally wraps the core in external West lever and East lamp panels (`wrap_module_for_demo`).

## Hierarchical Macro Flow, Auto-Placement, and Mixed HDL

For multi-macro systems ranging from custom accelerators to complete CPUs (`RedCore-8`), `rsceda.eda` provides three layered primitives on top of the same deterministic C17 PathFinder router.

- **Configurable Macro Flow (`rsceda.eda.macro_flow`, `MacroFlowConfig`)**: `run_macro_flow(module, nets, config=..., keepout=...)` takes any `Module` with placed sub-modules and a list of `MacroNet` pin-to-pin connections, runs `route_macros_3d` across a configurable `margin_schedule` (`MacroFlowConfig.dense()`, `fast()`, `auto_dense()`, `auto_fast()`, `fixed_margin()`), preserves external terminal keepout corridors (`rsceda.hdl.io_keepout`), applies `post_passes` (`GlassOptPass`, `DensityAuditPass`), and checks full `World.validate()` + `check_crosstalk()`.

A clock net can set `MacroNet(..., allow_torch_vias=False)` to route with dust, repeaters, and glass transitions and avoid pulses from torch towers during power-up.
- **Automatic 3D Macro Placement (`rsceda.eda.macro_placer`)**: `place_macros_3d()` packs heterogeneous three-dimensional macros automatically using deterministic connectivity-guided shelf packing (`auto_3d_pack`) while respecting optional `at=(x, y, z)` pinned coordinates, `abut_to=(other, face, gap)` relative constraints, and configurable `macro_gap=(gx, gy, gz)` routing aisles (default `(5, 3, 5)`).
- **Coordinate-Free Mixed HDL (`rsceda.eda.design`)**: `Design` allows hardware authors to register `DenseTech` library macros or hand-built modules (`add_macro`), add inline standard-cell logic (`gate`, `add_cell`) and constants (`const`), wire scalar ports and multi-bit buses by name (`connect`), declare primary ports (`add_input`, `add_output`), and compile the entire system with `design.compile(flow=..., cell_flow=..., stdcell_lib=...)` without writing coordinates.

See [docs/user/mixed_hdl_design.md](user/mixed_hdl_design.md) for a complete runnable tutorial.

## Standard-Cell Library (`circuits.stdcells`)

Every cell in `build_default_stdcell_library()` sits on a `GLASS` floor, exposes every input pin through an isolating `REPEATER` facing into the cell body, avoids adjacent input pin interference, and passes exhaustive simulation and zero-gap vertical stacking verification.

| Cell | Function | Dimensions (`X x Y x Z`) | Volume | Blocks | Occupancy |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `BUF` | Buffer (`a`) | `2 x 2 x 1` | 4 | 4 | 100.0% |
| `NOT` | Inverter (`~a`) | `3 x 2 x 1` | 6 | 4 | 66.7% |
| `OR2` | Two-input OR (`a \| b`) | `2 x 2 x 2` | 8 | 6 | 75.0% |
| `SUB` | Masked subtract (`a & ~b`) | `2 x 2 x 2` | 8 | 6 | 75.0% |
| `NOR2` | Two-input NOR (`~(a \| b)`) | `3 x 2 x 2` | 12 | 6 | 50.0% |
| `AND2` | Two-input AND (`a & b`) | `3 x 2 x 3` | 18 | 12 | 66.7% |
| `NAND2` | Two-input NAND (`~(a & b)`) | `3 x 2 x 3` | 18 | 10 | 55.6% |
| `DFF` | Rising-edge master-slave D flip-flop | `5 x 2 x 3` | 30 | 22 | 73.3% |
| `MUX2` | Two-tall two-to-one multiplexer | `5 x 2 x 3` | 30 | 24 | 80.0% |
| `XOR2` | Two-input XOR (`a ^ b`) | `5 x 3 x 3` | 45 | 28 | 62.2% |
| `HA` | Three-tall three-dimensional half adder (`sum`, `cout`) | `6 x 3 x 3` | 54 | 29 | 53.7% |

## Three-Dimensional Router Physics and Determinism

The three-dimensional router models exact Minecraft Java Edition `1.21.1` signal propagation primitives directly inside its state transition graph rather than post-fixing illegal paths.

- **Flat Redstone Dust on Glass**: Propagates signal strength `15` down to `1` along four cardinal directions while allowing stacked wires at `Y = 2` pitch.
- **Directional Repeaters**: Refresh signal strength to `15` and permit zero-gap parallel routing beside foreign nets without side coupling.
- **Diagonal Glass Climbs and Solid Descents**: Climb `+1 Y` on transparent `GLASS` blocks and descend `-1 Y` off conductive `SOLID` blocks while verifying that no ceiling `SOLID` block cuts the diagonal step.
- **Strongly Powered Solid Bridges**: Drive zero-dust ninety-degree turns, direct `+1 Y` top dust taps, and direct `-1 Y` bottom dust drops.
- **Weakly Powered Solid Repeater Drops**: Step `-1 Y` from `DUST` through a weakly powered `SOLID` block directly into any adjacent `REPEATER` or cell input pin.
- **One-by-One Vertical Torch Elevators**: Climb `+4 Y` non-inverting inside a `1 x 1` column using alternating `SOLID` and floor `TORCH` blocks.
- **Acyclic Multi-Segment Self-Latch Prevention**: Tracks monotonic repeater segment identifiers so downstream segments can never couple back into upstream segments or driver pins, while sink coupling is restricted to the exact input repeater voxel.
- **Cross-Process Determinism**: All voxel, net, and conflict set traversals in `rsceda.eda.pathfinder` and `rsceda.eda.index` iterate in canonical sorted coordinate order so routing produces bit-for-bit identical worlds independent of `PYTHONHASHSEED`.

## Native C17 A* Acceleration

The inner Pareto-pruned three-dimensional A* loop is implemented across three C17 compilation units under `src/rsceda/eda/native/` (`astar3d_heap.c`, `astar3d_rules.c`, `astar3d.c`, sharing `astar3d_internal.h`, ABI v3) and compiled on demand into `build/native/` via `rsceda.native_build` using `clang`, `cc`, or `gcc` with `-O3 -std=c17 -Wall -Wextra -Werror`.

- Stores `int16_t` coordinates inside `NodeRec` and `AtomRec` (supporting grids up to `32,767` blocks per axis with explicit dimension and volume overflow checks).
- Stamps each popped node's ancestor path once per `heap_pop` into an `O(1)` generation-stamped voxel table for constant-time self-conflict detection.
- Precomputes an eight-bit fixed-legality mask per voxel per net and maintains flat nine-byte-per-voxel routed occupancy counters and a generation-stamped twenty-one-slot Pareto frontier table per voxel.
- Automatically rebuilds stale on-disk shared libraries on ABI mismatch and warns explicitly if falling back to the pure-Python router.

## Synthesized Single-Module Benchmarks

All modules below are built by `circuits.stdcells.netlists` and pass `World.validate()`, `check_crosstalk()`, zero dead-end wire auditing, and C17 `CircuitHarness` verification.

| Module | Cells | Nets | Synthesized Size (`X x Y x Z`) | Volume | Total Blocks | Solid Occupancy | Glass Blocks | Dead-End Wires |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `FullAdder(1b)` | 3 | 8 | `9 x 6 x 4` | 216 | 90 | 41.7% | 0 (0.0%) | 0 |
| `Decoder(2->4)` | 6 | 8 | `8 x 6 x 7` | 336 | 144 | 42.9% | 3 (2.1%) | 0 |
| `Decoder(3->8)` | 15 | 18 | `10 x 10 x 10` | 1,000 | 490 | 49.0% | 7 (1.4%) | 0 |
| `Adder(4b)` | 12 | 29 | `15 x 9 x 10` | 1,350 | 524 | 38.8% | 13 (2.5%) | 0 |
| `Adder(8b)` | 24 | 57 | `19 x 12 x 14` | 3,192 | 1,293 | 40.5% | 15 (1.2%) | 0 |
| `ALU(4b)` (`ADD/SUB/AND/XOR`, `cout`, `zero`) | 28 | 46 | `22 x 16 x 18` | 6,336 | 1,760 | 27.8% | 37 (2.1%) | 0 |

## Command-Line Export

Synthesized cores can be inspected or exported directly via the `synth` target in the `rsceda` CLI:

```bash
./venv/bin/python -m cli info synth --target adder8
./venv/bin/python -m cli export synth --target adder8 --out ./exports/RSCEDA_EDA_Adder8
./venv/bin/python -m cli export synth --target alu4 --out ./exports/RSCEDA_EDA_ALU4
./venv/bin/python -m cli export synth --target adder4 --raw-io --out ./exports/RSCEDA_EDA_Adder4_Raw
```
