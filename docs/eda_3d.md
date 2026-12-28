# Automated Three-Dimensional Redstone Electronic Design Automation

This document describes the automated three-dimensional Redstone Electronic Design Automation synthesis pipeline implemented in `rsceda.eda` and the accompanying standard-cell library in `circuits.stdcells`.

The system accepts a structural logic netlist containing no physical coordinates and compiles it into a physically validated, crosstalk-free, dead-end-free three-dimensional Redstone `Module` with six-face boundary input/output pins, low glass usage (typically under three percent of total blocks), and solid voxel occupancy between thirty-five and fifty-five percent.

## Background

Planar and semi-three-dimensional hand-laid digital circuits typically occupy five to ten percent of their bounding volume because straight routing corridors, uniform bit-slice margins, and dedicated inter-stage buses reserve open air.

Three-dimensional Minecraft Redstone circuits reach thirty-five to sixty-five percent solid occupancy without pistons, observers, quasi-connectivity, or zero-tick mechanics by combining `GLASS` dielectric supports (`Y = 2` vertical stacking with zero air gap), zero-gap parallel repeater bundles, strongly powered conductive bridges, and irregular three-dimensional wire routing around logic cells.

Manual computation of three-dimensional voxel routes scales poorly with gate and net count.

Separating circuit specification into a library of electrically isolated standard cells (`circuits.stdcells`) and an automated three-dimensional placement and routing compiler (`rsceda.eda`) allows modules to be defined by logical connectivity while the compiler resolves three-dimensional packing, signal-strength attenuation, crosstalk avoidance, self-latch prevention, and verification.

## Glass Dielectric Equivalence

Starting in Minecraft Java Edition `1.14` and continuing through `1.21.1`, `GLASS` is electrically identical to top slabs for Redstone wiring.

- `GLASS` supports Redstone dust, repeaters, and comparators directly on its top face.
- `GLASS` is non-conductive, so components sitting on top of `GLASS` never inject weak or strong power into the layer directly beneath it.
- `GLASS` is transparent to diagonal Redstone dust, so a `GLASS` block never cuts an upward or downward diagonal wire passing beside it.

Using `GLASS` during placement and three-dimensional routing enables zero-air-gap `Y = 2` vertical stacking of both cells and wiring layers without introducing any new block types beyond the deterministic minimal subset.

Once routing converges, the post-routing support optimizer (`rsceda.eda.optimize_glass_supports`) prunes any unused glass blocks and converts every electrically redundant `GLASS` support back into an opaque conductive `SOLID` block whenever zero dust connections are lost, no cross-net or cross-segment edges are added (ordinary same-net, same-segment `+1 Y` diagonal climbs safely convert to normal `SOLID` ramps), horizontal `WireSide` states remain invariant, and zero power leakage occurs on the remaining five faces.

As a result, `GLASS` remains only at genuine cross-net/cross-segment vertical-isolation crossings and diagonal-climb ceilings (typically zero to three percent of total blocks instead of forty to forty-five percent).

## Architecture Overview

The automated synthesis flow consists of six stages executed by `rsceda.eda.compile_netlist_3d`.

- **Structural Netlist Intermediate Representation (`rsceda.eda.netlist`)**: Represents primary input ports, primary output ports, single-bit logical nets, and standard-cell instantiations (`Netlist`, `CellInstance`, `Net`, `PinRef`) with optional `slice_idx` hints for bit-sliced datapaths and a built-in combinational functional oracle (`Netlist.evaluate`).
- **Standard-Cell Framework and Library (`rsceda.eda.stdcell`, `circuits.stdcells.library`)**: Wraps self-contained `Module` definitions in `StdCell` descriptors with zero redundant floor glass, cached eight-way orientation transforms (four ninety-degree rotations times two Z-axis reflections), and exhaustive truth-table, crosstalk, glass-hygiene, and `Y = 2` vertical-stacking verification.
- **Six-Face Three-Dimensional Placer (`rsceda.eda.placer`)**: Estimates a three-dimensional bounding box (`estimate_compact_box`) without reserved West or East demonstration corridors, places standard cells across all eight orientations with zero-gap `Y = 2` and `Y = 3` shelf alignment via constructive placement and Simulated Annealing (`place_3d_compact`), adjusts placement using congestion feedback from PathFinder before expanding the bounding box, exposes single-fanout cell pins on outer horizontal faces without intermediate routing, and assigns remaining primary input/output pins to unobstructed voxels across all six outer faces (`WEST`, `EAST`, `NORTH`, `SOUTH`, `TOP`, `BOTTOM`), with optional `3d_grid` and `planar` modes.
- **Physics-Aware Three-Dimensional A* and PathFinder Router (`rsceda.eda.router`, `rsceda.eda.native`)**: Routes multi-terminal three-dimensional Steiner trees using a seven-mode Pareto-pruned three-dimensional A* search accelerated by an on-demand multi-file C17 shared library (`src/rsceda/eda/native/` compiled into `build/native/`, ABI v3, using `int16_t` coordinates up to `32,767` per axis with overflow checks, `O(1)` generation-stamped ancestor self-conflict detection with cached atom coordinates, fixed `SOLID` floor reuse under routed repeaters, vertical strong-solid and weak-solid terminal support, symmetric ABI auto-rebuild, and a Python fallback with warning) inside an iterative PathFinder negotiated-congestion rip-up and reroute loop coupled to `World.validate()` and `check_crosstalk()`.
- **Support Material Optimization (`rsceda.eda.glass_opt`)**: Prunes unused `GLASS` blocks and converts electrically redundant `GLASS` supports to `SOLID` blocks (`optimize_glass_supports`) while preserving local dust signal graphs and zero crosstalk.
- **Materialization, Compaction, Auditing, External Demonstration Breakout, and Verification (`rsceda.eda.compiler`, `rsceda.export.breakout`)**: Materializes placed cells and routed wires into a normalized `Module`, optionally runs greedy three-dimensional bounding-box compaction (`tighten=True`), checks the routed graph for zero dangling dead-end wires (`count_dead_end_wires`), verifies functional equivalence across all six faces in the C17 `CircuitHarness`, and optionally wraps the unmodified core in external West lever and East lamp demonstration panels (`wrap_module_for_demo`).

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

## Three-Dimensional Router Physics and Correctness Constraints

The three-dimensional router models exact Minecraft Java Edition `1.21.1` signal propagation primitives directly inside its state transition graph rather than post-fixing illegal paths.

- **Flat Redstone Dust on Glass**: Propagates signal strength `15` down to `1` along four cardinal directions while allowing stacked wires at `Y = 2` pitch.
- **Directional Repeaters**: Refresh signal strength to `15` and permit zero-gap parallel routing beside foreign nets without side coupling.
- **Diagonal Glass Climbs and Solid Descents**: Climb `+1 Y` on transparent `GLASS` blocks (forming zero-delay vertical glass ladders) and descend `-1 Y` off conductive `SOLID` blocks while verifying that no ceiling `SOLID` block cuts the diagonal step.
- **Strongly Powered Solid Bridges**: Drive zero-dust ninety-degree turns, direct `+1 Y` top dust taps, and direct `-1 Y` bottom dust drops (enabling one-block-wide vertical staircases inside tight corridors).
- **Weakly Powered Solid Repeater Drops**: Step `-1 Y` from `DUST` through a weakly powered `SOLID` block directly into any adjacent `REPEATER` or cell input pin with zero diagonal ceiling-cut constraints.
- **One-by-One Vertical Torch Elevators**: Climb `+4 Y` non-inverting inside a `1 x 1` column using alternating `SOLID` and floor `TORCH` blocks.
- **Acyclic Multi-Segment Self-Latch Prevention**: Tracks monotonic repeater segment identifiers across every active wire voxel and fixed driver-output voxel so downstream segments (`seg >= 1`) can never couple back into upstream segments or cell output pins, while input sink coupling is restricted strictly to the exact input repeater voxel to prevent post-repeater cell-body latches.
- **Unreached-Sink Floor Protection**: Reserves every unreached sink voxel and its direct floor voxel (`y - 1`) while routing earlier Steiner branches of a multi-fanout net so a net never paves over its own remaining sinks.

## Native C17 A* Acceleration

The inner Pareto-pruned three-dimensional A* loop is implemented across three C17 compilation units under `src/rsceda/eda/native/` (`astar3d_heap.c`, `astar3d_rules.c`, `astar3d.c`, sharing `astar3d_internal.h`, ABI v3) and compiled on demand into `build/native/` via `rsceda.native_build` using `clang`, `cc`, or `gcc` with `-O3 -std=c17 -Wall -Wextra -Werror`.

- Stores `int16_t` coordinates inside both `NodeRec` and `AtomRec` (supporting grids up to `32,767` blocks per axis with explicit dimension and volume overflow checks in `eda_astar_create`), eliminating integer division and modulo coordinate decoding inside the inner search loop.
- Stamps the popped node's ancestor path once per `heap_pop` into an `O(1)` generation-stamped voxel table (`anc_gen`, `anc_btype`, `anc_step`), reducing single-path self-conflict checking inside every neighbor expansion from `O(L)` to strict `O(1)`.
- Precomputes a single eight-bit fixed-legality mask per voxel per net so fixed-cell and pin-throat checks execute in one bitwise operation.
- Maintains flat incremental nine-byte-per-voxel routed occupancy counters and an `O(1)` generation-stamped twenty-one-slot Pareto frontier table per voxel without per-call memory clearing.
- Automatically forces a native rebuild when an on-disk shared library reports a stale ABI version, and emits an explicit `RuntimeWarning` if falling back to the pure-Python A* implementation in `rsceda.eda.router`.

## Synthesized Single-Module Benchmarks

The structural netlist library in `circuits.stdcells.netlists` provides coordinate-free builders and synthesis entry points (`synthesize_full_adder_3d`, `synthesize_decoder_3d`, `synthesize_adder_3d`, `synthesize_alu_3d`).

All modules below pass `World.validate()`, `check_crosstalk()`, zero dead-end wire auditing, and C17 `CircuitHarness` functional equivalence checks.

| Module | Cells | Nets | Synthesized Size (`X x Y x Z`) | Volume | Total Blocks | Solid Occupancy | Glass Blocks | Dead-End Wires |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `FullAdder(1b)` | 3 | 8 | `9 x 6 x 4` | 216 | 90 | 41.7% | 0 (0.0%) | 0 |
| `Decoder(2->4)` | 6 | 8 | `8 x 6 x 7` | 336 | 144 | 42.9% | 3 (2.1%) | 0 |
| `Decoder(3->8)` | 15 | 18 | `10 x 10 x 10` | 1,000 | 490 | 49.0% | 7 (1.4%) | 0 |
| `Adder(4b)` | 12 | 29 | `15 x 9 x 10` | 1,350 | 524 | 38.8% | 13 (2.5%) | 0 |
| `Adder(8b)` | 24 | 57 | `19 x 12 x 14` | 3,192 | 1,293 | 40.5% | 15 (1.2%) | 0 |
| `ALU(4b)` (`ADD/SUB/AND/XOR`, `cout`, `zero`) | 28 | 46 | `22 x 16 x 18` | 6,336 | 1,760 | 27.8% | 37 (2.1%) | 0 |

## Usage Example

Synthesizing a custom netlist requires only logical connectivity and a standard-cell library.

```python
from circuits.stdcells import build_default_stdcell_library
from rsceda.eda import Netlist, compile_netlist_3d

lib = build_default_stdcell_library()
nl = Netlist("my_adder_2b")
a = nl.add_input("a", 2)
b = nl.add_input("b", 2)
[cin] = nl.add_input("cin", 1)

c = cin
s = []
for i in range(2):
    h1 = nl.add_cell("HA", inputs={"a": a[i], "b": b[i]}, outputs=("sum", "cout"), slice_idx=i)
    h2 = nl.add_cell("HA", inputs={"a": h1["sum"], "b": c}, outputs=("sum", "cout"), slice_idx=i)
    c = nl.gate("OR2", a=h1["cout"], b=h2["cout"], slice_idx=i)
    s.append(h2["sum"])

nl.add_output("sum", s)
nl.add_output("cout", c)

vectors = [{"a": av, "b": bv, "cin": cv} for av in range(4) for bv in range(4) for cv in range(2)]
result = compile_netlist_3d(nl, lib, tighten=True, verify_vectors=vectors)
print(result.stats)
```

Synthesized modules can also be exported directly to Minecraft Java Edition `1.21.1` Anvil worlds via the `eda_*` presets documented in `docs/minecraft_export.md`.

By default, `eda_*` presets preserve the six-face core at the center without modification and attach an external demonstration breakout harness (`wrap_module_for_demo`) that routes extension wires to ordered West input lever panels and East output lamp panels; pass `--raw-io` to export the bare six-face core directly.

```bash
./venv/bin/python -m cli.export eda_adder8 --out ./exports/RSCEDA_EDA_Adder8
./venv/bin/python -m cli.export eda_alu4 --out ./exports/RSCEDA_EDA_ALU4
./venv/bin/python -m cli.export eda_adder4 --raw-io --out ./exports/RSCEDA_EDA_Adder4_Raw
```

## Boundaries and Scope

The current automated three-dimensional synthesis pipeline targets dense single modules ranging from individual arithmetic gates up to roughly forty standard cells and sixty to eighty nets.

Full-chip macro-level processors such as `RedCore-8` and `RV32I` continue to use the hierarchical module builders and multi-floor `BackplaneRouter` documented in `docs/circuit_library.md` and `docs/rv32i_arch.md`.
