# Minecraft Java Edition 1.21.1 Anvil World Exporter and CLI

This document describes the native Minecraft Java Edition `1.21.1` (`DataVersion 3955`) world save exporter implemented in `rsceda.export` and the unified `rsceda` command-line interface in `src/cli/`.

The exporter converts any simulated `World` or modular `Module` into a Minecraft singleplayer save directory (`level.dat` and sparse `region/r.<rx>.<rz>.mca` Anvil region files) using only the Python standard library, avoiding the bounding-box air-voxel storage overhead of dense schematic formats such as `.litematic` on large processors.

## Sparse Anvil World Storage

Dense schematic formats serialize every voxel inside a circuit's axis-aligned bounding box, including empty air.

Writing sparse Anvil `.mca` region files omits empty chunks, reduces output file size, requires no in-game pasting step, and produces a world directory that opens directly in vanilla or Fabric Minecraft Java Edition `1.21.1`.

## Block-State and Coordinate Mapping

Every `rsceda` block type translates into its exact Minecraft Java Edition `1.21.1` block state and block entity representation.

- **Conductive Solid Blocks (`SOLID`)**: Exported as opaque conductive concrete blocks (`minecraft:*_concrete`), automatically color-coded per processor subsystem when exporting a `Module` (or uniform `minecraft:white_concrete` with `--no-color`).
- **Transparent One-Way Bridges (`GLASS`)**: Exported as `minecraft:glass`.
- **Target Blocks (`TARGET`)**: Exported as `minecraft:target` with exact `power` state.
- **Redstone Dust (`DUST`)**: Exported as `minecraft:redstone_wire` with exact Java Edition 1.16+ horizontal/upward side connections (`north`, `east`, `south`, `west`) and `power` level.
- **Redstone Torches (`TORCH`)**: Floor torches export as `minecraft:redstone_torch[lit=...]` and wall torches export as `minecraft:redstone_wall_torch[facing=<attached.opposite>,lit=...]`.
- **Repeaters (`REPEATER`)**: Exported as `minecraft:repeater` with `facing` flipped to Minecraft's input-facing convention (`facing = block.facing.opposite`), preserving `delay`, `powered`, and `locked`.
- **Comparators (`COMPARATOR`)**: Exported as `minecraft:comparator` with `facing` flipped (`block.facing.opposite`), `mode`, `powered`, and a matching `minecraft:comparator` block entity carrying `OutputSignal`.
- **Levers and Buttons (`LEVER`, `BUTTON`)**: Exported as `minecraft:lever` and `minecraft:stone_button` with exact `face` (`floor`, `ceiling`, or `wall`), `facing`, and `powered` states.
- **Redstone Lamps (`LAMP`)**: Exported as `minecraft:redstone_lamp[lit=...]`.
- **Analog Signal Sources (`SIGNAL_SOURCE`)**: Exported as full-cube `minecraft:barrel[facing=up,open=false]` blocks paired with `minecraft:barrel` block entities containing the exact number of non-stackable `minecraft:wooden_shovel` items (`0` to `27`) needed to emit comparator strength `0` through `15` under the Minecraft `1.21` item schema (`count` integer), allowing dense adjacent placement without chest merging.

## Unified Command-Line Interface (`rsceda`)

The CLI (`rsceda` when installed from `pyproject.toml`, or `./venv/bin/python -m cli`) provides four subcommands:

- `list`: Lists all nine orthogonal targets grouped by category with their available options.
- `info <target> [options]`: Builds a target without Minecraft peripheral wrapping and prints dimensions (`W x H x D`), bounding volume, block count, solid occupancy, ports, and buses.
- `run <cpu8|rv32i> [options]`: Executes a processor target to `HALT` in the native C17 simulator, verifying every clock cycle against the software reference model and printing cycles, game ticks, and outputs.
- `export <target> --out <dir> [options]`: Exports any target into a Minecraft Java Edition `1.21.1` Creative/Peaceful void world with a five-by-five smooth-quartz spawn platform and prints exact `/tp @s X Y Z` teleport landmarks.

The shortcut `./venv/bin/python -m cli.export <target> --out <dir> [options]` forwards directly to `rsceda export`.

### Available Targets

| Target | Category | Description | Key Options |
| :--- | :--- | :--- | :--- |
| `cpu8` | Processors | Unified RedCore-8 8-bit CPU (`DenseTech + MacroFlow`, `45 x 47 x 82` at `31.37%` occ in dense mode) | `--density dense\|spacious`, `--words 16`, `--ram-kind binary\|banked\|hex`, `--asm FILE` |
| `rv32i` | Processors | Unified 32-bit RISC-V RV32I processor (`DenseTech + MacroFlow`, Clang/LLD bare-metal C or ELF32) | `--density dense\|spacious`, `--words 32`, `--c-file FILE`, `--elf FILE` |
| `ram` | Memory Macros | 3D dense RAM (vertical-stack binary, multi-bank Z-tiled, or 2-comparator Hex) | `--kind binary\|banked\|hex`, `--words 16\|64`, `--width 8` |
| `rom` | Memory Macros | 3D dense vertical-stack binary ROM | `--words 16`, `--width 16`, `--asm FILE` |
| `regfile` | Memory Macros | 3D dense dual-read register file with hardwired zero register | `--words 8`, `--width 8` |
| `alu` | Arithmetic & Routing | 3D dense 10-operation ALU (`ADD`/`SUB`/`AND`/`OR`/`XOR`/`SLL`/`SRL`/`SRA`/`SLT`/`SLTU`) | `--width 8\|32` |
| `adder` | Arithmetic & Routing | 3D dense vertical-stack or folded ripple-carry adder | `--width 8\|32` |
| `mux` | Arithmetic & Routing | 3D dense vertical-stack N:1 bus multiplexer | `--inputs 4`, `--width 8` |
| `synth` | 3D Standard-Cell Synthesis | Automatically synthesized 3D combinational core from `circuits.stdcells` | `--target fa\|dec24\|dec38\|adder4\|adder8\|alu4`, `--raw-io` |

### Usage Examples

Invoke the CLI from the repository root using `./venv/bin/python -m cli` (or `rsceda` after editable installation).

```bash
# Discover all targets and options
./venv/bin/python -m cli list

# Inspect dimensions, occupancy, and I/O ports without writing a world save
./venv/bin/python -m cli info ram --kind binary --words 16 --width 8
./venv/bin/python -m cli info ram --kind hex --words 16 --width 8
./venv/bin/python -m cli info synth --target adder8

# Simulate RedCore-8 or RV32I directly from the command line
./venv/bin/python -m cli run cpu8
./venv/bin/python -m cli run cpu8 --density spacious --asm path/to/program.asm
./venv/bin/python -m cli run cpu8 --ram-kind banked --words 16
./venv/bin/python -m cli run rv32i --c-file path/to/program.c

# Export dense memory, arithmetic, and synthesized cores to Minecraft 1.21.1
./venv/bin/python -m cli export ram --kind binary --words 16 --out ./exports/RSCEDA_RAM_Bin
./venv/bin/python -m cli export ram --kind banked --words 64 --out ./exports/RSCEDA_RAM_Banked
./venv/bin/python -m cli export ram --kind hex --words 16 --out ./exports/RSCEDA_RAM_Hex
./venv/bin/python -m cli export alu --width 8 --out ./exports/RSCEDA_DenseALU8
./venv/bin/python -m cli export synth --target alu4 --out ./exports/RSCEDA_EDA_ALU4
./venv/bin/python -m cli export synth --target adder4 --raw-io --out ./exports/RSCEDA_EDA_Adder4_Raw

# Export RedCore-8 (dense or spacious) and RV32I processors
./venv/bin/python -m cli export cpu8 --out ./exports/RSCEDA_RedCore8
./venv/bin/python -m cli export cpu8 --density spacious --out ./exports/RSCEDA_RedCore8_Spacious
./venv/bin/python -m cli export rv32i --out ./exports/RSCEDA_RV32I
./venv/bin/python -m cli export rv32i --c-file path/to/program.c --out ./exports/RSCEDA_CustomC
```

### Shared and Export Options

- `--density {dense,spacious}`: Spatial density profile for processors (`dense` by default; `spacious` widens aisles and margins for in-game visual inspection).
- `--kind {binary,banked,hex}`: Memory architecture selector for `ram` (default `binary`).
- `--ram-kind {binary,banked,hex}`: `DenseTech.with_overrides(...)` RAM architecture override for `cpu8` (default `binary`).
- `--words INT` / `--ram-words INT`: Power-of-two word depth for memory macros or processor data RAM (`16` default for `cpu8`/`ram`/`rom`, `64` for banked `ram`, `8` for `regfile`, `32` for `rv32i`).
- `--width INT`: Bit width for `ram`, `rom`, `regfile`, `alu`, `adder`, or `mux`.
- `--inputs INT`: Number of input buses for `mux` (default `4`).
- `--target {fa,dec24,dec38,adder4,adder8,alu4}`: Built-in standard-cell netlist for `synth` (default `alu4`).
- `--asm PATH`: RedCore-8 assembly file for `cpu8` or `rom` (defaults to built-in Fibonacci).
- `--c-file PATH` / `--elf PATH`: Bare-metal C source file or precompiled ELF32 binary for `rv32i`.
- `--max-cycles INT` / `--no-verify`: Simulation cycle cap and optional reference-check bypass for `run`.
- `--out PATH` (required on `export`): Target Minecraft world save directory; existing contents are overwritten.
- `--name TITLE`: World display name inside Minecraft (defaults to target title).
- `--y-offset INT`: Vertical Y coordinate shift applied to all exported blocks (default `64`).
- `--raw-io`: For `synth`, omit external demonstration breakout panels (`wrap_module_for_demo`) and export the bare six-face core with boundary levers and lamps.
- `--no-color`: Export all conductive solid blocks as uniform `minecraft:white_concrete`.
- `--realistic-lighting`: Omit full-bright skylight data so Minecraft computes realistic shadows.
- `--settle` / `--no-settle`: Control pre-export simulation settling (enabled by default for all targets except `rv32i`).

### Installing and Viewing in Minecraft Java Edition 1.21.1

Copy or move the generated output folder into your Minecraft `saves/` directory.

- **macOS**: `~/Library/Application Support/minecraft/saves/`
- **Linux**: `~/.minecraft/saves/`
- **Windows**: `%APPDATA%\.minecraft\saves\`

Launch Minecraft Java Edition `1.21.1` (vanilla or Fabric with optimization mods such as Sodium, Lithium, or Distant Horizons), open Singleplayer, and enter the exported world.

Use the `/tp @s X Y Z` coordinates printed at the end of the export command to jump directly to input levers, output lamps, or individual processor subsystems.

For live in-game Redstone execution on larger circuits, ensure all active chunks remain loaded using simulation distance settings or `/forceload add`.
