# Minecraft Java Edition 1.21.1 Anvil World Exporter

This document describes the native Minecraft Java Edition `1.21.1` (`DataVersion 3955`) world save exporter implemented in `rsceda.export`.

The exporter converts any simulated `World` or modular `Module` into a Minecraft singleplayer save directory (`level.dat` and sparse `region/r.<rx>.<rz>.mca` Anvil region files) using only the Python standard library, avoiding the bounding-box air-voxel storage overhead of dense schematic formats such as `.litematic` on multi-million-block processors.

## Sparse Anvil World Storage

Dense schematic formats serialize every voxel inside a circuit's axis-aligned bounding box, including empty air.

For a thirty-two-bit `RV32I` processor spanning roughly six thousand one hundred by six hundred twenty-five blocks in `compact` layout (or nine thousand six hundred by two thousand two hundred blocks in `spacious` layout), a dense bounding box contains hundreds of millions to over one billion voxels even though roughly one percent of those voxels contain non-air blocks.

Writing sparse Anvil `.mca` region files omits empty chunks, reduces output file size, requires no in-game pasting step, and produces a world directory that opens in vanilla or Fabric Minecraft Java Edition `1.21.1`.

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

## Command-Line World Generator

The top-level command-line entry point `cli.export` (also accessible via `python -m cli export`) provides built-in presets targeting Minecraft Java Edition `1.21.1` in Creative mode, Peaceful difficulty, locked noon daylight, and a void superflat Overworld (`minecraft:the_void`) with a five-by-five smooth-quartz spawn platform.

- `alu4`: Four-bit three-dimensional Arithmetic Logic Unit wrapped with physical input levers, output Redstone lamps, and baked live-settled signal states; fits inside standard simulation distance so levers can be toggled in-game.
- `alu8`: Eight-bit three-dimensional Arithmetic Logic Unit wrapped with input levers, output lamps, and baked live-settled signal states.
- `dense_ram_bin`: Ultra-dense vertical-stack three-dimensional binary locking-repeater RAM (`29 x 40 x 7` for `16x8`, `~62.4%` whole-module occupancy, `~69.8%` cell-core occupancy) configurable via `--ram-words` and `--ram-width`.
- `dense_ram_hex`: Ultra-dense multi-deck three-dimensional two-comparator 4-bit Hex RAM with folded top DACs and bottom SAR ADCs (`34 x 24 x 32` for `16x8`, `~48%` cell-core occupancy) configurable via `--ram-words` and `--ram-width`.
- `dense_ram_banked` exports banked binary RAM with shared clock, address, and write data buses. The default is `64x8` across four banks.
- `dense_rf` exports a dual-read, single-write binary register file with two sets of read lamps and a hardwired zero register. The default is `8x8`.
- `dense_rom` exports vertically stacked binary ROM with address levers and data lamps. The default is `16x16`, preloaded with RedCore-8 Fibonacci instructions and padded with zero words.
- `dense_alu8` exports an eight-bit dense Arithmetic Logic Unit with the ten `AluOp` operations, four opcode levers, and a zero flag lamp.
- `eda_fa`: Synthesized three-dimensional one-bit full adder (`9 x 6 x 4`, `0.0%` glass) generated by `rsceda.eda`, wrapped by default in an external demonstration breakout harness.
- `eda_dec24`: Synthesized three-dimensional two-to-four binary decoder (`8 x 6 x 7`, `~43%` solid occupancy, `~2.1%` glass) generated by `rsceda.eda`.
- `eda_dec38`: Synthesized three-dimensional three-to-eight binary decoder (`10 x 10 x 10`, `~49%` solid occupancy, `~1.4%` glass) generated by `rsceda.eda`.
- `eda_adder4`: Synthesized three-dimensional four-bit ripple-carry adder (`15 x 9 x 10`, `~39%` solid occupancy, `~2.5%` glass) generated by `rsceda.eda`.
- `eda_adder8`: Synthesized three-dimensional eight-bit ripple-carry adder (`19 x 12 x 14`, `~41%` solid occupancy, `~1.2%` glass) generated by `rsceda.eda`.
- `eda_alu4`: Synthesized three-dimensional four-bit four-operation Arithmetic Logic Unit (`ADD`, `SUB`, `AND`, `XOR`, `cout`, `zero`, `~2.1%` glass) generated by `rsceda.eda`.
- `cpu8`: Complete eight-bit `RedCore-8` v1 processor preloaded with the Fibonacci program, color-coded by subsystem, wrapped with `clk`/`rst` levers and output lamps.
- `cpu8_v2`: Ultra-dense four-deck 3D bit-sliced `RedCore-8` v2 processor (`94 x 153 x 304`, Hex ROM/RAM/RegisterFile + pure-binary 2-wide datapath) preloaded with the Fibonacci program, color-coded by subsystem, wrapped with `clk`/`rst` levers and output lamps.
- `cpu8_v3` exports a macro-routed `RedCore-8` processor with vertically stacked binary storage and datapath. The default Fibonacci configuration uses 16 data words and measured `45 x 47 x 82` at `31.37%` occupancy. [Physical layout benchmark](cpu8_isa.md#physical-layout-benchmark)
- `rv32i`: Complete thirty-two-bit `RV32I` processor preloaded with a Clang-compiled bare-metal Fibonacci program (or a user-supplied `--c-file` or `--elf`), color-coded by subsystem.

After exporting, the command prints exact `/tp @s X Y Z` coordinates for the spawn point and every major hardware landmark.

### Basic Usage

Invoke the exporter from the repository root using the project virtual environment.

```bash
./venv/bin/python -m cli.export <preset> --out <output_dir> [options]
```

Common command-line examples cover interactive testing, full eight-bit inspection, and custom C compilation for the thirty-two-bit RISC-V processor.

```bash
# Export an interactive 4-bit ALU (live-settled by default)
./venv/bin/python -m cli.export alu4 --out ./exports/RSCEDA_ALU4

# Export an 8-bit ALU in compact mode (default, 72 x 50 x 55)
./venv/bin/python -m cli.export alu8 --out ./exports/RSCEDA_ALU8

# Export an 8-bit ALU in spacious mode for close visual inspection
./venv/bin/python -m cli.export alu8 --layout spacious --out ./exports/RSCEDA_ALU8_Spacious

# Export synthesized 3D EDA modules with external demonstration panels
./venv/bin/python -m cli.export eda_adder8 --out ./exports/RSCEDA_EDA_Adder8
./venv/bin/python -m cli.export eda_alu4 --out ./exports/RSCEDA_EDA_ALU4

# Export the bare 6-face EDA core without external demonstration breakout wires
./venv/bin/python -m cli.export eda_adder4 --raw-io --out ./exports/RSCEDA_EDA_Adder4_Raw

# Export ultra-dense 3D RAM prototypes (binary locking-repeater blade vs folded 2-comparator Hex RAM)
./venv/bin/python -m cli.export dense_ram_bin --ram-words 16 --ram-width 8 --out ./exports/RSCEDA_DenseRAM_Bin
./venv/bin/python -m cli.export dense_ram_hex --ram-words 16 --ram-width 8 --out ./exports/RSCEDA_DenseRAM_Hex

# Export banked RAM, a dual-read register file, a binary ROM, and a dense ALU.
./venv/bin/python -m cli.export dense_ram_banked --ram-words 64 --out ./exports/RSCEDA_BankedRAM
./venv/bin/python -m cli.export dense_rf --out ./exports/RSCEDA_DenseRF
./venv/bin/python -m cli.export dense_rom --out ./exports/RSCEDA_DenseROM
./venv/bin/python -m cli.export dense_alu8 --out ./exports/RSCEDA_DenseALU8

# Export the 8-bit RedCore-8 CPU running Fibonacci.
./venv/bin/python -m cli.export cpu8 --ram-words 16 --out ./exports/RSCEDA_RedCore8
./venv/bin/python -m cli.export cpu8_v2 --ram-words 16 --out ./exports/RSCEDA_RedCore8_V2
./venv/bin/python -m cli.export cpu8_v3 --ram-words 16 --out ./exports/RSCEDA_RedCore8_V3

# Export the 32-bit RV32I CPU with the built-in Fibonacci C program
./venv/bin/python -m cli.export rv32i --out ./exports/RSCEDA_RV32I

# Export the 32-bit RV32I CPU loaded with a custom bare-metal C program
./venv/bin/python -m cli.export rv32i --c-file path/to/program.c --out ./exports/RSCEDA_CustomC

# Export the 32-bit RV32I CPU loaded with a precompiled RV32I ELF32 binary
./venv/bin/python -m cli.export rv32i --elf path/to/program.elf --out ./exports/RSCEDA_CustomELF
```

### Command-Line Options

The following flags configure output metadata, placement elevation, program loading, coloring, lighting, and initial simulation state.

- `preset` (positional, required) selects one of the circuits above. Run `./venv/bin/python -m cli.export --help` for the list accepted by the installed version.
- `--out PATH` (required): Target Minecraft world save directory; existing contents are overwritten.
- `--name TITLE`: Display name shown in the Minecraft Singleplayer menu; defaults to the preset title.
- `--y-offset INT`: Vertical Y coordinate shift applied to all exported blocks; defaults to `64`.
- `--ram-words INT` sets the memory depth or the number of registers for `dense_rf`. It must be a power of two of at least `2`. Defaults are `8` for `cpu8`, `cpu8_v2`, and `dense_rf`, `16` for `cpu8_v3`, `dense_ram_bin`, `dense_ram_hex`, and `dense_rom`, `32` for `rv32i`, and `64` for `dense_ram_banked`.
- `--ram-width INT` sets the word width for the standalone dense memory presets. It defaults to `16` for `dense_rom` and `8` for the other presets.
- `--layout {compact,spacious}`: Spatial density profile controlling bit-slice pitches, barrel-shifter folding, ALU collector geometry, and multi-floor backplane stacking; defaults to `compact` (smallest three-dimensional volume), while `spacious` spreads lanes out for visual inspection.
- `--c-file PATH`: Bare-metal C source file compiled with `clang` and `ld.lld` and burned into `rv32i` Instruction Read-Only Memory (`--c-file` applies to `rv32i` only).
- `--elf PATH`: Precompiled `RV32I` ELF32 binary loaded into `rv32i` Instruction Read-Only Memory and optional `.rodata` Data Read-Only Memory (`--elf` applies to `rv32i` only).
- `--raw-io`: For `eda_*` presets, omit the external demonstration breakout panels (`wrap_module_for_demo`) and export the six-face core block with levers and lamps attached to its outer boundary pins.
- `--no-color`: Export all conductive solid blocks as uniform `minecraft:white_concrete` instead of per-module color coding.
- `--realistic-lighting`: Omit full-bright skylight data so Minecraft computes realistic block shadows when chunks load.
- `--settle` runs the Redstone simulator before exporting to include the settled signal strengths and lit states. Circuit and RedCore-8 presets settle by default.
- `--no-settle` writes static block states and is the default for `rv32i`.

### Installing and Viewing in Minecraft Java Edition 1.21.1

Copy or move the generated output folder into your Minecraft `saves/` directory.

- **macOS**: `~/Library/Application Support/minecraft/saves/`
- **Linux**: `~/.minecraft/saves/`
- **Windows**: `%APPDATA%\.minecraft\saves\`

Launch Minecraft Java Edition `1.21.1` (vanilla or Fabric with optimization mods such as Sodium, Lithium, or Distant Horizons), open Singleplayer, and enter the exported world.

Use the `/tp @s X Y Z` coordinates printed at the end of the export command to jump directly to input levers, output lamps, or individual processor subsystems.

For live in-game Redstone execution on larger circuits, ensure all active chunks remain loaded using simulation distance settings or `/forceload add`.
