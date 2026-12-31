# Digital Circuit Library Design

This document describes the package layout, canonical port contracts, technology factory abstraction, and active three-dimensional building blocks in `src/circuits/lib/`.

The library centers on ultra-dense vertical-stack binary circuits exposed through contract-checked `CircuitTech` factories (`DenseTech`) alongside three-dimensional analog Hex storage and standard primitive gates.

## Package Structure

Active modules under `src/circuits/lib/` are divided into six cohesive areas, plus a temporary `legacy/` quarantine for older v1 modules still consumed by `RV32I` until Phase 5 migrates `RV32I` to `DenseTech`.

- **`circuits.lib.contracts`**: Canonical `ModuleContract` definitions (`LatchSpec`, `RegisterSpec`, `RegFileSpec`, `RamSpec`, `RomSpec`, `AdderSpec`, `AluSpec`, `MuxSpec`) and `assert_matches_contract()`, validating required ports, multi-bit bus widths, directions, and `signal_dir` metadata.
- **`circuits.lib.tech`**: `CircuitTech` abstract factory and `DenseTech` default implementation supporting automatic multi-bank Z-tiling (`ram_bank_words`, `rom_bank_words`) and immutable single-component overrides via `with_overrides(...)` (accepting either a builder callable or a pre-built `Module`, automatically cloned and contract-checked).
- **`circuits.lib.memory`**: Vertical-stack binary storage macros (`build_dense_binary_latch`, `build_dense_binary_register`, `build_dense_binary_ram`, `build_dense_binary_ram_banked`, `build_dense_binary_regfile`, `build_dense_binary_rom`) together with two-comparator 4-bit Hex RAM (`build_dense_hex_ram`) and 4-bit Hex codecs (`build_hex_dac4`, `build_hex_adc4`, `place_analog_down_step_4`).
- **`circuits.lib.arithmetic`** includes the RISC-V `AluOp` encoding, vertical-stack adders and arithmetic cores, folded barrel shifters, and ten-operation ALUs at 8 and 32 bits (`build_dense_alu`).
- **`circuits.lib.mux`**: Ultra-dense `D = 7` vertical-stack N:1 bus multiplexers (`build_dense_mux` supporting 2:1, 3:1, 4:1, 8:1, and arbitrary input counts).
- **`circuits.lib.common`**: Fundamental logic gates (`build_buffer`, `build_not_gate`, `build_or_gate`, `build_nor_gate`, `build_and_gate`, `build_nand_gate`, `build_xor_gate`, `build_xnor_gate`), enable-controlled clock generator (`build_clock_generator`), and three-layer PCB-style zero-crosstalk crossbar router (`build_crossbar`).
- **`circuits.lib.legacy`**: Quarantine package holding v1 `LayoutConfig`-parameterized modules (`layout`, `mux`, `mux_tree`, `legacy/arithmetic/`, `legacy/memory/`) used by the current thirty-two-bit `RV32I` processor pending its migration to `DenseTech`.

## Canonical Contracts and `DenseTech`

Using `DenseTech` decouples higher-level systems (`RedCore-8`, `Design` hardware graphs, and custom user subsystems) from concrete macro constructors.

```python
from circuits.lib.memory import build_dense_hex_ram
from circuits.lib.tech import DenseTech

# Default vertical-stack binary technology with automatic Z-banking above 16 words.
tech = DenseTech(ram_bank_words=16, rom_bank_words=16)
ram = tech.ram(16, 8)
alu = tech.alu(8)

# Swap RAM to 2-comparator Hex RAM while keeping all other macros unchanged.
hex_tech = tech.with_overrides(
    ram=lambda *, num_words, width, **_: build_dense_hex_ram(num_words, width),
)
```

Every component produced by `CircuitTech` satisfies its `ModuleContract` automatically (raising `ContractError` immediately if an override violates port names, widths, or `signal_dir` expectations).

## Dense Vertical-Stack Building Blocks

The active vertical-stack macros pack bit columns along `X` and word or operand rows along `Y` inside razor-thin `Z` blades using only the deterministic Redstone subset (zero pistons, zero observers, zero zero-tick mechanics).

- **Binary Locking-Repeater RAM (`build_dense_binary_ram`, `build_dense_binary_ram_banked`)**: Stacks words vertically at `y_pitch = 2` inside a `D = 7` blade (`29 x 40 x 7` for `16 x 8`, `62.4%` whole-module occupancy, `69.8%` cell-core occupancy), scaling cleanly to `64+` words via `rsceda.hdl.tile_blades_z` multi-bank Z-tiling.
- **2-Comparator Hex RAM (`build_dense_hex_ram`)**: Stores four-bit nibbles as analog signal strengths `0..15` inside two-comparator memory loops with folded top barrel DACs and bottom SAR ADCs (`34 x 24 x 32` for `16 x 8`), conforming to the identical `RamSpec` binary interface.
- **Dual-Read Register File (`build_dense_binary_regfile`)**: Vertical-stack register array with two independent read buses (`rdata1`, `rdata2`), single write port, and optional hardwired zero register (`zero_reg=True`, `~34.3%` occupancy at `8 x 8`).
- **Vertical-Stack ROM (`build_dense_binary_rom`)**: Flush torch-tower NOR decoder and vertical read-bus wire-OR array (`~29.3%` occupancy at `16 x 16`).
- **Latch and Register (`build_dense_binary_latch`, `build_dense_binary_register`)**: Compact repeater-locking data latch (`lock`, `d`, `q`) and rising-edge master-slave loadable register (`clk`, `we`, optional `rst`, `d`, `q`, `~34.6%` occupancy at 8 bits).
- **Dense Adder and ALU (`build_dense_adder`, `build_dense_alu_core`, `build_dense_alu`)** use a vertical ripple-carry core with four blocks between bit slices.
  The eight-bit ALU fixes the crossovers between the shift stages and combines arithmetic and shift results in paired lanes.
  The 32-bit ALU places four arithmetic byte stacks beside one another using `build_folded_alu_core32` and connects their carry ports with fixed repeater descents.
  Its five barrel-shift stages feed the result row, with four byte-wide zero detectors below it.
  The full module places 73,297 blocks in `133 x 51 x 109`.
  Its first floorplan placed 75,919 blocks in `109 x 140 x 99`.
  The legacy 32-bit ALU places 97,535 blocks in `107 x 50 x 151`.
- **Folded Barrel Shifter (`build_dense_barrel_shifter`)** has fixed bypass, left-shift, and right-shift tracks with a fill input for each shift distance.
- **Byte-Masked Word RAM (`build_dense_word_ram`)** places four byte blades on a shared word address and a delay-matched write clock.
  The `32 x 32` configuration uses 42,072 blocks in `30 x 81 x 43` at 40.26% occupancy.
- **Dense Incrementer (`build_dense_incrementer`)** uses alternating mirrored half-adders for a fixed increment, with the carry rising along the edge of each slice. The eight-bit module measures `8 x 31 x 4` and uses 298 blocks.
- **Dense Vertical-Stack Multiplexer (`build_dense_mux`)**: `D = 7` vertical blade matching the RAM/ROM decoder and `GLASS`-diode read-bus geometry for arbitrary `N:1` selection.

## Arithmetic Logic Unit Operation Encoding

The `AluOp` enumeration in `circuits.lib.arithmetic` aligns directly with the four-bit RISC-V `RV32I` `{funct7[5], funct3}` encoding so instruction decoders can wire opcode bits straight into `alu.op`.

- `ADD` (`0`), `SUB` (`8`), `AND` (`7`), `OR` (`6`), `XOR` (`4`).
- `SLL` (`1`), `SRL` (`5`), `SRA` (`13`).
- `SLT` (`2`), `SLTU` (`3`).

## Timing Constraints

Combinational gates match internal branch delays to suppress hazardous intermediate pulses.

Sequential storage avoids one-tick monostable edge pulses and uses repeater-locked master-slave flip-flops whose capture behavior remains deterministic across clock-tree skew provided clock high and low phases exceed combinational settling time.
