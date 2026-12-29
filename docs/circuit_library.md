# Digital Circuit Library Design

This document describes the design conventions, component architecture, and interfaces of the reusable three-dimensional Minecraft Redstone digital circuit library in `src/circuits/`.

The library provides parameterized combinational and sequential building blocks suitable for constructing both compact eight-bit processors and full thirty-two-bit RISC-V (`RV32I`) processors.

## Layout and Signal Conventions

All standard modules follow a consistent three-dimensional orientation for uniform port alignment.

- Data flows primarily along the positive X axis (East), with inputs exposed on the West face (`signal_dir = EAST`) and outputs exposed on the East face (`signal_dir = EAST`).
- Multi-bit buses are arranged least-significant-bit first along the positive Z axis (South), with at least two blocks between adjacent wire lanes to prevent parallel Redstone dust coupling.
- Circuit modules do not embed manual levers on input pins; standalone verification uses `CircuitHarness.for_module`, which attaches temporary external levers behind each input port.
- Every module is validated with `World.validate` and `check_crosstalk`.

## Configurable Layout Profiles (`circuits.lib.layout`)

Scalable modules and processor builders accept an optional `layout` parameter (`LayoutConfig | str | None`), defaulting to `LayoutConfig.compact()`.

- **`LayoutConfig.compact()` (default)**: Reduces three-dimensional bounding volume by setting bit-slice pitches (`mux2_slice_pitch = 4`, `register_slice_pitch = 4`, `adder_slice_pitch = 4`, `alu_slice_pitch = 4`, `mem_row_pitch = 8`), enabling three-dimensional vertical-slice arithmetic (`alu_unified_core = True`: lateral-carry adder, unified seven-operation Arithmetic Logic Unit core, two-tier glass-diode control Programmable Logic Array, two-layer hold-bypass three-floor S-folded barrel shifters, two-deck staggered registers, and multi-deck vertically stacked ROM, RAM, and RegisterFile arrays with horizontal switchback merge shafts), enabling Left-Edge column packing (`crossbar_col_pitch = 5`), collecting Arithmetic Logic Unit outputs through a seven-block-wide vertical switchback down-shaft (`alu_compact_collector = True`), cascading three-to-one and four-to-one bus multiplexers (`build_bus_mux3`, `build_bus_mux4`), stacking return corridors across four vertical glass decks (`route_stacked_return`), and stacking processor backplanes vertically (`backplane_col_clearance = 2`, `cpu8_backplane_floors = 8`, `rv32i_backplane_floors = 9`; optional `dual_sided_floorplan = True` places shallow datapath stages on the North side of the backplane).
- **`LayoutConfig.spacious()`**: Widens bit-slice and memory array pitches (`mux2_slice_pitch = 8`, `register_slice_pitch = 8`, `adder_slice_pitch = 12`, `alu_slice_pitch = 12`, `mem_row_pitch = 12`, `mem_col_pitch = 18`), disables unified-core arithmetic, crossbar packing, and shifter folding (`alu_unified_core = False`), replaces the Arithmetic Logic Unit switchback down-shaft with a straight forty-five-degree staircase, and flattens processor backplanes to a single floor (`track_floors = 1`, `col_clearance = 3`) for visual inspection in Minecraft.
- **Custom Overrides**: Callers may construct `LayoutConfig(...)` directly to tune individual pitch, folding, unified-core, or backplane parameters while preserving full physical and crosstalk verification.

## Layer Breakdown

The library is structured in six layers of increasing abstraction.

- **Primitive Logic Gates (`circuits.lib.gates`)**: Provides `build_buffer`, `build_not_gate`, compact `build_or_gate` (`3 x 2 x 3`), `build_nor_gate`, `build_and_gate` (`4 x 3 x 3`), `build_nand_gate`, parallel subtract-comparator `build_xor_gate` (`6 x 3 x 3`, three Redstone ticks with no overhead bridge), and `build_xnor_gate` (`9 x 3 x 3`) using target-block input capture and input repeaters to eliminate backfeed and direction-dependent wire disconnection.
- **Multiplexers and Decoders (`circuits.lib.mux`, `circuits.lib.mux_tree`)**: Provides vertically stacked three-dimensional `build_mux2` (`10 x 4 x 3`), `build_bus_mux2` (`slice_pitch = 4` compact / `8` spacious), direct-cascaded `build_bus_mux3` (`slice_pitch = 6`) and `build_bus_mux4` (`slice_pitch = 8`), together with `build_decoder` and `build_bus_mux`, built from comparator subtraction gates and a three-dimensional torch decoding matrix parameterized by address width.
- **Interconnect (`circuits.lib.interconnect`, `rsceda.hdl.backplane`, `rsceda.hdl.floorplan`)**: Provides `build_crossbar`, a three-layer printed-circuit-board-style zero-crosstalk crossbar router with optional Left-Edge vertical column packing (`col_pitch = 5` compact / `6` spacious) supporting arbitrary lane permutations and one-to-many fanout, `BackplaneRouter`, a configurable multi-floor torch-via backplane router supporting single- and dual-sided vertical track stacking (`track_floors >= 1`, `col_clearance >= 2`) and Left-Edge interval packing, and macro floorplanning primitives (`route_stacked_return`, `OverpassJogAllocator`, `place_in_north_slot`, `drop_north_input`, `route_stacked_north_return`).
- **Arithmetic and Logic (`circuits.lib.arithmetic`)**: Subpackage (`ops`, `adders`, `adder_lateral`, `shifter_planar`, `shifter_compact`, `alu_control`, `alu_core`, `alu_compact`, `alu_spacious`) providing `AluOp`, three-dimensional `build_half_adder` (`7 x 4 x 3`), stacked `build_full_adder` (`22 x 6 x 5`), `build_ripple_carry_adder` (delegating in compact mode to four-wide direct lateral-carry `build_lateral_adder` with zero carry loopback), vertically stacked dual-floor `build_barrel_shifter`, and parameterized `build_alu` (delegating in compact mode to `build_compact_3d_alu`: a single nine-block-tall `build_unified_alu_core` computing `ADD`, `SUB`, `XOR`, `AND`, `OR`, `SLT`, and `SLTU`, a twelve-block-deep two-tier glass-diode `build_alu_control_pla`, two-layer hold-bypass three-floor S-folded `build_compact_shifter_3d` stages using zero-delay glass turnarounds and zero-mask left-shift slices, a seven-block-wide vertical switchback output shaft, full `zero`, `cout`, `overflow`, and `negative` flags, and zero dead-end wires).
- **Memory and Storage (`circuits.lib.memory`)**: Subpackage (`latches`, `decoder_slice`, `merge_shaft`, `ram_3d`, `ram`, `rom`) providing compact repeater-locking `build_d_latch` (`4 x 2 x 3`), skew-tolerant master-slave `build_d_flip_flop` (`7 x 2 x 3`) and `build_compact_dff` (`5 x 2 x 3`), loadable `build_register` (two-deck vertically staggered in compact mode with synchronous reset), multi-deck vertically stacked `build_register_file` (`row_pitch = 8`, `col_pitch = 11`, horizontal switchback read-merge shafts, optional hardwired zero register `x0`), addressable `build_ram`, and multi-deck stacked diode-matrix `build_rom`.
- **Clock Generation (`circuits.lib.clock`)**: Provides an enable-controlled `build_clock_generator` with configurable half-period in Redstone ticks and zero torch burnout.
- **Automated Three-Dimensional Standard-Cell Synthesis (`circuits.stdcells`, `rsceda.eda`)**: Provides eleven `GLASS`-shielded three-dimensional standard cells (`BUF`, `NOT`, `OR2`, `SUB`, `NOR2`, `AND2`, `NAND2`, `DFF`, `XOR2`, `MUX2`, `HA`) and a C17-accelerated three-dimensional placement and PathFinder routing compiler that synthesizes coordinate-free structural netlists into solid thirty-to-fifty-five-percent-occupancy single modules (see `docs/eda_3d.md`).

## Arithmetic Logic Unit Operation Encoding

The `AluOp` enumeration aligns directly with the four-bit RISC-V `RV32I` `{funct7[5], funct3}` encoding so instruction decoders can wire opcode bits straight into `alu.op`.

- `ADD` (`0`), `SUB` (`8`), `AND` (`7`), `OR` (`6`), `XOR` (`4`).
- `SLL` (`1`), `SRL` (`5`), `SRA` (`13`).
- `SLT` (`2`), `SLTU` (`3`).

## Timing Constraints

Combinational gates match internal branch delays to suppress hazardous intermediate pulses.

Sequential storage avoids one-tick monostable edge pulses and uses repeater-locked master-slave flip-flops whose capture behavior remains deterministic across clock-tree skew provided clock high and low phases exceed combinational settling time.
