# Automated Three-Dimensional EDA Quickstart

This guide demonstrates how to construct a custom digital circuit from a coordinate-free structural netlist, synthesize it into a three-dimensional Redstone `Module`, verify its behavior in simulation, and export it to a Minecraft Java Edition `1.21.1` world save.

## Available Standard Cells

The default library returned by `build_default_stdcell_library()` provides eleven `GLASS`-shielded standard cells.

| Cell Name | Input Pins | Output Pins | Boolean Function |
| :--- | :--- | :--- | :--- |
| `BUF` | `a` | `out` | `out = a` |
| `NOT` | `a` | `out` | `out = ~a` |
| `OR2` | `a`, `b` | `out` | `out = a \| b` |
| `SUB` | `a`, `b` | `out` | `out = a & ~b` |
| `NOR2` | `a`, `b` | `out` | `out = ~(a \| b)` |
| `AND2` | `a`, `b` | `out` | `out = a & b` |
| `NAND2` | `a`, `b` | `out` | `out = ~(a & b)` |
| `XOR2` | `a`, `b` | `out` | `out = a ^ b` |
| `MUX2` | `a`, `b`, `sel` | `out` | `out = b if sel else a` |
| `HA` | `a`, `b` | `sum`, `cout` | `sum = a ^ b`, `cout = a & b` |
| `DFF` | `d`, `clk` | `q` | Rising-edge master-slave flip-flop |

For single-output cells whose output pin is named `out`, `Netlist.gate(cell_type, **inputs)` instantiates the cell and returns the output net name directly.

For multi-output cells (`HA`) or cells whose output pin is not named `out` (`DFF`), use `Netlist.add_cell(cell_type, inputs=..., outputs=...)`, which returns a dictionary mapping each output pin name to its created net name.

## Example: Two-Bit Unsigned Comparator

The following script builds a two-bit unsigned comparator with inputs `a[0..1]` and `b[0..1]` and outputs `eq` (`a == b`) and `gt` (`a > b`).

It verifies the logical netlist with `Netlist.evaluate()`, compiles the netlist into a three-dimensional Redstone `Module` with `compile_netlist_3d()` and `CellFlowConfig.dense()`, prints synthesis metrics, wraps the core with external demonstration panels, settles initial Redstone states, and writes a Minecraft `1.21.1` Anvil world save.

```python
from circuits.stdcells import build_default_stdcell_library
from rsceda.eda import CellFlowConfig, Netlist, compile_netlist_3d
from rsceda.export import export_world_to_anvil, wrap_module_for_demo
from rsceda.sim import Simulator

lib = build_default_stdcell_library()

# 1. Build a coordinate-free structural netlist.
nl = Netlist("cmp_2b")
a = nl.add_input("a", 2)
b = nl.add_input("b", 2)

neq0 = nl.gate("XOR2", a=a[0], b=b[0], slice_idx=0)
neq1 = nl.gate("XOR2", a=a[1], b=b[1], slice_idx=1)
eq = nl.gate("NOR2", a=neq0, b=neq1)

gt1 = nl.gate("SUB", a=a[1], b=b[1], slice_idx=1)
gt0 = nl.gate("SUB", a=a[0], b=b[0], slice_idx=0)
eq1 = nl.gate("NOT", a=neq1, slice_idx=1)
gt0_masked = nl.gate("AND2", a=eq1, b=gt0, slice_idx=0)
gt = nl.gate("OR2", a=gt1, b=gt0_masked)

nl.add_output("eq", eq)
nl.add_output("gt", gt)

# 2. Verify the logical netlist against expected truth-table values.
vectors = [{"a": av, "b": bv} for av in range(4) for bv in range(4)]
for vec in vectors:
    out = nl.evaluate(vec, lib)
    assert out["eq"] == int(vec["a"] == vec["b"])
    assert out["gt"] == int(vec["a"] > vec["b"])

# 3. Synthesize, compact, optimize glass supports, and verify in 3D simulation.
res = compile_netlist_3d(
    nl,
    lib,
    config=CellFlowConfig.dense(),
    verify_vectors=vectors,
)
st = res.stats
print(
    f"Core size={st.size.x}x{st.size.y}x{st.size.z}, "
    f"blocks={st.total_blocks}, occ={100.0 * st.occupancy:.1f}%, "
    f"glass={st.glass_blocks}, dead_ends={st.dead_end_wires}"
)

# 4. Wrap with external West input levers and East output lamps for inspection.
demo = wrap_module_for_demo(
    res.module,
    attach_input_levers=True,
    attach_output_lamps=True,
)
world = demo.module.to_world(validate=True, verify_crosstalk=True)
sim = Simulator(world, validate=False)
sim.run_until_stable(max_gt=10_000)

# 5. Export to a Minecraft Java Edition 1.21.1 Anvil world directory.
stats = export_world_to_anvil(
    demo.module,
    "./exports/Custom_Cmp2",
    level_name="RSCEDA Custom Comparator-2",
    simulator=sim,
    overwrite=True,
)
sim.close()
print(f"Exported {stats.blocks_exported} blocks to {stats.output_dir.resolve()}")
```

## Exporting the Raw Core vs. Demonstration Breakout

`compile_netlist_3d()` places primary input and output ports across all six outer faces of the core (`io_layout="free_6face"`) to reduce wire length and bounding volume.

- Use `wrap_module_for_demo(res.module)` when inspecting the circuit manually in Minecraft; the core remains unmodified inside an outer routing shell that brings inputs to an ordered West lever panel and outputs to an ordered East lamp panel.
- Use `wrap_module_for_minecraft(res.module)` to attach levers and lamps directly to the six-face core boundary without external breakout routing.
- Use `res.module` directly inside a higher-level `Design` (`d.add_macro(...)`) or `Module` (`parent.place(res.module, at=...)`) when composing hierarchical hardware.

## Key `CellFlowConfig` and `compile_netlist_3d()` Options

The synthesis compiler exposes structured configuration presets (`CellFlowConfig.dense()`, `CellFlowConfig.fast()`) as well as direct keyword overrides.

- `config`: Optional `CellFlowConfig` controlling `PlaceConfig` (`io_layout`, `sa_steps`, `seed`), `RouteConfig` (`max_iters`, `max_expansions`), `tighten`, `tighten_rounds`, `optimize_glass`, and custom `post_passes`.
- `io_layout`: Selects boundary pin assignment strategy (`"free_6face"` by default; `"3d_grid"` or `"planar"` restrict pins to West inputs and East outputs).
- `slice_idx` (on `Netlist.add_cell` / `Netlist.gate`): Optional integer hint grouping cells belonging to the same bit slice so Simulated Annealing initializes them near each other.
- `tighten`: When `True`, runs greedy axis-shrinking rounds (`tighten_rounds`, default `3`) after the first valid routing converges.
- `optimize_glass`: When `True` (default), replaces electrically redundant `GLASS` blocks with conductive `SOLID` blocks via `GlassOptPass` without modifying signal graphs or crosstalk properties.
- `box`: Optional `(width, height, depth)` tuple overriding the initial bounding-box estimate from `estimate_compact_box()`.
- `verify_vectors`: List of input dictionaries (`[{"a": 1, "b": 2}, ...]`) evaluated against `Netlist.evaluate()` inside the C17 `CircuitHarness` after materialization.

## Scaling Beyond Single Modules

The automated standard-cell synthesis flow targets individual modules containing up to roughly forty standard cells and sixty to eighty nets.

To combine dense memories, arithmetic units, and custom control logic without manual coordinates, continue with [Mixed Macro and Logic HDL Design](mixed_hdl_design.md); for voxel-level manual layouts, see [HDL Construction, Verification, and Custom Cells](hdl_and_verification.md).
