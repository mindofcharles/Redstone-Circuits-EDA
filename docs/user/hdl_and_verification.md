# HDL Construction, Verification, and Custom Cells

This guide describes how to build three-dimensional Redstone circuits directly with `rsceda.hdl.Module`, reuse blocks from `circuits.lib` and `DenseTech`, verify designs with `CircuitHarness` and waveform tools, register custom standard cells, and diagnose validation failures.

For coordinate-free composition of dense library macros and custom logic, see [Mixed Macro and Logic HDL Design](mixed_hdl_design.md).

## Coordinate and Port Conventions

All `Module` objects use integer three-dimensional Minecraft coordinates (`+X` East, `+Y` Up, `+Z` South).

- Leaf modules should not embed `LEVER` blocks on input ports; `CircuitHarness.for_module()` and `wrap_module_for_minecraft()` attach external drivers using each port's `signal_dir`.
- Every `INPUT` port or bus must specify `signal_dir` indicating the direction in which the external signal enters the pin (for example, `Direction.EAST` on a West-facing input pin).
- Every active wire or component voxel placed in a module should carry a `net` tag so static crosstalk analysis (`check_crosstalk()`) can detect unintended electrical coupling between distinct nets.
- Intentional electrical connections between two different nets (such as a wire net entering a sub-module's input pin net) must be declared explicitly via `module.allow_net_coupling(net_a, net_b)`.

## Example: Composing a Hierarchical Module

The example below composes a `build_xor_gate()` and a `build_and_gate()` from `circuits.lib.common` into a half-adder module, routes inputs and outputs with `route_straight()`, validates physical placement and crosstalk, runs exhaustive verification, and prints a layer slice and waveform.

```python
from circuits.lib.common import build_and_gate, build_xor_gate
from rsceda.hdl import (
    CircuitHarness,
    Module,
    PortDirection,
    WaveformRecorder,
    place_glass_ladder,
    render_layer_ascii,
    route_straight,
)
from rsceda.sim import Block, Direction


def build_custom_half_adder() -> Module:
    m = Module("custom_ha")

    # Stack u_and four blocks above u_xor so inputs fan out vertically without crossings.
    xor_inst = m.place(build_xor_gate(), at=(5, 0, 0), name="u_xor")
    and_inst = m.place(build_and_gate(), at=(5, 4, 0), name="u_and")

    # Input a: ground line into u_xor.a, plus a GLASS ladder at z=-1 up to u_and.a.
    route_straight(m, (0, 1, 0), Direction.EAST, 4, net="in_a")
    top_a = place_glass_ladder(m, (2, 1, -1), Direction.EAST, 4, net="in_a")
    route_straight(m, (top_a.x, 5, 0), Direction.EAST, 2, support=Block.glass(), net="in_a")

    # Input b: ground line into u_xor.b, plus a GLASS ladder at z=3 up to u_and.b.
    route_straight(m, (0, 1, 2), Direction.EAST, 4, net="in_b")
    top_b = place_glass_ladder(m, (2, 1, 3), Direction.EAST, 4, net="in_b")
    route_straight(m, (top_b.x, 5, 2), Direction.EAST, 2, support=Block.glass(), net="in_b")

    # Declare intentional net boundaries into sub-module input pins.
    m.allow_net_coupling("in_a", "u_xor.in_a")
    m.allow_net_coupling("in_a", "u_and.in_a")
    m.allow_net_coupling("in_b", "u_xor.in_b")
    m.allow_net_coupling("in_b", "u_and.in_b")

    # Expose ports.
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("sum", xor_inst.port_pos("out"), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("cout", and_inst.port_pos("out"), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


ha = build_custom_half_adder()

# Validate placement and static crosstalk, then verify all four input combinations.
tb = CircuitHarness.for_module(ha, validate=True, verify_crosstalk=True)
vectors = [
    ({"a": a, "b": b}, {"sum": a ^ b, "cout": a & b})
    for a in (0, 1)
    for b in (0, 1)
]
worst_gt = tb.verify_vectors(vectors)
print(f"Verified 4 vectors (worst settling time: {worst_gt} gt)")

# Record a waveform for a single transition.
rec = WaveformRecorder(tb.sim)
for pname in ("a", "b", "sum", "cout"):
    rec.add_harness_port(tb, pname)
tb.write("a", 0)
tb.write("b", 0)
tb.run_until_stable()
rec.sample()
tb.write("a", 1)
tb.write("b", 1)
rec.step_and_sample_gt(8)
print(rec.render_ascii())

# Print horizontal slice at y=1.
print(render_layer_ascii(tb.sim, y=1))
```

## Routing Helpers, Macro Flow, and Multi-Floor Backplanes

`rsceda.hdl` and `rsceda.eda` provide routing primitives suited to different circuit scales.

- `route_straight(mod, start, direction, length, ...)`: Places a straight line of `DUST` and `REPEATER` blocks on a `SOLID` or `GLASS` support strip, inserting repeaters at `repeater_interval` (default `12`) to prevent attenuation past `15` hops.
- `route_manhattan(mod, start, end, ...)`: Connects two coordinates on the same `Y` plane with an orthogonal L-shaped path.
- `route_bus(mod, starts, direction, length, ...)`: Routes parallel multi-bit wire tracks simultaneously.
- `place_staircase(...)`, `place_glass_ladder(...)`, `place_torch_tower(...)`: Build vertical transitions between `Y` layers.
- `run_macro_flow(mod, nets, config=MacroFlowConfig.dense(), keepout=...)`: Automatically routes arbitrary three-dimensional inter-macro `MacroNet` topologies with C17 PathFinder, `io_keepout()` terminal preservation, and post-routing glass optimization.
- `BackplaneRouter`: Allocates structured multi-floor vertical torch-via tracks (`track_floors >= 1`, `col_clearance >= 2`) with Left-Edge interval packing (`route_packed()`) for regular wide buses.

## Reusing `circuits.lib` with `DenseTech`

The active dense circuit library is accessed either directly from `circuits.lib` (`build_dense_alu`, `build_dense_adder`, `build_dense_mux`, `build_dense_binary_ram`, `build_dense_binary_rom`, `build_dense_binary_regfile`, `build_dense_hex_ram`) or through the contract-verified `DenseTech` factory.

```python
from circuits.lib.arithmetic import AluOp
from circuits.lib.tech import DenseTech
from rsceda.hdl import CircuitHarness

tech = DenseTech()
alu = tech.alu(8)

tb = CircuitHarness.for_module(alu, validate=True, verify_crosstalk=True)
tb.write("a", 0x35)
tb.write("b", 0x1B)
tb.write("op", int(AluOp.ADD))
tb.run_until_stable()
assert tb.read("result") == 0x50
```

Legacy `LayoutConfig`-based components retained temporarily for `RV32I` live under `circuits.lib.legacy`.

## Exporting an HDL Module to Minecraft

Wrap a lever-free `Module` with physical levers and Redstone lamps using `wrap_module_for_minecraft()`, optionally settle initial states in `Simulator`, and write the Anvil world with `export_world_to_anvil()`.

```python
from rsceda.export import export_world_to_anvil, wrap_module_for_minecraft
from rsceda.sim import Simulator

wrapped = wrap_module_for_minecraft(
    ha,
    attach_input_levers=True,
    attach_output_lamps=True,
)
world = wrapped.to_world(validate=True, verify_crosstalk=True)
sim = Simulator(world, validate=False)
sim.run_until_stable()
export_world_to_anvil(
    wrapped,
    "./exports/Custom_HDL_HA",
    level_name="RSCEDA Custom Half Adder",
    simulator=sim,
    overwrite=True,
)
sim.close()
```

## Defining a Custom Standard Cell

To extend `StdCellLibrary` for use with `compile_netlist_3d()` or `Design.gate()`, build a `GLASS`-floored `Module` where every input enters through an isolating `REPEATER` facing into the cell body, wrap it in `StdCell`, register it in a `StdCellLibrary`, and run `verify_all()`.

```python
from circuits.stdcells import build_default_stdcell_library
from rsceda.eda import StdCell
from rsceda.hdl import Module, PortDirection
from rsceda.sim import Block, Direction


def build_implies_cell() -> StdCell:
    # Computes out = (~a) | b in 3x2x2 on a GLASS floor.
    m = Module("cell_imp")
    m.set_block((0, 0, 0), Block.glass())
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="in_a")
    m.set_block((1, 1, 0), Block.solid(), net="in_a")
    m.set_block((2, 1, 0), Block.torch(Direction.WEST), net="out")
    m.set_block((0, 0, 1), Block.glass())
    m.set_block((0, 1, 1), Block.repeater(Direction.EAST, delay=1), net="in_b")
    m.set_block((1, 0, 1), Block.glass())
    m.set_block((1, 1, 1), Block.repeater(Direction.EAST, delay=1), net="in_b")
    m.set_block((2, 0, 1), Block.glass())
    m.set_block((2, 1, 1), Block.dust(), net="out")
    m.allow_net_coupling("in_a", "out")
    m.allow_net_coupling("in_b", "out")
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (0, 1, 1), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (2, 1, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return StdCell(
        "IMP2",
        m,
        logic_fn=lambda inp: {"out": int((not inp["a"]) or bool(inp["b"]))},
    )


lib = build_default_stdcell_library()
lib.register(build_implies_cell())
lib.verify_all()
```

`StdCellLibrary.verify_all()` checks physical placement, static crosstalk, zero unused `GLASS` floor blocks, and exhaustive truth-table agreement across all registered cells.

## Common Validation and Simulation Diagnostics

| Diagnostic | Cause | Resolution |
| :--- | :--- | :--- |
| `PlacementError` | Unsupported `DUST`, `REPEATER`, `COMPARATOR`, `TORCH`, `LEVER`, or `BUTTON` (missing floor or host block, or torch attached to ceiling) | Add the required supporting block (`SOLID`, `TARGET`, or `GLASS` below floor components; conductive solid block adjacent to wall components). |
| `CollisionError` | Two non-air blocks written to the same `(x, y, z)` coordinate without `allow_overwrite=True` or `allow_shared_solid=True` | Shift the conflicting placement or wire route; use `allow_shared_solid=True` only when two routes intentionally share a neutral floor solid block. |
| `CrosstalkError` | Two differently named nets can couple via dust adjacency, strong/weak solid conduction, or repeater/comparator input | Increase spacing (at least `2` blocks between parallel dust lanes), substitute `GLASS` for vertical dielectric isolation, or call `allow_net_coupling()` if the junction is intentional. |
| `ContractError` | A macro returned by `CircuitTech` or `with_overrides()` is missing required ports, buses, bit widths, or `signal_dir` metadata | Align the custom macro's port names, widths, and directions with the target `ModuleContract` in `circuits.lib.contracts`. |
| `BurnoutWarning` / `SimulationError` | A `TORCH` toggled `8` or more times within `60 gt`, or `run_until_stable()` exceeded `max_gt` | Increase combinational delay or clock half-period, remove unintended feedback loops, or raise `max_gt` for long-latency circuits. |
| `RuntimeError` in `compile_netlist_3d()` / `run_macro_flow()` | Placement or PathFinder routing did not converge within the configured budget | Increase `margin_schedule`, `macro_gap`, `max_iters`, or `max_attempts`; verify no unreserved pin throat is blocked by an abutting macro. |
