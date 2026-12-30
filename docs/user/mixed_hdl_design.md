# Mixed Macro and Logic HDL Design

This guide demonstrates how to build custom three-dimensional Redstone systems with `rsceda.eda.Design` without manually calculating block coordinates.

`Design` combines reusable dense macros built through `circuits.lib.tech.DenseTech` (such as vertical-stack Random-Access Memory, Read-Only Memory, register files, adders, Arithmetic Logic Units, and multiplexers) with custom coordinate-free standard-cell logic (`Design.gate()` and `Design.add_cell()`) in a single declarative hardware graph.

The compiler automatically synthesizes custom logic clusters via `CellFlowConfig`, places all macros in three dimensions with `place_macros_3d()`, routes inter-macro nets with `MacroFlowConfig`, and verifies physical rules and static crosstalk.

## When to Use `Design`

Use `Design` whenever a circuit mixes structured data-path or memory arrays with custom control, decode, or glue logic.

- Standard-cell synthesis alone (`compile_netlist_3d`) targets small standalone logic blocks of roughly `1` to `40` cells.
- Manual `Module` placement gives exact voxel control but requires hand-tracking bounding boxes and corridors.
- `Design` lets you instantiate verified dense macros from `DenseTech`, describe custom control logic as standard cells, wire signals and buses by port name, and switch technology or flow algorithms independently of the circuit structure.

## Example: Write-Locked Accumulator Subsystem (Zero Coordinates)

The example below builds an eight-bit hardware subsystem combining a `16 x 8` vertical-stack binary Random-Access Memory, an eight-bit ten-operation dense Arithmetic Logic Unit, and a custom `SUB` write-enable lock gate (`ram_we = we & ~lock`).

No `(x, y, z)` coordinates appear anywhere in the design description.

```python
from circuits.lib.arithmetic import AluOp
from circuits.lib.memory import build_dense_hex_ram
from circuits.lib.tech import CircuitTech, DenseTech
from circuits.stdcells import build_default_stdcell_library
from rsceda.eda import CellFlowConfig, DensityAuditPass, Design, MacroFlowConfig
from rsceda.export import export_world_to_anvil, wrap_module_for_minecraft
from rsceda.hdl import CircuitHarness
from rsceda.sim import Simulator


def build_subsystem_design(tech: CircuitTech) -> Design:
    d = Design("ram_alu_subsystem", stdcell_lib=build_default_stdcell_library())
    clk = d.add_input("clk")
    we = d.add_input("we")
    lock = d.add_input("lock")
    addr = d.add_input("addr", 4)
    operand_b = d.add_input("b", 8)
    op = d.add_input("op", 4)

    # Register standard library macros built from the selected CircuitTech.
    ram = d.add_macro("ram", tech.ram(16, 8))
    alu = d.add_macro("alu", tech.alu(8))

    # Add custom standard-cell glue logic (synthesized automatically into a 3D cell macro).
    gated_we = d.gate("SUB", a=we, b=lock, name="we_lock")

    # Wire scalar ports and multi-bit buses by name.
    d.connect(clk, ram.port("clk"))
    d.connect(gated_we, ram.port("we"))
    d.connect(addr, ram.bus("addr"))
    d.connect(ram.bus("rdata"), alu.bus("a"))
    d.connect(operand_b, alu.bus("b"))
    d.connect(op, alu.bus("op"))
    d.connect(alu.bus("result"), ram.bus("wdata"))

    # Expose primary outputs.
    d.add_output("result", alu.bus("result"))
    d.add_output("rdata", ram.bus("rdata"))
    d.add_output("zero", alu.port("zero"))
    return d


# 1. Compile with default DenseTech and auto-placed dense MacroFlow.
design = build_subsystem_design(DenseTech())
flow = MacroFlowConfig.auto_dense(post_passes=(DensityAuditPass(),))
res = design.compile(flow=flow, cell_flow=CellFlowConfig.fast())
print(
    f"Compiled size={res.density.size}, "
    f"blocks={res.density.block_count}, "
    f"occ={res.density.occupancy:.2%}"
)

# 2. Verify the compiled 3D Redstone hardware in the C17 simulator.
tb = CircuitHarness.for_module(res.module, validate=True, verify_crosstalk=True)
tb.write("clk", 0)
tb.write("we", 1)
tb.write("lock", 0)
tb.write("addr", 3)
tb.write("b", 25)
tb.write("op", int(AluOp.ADD))
tb.run_until_stable()

# Clock pulse 1: RAM[3] = 0 + 25 = 25.
tb.write("clk", 1)
tb.run_until_stable()
tb.write("clk", 0)
tb.run_until_stable()
assert tb.read("rdata") == 25

# Clock pulse 2 with lock=1: write is suppressed, RAM[3] remains 25.
tb.write("lock", 1)
tb.write("b", 99)
tb.run_until_stable()
tb.write("clk", 1)
tb.run_until_stable()
tb.write("clk", 0)
tb.run_until_stable()
assert tb.read("rdata") == 25
tb.sim.close()

# 3. Export the compiled subsystem directly to Minecraft Java Edition 1.21.1.
wrapped = wrap_module_for_minecraft(
    res.module,
    attach_input_levers=True,
    attach_output_lamps=True,
)
world = wrapped.to_world(validate=True, verify_crosstalk=True)
sim = Simulator(world, validate=False)
sim.run_until_stable()
export_world_to_anvil(
    wrapped,
    "./exports/Custom_RamAlu",
    level_name="RSCEDA Custom RAM+ALU",
    simulator=sim,
    overwrite=True,
)
sim.close()
```

## Swapping Component Implementations via `DenseTech.with_overrides()`

Because `build_subsystem_design(tech)` requests macros through `CircuitTech` contracts rather than hard-coded constructors, you can swap individual macro implementations without editing the circuit graph.

Every overridden builder is checked against the canonical contract in `circuits.lib.contracts` (`RamSpec`, `RomSpec`, `RegFileSpec`, `RegisterSpec`, `LatchSpec`, `AdderSpec`, `AluSpec`, `MuxSpec`) so port mismatches fail immediately with `ContractError`.

```python
hex_tech = DenseTech().with_overrides(
    ram=lambda *, num_words, width, **_: build_dense_hex_ram(num_words, width),
)
hex_res = build_subsystem_design(hex_tech).compile(
    flow=MacroFlowConfig.auto_fast(),
    cell_flow=CellFlowConfig.fast(),
)
```

You can also pass a pre-built `Module` instance to `with_overrides(...)` (it is cloned automatically on every instantiation) or tune `DenseTech(ram_bank_words=8, rom_bank_words=16)` to adjust automatic multi-bank Z-tiling thresholds.

## Choosing Placement, Routing, and Optimization Algorithms

`Design.compile()` separates circuit topology from physical implementation strategies through `MacroFlowConfig` and `CellFlowConfig`.

- **Auto-placed high density**: `MacroFlowConfig.auto_dense(macro_gap=(5, 3, 5))` runs deterministic connectivity-guided three-dimensional packing (`place_macros_3d`) followed by C17 PathFinder routing and glass minimization.
- **Fast iteration**: `MacroFlowConfig.auto_fast()` uses slightly wider corridors (`macro_gap=(6, 3, 6)`) and lower PathFinder iteration budgets for quick experimentation.
- **Manual or hybrid constraints**: Pass `at=(x, y, z)` to pin any macro (`d.add_macro("ram", tech.ram(16, 8), at=(0, 0, 0))`) or `abut_to="ram", abut_face=Direction.SOUTH, abut_gap=5` to anchor one macro relative to another while letting `place_macros_3d` pack all remaining macros automatically; use `d.constrain_group(group, ...)` to constrain synthesized standard-cell groups.
- **Post-routing optimization passes**: Append custom `PostOptPass` objects (such as `DensityAuditPass()` or custom transformations) to `post_passes=(...)` in `MacroFlowConfig` or `CellFlowConfig`; `GlassOptPass()` is enabled automatically whenever `optimize_glass=True`.

## Combining Custom Sub-Modules and Constants

`Design.add_macro(name, mod)` accepts any `Module` — whether produced by `DenseTech`, `compile_netlist_3d()`, or hand-crafted `rsceda.hdl` code — and `Design.const(value, width)` injects constant logic `0`/`1` signals or buses directly into ports and gates.
