"""Fixed local operand fanouts and address terminals for the compact datapath."""

from __future__ import annotations

from dataclasses import replace

from circuits.cpu8.hw.placement import place_normalized
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.module import Module, PlacedInstance
from rsceda.hdl.routing import place_glass_ladder
from rsceda.sim.types import Block, Direction, Vec3


def place_datapath_alu(m: Module, alu: Module, rf: PlacedInstance, z: int) -> PlacedInstance:
    """Align the operand input row to the first register-file read row."""
    x = 0
    if "a_forward" in alu.buses:
        bounds = alu.bounds()
        assert bounds is not None
        first_operand = alu.buses["a"].positions[0].x - bounds[0].x
        x = rf.bus_positions("rdata1")[0].x - first_operand
    return place_normalized(m, alu, (x, 0, z), "alu")


def compact_datapath_flow(*, return_style: str, has_read_face: bool) -> MacroFlowConfig:
    if return_style == "paired_results":
        return MacroFlowConfig.fast(margin_schedule=((1, 0, 0, 1),), max_iters=66, max_expansions=160_000)
    if return_style == "paired_operands":
        return MacroFlowConfig.fast(margin_schedule=((1, 1, 0, 1),), max_iters=85, max_expansions=160_000)
    paired = return_style == "paired"
    if paired and has_read_face:
        return MacroFlowConfig.fast(
            margin_schedule=((1, 0, 0, 1), (2, 1, 0, 1)), max_iters=27, max_expansions=160_000,
        )
    return MacroFlowConfig.fast(
        margin_schedule=((1, 0, 0, 1),) if paired else ((1, 0, 0, 1), (2, 1, 1, 2)),
        max_iters=64, max_expansions=160_000,
    )


def general_datapath_flow(*, spacious: bool, standard_memory: bool) -> MacroFlowConfig:
    if spacious:
        return MacroFlowConfig.dense(
            margin_schedule=((3, 2, 3, 2), (4, 3, 4, 2)), max_expansions=320_000,
        )
    if standard_memory:
        return MacroFlowConfig.dense()
    return MacroFlowConfig.dense(
        margin_schedule=((2, 1, 1, 2), (3, 2, 2, 2), (4, 2, 3, 2), (5, 3, 4, 2)),
    )


def primary_read_nets(
    m: Module,
    bit: int,
    source: MacroPin,
    operand: MacroPin,
    forward: MacroPin | None,
    out: MacroPin,
) -> list[MacroNet]:
    """Join the register-file output to an aligned operand terminal."""
    if forward is None:
        return [MacroNet(f"rd1_{bit}", source, [operand, out])]
    nets = []
    if source.signal_dir is operand.signal_dir and source.pos.offset(source.signal_dir) == operand.pos:
        if source.cell_net is not None and operand.cell_net is not None:
            m.allow_net_coupling(source.cell_net, operand.cell_net)
    else:
        nets.append(MacroNet(f"rd1_{bit}", source, [operand]))
    nets.append(MacroNet(f"reg_out_{bit}", forward, [out]))
    return nets


def extend_write_addresses(m: Module, pins: list[MacroPin]) -> list[MacroPin]:
    """Give the pitch-one write-address bus a clear repeater row at the return face."""
    inputs: list[MacroPin] = []
    for i, pin in enumerate(pins):
        net = f"write_address_{i}"
        pos = pin.pos.offset(pin.signal_dir.opposite)
        m.set_block(pos.down(), Block.glass())
        m.set_block(pos, Block.repeater(pin.signal_dir), net=net)
        if pin.cell_net is not None:
            m.allow_net_coupling(net, pin.cell_net)
        inputs.append(MacroPin(pos, pin.signal_dir, net))
    return inputs


def _place_sign_row(m: Module, sinks: list[MacroPin], net: str) -> MacroPin:
    xs = {pin.pos.x for pin in sinks}
    y, z = sinks[0].pos.y, sinks[0].pos.z - 2
    entry = Vec3(max(xs) + 1, y, z)
    # Dust at the taps feeds the inputs. Side repeaters insulate the trunk
    # where the adjacent writeback lanes pass between those tap columns.
    for x in range(min(xs), entry.x + 1):
        pos = Vec3(x, y, z)
        block = Block.dust() if x in xs else Block.repeater(Direction.WEST)
        m.set_block(pos.down(), Block.glass())
        m.set_block(pos, block, net=net)
    _place_taps(m, sinks, net)
    return MacroPin(entry, Direction.WEST, net)


def _place_taps(m: Module, sinks: list[MacroPin], net: str) -> None:
    for pin in sinks:
        pos = pin.pos.offset(Direction.NORTH)
        m.set_block(pos.down(), Block.glass())
        m.set_block(pos, Block.repeater(Direction.SOUTH), net=net)
        if pin.cell_net is not None:
            m.allow_net_coupling(net, pin.cell_net)


def _place_sign_stack(m: Module, sinks: list[MacroPin], net: str) -> MacroPin:
    first, last = sinks[0].pos, sinks[-1].pos
    base = first.offset(Direction.NORTH, 2)
    entry = base.offset(Direction.NORTH)
    m.set_block(entry.down(), Block.glass())
    m.set_block(entry, Block.repeater(Direction.SOUTH), net=net)
    place_glass_ladder(m, base, Direction.EAST, last.y - first.y, net=net)
    _place_taps(m, sinks, net)
    return MacroPin(entry, Direction.SOUTH, net)


def prewire_sign_extensions(
    m: Module,
    nets: list[MacroNet],
    alu_b: list[MacroPin],
    alu_c: list[MacroPin],
    branch_offset: list[MacroPin],
) -> list[MacroNet]:
    """Share the three high-bit taps of each sign-extended operand."""
    rows = (alu_b[5:], alu_c[5:], branch_offset[5:])
    roots = (
        _place_sign_row(m, rows[0], "operand_b_sign"),
        _place_sign_row(m, rows[1], "operand_c_sign"),
        _place_sign_stack(m, rows[2], "branch_offset_sign"),
    )
    mapped = {pin: root for row, root in zip(rows, roots) for pin in row}
    return [replace(n, sinks=tuple(dict.fromkeys(mapped.get(p, p) for p in n.sinks))) for n in nets]
