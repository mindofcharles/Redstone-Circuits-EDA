"""Fixed local operand fanouts and address terminals for the compact datapath."""

from __future__ import annotations

from dataclasses import replace

from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.module import Module
from rsceda.hdl.routing import place_glass_ladder
from rsceda.sim.types import Block, Direction, Vec3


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
