"""Fixed operand lanes over the register file."""

from __future__ import annotations

from circuits.cpu8.hw.datapath_routing import primary_read_nets
from circuits.cpu8.hw.placement import add_terminal_repeater
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.module import Module, PlacedInstance
from rsceda.hdl.routing import place_rising_trace
from rsceda.sim.types import Block, Direction


def place_operand_mux(m: Module, mux: Module, rf: PlacedInstance) -> PlacedInstance:
    """Set the register operand input above the matching read column."""
    read = rf.bus_positions("rdata2")[0]
    entry = read.add((0, 6, -6))
    return m.place(mux, at=entry.sub(mux.buses["a"].positions[0]), name="alub_mux3")


def _allow_lane(m: Module, net: str, *pins: MacroPin) -> None:
    for pin in pins:
        if pin.cell_net is not None:
            m.allow_net_coupling(net, pin.cell_net)


def _place_store_tap(m: Module, bit: int, read: MacroPin, mux: MacroPin) -> MacroPin:
    p = read.pos
    side = 1 if bit % 2 == 0 else -1
    net = f"operand_read_{bit}"
    assert p.add((0, 6, -6)) == mux.pos

    # Climb beside the first operand's entry, then run back under the MUX.
    rail = p.add((side, 4, 0))
    path = [p.add(offset) for offset in ((0, 0, 1), (side, 1, 1), (side, 2, 0), (side, 3, 1))]
    path.extend(rail.offset(Direction.NORTH, step) for step in range(7))
    path.extend((p.add((side, 5, -7)), p.add((0, 6, -7))))
    place_rising_trace(m, path, net=net)

    # Split before the selector so RAM receives the full register operand.
    tap = p.add((0, 4, -4))
    place_rising_trace(m, [tap.offset(Direction.NORTH, step) for step in range(6)], net=net)
    output = add_terminal_repeater(m, tap.offset(Direction.NORTH, 6), Direction.NORTH, net)
    _allow_lane(m, net, read, mux)
    return output


def _raise_output_tap(m: Module, bit: int, source: MacroPin) -> MacroPin:
    """Lift the first read port's OUT branch above the selector and B seam."""
    net = f"rd1_forward_{bit}"
    side = 1 if bit % 2 == 0 else -1
    lower = source.pos.offset(Direction.NORTH, 2)
    add_terminal_repeater(m, lower.offset(Direction.SOUTH), Direction.NORTH, net)
    m.set_block(lower, Block.solid(), net=net)
    path = [lower.add((side * ((rise - 1) % 2), rise, 0)) for rise in range(1, 7)]
    path.extend(lower.add(offset) for offset in ((side, 7, 1), (side, 8, 0), (0, 9, 0)))
    place_rising_trace(m, path, net=net)
    output = add_terminal_repeater(m, path[-1].offset(Direction.NORTH), Direction.NORTH, net)
    _allow_lane(m, net, source)
    return output


def build_operand_nets(
    m: Module,
    rf: PlacedInstance,
    mux: PlacedInstance,
    alu: PlacedInstance,
    ram: PlacedInstance,
    output: PlacedInstance,
    *,
    paired: bool,
) -> list[list[MacroNet]]:
    """Wire fixed lanes when the operands share a face, then return the remaining nets by bit."""
    read_a = MacroPin.from_bus(rf, "rdata1", m)
    read_b = MacroPin.from_bus(rf, "rdata2", m)
    mux_a = MacroPin.from_bus(mux, "a", m)
    mux_y = MacroPin.from_bus(mux, "y", m)
    alu_a = MacroPin.from_bus(alu, "a", m)
    alu_b = MacroPin.from_bus(alu, "b", m)
    forward = MacroPin.from_bus(alu, "a_forward", m) if "a_forward" in alu.buses else [None] * 8
    ram_data = MacroPin.from_bus(ram, "wdata", m)
    out_data = MacroPin.from_bus(output, "d", m)

    nets = []
    for bit in range(8):
        out_branch = forward[bit]
        if paired:
            assert out_branch is not None
            out_branch = _raise_output_tap(m, bit, out_branch)
        group = primary_read_nets(m, bit, read_a[bit], alu_a[bit], out_branch, out_data[bit])
        if paired:
            store = _place_store_tap(m, bit, read_b[bit], mux_a[bit])
            group.append(MacroNet(f"rd2_{bit}", store, [ram_data[bit]]))
            _join_operand_b(m, bit, mux_y[bit], alu_b[bit])
        else:
            group.append(MacroNet(f"rd2_{bit}", read_b[bit], [mux_a[bit], ram_data[bit]]))
            group.append(MacroNet(f"alub_{bit}", mux_y[bit], [alu_b[bit]]))
        nets.append(group)
    return nets


def _join_operand_b(m: Module, bit: int, source: MacroPin, sink: MacroPin) -> None:
    net = f"operand_b_{bit}"
    assert source.pos.offset(Direction.SOUTH, 3) == sink.pos
    for step in (1, 2):
        pos = source.pos.offset(Direction.SOUTH, step)
        add_terminal_repeater(m, pos, Direction.SOUTH, net)
    _allow_lane(m, net, source, sink)
