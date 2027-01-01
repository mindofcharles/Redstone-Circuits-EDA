"""Fixed result lanes and local fanout for the next-PC selector."""

from __future__ import annotations

from dataclasses import replace

from circuits.cpu8.hw.placement import add_terminal_repeater
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.module import Module, PlacedInstance
from rsceda.hdl.routing import place_rising_trace
from rsceda.sim.types import Block, Direction, Vec3


def place_result_selector(m: Module, mux: Module, rf: PlacedInstance) -> PlacedInstance:
    """Face the next-PC selector's indirect-jump input toward the ALU result row."""
    target = rf.bus_positions("rdata1")[0].add((0, 20, -4))
    pin = mux.buses["d"].positions[0]
    origin = target.sub(Vec3(pin.x, pin.y, -pin.z))
    return m.place(mux, at=origin, mirror_z=True, name="npc_mux4")


def _allow_lane(m: Module, net: str, *pins: MacroPin) -> None:
    for pin in pins:
        if pin.cell_net is not None:
            m.allow_net_coupling(net, pin.cell_net)


def _continue_north(m: Module, path: list[Vec3], end: Vec3, landing_z: int, net: str) -> None:
    """Extend a roof lane down to a receiver, supporting each downward step with solid blocks."""
    start = path[-1]
    drop_start = landing_z + start.y - end.y
    for z in range(start.z - 1, end.z - 1, -1):
        y = end.y + max(0, min(z, drop_start) - landing_z)
        pos = Vec3(end.x, y, z)
        if landing_z < z <= drop_start:
            m.set_block(pos.down(), Block.solid(), net=net)
        path.append(pos)
    place_rising_trace(m, path, net=net)


def _wire_branch_bit(m: Module, fork: Vec3, sink: MacroPin, net: str) -> None:
    """Take result bit zero over the operand rows to the branch comparator."""
    ridge = fork.up(2).offset(Direction.SOUTH, 2)
    path = [ridge.offset(Direction.NORTH)]
    path.extend(Vec3(x, ridge.y, ridge.z) for x in range(ridge.x, sink.pos.x + 1))
    end = sink.pos.offset(Direction.SOUTH, 2)
    _continue_north(m, path, end, end.z, net)
    add_terminal_repeater(m, sink.pos.offset(Direction.SOUTH), Direction.NORTH, net)
    _allow_lane(m, net, sink)


def _wire_alu_result(
    m: Module, bit: int, net: MacroNet, jump: MacroPin, branch: MacroPin,
) -> MacroNet:
    source = net.driver
    fork = source.pos.offset(Direction.NORTH)
    lane = f"alu_bus_{bit}"
    m.set_block(fork, Block.solid(), net=lane)
    lower = add_terminal_repeater(m, fork.offset(Direction.NORTH), Direction.NORTH, lane)

    # The upper branch reaches the indirect-jump input while the repeater
    # below supplies writeback and the low address bits of data memory.
    path = [fork.up(), fork.up(2).offset(Direction.NORTH)]
    end = jump.pos.offset(Direction.SOUTH)
    _continue_north(m, path, end, end.z + 1, lane)
    _allow_lane(m, lane, source, jump)
    if branch in net.sinks:
        _wire_branch_bit(m, fork, branch, lane)
    return replace(net, driver=lower, sinks=tuple(pin for pin in net.sinks if pin not in (jump, branch)))


def _split_increment(m: Module, bit: int, net: MacroNet) -> tuple[MacroNet, MacroNet]:
    """Split the sequential address toward the link and next-PC inputs."""
    name = f"sequential_pc_{bit}"
    fork = net.driver.pos.offset(Direction.WEST)
    m.set_block(fork.down(), Block.glass())
    m.set_block(fork, Block.solid(), net=name)
    link = add_terminal_repeater(m, fork.offset(Direction.NORTH), Direction.NORTH, name)
    next_pc = add_terminal_repeater(m, fork.offset(Direction.SOUTH), Direction.SOUTH, name)
    _allow_lane(m, name, net.driver)
    return (
        replace(net, name=f"{net.name}_link", driver=link, sinks=net.sinks[1:]),
        replace(net, name=f"{net.name}_next", driver=next_pc, sinks=net.sinks[:1]),
    )


def _turn_branch_sum(m: Module, bit: int, net: MacroNet) -> MacroNet:
    """Bring the branch-addition bits north along one vertical row."""
    name = f"branch_sum_{bit}"
    source = net.driver.pos
    add_terminal_repeater(m, source.offset(Direction.WEST), Direction.WEST, name)
    turn = source.offset(Direction.WEST, 2)
    m.set_block(turn, Block.solid(), net=name)
    add_terminal_repeater(m, turn.offset(Direction.NORTH), Direction.NORTH, name)
    lane = [turn.offset(Direction.NORTH, step) for step in range(2, 7)]
    place_rising_trace(m, lane, net=name)
    launch = add_terminal_repeater(m, lane[-1].offset(Direction.NORTH), Direction.NORTH, name)
    _allow_lane(m, name, net.driver)
    return replace(net, driver=launch)


def prewire_result_paths(
    m: Module,
    nets: list[MacroNet],
    alu: PlacedInstance,
    selector: PlacedInstance,
    increment: PlacedInstance,
    branch_adder: PlacedInstance,
    branch_control: PlacedInstance,
) -> list[MacroNet]:
    """Lay the result and PC bundles, leaving the remaining tails to MacroFlow."""
    jump_inputs = MacroPin.from_bus(selector, "d", m)
    compare = MacroPin.from_port(branch_control, "ar0", m)
    result_bits = {pos: i for i, pos in enumerate(alu.bus_positions("result"))}
    increment_bits = {pos: i for i, pos in enumerate(increment.bus_positions("sum"))}
    branch_bits = {pos: i for i, pos in enumerate(branch_adder.bus_positions("sum"))}

    remaining = []
    for net in nets:
        pos = net.driver.pos
        if pos in result_bits:
            bit = result_bits[pos]
            remaining.append(_wire_alu_result(m, bit, net, jump_inputs[bit], compare))
        elif pos in increment_bits:
            remaining.extend(_split_increment(m, increment_bits[pos], net))
        elif pos in branch_bits:
            remaining.append(_turn_branch_sum(m, branch_bits[pos], net))
        else:
            remaining.append(net)
    return remaining
