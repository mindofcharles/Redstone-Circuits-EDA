"""Byte-stacked arithmetic and logic for a low-profile 32-bit ALU."""

from __future__ import annotations

from circuits.lib.arithmetic.dense_adder import build_dense_alu_core
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import place_folded_descent, place_rising_trace
from rsceda.sim.types import Block, Direction, Vec3


def _place_repeater(m: Module, pos: Vec3, facing: Direction, net: str) -> MacroPin:
    m.set_block(pos.down(), Block.glass())
    m.set_block(pos, Block.repeater(facing), net=net)
    return MacroPin(pos, facing, net)


def _connect_byte_carry(m: Module, source: MacroPin, sink: MacroPin, net: str) -> None:
    """Cross the gap at the top, then descend behind the next byte."""
    p, q = source.pos, sink.pos
    bottom = q.add((-2, 1, 8))
    drop_y = p.y - bottom.y - 1
    entry, facing = place_folded_descent(m, bottom, Direction.NORTH, drop_y, net=net)
    _place_repeater(m, p.offset(Direction.EAST), Direction.EAST, net)

    upper = entry.offset(facing.opposite).up().offset(facing.opposite)
    # Turn before the next byte's operand terminals and their external drivers.
    gap_x = q.x - 7
    bridge = [Vec3(x, p.y, p.z) for x in range(p.x + 2, gap_x + 1)]
    bridge.extend(Vec3(gap_x, p.y, z) for z in range(p.z + 1, upper.z + 1))
    bridge.extend(Vec3(x, p.y, upper.z) for x in range(gap_x + 1, upper.x + 1))
    m.set_block(upper.down(), Block.solid(), net=net)
    place_rising_trace(m, bridge, net=net)
    place_rising_trace(m, [entry.offset(facing.opposite)], net=net)

    _place_repeater(m, bottom.down().offset(Direction.NORTH), Direction.NORTH, net)
    approach = [Vec3(bottom.x, q.y, z) for z in range(bottom.z - 2, q.z - 1, -1)]
    approach.append(q.offset(Direction.WEST))
    place_rising_trace(m, approach, net=net)
    for pin in (source, sink):
        if pin.cell_net is not None:
            m.allow_net_coupling(pin.cell_net, net)


def build_folded_alu_core32() -> Module:
    """Build ADD, SUB, XOR, OR and AND from four vertical eight-bit slices.

    The control and result encoding matches ``build_dense_alu_core``. Each
    byte above bit 7 receives the preceding byte's carry on a fixed folded
    repeater lane. The four control inputs fan out to every byte.
    """
    m = Module("folded_alu_core_32")
    low = build_dense_alu_core(8, decoded_lsb=True)
    upper = build_dense_alu_core(8, external_carry=True)
    byte_pitch = 31
    slices = [
        m.place(part, at=(6 + byte_pitch * byte, 1, 4), name=f"byte{byte}")
        for byte, part in enumerate((low, upper, upper, upper))
    ]
    for byte, (prev, following) in enumerate(zip(slices, slices[1:])):
        _connect_byte_carry(
            m, MacroPin.from_port(prev, "cout", m), MacroPin.from_port(following, "cin", m),
            f"carry{byte}",
        )

    controls = ("is_sub", "nen_p", "nen_g", "nen_sum")
    nets = []
    inputs = []
    for i, name in enumerate(controls):
        pin = _place_repeater(m, Vec3(1 + 2 * i, 2, 27), Direction.NORTH, name)
        m.add_port(name, pin.pos, PortDirection.INPUT, signal_dir=pin.signal_dir)
        nets.append(MacroNet(name, pin, [MacroPin.from_port(part, name, m) for part in slices]))
        inputs.append(pin)

    outputs = [MacroPin.from_port(slices[-1], "cout", m)]
    cout = outputs[0]
    m.add_port("cout", cout.pos, PortDirection.OUTPUT, signal_dir=cout.signal_dir)
    for name in ("a", "b", "y"):
        pins = [p for part in slices for p in MacroPin.from_bus(part, name, m)]
        direction = PortDirection.OUTPUT if name == "y" else PortDirection.INPUT
        m.add_bus(name, [p.pos for p in pins], direction, signal_dir=pins[0].signal_dir)
        (outputs if name == "y" else inputs).extend(pins)

    flow = run_macro_flow(
        m,
        nets,
        keepout=io_keepout(
            input_pins=[(p.pos, p.signal_dir) for p in inputs],
            output_pins=[(p.pos, p.signal_dir) for p in outputs],
        ),
        config=MacroFlowConfig.fixed_margin(
            2, 1, 2, margin_y_bottom=1, max_iters=29, max_expansions=120_000,
        ),
    )
    if not flow.success:
        raise RuntimeError(f"Folded 32-bit ALU core routing failed: {flow}")
    return flow.module


__all__ = ["build_folded_alu_core32"]
