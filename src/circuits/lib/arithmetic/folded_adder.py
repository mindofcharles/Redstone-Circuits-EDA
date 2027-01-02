"""Low-profile folded 32-bit adder and folded wide incrementer with fixed carry descents."""

from __future__ import annotations

from circuits.lib.arithmetic.dense_adder import build_dense_adder
from circuits.lib.arithmetic.dense_incrementer import build_dense_incrementer
from rsceda.eda.macro_router import MacroPin
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import place_folded_descent, place_rising_trace
from rsceda.sim.types import Block, Direction, Vec3


def _place_repeater(m: Module, pos: Vec3, facing: Direction, net: str) -> None:
    m.set_block(pos.down(), Block.glass())
    m.set_block(pos, Block.repeater(facing), net=net)


def _connect_folded_carry(
    m: Module,
    source: MacroPin,
    sink: MacroPin,
    net: str,
    *,
    z_back: int,
    gap_x: int,
) -> None:
    """Carry ``source`` (EAST) across ``gap_x``, descend along ``z_back``, and enter ``sink`` (EAST)."""
    p, q = source.pos, sink.pos
    bottom = Vec3(q.x - 3, q.y + 1, z_back)
    drop_y = p.y - bottom.y - 1
    entry, facing = place_folded_descent(m, bottom, Direction.NORTH, drop_y, net=net)
    _place_repeater(m, p.offset(Direction.EAST), Direction.EAST, net)

    upper = entry.offset(facing.opposite).up().offset(facing.opposite)
    bridge = [Vec3(x, p.y, p.z) for x in range(p.x + 2, gap_x + 1)]
    z_step = 1 if upper.z >= p.z else -1
    bridge.extend(Vec3(gap_x, p.y, z) for z in range(p.z + z_step, upper.z + z_step, z_step))
    bridge.extend(Vec3(x, p.y, upper.z) for x in range(gap_x + 1, upper.x + 1))
    m.set_block(upper.down(), Block.solid(), net=net)
    place_rising_trace(m, bridge, net=net)
    place_rising_trace(m, [entry.offset(facing.opposite)], net=net)

    _place_repeater(m, bottom.down().offset(Direction.NORTH), Direction.NORTH, net)
    approach = [Vec3(bottom.x, q.y, z) for z in range(bottom.z - 2, q.z - 1, -1)]
    place_rising_trace(m, approach, net=net)
    _place_repeater(m, q.offset(Direction.WEST, 2), Direction.EAST, net)
    _place_repeater(m, q.offset(Direction.WEST, 1), Direction.EAST, net)
    for pin in (source, sink):
        if pin.cell_net is not None:
            m.allow_net_coupling(pin.cell_net, net)


def build_folded_adder32() -> Module:
    """Build a 32-bit ripple-carry adder from four side-by-side 8-bit dense adders.

    Conforms to ``AdderSpec(32)`` while keeping vertical height around ~35 blocks.
    """
    m = Module("folded_adder_32")
    byte_add = build_dense_adder(8)
    b_lo, b_hi = byte_add.bounds()  # type: ignore[misc]
    byte_pitch = (b_hi.x - b_lo.x + 1) + 10
    slices = [
        m.place(byte_add, at=(byte_pitch * i - b_lo.x, 1 - b_lo.y, 2 - b_lo.z), name=f"byte{i}")
        for i in range(4)
    ]

    for i, (prev, nxt) in enumerate(zip(slices, slices[1:])):
        src = MacroPin.from_port(prev, "cout", m)
        snk = MacroPin.from_port(nxt, "cin", m)
        z_back = max(prev.bounds()[1].z, nxt.bounds()[1].z) + 7
        _connect_folded_carry(m, src, snk, f"carry{i}", z_back=z_back, gap_x=prev.bounds()[1].x + 3)

    for name, direction in (
        ("a", PortDirection.INPUT),
        ("b", PortDirection.INPUT),
        ("sum", PortDirection.OUTPUT),
    ):
        pins = [p for s in slices for p in MacroPin.from_bus(s, name, m)]
        m.add_bus(name, [p.pos for p in pins], direction, signal_dirs=[p.signal_dir for p in pins])
    cin = MacroPin.from_port(slices[0], "cin", m)
    cout = MacroPin.from_port(slices[-1], "cout", m)
    m.add_port("cin", cin.pos, PortDirection.INPUT, signal_dir=cin.signal_dir)
    m.add_port("cout", cout.pos, PortDirection.OUTPUT, signal_dir=cout.signal_dir)
    return m


def build_folded_incrementer(width: int, *, max_slice_bits: int = 16) -> Module:
    """Build ``sum = a + 1`` split into low-profile vertical stacks of at most ``max_slice_bits``."""
    if width <= max_slice_bits:
        return build_dense_incrementer(width)

    sizes: list[int] = []
    rem = width
    while rem > 0:
        # Balance chunk heights when splitting across 2+ stacks (e.g., 30 -> 15 + 15).
        chunks_left = (rem + max_slice_bits - 1) // max_slice_bits
        chunk = (rem + chunks_left - 1) // chunks_left
        sizes.append(chunk)
        rem -= chunk

    m = Module(f"folded_incrementer_{width}")
    slices = []
    cursor_x = 0
    for idx, sz in enumerate(sizes):
        part = build_dense_incrementer(
            sz, external_carry=(idx > 0), expose_cout=(idx + 1 < len(sizes))
        )
        lo, hi = part.bounds()  # type: ignore[misc]
        inst = m.place(part, at=(cursor_x - lo.x, 1 - lo.y, 2 - lo.z), name=f"inc{idx}")
        slices.append(inst)
        cursor_x = inst.bounds()[1].x + 12

    for idx, (prev, nxt) in enumerate(zip(slices, slices[1:])):
        src = MacroPin.from_port(prev, "cout", m)
        snk = MacroPin.from_port(nxt, "cin", m)
        z_back = max(prev.bounds()[1].z, nxt.bounds()[1].z) + 7
        _connect_folded_carry(m, src, snk, f"inc_carry{idx}", z_back=z_back, gap_x=prev.bounds()[1].x + 3)

    for name, direction in (("a", PortDirection.INPUT), ("sum", PortDirection.OUTPUT)):
        pins = [p for s in slices for p in MacroPin.from_bus(s, name, m)]
        m.add_bus(name, [p.pos for p in pins], direction, signal_dirs=[p.signal_dir for p in pins])
    return m


__all__ = ["build_folded_adder32", "build_folded_incrementer"]
