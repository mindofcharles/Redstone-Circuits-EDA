"""Lockable paired output rows for dense writeback multiplexers."""

from __future__ import annotations

from rsceda.eda.macro_router import MacroPin
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import place_glass_ladder
from rsceda.sim.types import Block, BlockType, Direction, Vec3


def build_latched_writeback_mux(mux: Module) -> Module | None:
    """Lock a paired-column multiplexer and expose the last tap as the commit clock."""
    bus = mux.buses.get("y")
    if bus is None or bus.width < 2 or bus.width % 2:
        return None
    first = bus.positions[0]
    if any(
        pos != first.offset(Direction.EAST, 6 * (i // 2) + 4 * (i % 2))
        or bus.bit_signal_dir(i) is not Direction.SOUTH
        or mux.get_block(pos).kind is not BlockType.REPEATER
        or mux.get_block(pos).facing is not Direction.SOUTH
        for i, pos in enumerate(bus.positions)
    ):
        return None

    m = Module(f"latched_{mux.name}")
    inst = m.place(mux, name="mux")
    pins = MacroPin.from_bus(inst, "y", m)
    lock_net = "lock_in"
    # The rail runs below the outputs and passes behind the mux's select lines.
    lock_pos = Vec3(first.x - 2, first.y - 4, first.z + 4)
    centers = [p.pos.offset(Direction.EAST, 2) for p in pins[::2]]
    for x in range(lock_pos.x, centers[-1].x + 1):
        pos = Vec3(x, lock_pos.y, lock_pos.z)
        refresh = x == lock_pos.x or (x - first.x) % 12 == 5
        m.set_block(pos.down(), Block.glass())
        m.set_block(pos, Block.repeater(Direction.EAST) if refresh else Block.dust(), net=lock_net)

    for index, center in enumerate(centers):
        tower = Vec3(center.x, lock_pos.y, lock_pos.z - 2)
        tap = tower.offset(Direction.SOUTH)
        m.set_block(tap.down(), Block.glass())
        m.set_block(tap, Block.repeater(Direction.NORTH), net=lock_net)
        place_glass_ladder(m, tower, Direction.EAST, 4, net=lock_net)

        for wire in (center, center.offset(Direction.SOUTH)):
            m.set_block(wire.down(), Block.glass())
            m.set_block(wire, Block.dust(), net=lock_net)
        for pin, dir_ in zip(pins[2 * index : 2 * index + 2], (Direction.WEST, Direction.EAST)):
            latch = center.offset(dir_)
            m.set_block(latch.down(), Block.glass())
            m.set_block(latch, Block.repeater(dir_), net=lock_net)
            if pin.cell_net is not None:
                m.allow_net_coupling(lock_net, pin.cell_net)

    # The last tap receives the clock after every prior tap has been driven.
    # Give its side repeaters time to lock before releasing the commit clock.
    ready = centers[-1].offset(Direction.SOUTH, 3)
    m.set_block(ready.down(), Block.glass())
    m.set_block(ready, Block.repeater(Direction.SOUTH, delay=4), net="writeback_ready")
    m.allow_net_coupling(lock_net, "writeback_ready")

    for name, bus in inst.buses.items():
        m.add_bus(name, bus.positions, bus.direction, signal_dir=bus.signal_dir, signal_dirs=bus.signal_dirs)
    for name, port in inst.ports.items():
        m.add_port(name, port.pos, port.direction, signal_dir=port.signal_dir)
    m.add_port("lock", lock_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("commit", ready, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


__all__ = ["build_latched_writeback_mux"]
