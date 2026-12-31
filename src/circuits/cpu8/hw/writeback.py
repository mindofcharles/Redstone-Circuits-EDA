"""Regular RAM-to-writeback seam and lockable multiplexer outputs."""

from __future__ import annotations

from rsceda.eda.macro_router import MacroPin
from rsceda.hdl.abutment import connect_abutted_bus_z
from rsceda.hdl.module import Module, PlacedInstance, PortDirection
from rsceda.hdl.routing import place_folded_descent, place_glass_ladder
from rsceda.sim.types import Block, BlockType, Direction, Vec3


def tap_instruction_lock(m: Module, latch: PlacedInstance) -> MacroPin | None:
    """Drive the writeback lock after the instruction latch's lock spine."""
    pin = MacroPin.from_port(latch, "lock", m)
    spine = pin.pos.offset(Direction.SOUTH, 2)
    if pin.signal_dir is not Direction.SOUTH or m.get_block(spine).kind is not BlockType.DUST:
        return None

    ready = spine.offset(Direction.SOUTH)
    net = "instruction_locked"
    m.set_block(ready.down(), Block.glass())
    m.set_block(ready, Block.repeater(Direction.SOUTH, delay=3), net=net)
    if pin.cell_net is not None:
        m.allow_net_coupling(pin.cell_net, net)
    return MacroPin(ready, Direction.SOUTH, net)


def build_latched_writeback_mux(mux: Module) -> Module | None:
    """Lock the output repeaters of an eight-bit, paired-column multiplexer."""
    bus = mux.buses["y"]
    if bus.width != 8:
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


def place_ram_writeback(
    m: Module, ram: PlacedInstance, mux: Module, *, gap: int
) -> PlacedInstance | None:
    """Align the RAM read bus to the latched mux and wire the straight seam."""
    sources = MacroPin.from_bus(ram, "rdata", m)
    data = mux.buses["b"]
    source, sink = sources[0].pos, data.positions[0]
    origin = Vec3(source.x - sink.x, source.y - sink.y, source.z - sink.z + gap + 1)
    if len(sources) != data.width or any(
        p.signal_dir is not Direction.SOUTH
        or data.bit_signal_dir(i) is not Direction.SOUTH
        or p.pos.offset(Direction.SOUTH, gap + 1) != pos.add(origin)
        for i, (p, pos) in enumerate(zip(sources, data.positions))
    ):
        return None

    inst = m.place(mux, at=origin, name="wb_mux4")
    sinks = MacroPin.from_bus(inst, "b", m)
    connect_abutted_bus_z(
        m,
        [p.pos for p in sources],
        [p.pos for p in sinks],
        src_nets=[p.cell_net for p in sources],
        dst_nets=[p.cell_net for p in sinks],
        net_prefix="ram_writeback",
    )
    return inst


def place_writeback_return(m: Module, rf: PlacedInstance, *, height: int) -> PlacedInstance:
    """Join the register file's data and write clock inputs to a common descending face."""
    data = MacroPin.from_bus(rf, "wdata", m)
    clock = MacroPin.from_port(rf, "clk", m)
    origin = data[0].pos
    bundle = Module("folded_writeback_return")
    entries: list[Vec3] = []
    directions: list[Direction] = []
    for i, sink in enumerate((*data, clock)):
        net = f"data_{i}" if i < len(data) else "clock"
        bottom = sink.pos.sub(origin).offset(sink.signal_dir.opposite).up()
        entry, facing = place_folded_descent(bundle, bottom, sink.signal_dir, height, net=net)
        entries.append(entry)
        directions.append(facing)
        if sink.cell_net is not None:
            m.allow_net_coupling(f"writeback_return.{net}", sink.cell_net)

    bundle.add_bus("data", entries[:-1], PortDirection.INPUT, signal_dirs=directions[:-1])
    bundle.add_port("clk", entries[-1], PortDirection.INPUT, signal_dir=directions[-1])
    return m.place(bundle, at=origin, name="writeback_return")
