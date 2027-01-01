"""Regular RAM-to-writeback seam and lockable multiplexer outputs."""

from __future__ import annotations

from circuits.lib.memory.writeback import place_writeback_return
from circuits.lib.mux.latched_mux import build_latched_writeback_mux
from rsceda.eda.macro_router import MacroPin
from rsceda.hdl.abutment import connect_abutted_bus_z
from rsceda.hdl.module import Module, PlacedInstance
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
