"""Parallel folded write data and clock lanes for dense register files."""

from __future__ import annotations

from rsceda.eda.macro_router import MacroPin
from rsceda.hdl.module import Module, PlacedInstance, PortDirection
from rsceda.hdl.routing import place_folded_descent
from rsceda.sim.types import Direction, Vec3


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


__all__ = ["place_writeback_return"]
