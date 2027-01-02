"""Dense RV32I register file with a lockable writeback selector."""

from __future__ import annotations

from circuits.lib.memory.writeback import place_writeback_return
from circuits.lib.mux.dense_mux import build_dense_mux
from circuits.lib.mux.latched_mux import build_latched_writeback_mux
from circuits.lib.tech import DEFAULT_TECH
from rsceda.eda.macro_router import MacroPin
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import place_rising_trace
from rsceda.sim.types import Block, Direction, Vec3


def _place_commit_lane(m: Module, release: MacroPin, clock: MacroPin) -> MacroPin:
    """Carry the last lock tap over the data lanes to the register-file clock."""
    net = "commit_line"
    start = release.pos
    rear = clock.pos.offset(Direction.NORTH)
    crest = start.up(2).offset(Direction.SOUTH, 3)
    turn = Vec3(rear.x - 2, crest.y, crest.z)
    assert turn.z == rear.z + 1
    path = [start.offset(Direction.SOUTH), start.up().offset(Direction.SOUTH, 2), crest]
    path.extend(Vec3(x, crest.y, crest.z) for x in range(crest.x - 1, turn.x - 1, -1))
    step = turn.down().offset(Direction.NORTH)
    for ledge in (turn, step):
        m.set_block(ledge.down(), Block.solid(), net=net)
    path.extend((step, step.down().offset(Direction.EAST), rear))
    place_rising_trace(m, path, net=net)
    tap = crest.offset(Direction.EAST)
    m.set_block(tap.down(), Block.glass())
    m.set_block(tap, Block.repeater(Direction.EAST), net="commit_out")
    m.allow_net_coupling(net, "commit_out")
    for pin in (release, clock):
        if pin.cell_net is not None:
            m.allow_net_coupling(net, pin.cell_net)
    return MacroPin(tap, Direction.EAST, "commit_out")


def build_rv32i_dense_writeback() -> Module:
    """Select and latch ALU, load, or link data, then write the register file.

    Set ``rd``, ``write_enable`` and ``writeback_sel`` before raising ``lock``.
    The final lock tap releases the write edge after the data repeaters are
    locked. Lower ``lock`` to prepare the next write. The two read ports
    remain independently addressed by ``rs1`` and ``rs2``.
    """
    m = Module("rv32i_dense_writeback")
    rf = m.place(DEFAULT_TECH.regfile(32, 32, zero_reg=True), name="rf")
    lanes = place_writeback_return(m, rf, height=60)
    latched = build_latched_writeback_mux(build_dense_mux(3, 32, strict_select=True))
    assert latched is not None

    # The lock spine sits below the output face. Repeaters cross its upper
    # taps and keep each data bit isolated while it enters the folded return.
    seam_length = 5
    entry = lanes.bus_positions("data")[0]
    origin = entry.offset(Direction.NORTH, seam_length + 1).sub(latched.buses["y"].positions[0])
    mux = m.place(latched, at=origin, name="writeback")
    sources = MacroPin.from_bus(mux, "y", m)
    sinks = MacroPin.from_bus(lanes, "data", m)
    for i, (source, sink) in enumerate(zip(sources, sinks, strict=True)):
        assert source.pos.offset(Direction.SOUTH, seam_length + 1) == sink.pos
        net = f"write_data_{i}"
        for step in range(1, seam_length + 1):
            pos = source.pos.offset(Direction.SOUTH, step)
            m.set_block(pos.down(), Block.glass())
            m.set_block(pos, Block.repeater(Direction.SOUTH), net=net)
        for pin in (source, sink):
            if pin.cell_net is not None:
                m.allow_net_coupling(net, pin.cell_net)

    commit = _place_commit_lane(m, MacroPin.from_port(mux, "commit", m), MacroPin.from_port(lanes, "clk", m))
    for inst, name, alias in (
        (rf, "raddr1", "rs1"), (rf, "raddr2", "rs2"), (rf, "waddr", "rd"),
        (rf, "rdata1", "rdata1"), (rf, "rdata2", "rdata2"),
        (mux, "a", "alu_data"), (mux, "b", "load_data"), (mux, "c", "link_data"),
        (mux, "sel", "writeback_sel"),
    ):
        bus = inst.bus(name)
        m.add_bus(alias, bus.positions, bus.direction, signal_dir=bus.signal_dir)
    m.add_port("lock", mux.port_pos("lock"), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("write_enable", rf.port_pos("we"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("commit", commit.pos, PortDirection.OUTPUT, signal_dir=commit.signal_dir)
    return m


__all__ = ["build_rv32i_dense_writeback"]
