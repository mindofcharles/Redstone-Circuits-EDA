"""Dense RV32I operand selection, arithmetic and register writeback."""

from __future__ import annotations

from functools import lru_cache

from circuits.lib.mux import build_dense_mux
from circuits.lib.tech import DEFAULT_TECH
from circuits.rv32i.hw.dense_writeback import build_rv32i_dense_writeback
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import place_folded_descent, place_glass_ladder, route_straight
from rsceda.sim.types import Block, BlockType, Direction, Vec3


def _repeater(m: Module, pos: Vec3, facing: Direction, net: str) -> MacroPin:
    if m.get_block(pos.down()).kind is BlockType.AIR:
        m.set_block(pos.down(), Block.glass())
    m.set_block(pos, Block.repeater(facing), net=net)
    return MacroPin(pos, facing, net)


def _join(m: Module, net: str, *pins: MacroPin) -> None:
    for pin in pins:
        if pin.cell_net is not None:
            m.allow_net_coupling(net, pin.cell_net)


def _inside_pair(bit: int) -> Direction:
    return Direction.EAST if bit % 2 == 0 else Direction.WEST


def _read_seam(
    m: Module, sources: list[MacroPin], sinks: list[MacroPin], label: str, *, store_z: int | None = None,
) -> list[MacroPin]:
    """Join a read row to its selector and lift the raw store word out of the seam."""
    store = []
    for bit, (source, sink) in enumerate(zip(sources, sinks, strict=True)):
        net = f"{label}_{bit}"
        p, q = source.pos, sink.pos
        assert (p.x, p.y) == (q.x, q.y)
        for z in range(p.z + 1, q.z):
            pos = Vec3(p.x, p.y, z)
            if z == store_z:
                m.set_block(pos, Block.solid(), net=net)
                tap = place_glass_ladder(m, pos.up(), _inside_pair(bit), 8, net=net)
                store.append(_repeater(m, tap.offset(Direction.SOUTH), Direction.SOUTH, net))
            else:
                _repeater(m, pos, Direction.SOUTH, net)
        _join(m, net, source, sink)
    return store


def _result_seam(m: Module, sources: list[MacroPin], sinks: list[MacroPin]) -> list[MacroPin]:
    outputs = []
    for bit, (source, sink) in enumerate(zip(sources, sinks, strict=True)):
        net = f"alu_result_{bit}"
        tap = source.pos.offset(Direction.SOUTH)
        m.set_block(tap, Block.solid(), net=net)
        lift = place_glass_ladder(m, tap.up(), _inside_pair(bit), 2, net=net)
        outputs.append(_repeater(m, lift.offset(Direction.NORTH), Direction.NORTH, net))
        for z in range(tap.z + 1, sink.pos.z):
            _repeater(m, Vec3(tap.x, tap.y, z), Direction.SOUTH, net)
        _join(m, net, source, sink)
    return outputs


def _forward_operands(
    m: Module,
    sources: list[MacroPin],
    sinks: list[MacroPin],
    label: str,
    *,
    lift: int,
    drop_z: int,
) -> list[MacroPin]:
    """Run the selected word above the register file and descend beside the ALU input banks."""
    outputs = []
    for bit, (source, sink) in enumerate(zip(sources, sinks, strict=True)):
        net = f"{label}_{bit}"
        turn = source.pos.offset(Direction.SOUTH)
        m.set_block(turn, Block.solid(), net=net)
        crest = place_glass_ladder(m, turn.up(), _inside_pair(bit), lift, net=net)
        roof = _repeater(m, crest.offset(Direction.NORTH), Direction.NORTH, net)

        # Each drop ends on the ALU input's height. The router only changes
        # the paired column pitch to the four banks' vertical pin pitch.
        bottom = Vec3(turn.x, sink.pos.y + 1, drop_z)
        entry, facing = place_folded_descent(m, bottom, Direction.NORTH, roof.pos.y - bottom.y, net=net)
        assert facing is Direction.NORTH
        start = roof.pos.offset(Direction.NORTH)
        route_straight(
            m, start, Direction.NORTH, start.z - entry.z - 1,
            support=Block.glass(), repeater_interval=12, net=net,
        )
        outputs.append(_repeater(m, bottom.down().offset(Direction.SOUTH), Direction.SOUTH, net))
        _join(m, net, source)
    return outputs


def _export_bus(m: Module, name: str, pins: list[MacroPin], direction: PortDirection) -> None:
    m.add_bus(name, [pin.pos for pin in pins], direction, signal_dirs=[pin.signal_dir for pin in pins])


@lru_cache(maxsize=1)
def build_rv32i_dense_execute() -> Module:
    """Build the 32-bit execution and writeback stage with a hardwired x0.

    Supply register addresses ``rs1`` and ``rs2``, the destination ``rd``,
    and the opcode in ``alu_op``. Operand A selects the first register, the
    program counter, or zero. Operand B selects the second register or the
    immediate. ``writeback_sel`` selects the ALU result, load data, or link
    address. Raising ``lock`` captures the writeback value and then clocks
    the register file when ``write_enable`` is high.
    """
    m = Module("rv32i_dense_execute")
    registers = m.place(build_rv32i_dense_writeback(), name="registers")
    wb_inputs = MacroPin.from_bus(registers, "alu_data", m)
    alu_module = DEFAULT_TECH.alu(32)
    first_result = alu_module.buses["result"].positions[0]
    alu_origin = wb_inputs[0].pos.offset(Direction.NORTH, 5).sub(first_result)
    alu = m.place(alu_module, at=alu_origin, name="alu")
    result = _result_seam(m, MacroPin.from_bus(alu, "result", m), wb_inputs)

    mux_a = m.place(build_dense_mux(3, 32, strict_select=True), at=(0, 74, 17), name="operand_a")
    mux_b = m.place(DEFAULT_TECH.mux(2, 32), at=(0, 72, 27), name="operand_b")
    _read_seam(m, MacroPin.from_bus(registers, "rdata1", m), MacroPin.from_bus(mux_a, "a", m), "read_a")
    store = _read_seam(
        m, MacroPin.from_bus(registers, "rdata2", m), MacroPin.from_bus(mux_b, "a", m), "read_b", store_z=25,
    )
    alu_front = alu.bounds()[0].z
    nets = []
    for name, mux, lift, clearance in (("a", mux_a, 6, 4), ("b", mux_b, 14, 12)):
        sinks = MacroPin.from_bus(alu, name, m)
        drivers = _forward_operands(
            m, MacroPin.from_bus(mux, "y", m), sinks, f"forward_{name}", lift=lift, drop_z=alu_front - clearance,
        )
        nets.extend(
            MacroNet(f"input_{name}_{bit}", source, [sink])
            for bit, (source, sink) in enumerate(zip(drivers, sinks, strict=True))
        )

    for inst, name, alias in (
        (registers, "rs1", "rs1"), (registers, "rs2", "rs2"), (registers, "rd", "rd"),
        (registers, "load_data", "load_data"), (registers, "link_data", "link_data"),
        (registers, "writeback_sel", "writeback_sel"), (alu, "op", "alu_op"),
        (mux_a, "b", "pc"), (mux_a, "sel", "alu_a_sel"), (mux_b, "b", "immediate"),
    ):
        _export_bus(m, alias, MacroPin.from_bus(inst, name, m), PortDirection.INPUT)
    _export_bus(m, "result", result, PortDirection.OUTPUT)
    _export_bus(m, "store_data", store, PortDirection.OUTPUT)
    for inst, name, alias in (
        (registers, "lock", "lock"), (registers, "write_enable", "write_enable"),
        (registers, "commit", "commit"), (mux_b, "sel", "alu_b_sel"), (alu, "zero", "zero"),
    ):
        port = inst.port(name)
        m.add_port(alias, port.pos, port.direction, signal_dir=port.signal_dir)

    def face(direction: PortDirection) -> list[tuple[Vec3, Direction | None]]:
        positions = [(port.pos, port.signal_dir) for port in m.ports.values() if port.direction is direction]
        positions.extend(
            (pos, bus.bit_signal_dir(i))
            for bus in m.buses.values() if bus.direction is direction
            for i, pos in enumerate(bus.positions)
        )
        return positions

    flow = run_macro_flow(
        m,
        nets,
        keepout=io_keepout(input_pins=face(PortDirection.INPUT), output_pins=face(PortDirection.OUTPUT)),
        config=MacroFlowConfig.fast(
            margin_schedule=((3, 3, 3, 3), (5, 4, 4, 3)), max_iters=42, max_expansions=210_000,
        ),
    )
    if not flow.success:
        raise RuntimeError(f"RV32I dense execution routing failed: {flow}")
    return flow.module


__all__ = ["build_rv32i_dense_execute"]
