"""Connect dense RV32I execution and memory for register-to-register loads and stores."""

from __future__ import annotations

from collections.abc import Sequence

from circuits.rv32i.hw.dense_execute import build_rv32i_dense_execute
from circuits.rv32i.hw.dense_memory_map import build_rv32i_dense_memory_map
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import MacroFlowResult, run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.crosstalk import CrosstalkError
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import CollisionError, Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction

_REGION_ADDRESS_BITS = (31, 28, 20, 16, 15)


def _raise_link_inputs(m: Module, pins: list[MacroPin]) -> list[MacroPin]:
    """Keep the link input connector clear of the adjacent load-data row."""
    raised = []
    for bit, pin in enumerate(pins):
        lane = f"link_panel_{bit}"
        for step in range(1, 7):
            pos = pin.pos.offset(Direction.NORTH, step).up(int(step >= 4))
            support = Block.solid() if step == 4 else Block.glass()
            m.set_block(pos.down(), support, net=lane if support.is_conductor else None)
            block = Block.repeater(Direction.SOUTH) if step in (1, 6) else Block.dust()
            m.set_block(pos, block, net=lane)
        if pin.cell_net is not None:
            m.allow_net_coupling(lane, pin.cell_net)
        raised.append(MacroPin(pos, Direction.SOUTH, lane))
    return raised


def _extend_load_row(m: Module, pins: list[MacroPin]) -> list[MacroPin]:
    """Bring the aligned word across the memory face on matching buffered lanes."""
    extended = []
    for bit, pin in enumerate(pins):
        lane = f"load_launch_{bit}"
        facing = pin.signal_dir
        start = pin.pos.offset(facing)
        route = route_straight(m, start, facing, 4, support=Block.glass(), dust_since_refresh=12,
                               repeater_interval=12, net=lane)
        end = route.end.offset(facing)
        m.set_block(end.down(), Block.glass())
        m.set_block(end, Block.repeater(facing), net=lane)
        if pin.cell_net is not None:
            m.allow_net_coupling(lane, pin.cell_net)
        extended.append(MacroPin(end, facing, lane))
    return extended


def _route_datapath(execute: Module, memory: Module, *, overlap: bool) -> MacroFlowResult:
    _, execute_hi = execute.bounds()
    _, memory_hi = memory.bounds()

    m = Module("rv32i_dense_datapath")
    exe = m.place(execute, name="execute")
    mem = m.place(
        memory,
        at=(execute_hi.x + memory_hi.x + (-25 if overlap else 13), 0, execute_hi.z - memory_hi.z + int(overlap)),
        mirror_x=True, name="memory",
    )

    store = MacroPin.from_bus(exe, "store_data", m)
    load = MacroPin.from_bus(mem, "data", m)
    if overlap:
        load = _extend_load_row(m, load)
    nets = [
        MacroNet(f"store_{bit}", source, [sink])
        for bit, (source, sink) in enumerate(zip(store, MacroPin.from_bus(mem, "store_data", m), strict=True))
    ]
    nets.extend(
        MacroNet(f"load_{bit}", source, [sink])
        for bit, (source, sink) in enumerate(zip(load, MacroPin.from_bus(exe, "load_data", m), strict=True))
    )

    result = MacroPin.from_bus(exe, "result", m)
    slots = MacroPin.from_bus(mem, "addr", m)
    targets: dict[int, list[MacroPin]] = {}
    for bits, pins in (
        (range(2, 2 + len(slots)), slots),
        (_REGION_ADDRESS_BITS, MacroPin.from_bus(mem, "addr_hi", m)),
        ((0, 1), MacroPin.from_bus(mem, "byte_offset", m)),
    ):
        for bit, pin in zip(bits, pins, strict=True):
            targets.setdefault(bit, []).append(pin)
    nets.extend(MacroNet(f"address_{bit}", result[bit], targets[bit]) for bit in sorted(targets))

    inputs: list[MacroPin] = []
    outputs: list[MacroPin] = []
    for inst, names in (
        (exe, ("rs1", "rs2", "rd", "writeback_sel", "alu_op", "alu_a_sel", "pc", "immediate", "link_data")),
        (mem, ("funct3",)),
    ):
        for name in names:
            pins = MacroPin.from_bus(inst, name, m)
            if name == "link_data":
                pins = _raise_link_inputs(m, pins)
            m.add_bus(name, [pin.pos for pin in pins], PortDirection.INPUT, signal_dirs=[pin.signal_dir for pin in pins])
            inputs.extend(pins)
    for inst, names in (
        (exe, ("alu_b_sel", "lock", "write_enable", "zero")),
        (mem, ("clk", "store_enable", "io_we", "halt_set")),
    ):
        for name in names:
            pin = MacroPin.from_port(inst, name, m)
            direction = inst.port(name).direction
            m.add_port("mem_clk" if name == "clk" else name, pin.pos, direction, signal_dir=pin.signal_dir)
            (inputs if direction is PortDirection.INPUT else outputs).append(pin)

    if overlap:
        m.to_world(validate=True, verify_crosstalk=True)
    return run_macro_flow(
        m,
        nets,
        keepout=io_keepout(
            input_pins=[(pin.pos, pin.signal_dir) for pin in inputs],
            output_pins=[(pin.pos, pin.signal_dir) for pin in outputs],
        ),
        config=MacroFlowConfig.fast(
            margin_schedule=((4, 4, 4, 2),) if overlap else ((4, 4, 4, 2), (6, 5, 6, 3)),
            max_iters=22 if overlap else 54, max_expansions=270_000,
        ),
    )


def build_rv32i_dense_datapath(ram_words: int = 32, *, rodata: Sequence[int] = ()) -> Module:
    """Build execution, writeback, and address-decoded memory as one datapath.

    The ALU drives the byte address and the second register read drives the
    store payload. Loads return to writeback selector input 1. Drive the
    operand and writeback selectors directly, supply the memory instruction's
    ``funct3``, and use separate ``lock`` and ``mem_clk`` edges for register commits
    and RAM writes.
    """
    execute = build_rv32i_dense_execute()
    memory = build_rv32i_dense_memory_map(ram_words, rodata=rodata)
    try:
        compact = _route_datapath(execute, memory, overlap=True)
        if compact.success:
            return compact.module
    except (CollisionError, CrosstalkError):
        # The load aligner's height depends on the installed RAM and ROM.
        pass

    flow = _route_datapath(execute, memory, overlap=False)
    if not flow.success:
        raise RuntimeError(f"RV32I dense datapath routing failed: {flow}")
    return flow.module


__all__ = ["build_rv32i_dense_datapath"]
