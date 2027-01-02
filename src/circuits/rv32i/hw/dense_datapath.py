"""Connect dense RV32I execution and memory for register-to-register loads and stores."""

from __future__ import annotations

from collections.abc import Sequence

from circuits.lib.tech import DEFAULT_TECH, CircuitTech
from circuits.rv32i.hw.dense_execute import build_rv32i_dense_execute
from circuits.rv32i.hw.dense_memory_map import build_rv32i_dense_memory_map
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import MacroFlowResult, run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.crosstalk import CrosstalkError
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import CollisionError, Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3

_REGION_ADDRESS_BITS = (31, 28, 20, 16, 15)


def _raise_link_inputs(m: Module, pins: list[MacroPin], *, extend_north: bool = False) -> list[MacroPin]:
    """Keep the link input connector clear of the adjacent load-data row.

    When ``extend_north`` is set (CPU assembly), carry all 32 lanes straight North
    at ``y = pin.y + 4`` over the open ALU roof to ``z = -120`` so the top-level
    router never has to thread through the recessed execute/memory overlap zone.
    """
    raised = []
    for bit, pin in enumerate(pins):
        lane = f"link_panel_{bit}"
        if not extend_north:
            for step in range(1, 7):
                pos = pin.pos.offset(Direction.NORTH, step).up(int(step >= 4))
                support = Block.solid() if step == 4 else Block.glass()
                m.set_block(pos.down(), support, net=lane if support.is_conductor else None)
                block = Block.repeater(Direction.SOUTH) if step in (1, 6) else Block.dust()
                m.set_block(pos, block, net=lane)
            if pin.cell_net is not None:
                m.allow_net_coupling(lane, pin.cell_net)
            raised.append(MacroPin(pos, Direction.SOUTH, lane))
            continue

        # Steps 1..3 at pin.y (z = pin.z - 1..-3), then 4-step descent from y = pin.y + 4
        # (z = pin.z - 4..-7), then straight North highway at y = pin.y + 4 to z = -120.
        for step in (1, 2, 3):
            p = pin.pos.offset(Direction.NORTH, step)
            m.set_block(p.down(), Block.glass())
            m.set_block(p, Block.repeater(Direction.SOUTH) if step == 1 else Block.dust(), net=lane)
        for dy in range(1, 5):
            p = pin.pos.offset(Direction.NORTH, 3 + dy).up(dy)
            m.set_block(p.down(), Block.solid(), net=lane)
            m.set_block(p, Block.dust(), net=lane)
        z_hi = pin.pos.z - 8
        y_hi = pin.pos.y + 4
        z_entry = -120
        m.set_block((pin.pos.x, y_hi - 1, z_hi), Block.glass())
        m.set_block((pin.pos.x, y_hi, z_hi), Block.repeater(Direction.SOUTH), net=lane)
        m.set_block((pin.pos.x, y_hi - 1, z_entry), Block.glass())
        m.set_block((pin.pos.x, y_hi, z_entry), Block.repeater(Direction.SOUTH), net=lane)
        route_straight(
            m,
            (pin.pos.x, y_hi, z_entry + 1),
            Direction.SOUTH,
            (z_hi - 1) - (z_entry + 1),
            support=Block.glass(),
            repeater_interval=12,
            net=lane,
        )
        if pin.cell_net is not None:
            m.allow_net_coupling(lane, pin.cell_net)
        raised.append(MacroPin(Vec3(pin.pos.x, y_hi, z_entry), Direction.SOUTH, lane))
    return raised


def _extend_pc_inputs(m: Module, pins: list[MacroPin]) -> list[MacroPin]:
    """Carry all 32 PC operand lanes straight North at y=79 to z=-120 above the RF/ALU."""
    extended: list[MacroPin] = []
    z_entry = -120
    for bit, pin in enumerate(pins):
        lane = f"pc_panel_{bit}"
        z_end = pin.pos.z - 1
        m.set_block((pin.pos.x, pin.pos.y - 1, z_entry), Block.glass())
        m.set_block((pin.pos.x, pin.pos.y, z_entry), Block.repeater(Direction.SOUTH), net=lane)
        m.set_block((pin.pos.x, pin.pos.y - 1, z_end), Block.glass())
        m.set_block((pin.pos.x, pin.pos.y, z_end), Block.repeater(Direction.SOUTH), net=lane)
        route_straight(
            m,
            (pin.pos.x, pin.pos.y, z_entry + 1),
            Direction.SOUTH,
            (z_end - 1) - (z_entry + 1),
            support=Block.glass(),
            repeater_interval=12,
            net=lane,
        )
        if pin.cell_net is not None:
            m.allow_net_coupling(lane, pin.cell_net)
        extended.append(MacroPin(Vec3(pin.pos.x, pin.pos.y, z_entry), Direction.SOUTH, lane))
    return extended


def _extend_immediate_inputs(m: Module, pins: list[MacroPin]) -> list[MacroPin]:
    """Carry all 32 immediate lanes North at y=92 (between forward_a and forward_b) to z=-120."""
    extended: list[MacroPin] = []
    z_entry = -120
    for bit, pin in enumerate(pins):
        lane = f"imm_panel_{bit}"
        px = pin.pos.x
        # Straight highway on y=92 (glass floor at y=91) from z=-120 to z=28.
        m.set_block((px, 91, z_entry), Block.glass())
        m.set_block((px, 92, z_entry), Block.repeater(Direction.SOUTH), net=lane)
        route_straight(
            m,
            (px, 92, z_entry + 1),
            Direction.SOUTH,
            27 - (z_entry + 1),
            support=Block.glass(),
            repeater_interval=12,
            net=lane,
        )
        m.set_block((px, 91, 28), Block.glass())
        m.set_block((px, 92, 28), Block.repeater(Direction.SOUTH), net=lane)
        # Step down 1 into a 3-wide descent in z=29..31 (leaves z=27..28 clear around store_data y=84
        # and stays >=2 blocks above mux_b output dust at (px, 79, 31)).
        m.set_block((px, 91, 29), Block.solid(), net=lane)
        m.set_block((px, 92, 29), Block.dust(), net=lane)
        m.set_block((px, 90, 30), Block.glass())
        m.set_block((px, 91, 30), Block.repeater(Direction.SOUTH), net=lane)
        m.set_block((px, 91, 31), Block.solid(), net=lane)
        m.set_block((px, 89, 31), Block.solid(), net=lane)
        m.set_block((px, 90, 31), Block.dust(), net=lane)

        for y_top, go_south in ((89, False), (87, True), (85, False), (83, True), (81, False)):
            z_dst = 31 if go_south else 29
            facing = Direction.SOUTH if go_south else Direction.NORTH
            m.set_block((px, y_top - 1, 30), Block.glass())
            m.set_block((px, y_top, 30), Block.repeater(facing), net=lane)
            m.set_block((px, y_top, z_dst), Block.solid(), net=lane)
            m.set_block((px, y_top - 2, z_dst), Block.solid(), net=lane)
            m.set_block((px, y_top - 1, z_dst), Block.dust(), net=lane)

        # Final 2-step staircase from (px, 80, 29) down to solid (px, 77, 27) driving pin.pos.
        m.set_block((px, 78, 28), Block.solid(), net=lane)
        m.set_block((px, 79, 28), Block.dust(), net=lane)
        m.set_block((px, 77, 27), Block.solid(), net=lane)
        m.set_block((px, 78, 27), Block.dust(), net=lane)
        if pin.cell_net is not None:
            m.allow_net_coupling(lane, pin.cell_net)
        extended.append(MacroPin(Vec3(px, 92, z_entry), Direction.SOUTH, lane))
    return extended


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


def _route_datapath(
    execute: Module,
    memory: Module,
    *,
    overlap: bool,
    include_io_out: bool = False,
    expose_result: bool = False,
    tech: CircuitTech | None = None,
) -> MacroFlowResult:
    _, execute_hi = execute.bounds()
    _, memory_hi = memory.bounds()
    data_x = memory.buses["data"].positions[0].x

    m = Module("rv32i_dense_datapath")
    exe = m.place(execute, name="execute")
    mem = m.place(
        memory,
        at=(execute_hi.x + data_x + (-18 if overlap else 13), 0, execute_hi.z - memory_hi.z + int(overlap)),
        mirror_x=True, name="memory",
    )

    io_reg = None
    if include_io_out:
        active_tech = DEFAULT_TECH if tech is None else tech
        io_u = active_tech.register(32, has_reset=True)
        io_lo, _ = io_u.bounds()  # type: ignore[misc]
        io_reg = m.place(
            io_u,
            at=(30 - io_lo.x, 56 - io_lo.y, execute_hi.z + 7 - io_lo.z),
            name="io_out",
        )

    store = MacroPin.from_bus(exe, "store_data", m)
    load = MacroPin.from_bus(mem, "data", m)
    if overlap:
        load = _extend_load_row(m, load)
    mem_store = MacroPin.from_bus(mem, "store_data", m)
    io_d = MacroPin.from_bus(io_reg, "d", m) if io_reg is not None else None
    nets = [
        MacroNet(
            f"store_{bit}",
            source,
            [sink, io_d[bit]] if io_d is not None else [sink],
        )
        for bit, (source, sink) in enumerate(zip(store, mem_store, strict=True))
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

    result_out: list[MacroPin] = []
    if expose_result:
        z_res_exit = -120
        for bit, src in enumerate(result):
            pos = Vec3(src.pos.x, src.pos.y, z_res_exit)
            rnet = f"result_ext_{bit}"
            m.set_block(pos.down(), Block.glass())
            m.set_block(pos, Block.repeater(Direction.NORTH), net=rnet)
            ext = MacroPin(pos, Direction.NORTH, rnet)
            if bit in targets:
                targets[bit].append(ext)
            else:
                route_straight(
                    m,
                    src.pos.offset(Direction.NORTH),
                    Direction.NORTH,
                    (src.pos.z - 1) - (z_res_exit + 1),
                    support=Block.glass(),
                    repeater_interval=12,
                    net=rnet,
                )
                if src.cell_net is not None:
                    m.allow_net_coupling(src.cell_net, rnet)
            result_out.append(ext)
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
                pins = _raise_link_inputs(m, pins, extend_north=expose_result)
            elif name == "pc" and expose_result:
                pins = _extend_pc_inputs(m, pins)
            elif name == "immediate" and expose_result:
                pins = _extend_immediate_inputs(m, pins)
            m.add_bus(name, [pin.pos for pin in pins], PortDirection.INPUT, signal_dirs=[pin.signal_dir for pin in pins])
            inputs.extend(pins)

    if expose_result:
        m.add_bus(
            "result",
            [pin.pos for pin in result_out],
            PortDirection.OUTPUT,
            signal_dirs=[pin.signal_dir for pin in result_out],
        )
        outputs.extend(result_out)

    if io_reg is not None:
        io_q = MacroPin.from_bus(io_reg, "q", m)
        m.add_bus("io_out", [p.pos for p in io_q], PortDirection.OUTPUT, signal_dirs=[p.signal_dir for p in io_q])
        outputs.extend(io_q)
        io_rst = MacroPin.from_port(io_reg, "rst", m)
        m.add_port("io_rst", io_rst.pos, PortDirection.INPUT, signal_dir=io_rst.signal_dir)
        inputs.append(io_rst)

        # Tap commit -> mem.clk + io_out.clk + external commit_out (torch-free).
        commit_src = MacroPin.from_port(exe, "commit", m)
        c_pos = Vec3(io_reg.bounds()[0].x - 3, io_reg.bounds()[0].y + 2, io_reg.bounds()[1].z + 2)
        m.set_block(c_pos.down(), Block.glass())
        m.set_block(c_pos, Block.repeater(Direction.WEST), net="dp_commit_out")
        commit_ext = MacroPin(c_pos, Direction.WEST, "dp_commit_out")
        nets.append(
            MacroNet(
                "commit_dist",
                commit_src,
                [MacroPin.from_port(mem, "clk", m), MacroPin.from_port(io_reg, "clk", m), commit_ext],
                allow_torch_vias=False,
            )
        )
        m.add_port("commit", commit_ext.pos, PortDirection.OUTPUT, signal_dir=commit_ext.signal_dir)
        outputs.append(commit_ext)

        # Tap mem.io_we -> io_out.we + external io_we_out.
        we_pos = Vec3(io_reg.bounds()[1].x + 3, io_reg.bounds()[0].y + 2, io_reg.bounds()[1].z + 2)
        m.set_block(we_pos.down(), Block.glass())
        m.set_block(we_pos, Block.repeater(Direction.SOUTH), net="dp_io_we_out")
        io_we_ext = MacroPin(we_pos, Direction.SOUTH, "dp_io_we_out")
        nets.append(
            MacroNet("io_we_dist", MacroPin.from_port(mem, "io_we", m), [MacroPin.from_port(io_reg, "we", m), io_we_ext])
        )
        m.add_port("io_we", io_we_ext.pos, PortDirection.OUTPUT, signal_dir=io_we_ext.signal_dir)
        outputs.append(io_we_ext)

    port_groups = (
        (exe, ("alu_b_sel", "lock", "write_enable", "zero") + (() if io_reg is not None else ("commit",))),
        (mem, ("store_enable", "halt_set") + (() if io_reg is not None else ("clk", "io_we"))),
    )
    for inst, names in port_groups:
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
            max_iters=32 if (overlap and (include_io_out or expose_result)) else (22 if overlap else 54),
            max_expansions=270_000,
        ),
    )


def build_rv32i_dense_datapath(
    ram_words: int = 32,
    *,
    rodata: Sequence[int] = (),
    include_io_out: bool = False,
    expose_result: bool = False,
    tech: CircuitTech | None = None,
) -> Module:
    """Build execution, writeback, and address-decoded memory as one datapath.

    The ALU drives the byte address and the second register read drives the
    store payload. Loads return to writeback selector input 1. Drive the
    operand and writeback selectors directly, supply the memory instruction's
    ``funct3``, and use separate ``lock`` and ``mem_clk`` edges for register commits
    and RAM writes. When ``include_io_out`` is set, an integrated 32-bit MMIO
    output register is placed beside the store path and ``commit`` drives both
    RAM and ``io_out`` clocks.
    """
    execute = build_rv32i_dense_execute()
    memory = build_rv32i_dense_memory_map(ram_words, rodata=rodata)
    try:
        compact = _route_datapath(
            execute,
            memory,
            overlap=True,
            include_io_out=include_io_out,
            expose_result=expose_result,
            tech=tech,
        )
        if compact.success:
            return compact.module
    except (CollisionError, CrosstalkError):
        # The load aligner's height depends on the installed RAM and ROM.
        pass

    flow = _route_datapath(
        execute,
        memory,
        overlap=False,
        include_io_out=include_io_out,
        expose_result=expose_result,
        tech=tech,
    )
    if not flow.success:
        raise RuntimeError(f"RV32I dense datapath routing failed: {flow}")
    return flow.module


__all__ = ["build_rv32i_dense_datapath"]
