"""Dense 3D RV32I front-end stage combining fetch, immediate generator, control, and halt register."""

from __future__ import annotations

from collections.abc import Sequence

from circuits.lib.tech import DEFAULT_TECH, CircuitTech
from circuits.rv32i.hw.dense_control import build_rv32i_dense_control
from circuits.rv32i.hw.dense_fetch import build_rv32i_dense_fetch
from circuits.rv32i.hw.immgen import build_rv32i_immgen
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import Module, PlacedInstance, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def _place_norm(
    parent: Module,
    sub: Module,
    lo_target: tuple[int, int, int],
    name: str,
    *,
    rot_cw: int = 0,
) -> PlacedInstance:
    tmp = Module("_probe")
    probe = tmp.place(sub, rot_cw=rot_cw, name="_p")
    lo, _ = probe.bounds()
    return parent.place(
        sub,
        at=(lo_target[0] - lo.x, lo_target[1] - lo.y, lo_target[2] - lo.z),
        rot_cw=rot_cw,
        name=name,
    )


def _make_panel(
    m: Module,
    *,
    count: int,
    origin: Vec3,
    step: Vec3,
    facing: Direction,
    prefix: str,
) -> list[MacroPin]:
    """Place ``count`` glass-supported repeaters in one neat row."""
    pins: list[MacroPin] = []
    for i in range(count):
        pos = Vec3(origin.x + i * step.x, origin.y + i * step.y, origin.z + i * step.z)
        net = f"{prefix}_{i}"
        m.set_block(pos.down(), Block.glass())
        m.set_block(pos, Block.repeater(facing, delay=1), net=net)
        pins.append(MacroPin(pos, facing, net))
    return pins


def _extend_south_bus(
    m: Module,
    pins: list[MacroPin],
    z_south: int,
    prefix: str,
) -> list[MacroPin]:
    """Carry a South-facing bus straight out to ``z_south`` on glass lanes."""
    out: list[MacroPin] = []
    for i, src in enumerate(pins):
        assert src.signal_dir is Direction.SOUTH
        span = z_south - src.pos.z
        if span <= 0:
            out.append(src)
            continue
        net = f"{prefix}_{i}"
        end = Vec3(src.pos.x, src.pos.y, z_south)
        if span >= 2:
            route_straight(
                m,
                src.pos.offset(Direction.SOUTH),
                Direction.SOUTH,
                span - 2,
                support=Block.glass(),
                repeater_interval=12,
                net=net,
            )
        m.set_block(end.down(), Block.glass())
        m.set_block(end, Block.repeater(Direction.SOUTH, delay=1), net=net)
        if src.cell_net is not None:
            m.allow_net_coupling(src.cell_net, net)
        out.append(MacroPin(end, Direction.SOUTH, net))
    return out


def build_rv32i_dense_front_end(
    text_words: Sequence[int],
    *,
    rom_words: int | None = None,
    density: str = "dense",
    tech: CircuitTech | None = None,
) -> Module:
    """Build the RV32I front end: fetch + immgen + dense control + 1-bit halt register.

    All wide datapath-facing outputs (``pc``, ``pc_plus4``, ``imm``, ``rd``, ``funct3``,
    ``rs1``, ``rs2``) exit along the South face so the front end can abut directly against
    ``dense_datapath`` (mirrored across Z) with short straight inter-stage buses.
    """
    active_tech = DEFAULT_TECH if tech is None else tech
    spacious = density == "spacious"
    gap_x = 16 if spacious else 8
    gap_y = 14 if spacious else 10

    fetch_u = build_rv32i_dense_fetch(text_words, rom_words=rom_words, tech=active_tech)
    immgen_u = build_rv32i_immgen()
    ctrl_u = build_rv32i_dense_control()
    halt_u = active_tech.register(1, has_reset=True)

    m = Module("rv32i_dense_front_end")
    fetch = _place_norm(m, fetch_u, (0, 0, 0), "fetch")
    _, f_hi = fetch.bounds()
    # South-align immgen and control with fetch's ir_latch and pc_dp so inst/imm/control
    # buses stay short regardless of IROM depth (16..256+ words).
    probe_tmp = Module("_ig_probe")
    ig_lo_p, ig_hi_p = probe_tmp.place(immgen_u, rot_cw=1, name="_ig").bounds()
    ig_d = ig_hi_p.z - ig_lo_p.z + 1
    ig_z = max(0, f_hi.z + 1 - ig_d)
    ctrl_b = ctrl_u.bounds()
    assert ctrl_b is not None
    ctrl_d = ctrl_b[1].z - ctrl_b[0].z + 1
    ctrl_z = max(0, f_hi.z + 1 - ctrl_d - 22)

    # Rotate immgen 90 deg CW so inst_hi faces North, imm_fmt faces East (toward control),
    # and imm[0..31] exits straight South along X aligned with pc_dp and execute.immediate!
    immgen = _place_norm(m, immgen_u, (36, f_hi.y + gap_y, ig_z), "immgen", rot_cw=1)
    ctrl = _place_norm(m, ctrl_u, (f_hi.x + gap_x, 0, ctrl_z), "control")
    c_lo, c_hi = ctrl.bounds()
    halt = _place_norm(m, halt_u, (c_lo.x + 8, 4, c_hi.z + 10), "halt_reg")

    # Tie halt_reg.d[0] = 1 via a redstone block directly behind the input repeater.
    halt_d0 = MacroPin.from_bus(halt, "d", m)[0]
    m.set_block(halt_d0.pos.offset(halt_d0.signal_dir.opposite), Block.redstone_block(), net="halt_const_1")
    if halt_d0.cell_net is not None:
        m.allow_net_coupling("halt_const_1", halt_d0.cell_net)

    # South-face panels aligned 1:1 with immgen.imm (pitch 4 in X) and pc_dp.
    ig_out = MacroPin.from_bus(immgen, "imm", m)
    south_pad = 12 if spacious else 10
    z_south = max(f_hi.z, immgen.bounds()[1].z, halt.bounds()[1].z) + south_pad
    imm_step_x = ig_out[1].pos.x - ig_out[0].pos.x
    imm_out = _make_panel(
        m,
        count=32,
        origin=Vec3(ig_out[0].pos.x, ig_out[0].pos.y, z_south),
        step=Vec3(imm_step_x, 0, 0),
        facing=Direction.SOUTH,
        prefix="fe_imm_out",
    )
    inst_dp = _make_panel(
        m,
        count=18,
        origin=Vec3(36, 18, z_south),
        step=Vec3(2, 0, 0),
        facing=Direction.SOUTH,
        prefix="fe_inst_dp",
    )
    pc_out = _extend_south_bus(m, MacroPin.from_bus(fetch, "pc", m), z_south, "fe_pc_out")
    pc4_out = _extend_south_bus(m, MacroPin.from_bus(fetch, "pc_plus4", m), z_south, "fe_pc4_out")

    rst_pos = Vec3(c_lo.x + 2, 1, z_south)
    m.set_block(rst_pos.down(), Block.glass())
    m.set_block(rst_pos, Block.repeater(Direction.NORTH, delay=1), net="fe_rst_in")
    rst_pin = MacroPin(rst_pos, Direction.NORTH, "fe_rst_in")

    cclk_pos = Vec3(c_lo.x - 4, 12, z_south)
    m.set_block(cclk_pos.down(), Block.glass())
    m.set_block(cclk_pos, Block.repeater(Direction.NORTH, delay=1), net="fe_cclk_in")
    cclk_pin = MacroPin(cclk_pos, Direction.NORTH, "fe_cclk_in")

    halt_out_pos = Vec3(halt.bounds()[0].x + 2, 1, z_south)
    m.set_block(halt_out_pos.down(), Block.glass())
    m.set_block(halt_out_pos, Block.repeater(Direction.SOUTH, delay=1), net="fe_halted_out")
    halted_pin = MacroPin(halt_out_pos, Direction.SOUTH, "fe_halted_out")

    inst = MacroPin.from_bus(fetch, "inst", m)
    ig_in = MacroPin.from_bus(immgen, "inst_hi", m)
    ig_fmt = MacroPin.from_bus(immgen, "imm_fmt", m)
    f_imm = MacroPin.from_bus(fetch, "imm", m)
    c_op5 = MacroPin.from_bus(ctrl, "opcode5", m)
    c_f3 = MacroPin.from_bus(ctrl, "funct3", m)
    c_fmt = MacroPin.from_bus(ctrl, "imm_fmt", m)
    c_npc = MacroPin.from_bus(ctrl, "next_pc_sel", m)
    f_npc = MacroPin.from_bus(fetch, "npc_sel", m)

    nets: list[MacroNet] = []
    for bit in range(2, 32):
        sinks: list[MacroPin] = []
        if 2 <= bit <= 6:
            sinks.append(c_op5[bit - 2])
        if 7 <= bit <= 31:
            sinks.append(ig_in[bit - 7])
        if 7 <= bit <= 24:
            sinks.append(inst_dp[bit - 7])
        if 12 <= bit <= 14:
            sinks.append(c_f3[bit - 12])
        if bit == 30:
            sinks.append(MacroPin.from_port(ctrl, "inst30", m))
        if sinks:
            nets.append(MacroNet(f"inst_{bit}", inst[bit], sinks))

    for bit in range(32):
        nets.append(MacroNet(f"imm_{bit}", ig_out[bit], [f_imm[bit], imm_out[bit]]))
    for i in range(3):
        nets.append(MacroNet(f"imm_fmt_{i}", c_fmt[i], [ig_fmt[i]]))
    for i in range(2):
        nets.append(MacroNet(f"npc_sel_{i}", c_npc[i], [f_npc[i]]))
    nets.extend(
        [
            MacroNet("pc_we", MacroPin.from_port(ctrl, "pc_we", m), [MacroPin.from_port(fetch, "pc_we", m)]),
            MacroNet("halt_we", MacroPin.from_port(ctrl, "halt_set", m), [MacroPin.from_port(halt, "we", m)]),
            MacroNet(
                "halted_fb",
                MacroPin.from_bus(halt, "q", m)[0],
                [MacroPin.from_port(ctrl, "halted_in", m), halted_pin],
            ),
            MacroNet(
                "fe_rst",
                rst_pin,
                [
                    MacroPin.from_port(fetch, "rst", m),
                    MacroPin.from_port(ctrl, "rst", m),
                    MacroPin.from_port(halt, "rst", m),
                ],
            ),
            MacroNet(
                "fe_commit_clk",
                cclk_pin,
                [MacroPin.from_port(fetch, "commit_clk", m), MacroPin.from_port(halt, "clk", m)],
                allow_torch_vias=False,
            ),
        ]
    )

    in_ports = (
        ("clk", MacroPin.from_port(fetch, "clk", m)),
        ("rst", rst_pin),
        ("commit_clk", cclk_pin),
        ("alu_zero", MacroPin.from_port(ctrl, "alu_zero", m)),
        ("alu_res0", MacroPin.from_port(ctrl, "alu_res0", m)),
        ("mem_halt_set", MacroPin.from_port(ctrl, "mem_halt_set", m)),
    )
    out_ports = (
        ("npc_locked", MacroPin.from_port(fetch, "npc_locked", m)),
        ("halted", halted_pin),
        ("rf_we", MacroPin.from_port(ctrl, "rf_we", m)),
        ("store_enable", MacroPin.from_port(ctrl, "store_enable", m)),
        ("alu_b_sel", MacroPin.from_port(ctrl, "alu_b_sel", m)),
    )
    in_buses = (("jalr_target", MacroPin.from_bus(fetch, "jalr_target", m)),)
    out_buses = (
        ("pc", pc_out),
        ("pc_plus4", pc4_out),
        ("imm", imm_out),
        ("rd", inst_dp[0:5]),
        ("funct3", inst_dp[5:8]),
        ("rs1", inst_dp[8:13]),
        ("rs2", inst_dp[13:18]),
        ("alu_a_sel", MacroPin.from_bus(ctrl, "alu_a_sel", m)),
        ("wb_sel", MacroPin.from_bus(ctrl, "wb_sel", m)),
        ("alu_op", MacroPin.from_bus(ctrl, "alu_op", m)),
    )

    keepout = io_keepout(
        input_pins=[(p.pos, p.signal_dir) for _, p in in_ports]
        + [(p.pos, p.signal_dir) for _, bs in in_buses for p in bs],
        output_pins=[(p.pos, p.signal_dir) for _, p in out_ports]
        + [(p.pos, p.signal_dir) for _, bs in out_buses for p in bs],
    )
    margins = ((6, 5, 6, 3), (8, 6, 8, 4)) if spacious else ((4, 4, 4, 2), (6, 5, 6, 3))
    flow = run_macro_flow(
        m,
        nets,
        keepout=keepout,
        config=MacroFlowConfig.fast(margin_schedule=margins, max_iters=55, max_expansions=220_000),
    )
    if not flow.success:
        raise RuntimeError(f"RV32I dense front-end routing failed: {flow}")

    routed = flow.module
    for name, pin in in_ports:
        routed.add_port(name, pin.pos, PortDirection.INPUT, signal_dir=pin.signal_dir)
    for name, pin in out_ports:
        routed.add_port(name, pin.pos, PortDirection.OUTPUT, signal_dir=pin.signal_dir)
    for name, pins in in_buses:
        routed.add_bus(name, [p.pos for p in pins], PortDirection.INPUT, signal_dirs=[p.signal_dir for p in pins])
    for name, pins in out_buses:
        routed.add_bus(name, [p.pos for p in pins], PortDirection.OUTPUT, signal_dirs=[p.signal_dir for p in pins])
    return routed


__all__ = ["build_rv32i_dense_front_end"]
