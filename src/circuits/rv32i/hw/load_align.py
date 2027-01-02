"""Compact 3D vertical bit-slice RV32I LoadAlign module (LB, LBU, LH, LHU, LW)."""

from __future__ import annotations

from functools import lru_cache

from circuits.lib.memory.dense_binary_rom import build_dense_binary_rom
from circuits.rv32i.hw.slice_mux import (
    SliceGate,
    SliceShift,
    build_vertical_gate_and_merge,
    build_vertical_input_stage,
)
from circuits.stdcells.library import build_default_stdcell_library
from rsceda.eda.compiler import compile_netlist_3d
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.eda.netlist import Netlist
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


@lru_cache(maxsize=1)
def _build_b1_gate_macro() -> Module:
    """Synthesize the 3-cell halfword/word byte-1 enable combiner."""
    lib = build_default_stdcell_library()
    nl = Netlist("la_b1_gate")
    [is_lhh] = nl.add_input("is_lhh", 1)
    [is_lw] = nl.add_input("is_lw", 1)
    [bo_lt2] = nl.add_input("bo_lt2", 1)
    [bo_ge2] = nl.add_input("bo_ge2", 1)
    lh_lo = nl.gate("AND2", a=is_lhh, b=bo_lt2, name="lh_lo")
    b1_lo = nl.gate("OR2", a=is_lw, b=lh_lo, name="b1_lo")
    b1_hi = nl.gate("AND2", a=is_lhh, b=bo_ge2, name="b1_hi")
    nl.add_output("b1_lo", b1_lo)
    nl.add_output("b1_hi", b1_hi)
    return compile_netlist_3d(
        nl, lib, box=(9, 6, 6), io_layout="free_4face", tighten=False, optimize_glass=False
    ).module


def _attach_load_ctrl_decoder(
    m: Module,
    *,
    en_col_xs: list[int],
    x_comp: int,
) -> tuple[Vec3, ...]:
    """Attach dense binary ROMs + 3-cell combiner North of z = -5 driving enables and sign disables."""
    bo_words = [(1 << bo) | ((1 << 4) if bo < 2 else (1 << 5)) for bo in range(4)]
    f3_words = []
    for f3 in range(8):
        bits = 0
        if f3 in (1, 5):
            bits |= 1 << 0  # is_lhh
        if f3 == 2:
            bits |= 1 << 1  # is_lw
        if f3 != 0:
            bits |= 1 << 2  # dis_lb
        if f3 != 1:
            bits |= 1 << 3  # dis_lh
        f3_words.append(bits)

    bo_unit = build_dense_binary_rom(bo_words, 6, banks=1)
    f3_unit = build_dense_binary_rom(f3_words, 4, banks=2)
    gate_unit = _build_b1_gate_macro()

    bo_b = bo_unit.bounds()
    f3_b = f3_unit.bounds()
    g_b = gate_unit.bounds()
    assert bo_b is not None and f3_b is not None and g_b is not None

    x0 = en_col_xs[0] - 2
    sub = Module("la_ctrl_decoder")
    z_rom_south = -14
    bo_rom = sub.place(bo_unit, at=(2 - bo_b[0].x, 0, z_rom_south - bo_b[1].z), name="bo_rom")
    _, bo_hi = bo_rom.bounds()
    gate = sub.place(gate_unit, at=(bo_hi.x + 4 - g_b[0].x, 2, z_rom_south - g_b[1].z), name="b1_gate")
    _, g_hi = gate.bounds()
    f3_rom = sub.place(f3_unit, at=(g_hi.x + 4 - f3_b[0].x, 2, z_rom_south - f3_b[1].z), name="f3_rom")

    bo_data = MacroPin.from_bus(bo_rom, "data", sub)
    f3_data = MacroPin.from_bus(f3_rom, "data", sub)
    raw_ctrl_sinks = MacroPin.from_bus(bo_rom, "addr", sub) + MacroPin.from_bus(f3_rom, "addr", sub)

    # Expose a clean pitch-2 SOUTH-facing input panel North of both ROMs so callers avoid pitch-1 congestion.
    z_panel = min(bo_rom.bounds()[0].z, f3_rom.bounds()[0].z) - 5
    panel_x0 = bo_rom.bounds()[0].x + 2
    ctrl_pins: list[MacroPin] = []
    panel_nets: list[MacroNet] = []
    for i, sink in enumerate(raw_ctrl_sinks):
        px = panel_x0 + 2 * i
        pnet = f"ctrl_in_{i}"
        sub.set_block((px, 0, z_panel), Block.glass())
        sub.set_block((px, 1, z_panel), Block.repeater(Direction.SOUTH, delay=1), net=pnet)
        src = MacroPin(Vec3(px, 1, z_panel), Direction.SOUTH, pnet)
        ctrl_pins.append(src)
        panel_nets.append(MacroNet(pnet, src, [sink]))

    sinks: list[MacroPin] = []
    for r, xr in enumerate(en_col_xs):
        lx = xr - x0
        out_net = f"en_{r}"
        sub.set_block((lx, 0, -5), Block.solid(), allow_shared_solid=True)
        sub.set_block((lx, 1, -5), Block.repeater(Direction.SOUTH, delay=1), net=out_net)
        sinks.append(MacroPin(Vec3(lx, 1, -5), Direction.SOUTH, out_net))

    # Sign-extension disable entry repeaters at z = -5 feeding straight South into _wire_sign_extension.
    dis_specs = ((x_comp - x0, 5, "dis_lb"), (x_comp + 2 - x0, 7, "dis_lh"))
    dis_sinks: list[MacroPin] = []
    for lx, ly, dnet in dis_specs:
        sub.set_block((lx, ly - 1, -5), Block.glass())
        sub.set_block((lx, ly, -5), Block.repeater(Direction.SOUTH, delay=1), net=dnet)
        dis_sinks.append(MacroPin(Vec3(lx, ly, -5), Direction.SOUTH, dnet))

    nets = panel_nets + [
        MacroNet(f"bo_{r}", bo_data[r], [sinks[r]]) for r in range(4)
    ] + [
        MacroNet("bo_lt2", bo_data[4], [MacroPin.from_port(gate, "bo_lt2", sub)]),
        MacroNet("bo_ge2", bo_data[5], [MacroPin.from_port(gate, "bo_ge2", sub)]),
        MacroNet("is_lhh", f3_data[0], [MacroPin.from_port(gate, "is_lhh", sub)]),
        MacroNet("is_lw", f3_data[1], [MacroPin.from_port(gate, "is_lw", sub), sinks[6]]),
        MacroNet("b1_lo", MacroPin.from_port(gate, "b1_lo", sub), [sinks[4]]),
        MacroNet("b1_hi", MacroPin.from_port(gate, "b1_hi", sub), [sinks[5]]),
        MacroNet("dis_lb", f3_data[2], [dis_sinks[0]]),
        MacroNet("dis_lh", f3_data[3], [dis_sinks[1]]),
    ]

    sub_lo, sub_hi = sub.bounds()
    keepout = io_keepout(
        input_pins=[(p.pos, p.signal_dir) for p in ctrl_pins],
        output_pins=[(p.pos, p.signal_dir) for p in (*sinks, *dis_sinks)],
    )
    pin_voxels = {p.pos for p in (*sinks, *dis_sinks)} | {p.pos.down() for p in (*sinks, *dis_sinks)}
    for x in range(sub_lo.x - 4, sub_hi.x + 5):
        for y in range(-2, sub_hi.y + 5):
            for z in (-5, -4, -3, -2):
                v = Vec3(x, y, z)
                if v not in pin_voxels:
                    keepout.add(v)

    flow = run_macro_flow(
        sub,
        nets,
        keepout=keepout,
        config=MacroFlowConfig.fast(
            margin_schedule=((2, 2, 2, 1), (3, 3, 3, 2)),
            max_iters=50,
            max_expansions=90_000,
        ),
    )
    if not flow.success:
        raise RuntimeError(f"LoadAlign dense control routing failed: {flow}")

    routed = flow.module
    routed.add_bus("ctrl", [p.pos for p in ctrl_pins], PortDirection.INPUT, signal_dir=Direction.SOUTH)
    inst = m.place(routed, at=(x0, 0, 0), name="la_ctrl")
    for r in range(len(en_col_xs)):
        m.allow_net_coupling(f"la_ctrl.en_{r}", f"la_en_{r}")
    m.allow_net_coupling("la_ctrl.dis_lb", "la_dis_lb")
    m.allow_net_coupling("la_ctrl.dis_lh", "la_dis_lh")
    return inst.bus_positions("ctrl")


def _wire_sign_extension(m: Module, *, x_mid: int) -> list[Vec3]:
    """Attach y=5 sign-extension comparators (data[7]&is_lb, data[15]&is_lh) and y=4 OR spine."""
    x_comp = x_mid + 2
    x_ext = x_mid + 7
    x_tap = x_ext + 2
    x_final = x_tap + 2

    # 1. Run dis_lb on y=5 at x_comp and dis_lh on y=7 at x_comp + 2 from z = -4 South to comparators.
    for net_dis, y_run, x_lane, z_comp in (
        ("la_dis_lb", 5, x_comp, 7 * 4 + 2),
        ("la_dis_lh", 7, x_comp + 2, 15 * 4 + 2),
    ):
        route_straight(
            m,
            (x_lane, y_run, -4),
            Direction.SOUTH,
            (z_comp - 2) - (-4),
            support=Block.glass(),
            repeater_interval=9,
            dust_since_refresh=1,
            net=net_dis,
        )
        if y_run == 7:
            m.set_block((x_comp + 2, 6, z_comp - 2), Block.solid(), net=net_dis, allow_overwrite=True)
            m.set_block((x_comp + 1, 5, z_comp - 2), Block.solid(), net=net_dis)
            m.set_block((x_comp + 1, 6, z_comp - 2), Block.dust(), net=net_dis)
            m.set_block((x_comp, 4, z_comp - 2), Block.glass())
            m.set_block((x_comp, 5, z_comp - 2), Block.dust(), net=net_dis)
        m.set_block((x_comp, 4, z_comp - 1), Block.glass())
        m.set_block((x_comp, 5, z_comp - 1), Block.repeater(Direction.SOUTH, delay=1), net=net_dis)

    # 2. Lift data[7] (z=28) -> (x_mid, 5, 30) and data[15] (z=60) -> (x_mid, 5, 62), gate at x_comp.
    for bit_k, net_dis, net_src, net_out in (
        (7, "la_dis_lb", "la_sign7", "la_ext_lo"),
        (15, "la_dis_lh", "la_sign15", "la_ext_lh"),
    ):
        zk = bit_k * 4
        zt = zk + 2
        m.set_block((x_mid, 0, zk + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x_mid, 1, zk + 1), Block.repeater(Direction.SOUTH, delay=1), net=net_src)
        m.allow_net_coupling(f"la_out_{bit_k}", net_src)
        m.set_block((x_mid, 0, zt), Block.solid(), allow_shared_solid=True)
        m.set_block((x_mid, 1, zt), Block.solid(), net=net_src)
        for yt in (2, 4):
            m.set_block((x_mid, yt, zt), Block.torch(Direction.DOWN), net=net_src)
            m.set_block((x_mid, yt + 1, zt), Block.solid(), net=net_src)
        m.set_block((x_mid + 1, 4, zt), Block.glass())
        m.set_block((x_mid + 1, 5, zt), Block.repeater(Direction.EAST, delay=1), net=net_src)
        m.set_block((x_comp, 4, zt), Block.glass())
        m.set_block(
            (x_comp, 5, zt),
            Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
            net=net_out,
        )
        m.allow_net_coupling(net_src, net_out)
        m.allow_net_coupling(net_dis, net_out)
        m.set_block((x_comp + 1, 4, zt), Block.glass())
        m.set_block((x_comp + 1, 5, zt), Block.repeater(Direction.EAST, delay=1), net=net_out)
        m.set_block((x_comp + 2, 4, zt), Block.solid(), net=net_out)
        m.set_block((x_comp + 2, 5, zt), Block.dust(), net=net_out)
        m.set_block((x_comp + 3, 3, zt), Block.glass())
        m.set_block((x_comp + 3, 4, zt), Block.dust(), net=net_out)
        m.set_block((x_ext - 1, 3, zt), Block.glass())
        m.set_block((x_ext - 1, 4, zt), Block.repeater(Direction.EAST, delay=1), net=net_out)

    # 3. Single Southbound y=4 spine at x_ext: z=30..60 carries ext_lo, z=61 diode, z=62..122 carries ext_hi.
    m.allow_net_coupling("la_ext_lo", "la_ext_hi")
    m.allow_net_coupling("la_ext_lh", "la_ext_hi")
    drop_zs_lo = {k * 4 - 2 for k in range(8, 16)}
    drop_zs_hi = {k * 4 - 2 for k in range(16, 32)}
    dist = 0
    for z in range(30, 61):
        if z in drop_zs_lo:
            m.set_block((x_ext, 3, z), Block.solid(), net="la_ext_lo")
            m.set_block((x_ext, 4, z), Block.dust(), net="la_ext_lo")
            dist += 1
        elif dist >= 8:
            m.set_block((x_ext, 3, z), Block.glass())
            m.set_block((x_ext, 4, z), Block.repeater(Direction.SOUTH, delay=1), net="la_ext_lo")
            dist = 0
        else:
            m.set_block((x_ext, 3, z), Block.glass())
            m.set_block((x_ext, 4, z), Block.dust(), net="la_ext_lo")
            dist += 1
    m.set_block((x_ext, 3, 61), Block.glass())
    m.set_block((x_ext, 4, 61), Block.repeater(Direction.SOUTH, delay=1), net="la_ext_lo")
    dist = 0
    for z in range(62, 123):
        if z in drop_zs_hi:
            m.set_block((x_ext, 3, z), Block.solid(), net="la_ext_hi")
            m.set_block((x_ext, 4, z), Block.dust(), net="la_ext_hi")
            dist += 1
        elif dist >= 8 and z < 122:
            m.set_block((x_ext, 3, z), Block.glass())
            m.set_block((x_ext, 4, z), Block.repeater(Direction.SOUTH, delay=1), net="la_ext_hi")
            dist = 0
        else:
            m.set_block((x_ext, 3, z), Block.glass())
            m.set_block((x_ext, 4, z), Block.dust(), net="la_ext_hi")
            dist += 1

    # 4. Extend all 32 data outputs East to x_final and drop ext_lo / ext_hi into k = 8..31.
    out_positions: list[Vec3] = []
    for k in range(32):
        zk = k * 4
        out_net = f"la_out_{k}"
        for x in range(x_mid + 1, x_final + 1):
            m.set_block((x, 0, zk), Block.solid(), allow_shared_solid=True)
            if x == x_mid + 2:
                m.set_block((x, 1, zk), Block.repeater(Direction.EAST, delay=1), net=out_net)
            else:
                m.set_block((x, 1, zk), Block.dust(), net=out_net)
        if k >= 8:
            ext_net = "la_ext_lo" if k < 16 else "la_ext_hi"
            zd = zk - 2
            m.set_block((x_ext + 1, 2, zd), Block.solid(), net=ext_net)
            m.set_block((x_ext + 1, 3, zd), Block.dust(), net=ext_net)
            m.set_block((x_tap, 0, zd), Block.solid(), allow_shared_solid=True)
            m.set_block((x_tap, 1, zd), Block.solid(), net=ext_net)
            m.set_block((x_tap, 2, zd), Block.dust(), net=ext_net)
            m.set_block((x_tap, 0, zk - 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x_tap, 1, zk - 1), Block.repeater(Direction.SOUTH, delay=1), net=ext_net)
            m.allow_net_coupling(ext_net, out_net)
        out_positions.append(Vec3(x_final, 1, zk))
    return out_positions


@lru_cache(maxsize=1)
def build_rv32i_load_align() -> Module:
    """Build compact 3D 32-bit LoadAlign implementing LB, LBU, LH, LHU, and LW.

    Inputs:
    - ``raw`` (32-bit bus, ``signal_dir=EAST``): raw little-endian 32-bit word
    - ``ctrl`` (5-bit bus, ``signal_dir=SOUTH``): ``{funct3[2:0], byte_off[1:0]}``

    Output:
    - ``data`` (32-bit bus, ``signal_dir=EAST``): aligned and sign/zero-extended 32-bit word
    """
    m = Module("rv32i_load_align")

    shifts: list[SliceShift] = []
    for b in range(8):
        shifts.append(SliceShift(1, 8 + b, (b,), f"la_sh1_{b}"))
        shifts.append(SliceShift(2, 16 + b, (b,), f"la_sh2_{b}"))
        shifts.append(SliceShift(3, 24 + b, (b, 8 + b), f"la_sh3_{b}"))

    in_pos, f_nets, x_shift_end = build_vertical_input_stage(
        m,
        input_slices=list(range(32)),
        floor0_slices=set(range(32)),
        shifts=shifts,
        prefix="la",
        pitch=4,
    )

    gates: list[SliceGate] = []
    for b in range(8):
        gates.append(SliceGate(0, b, f_nets[(0, b)], 0))
        gates.append(SliceGate(1, b, f_nets[(1, b)], 1))
        gates.append(SliceGate(2, b, f_nets[(2, b)], 2))
        gates.append(SliceGate(3, b, f_nets[(3, b)], 3))
    for b in range(8):
        gates.append(SliceGate(0, 8 + b, f_nets[(0, 8 + b)], 4))
        gates.append(SliceGate(3, 8 + b, f_nets[(3, 8 + b)], 5))
    for b in range(16):
        gates.append(SliceGate(0, 16 + b, f_nets[(0, 16 + b)], 6))

    en_col_xs, _, x_mid = build_vertical_gate_and_merge(
        m,
        x_in=x_shift_end,
        num_slices=32,
        gates=gates,
        num_dis_cols=7,
        prefix="la",
        pitch=4,
    )

    ctrl_pos = _attach_load_ctrl_decoder(m, en_col_xs=en_col_xs, x_comp=x_mid + 2)
    out_positions = _wire_sign_extension(m, x_mid=x_mid)
    m.add_bus("raw", in_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("ctrl", ctrl_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("data", out_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
