"""2-wide (col_pitch=2) pure-binary bit-sliced RV32I 10-operation ALU."""

from __future__ import annotations

from circuits.lib.sliced.alu_core import build_sliced_alu_core, build_sliced_alu_ctrl
from circuits.lib.sliced.alu_wiring import (
    place_east_flags,
    route_wire_x,
    route_wire_z,
    wire_alu_controls,
)
from circuits.lib.sliced.mux import build_sliced_mux2, place_2wide_gate_rail
from circuits.lib.sliced.shifter import build_sliced_shifter
from circuits.lib.sliced.shifter_perm import place_1x1_riser
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def build_sliced_alu(width: int, *, include_shifter: bool = True) -> Module:
    """Build a 2-wide (col_pitch=2) pure-binary bit-sliced RV32I 10-operation ALU.

    External ports match ``build_alu`` / ``build_compact_3d_alu``:
    - ``a`` (``width``-bit INPUT, ``(2*i, 4, 0)``, ``signal_dir=SOUTH``)
    - ``b`` (``width``-bit INPUT, ``(2*i, 0, 0)``, ``signal_dir=SOUTH``)
    - ``op`` (4-bit INPUT on West face, ``signal_dir=EAST``)
    - ``result`` (``width``-bit OUTPUT, ``(2*i, 0, z_out)``, ``signal_dir=SOUTH``)
    - ``zero``, ``cout``, ``overflow``, ``negative`` (1-bit OUTPUT flags)
    """
    if width < 4 or (width & (width - 1)) != 0:
        raise ValueError("width must be a power of two >= 4")

    m = Module(f"sliced_alu_{width}")
    z_muxb = 16
    z_core = 30
    y_sh = 24
    z_sh = 8

    mux_b = m.place(build_sliced_mux2(width), at=(0, 0, z_muxb), name="muxb")
    core = m.place(build_sliced_alu_core(width), at=(0, 0, z_core), name="core")
    sh = (
        m.place(build_sliced_shifter(width), at=(0, y_sh, z_sh), name="sh")
        if include_shifter
        else None
    )

    shamt_bits = width.bit_length() - 1
    x_ctrl = -48
    z_ctrl = 40
    ctrl = m.place(build_sliced_alu_ctrl(), at=(x_ctrl, 0, z_ctrl), name="ctrl")

    a_pos: list[Vec3] = []
    b_pos: list[Vec3] = []
    tap_zs = (
        {z for k in range(shamt_bits) for z in (2 + 2 * k, 3 + 2 * k)}
        if include_shifter
        else set()
    )

    for i in range(width):
        x = 2 * i
        anet = f"a_{i}"
        bnet = f"b_{i}"
        nbnet = f"nb_{i}"
        a_pos.append(Vec3(x, 4, 0))
        b_pos.append(Vec3(x, 0, 0))
        m.allow_net_coupling(anet, f"core.a_{i}")
        m.allow_net_coupling(bnet, f"muxb.a_{i}")
        m.allow_net_coupling(bnet, nbnet)
        m.allow_net_coupling(nbnet, f"muxb.b_{i}")
        m.allow_net_coupling(f"muxb.y_{i}", f"core.b_{i}")
        if include_shifter:
            m.allow_net_coupling(anet, f"sh.a_{i}")

        # a[i]: REP(S)(z=0) -> SOLID(x,4,1)+DUST(x,5,1) -> climb 5->8 (z=2..4) -> optional tower to shifter -> drop 8->4
        m.set_block((x, 3, 0), Block.glass())
        m.set_block((x, 4, 0), Block.repeater(Direction.SOUTH, delay=1), net=anet)
        m.set_block((x, 4, 1), Block.solid(), net=anet)
        m.set_block((x, 5, 1), Block.dust(), net=anet)
        for s in (2, 3, 4):
            m.set_block((x, 3 + s, s), Block.glass())
            m.set_block((x, 4 + s, s), Block.dust(), net=anet)
        m.set_block((x, 7, 5), Block.glass())
        m.set_block((x, 8, 5), Block.repeater(Direction.SOUTH, delay=1), net=anet)
        if include_shifter:
            place_1x1_riser(m, x=x, z=6, y_bot=8, y_top=y_sh, net=anet)
            m.set_block((x, y_sh - 1, 7), Block.glass())
            m.set_block((x, y_sh, 7), Block.repeater(Direction.SOUTH, delay=1), net=anet)
            m.set_block((x, 7, 7), Block.glass())
            m.set_block((x, 8, 7), Block.repeater(Direction.SOUTH, delay=1), net=anet)
        else:
            for zz in (6, 7):
                m.set_block((x, 7, zz), Block.glass())
                m.set_block((x, 8, zz), Block.dust(), net=anet)
        dist = 0
        for zz in range(8, 26):
            m.set_block((x, 7, zz), Block.glass())
            if dist >= 10 and zz < 25:
                m.set_block((x, 8, zz), Block.repeater(Direction.SOUTH, delay=1), net=anet)
                dist = 0
            else:
                m.set_block((x, 8, zz), Block.dust(), net=anet)
                dist += 1
        for s in range(4):
            m.set_block((x, 7 - s, 26 + s), Block.solid(), net=anet, allow_shared_solid=True)
            m.set_block((x, 8 - s, 26 + s), Block.dust(), net=anet)

        # b[i]: straight b to muxb.a (z=16) & ~b via TORCH(DOWN) to muxb.b (y=4, z=16)
        m.set_block((x, -1, 0), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 0), Block.repeater(Direction.SOUTH, delay=1), net=bnet)
        m.set_block((x, 0, 1), Block.solid(), net=bnet)
        b_tap_z = (2 + 2 * i) if (include_shifter and i < shamt_bits) else -1
        for zz in range(2, z_muxb):
            m.set_block((x, -1, zz), Block.glass() if zz >= 4 else Block.solid(), allow_shared_solid=True)
            if zz == b_tap_z:
                m.set_block((x, 0, zz), Block.dust(), net=bnet)
            elif zz == 2 or zz in tap_zs or zz == 13:
                m.set_block((x, 0, zz), Block.repeater(Direction.SOUTH, delay=1), net=bnet)
            else:
                m.set_block((x, 0, zz), Block.dust(), net=bnet)
        m.set_block((x, 1, 1), Block.torch(Direction.DOWN), net=nbnet)
        m.set_block((x, 2, 1), Block.solid(), net=nbnet)
        m.set_block((x, 1, 2), Block.glass())
        m.set_block((x, 2, 2), Block.dust(), net=nbnet)
        m.set_block((x, 2, 3), Block.glass())
        m.set_block((x, 3, 3), Block.dust(), net=nbnet)
        m.set_block((x, 3, 4), Block.glass())
        m.set_block((x, 4, 4), Block.dust(), net=nbnet)
        for zz in range(5, z_muxb):
            m.set_block((x, 3, zz), Block.glass())
            if zz == 11:
                m.set_block((x, 4, zz), Block.repeater(Direction.SOUTH, delay=1), net=nbnet)
            else:
                m.set_block((x, 4, zz), Block.dust(), net=nbnet)

        for zz in (28, 29):
            m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, zz), Block.dust(), net=f"muxb.y_{i}")

    if sh is not None:
        sh_pins = sh.bus("shamt").positions
        for k in range(shamt_bits):
            xk = 2 * k
            z_tap = 2 + 2 * k
            snet = f"shamt_tap_{k}"
            m.allow_net_coupling(f"b_{k}", snet)
            m.allow_net_coupling(snet, f"sh.shamt_{k}")
            m.set_block((xk + 1, -1, z_tap), Block.solid(), net=snet, allow_shared_solid=True)
            m.set_block((xk + 1, 0, z_tap), Block.dust(), net=snet)
            for s in range(3):
                m.set_block((xk + 1, -2 - s, z_tap + 1 + s), Block.solid(), net=snet, allow_shared_solid=True)
                m.set_block((xk + 1, -1 - s, z_tap + 1 + s), Block.dust(), net=snet)
            z_w = z_tap + 3
            x_col = -16 - 3 * k
            route_wire_x(m, y=-3, z=z_w, x0=xk, x1=x_col + 1, net=snet)
            m.set_block((x_col, -3, z_w), Block.glass())
            m.set_block((x_col, -2, z_w), Block.dust(), net=snet)
            m.set_block((x_col - 1, -3, z_w), Block.glass())
            m.set_block((x_col - 1, -2, z_w), Block.repeater(Direction.WEST, delay=1), net=snet)
            x_tw = x_col - 2
            place_1x1_riser(m, x=x_tw, z=z_w, y_bot=-2, y_top=y_sh + 2, net=snet)
            zt_sh = sh_pins[k].z
            m.set_block((x_tw, y_sh + 1, z_w + 1), Block.glass())
            m.set_block((x_tw, y_sh + 2, z_w + 1), Block.repeater(Direction.SOUTH, delay=1), net=snet)
            route_wire_z(m, x=x_tw, y=y_sh + 2, z0=z_w + 2, z1=zt_sh, net=snet)
            m.set_block((x_tw + 1, y_sh + 1, zt_sh), Block.glass())
            m.set_block((x_tw + 1, y_sh + 2, zt_sh), Block.repeater(Direction.EAST, delay=1), net=snet)
            route_wire_x(m, y=y_sh + 2, z=zt_sh, x0=x_tw + 2, x1=sh_pins[k].x - 1, net=snet)

    z_core_out = z_core + 71  # 101
    if sh is not None:
        z_sh_out = sh.bus("y").positions[0].z
        z_merge = max(z_core_out + 4, z_sh_out + 14)
    else:
        z_sh_out = 0
        z_merge = z_core_out + 4

    cout_pos, ovf_pos, slt_w_pos, sltu_w_pos = place_east_flags(m, width=width, z_core=z_core)

    en_s_pin = place_2wide_gate_rail(
        m, width=width, y_gate=0, z_gate=z_merge + 2, x_start=-1, rail_net="alu_en_s", gate_net="alu_nens"
    )
    en_g_pin = place_2wide_gate_rail(
        m, width=width, y_gate=5, z_gate=z_merge + 4, x_start=-1, rail_net="alu_en_g", gate_net="alu_neng"
    )
    en_sh_pin = (
        place_2wide_gate_rail(
            m,
            width=width,
            y_gate=13,
            z_gate=z_merge + 4,
            x_start=-1,
            rail_net="alu_en_sh",
            gate_net="alu_nensh",
        )
        if sh is not None
        else None
    )

    z_res = z_merge + 20
    res_pos: list[Vec3] = []
    for i in range(width):
        x = 2 * i
        snet = f"core.sum{i}_p"
        gnet = f"core.ha{i}_g"
        rnet = f"res_{i}"
        m.allow_net_coupling(snet, rnet)
        m.allow_net_coupling(gnet, rnet)
        m.allow_net_coupling("alu_nens", rnet)
        m.allow_net_coupling("alu_neng", rnet)

        route_wire_z(m, x=x, y=0, z0=z_core_out + 1, z1=z_merge, net=snet)
        m.set_block((x, -1, z_merge + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_merge + 1), Block.repeater(Direction.SOUTH, delay=1), net=snet)
        m.set_block((x, -1, z_merge + 2), Block.glass())
        m.set_block((x, 0, z_merge + 2), Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT), net=rnet)
        m.set_block((x, -1, z_merge + 3), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_merge + 3), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
        for zz in range(z_merge + 4, z_merge + 8):
            m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, zz), Block.dust(), net=rnet)
        m.set_block((x, -1, z_merge + 8), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_merge + 8), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
        for zz in range(z_merge + 10, z_merge + 16):
            m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, zz), Block.dust(), net=rnet)
        m.set_block((x, -1, z_merge + 16), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_merge + 16), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
        if sh is None:
            m.set_block((x, 0, z_merge + 17), Block.solid(), net=rnet, allow_shared_solid=True)
        m.set_block((x, -1, z_merge + 18), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_merge + 18), Block.dust(), net=rnet)
        m.set_block((x, -1, z_res - 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_res - 1), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
        m.set_block((x, 0, z_res), Block.solid(), net=rnet)
        m.set_block((x, -1, z_res + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_res + 1), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
        res_pos.append(Vec3(x, 0, z_res + 1))

        route_wire_z(m, x=x, y=4, z0=z_core_out + 1, z1=z_merge + 1, net=gnet)
        m.set_block((x, 4, z_merge + 2), Block.glass())
        m.set_block((x, 5, z_merge + 2), Block.dust(), net=gnet)
        m.set_block((x, 4, z_merge + 3), Block.glass())
        m.set_block((x, 5, z_merge + 3), Block.repeater(Direction.SOUTH, delay=1), net=gnet)
        m.set_block((x, 4, z_merge + 4), Block.glass())
        m.set_block((x, 5, z_merge + 4), Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT), net=rnet)
        for s in range(5):
            m.set_block((x, 4 - s, z_merge + 5 + s), Block.solid(), net=rnet, allow_shared_solid=True)
            m.set_block((x, 5 - s, z_merge + 5 + s), Block.dust(), net=rnet)

        if sh is not None:
            sh_net = f"sh.st{shamt_bits - 1}_y_{i}"
            m.allow_net_coupling(sh_net, rnet)
            m.allow_net_coupling("alu_nensh", rnet)
            for s in range(11):
                m.set_block((x, y_sh - 1 - s, z_sh_out + 1 + s), Block.solid(), net=sh_net, allow_shared_solid=True)
                m.set_block((x, y_sh - s, z_sh_out + 1 + s), Block.dust(), net=sh_net)
            m.set_block((x, 12, z_sh_out + 12), Block.glass())
            m.set_block((x, 13, z_sh_out + 12), Block.dust(), net=sh_net)
            m.set_block((x, 12, z_sh_out + 13), Block.glass())
            m.set_block((x, 13, z_sh_out + 13), Block.repeater(Direction.SOUTH, delay=1), net=sh_net)
            for zz in range(z_sh_out + 14, z_merge + 3):
                m.set_block((x, 12, zz), Block.glass())
                m.set_block((x, 13, zz), Block.dust(), net=sh_net)
            m.set_block((x, 12, z_merge + 3), Block.glass())
            m.set_block((x, 13, z_merge + 3), Block.repeater(Direction.SOUTH, delay=1), net=sh_net)
            m.set_block((x, 12, z_merge + 4), Block.glass())
            m.set_block((x, 13, z_merge + 4), Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT), net=rnet)
            for s in range(13):
                m.set_block((x, 12 - s, z_merge + 5 + s), Block.solid(), net=rnet, allow_shared_solid=True)
                m.set_block((x, 13 - s, z_merge + 5 + s), Block.dust(), net=rnet)

    # Zero flag (1-way glass diode NOR rail directly above SOLID(2*i, 0, z_res)) and negative flag
    z_nor = z_res + 1
    m.allow_net_coupling("alu_any_nz", "alu_zero")
    for i in range(width):
        x = 2 * i
        m.allow_net_coupling(f"res_{i}", "alu_any_nz")
        m.set_block((x, 1, z_res), Block.dust(), net=f"res_{i}")
        m.set_block((x, 1, z_nor), Block.glass())
        m.set_block((x, 2, z_nor), Block.dust(), net="alu_any_nz")
    dist = 0
    for xx in range(2 * (width - 1), -2, -1):
        if xx % 2 == 0 and xx >= 0:
            dist += 1
            continue
        m.set_block((xx, 1, z_nor), Block.glass())
        if dist >= 8 and xx > 0:
            m.set_block((xx, 2, z_nor), Block.repeater(Direction.WEST, delay=1), net="alu_any_nz")
            dist = 0
        else:
            m.set_block((xx, 2, z_nor), Block.dust(), net="alu_any_nz")
            dist += 1
    m.set_block((-2, 1, z_nor), Block.glass())
    m.set_block((-2, 2, z_nor), Block.repeater(Direction.WEST, delay=1), net="alu_any_nz")
    m.set_block((-3, 2, z_nor), Block.solid(), net="alu_any_nz")
    m.set_block((-4, 1, z_nor), Block.glass())
    m.set_block((-4, 2, z_nor), Block.torch(Direction.EAST), net="alu_zero")
    m.set_block((-5, 1, z_nor), Block.glass())
    m.set_block((-5, 2, z_nor), Block.repeater(Direction.WEST, delay=1), net="alu_zero")
    zero_pos = Vec3(-5, 2, z_nor)

    x_msb = 2 * (width - 1)
    m.set_block((x_msb + 1, -1, z_res), Block.solid(), allow_shared_solid=True)
    m.set_block((x_msb + 1, 0, z_res), Block.repeater(Direction.EAST, delay=1), net=f"res_{width - 1}")
    neg_pos = Vec3(x_msb + 1, 0, z_res)

    wire_alu_controls(
        m,
        width=width,
        ctrl=ctrl,
        core=core,
        sh=sh,
        en_s_pin=en_s_pin,
        en_g_pin=en_g_pin,
        en_sh_pin=en_sh_pin,
        slt_w_pos=slt_w_pos,
        sltu_w_pos=sltu_w_pos,
        z_merge=z_merge,
    )

    m.add_bus("a", a_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("b", b_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("op", ctrl.bus("op").positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("result", res_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("zero", zero_pos, PortDirection.OUTPUT, signal_dir=Direction.WEST)
    m.add_port("cout", cout_pos, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("overflow", ovf_pos, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("negative", neg_pos, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


__all__ = ["build_sliced_alu"]
