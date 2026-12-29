"""East flag/compare generators and West control-bus wiring for the 2-wide sliced ALU."""

from __future__ import annotations

from circuits.lib.sliced.adder import place_3wide_xor_ha
from circuits.lib.sliced.shifter_perm import place_1x1_riser
from rsceda.hdl.module import Module
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def route_wire_x(
    m: Module, *, y: int, z: int, x0: int, x1: int, net: str, floor: Block | None = None
) -> None:
    """Route a straight horizontal X wire at ``(y, z)`` from ``x0`` to ``x1`` (inclusive)."""
    fl = floor if floor is not None else (Block.solid() if y <= 0 else Block.glass())
    step = 1 if x1 >= x0 else -1
    hdir = Direction.EAST if step > 0 else Direction.WEST
    dist = 0
    x = x0
    while True:
        m.set_block((x, y - 1, z), fl, allow_shared_solid=True)
        if x != x0 and x != x1 and dist >= 10:
            m.set_block((x, y, z), Block.repeater(hdir, delay=1), net=net)
            dist = 0
        else:
            m.set_block((x, y, z), Block.dust(), net=net)
            dist += 1
        if x == x1:
            break
        x += step


def route_wire_z(
    m: Module, *, x: int, y: int, z0: int, z1: int, net: str, floor: Block | None = None
) -> None:
    """Route a straight horizontal Z wire at ``(x, y)`` from ``z0`` to ``z1`` (inclusive)."""
    fl = floor if floor is not None else (Block.solid() if y <= 0 else Block.glass())
    step = 1 if z1 >= z0 else -1
    zdir = Direction.SOUTH if step > 0 else Direction.NORTH
    dist = 0
    z = z0
    while True:
        m.set_block((x, y - 1, z), fl, allow_shared_solid=True)
        if z != z0 and z != z1 and dist >= 10:
            m.set_block((x, y, z), Block.repeater(zdir, delay=1), net=net)
            dist = 0
        else:
            m.set_block((x, y, z), Block.dust(), net=net)
            dist += 1
        if z == z1:
            break
        z += step


def place_east_flags(
    m: Module,
    *,
    width: int,
    z_core: int,
) -> tuple[Vec3, Vec3, Vec3, Vec3]:
    """Build East flag/compare logic (``cout``, ``overflow``, ``slt_val``, ``sltu_val``)."""
    x_e = 2 * width + 2
    z_c = z_core + 26  # 56
    z_p = z_core + 25  # 55
    z_cm = z_core + 27  # 57
    z_xor = z_core + 34  # 64

    cout_net = "alu_cout"
    ovf_net = "alu_ovf"
    p_net = "alu_pmsb"
    cm_net = "alu_cmsb"
    slt_net = "alu_slt_raw"
    sltu_net = "alu_sltu_raw"
    m.allow_net_coupling(f"core.c_{width}", cout_net)
    m.allow_net_coupling(f"core.ha{width - 1}_p", p_net)
    m.allow_net_coupling(f"core.c_{width - 1}", cm_net)
    m.allow_net_coupling(cout_net, sltu_net)

    route_wire_x(m, y=8, z=z_c, x0=x_e + 1, x1=x_e + 10, net=cout_net)
    m.set_block((x_e + 11, 7, z_c), Block.glass())
    m.set_block((x_e + 11, 8, z_c), Block.repeater(Direction.EAST, delay=1), net=cout_net)

    # sltu_val = ~cout -> lift 8->12->14 -> run West along z_c + 8 (= 64) at y = 14
    m.set_block((x_e + 2, 7, z_c + 1), Block.glass())
    m.set_block((x_e + 2, 8, z_c + 1), Block.repeater(Direction.SOUTH, delay=1), net=cout_net)
    m.set_block((x_e + 2, 8, z_c + 2), Block.solid(), net=cout_net)
    m.set_block((x_e + 2, 7, z_c + 3), Block.glass())
    m.set_block((x_e + 2, 8, z_c + 3), Block.torch(Direction.NORTH), net=sltu_net)
    m.set_block((x_e + 2, 7, z_c + 4), Block.glass())
    m.set_block((x_e + 2, 8, z_c + 4), Block.repeater(Direction.SOUTH, delay=1), net=sltu_net)
    place_1x1_riser(m, x=x_e + 2, z=z_c + 5, y_bot=8, y_top=12, net=sltu_net)
    m.set_block((x_e + 2, 11, z_c + 6), Block.glass())
    m.set_block((x_e + 2, 12, z_c + 6), Block.dust(), net=sltu_net)
    m.set_block((x_e + 2, 12, z_c + 7), Block.glass())
    m.set_block((x_e + 2, 13, z_c + 7), Block.dust(), net=sltu_net)
    m.set_block((x_e + 2, 13, z_c + 8), Block.glass())
    m.set_block((x_e + 2, 14, z_c + 8), Block.dust(), net=sltu_net)
    m.set_block((x_e + 1, 13, z_c + 8), Block.glass())
    m.set_block((x_e + 1, 14, z_c + 8), Block.repeater(Direction.WEST, delay=1), net=sltu_net)
    route_wire_x(m, y=14, z=z_c + 8, x0=x_e, x1=-2, net=sltu_net)

    # cout branches into overflow XOR (y=10) and slt XOR (y=4)
    m.set_block((x_e + 6, 7, z_c + 1), Block.glass())
    m.set_block((x_e + 6, 8, z_c + 1), Block.dust(), net=cout_net)
    m.set_block((x_e + 6, 8, z_c + 2), Block.glass())
    m.set_block((x_e + 6, 9, z_c + 2), Block.dust(), net=cout_net)
    m.set_block((x_e + 6, 9, z_c + 3), Block.glass())
    m.set_block((x_e + 6, 10, z_c + 3), Block.dust(), net=cout_net)
    m.set_block((x_e + 6, 9, z_c + 4), Block.glass())
    m.set_block((x_e + 6, 10, z_c + 4), Block.repeater(Direction.SOUTH, delay=1), net=cout_net)
    route_wire_z(m, x=x_e + 6, y=10, z0=z_c + 5, z1=z_xor - 1, net=cout_net)

    m.set_block((x_e + 8, 7, z_c + 1), Block.glass())
    m.set_block((x_e + 8, 8, z_c + 1), Block.repeater(Direction.SOUTH, delay=1), net=cout_net)
    for s in range(4):
        m.set_block((x_e + 8, 7 - s, z_c + 2 + s), Block.solid(), net=cout_net, allow_shared_solid=True)
        m.set_block((x_e + 8, 8 - s, z_c + 2 + s), Block.dust(), net=cout_net)
    m.set_block((x_e + 8, 3, z_c + 6), Block.glass())
    m.set_block((x_e + 8, 4, z_c + 6), Block.dust(), net=cout_net)
    route_wire_z(m, x=x_e + 8, y=4, z0=z_c + 7, z1=z_xor - 1, net=cout_net)
    route_wire_x(m, y=4, z=z_xor - 1, x0=x_e + 7, x1=x_e + 6, net=cout_net)

    route_wire_x(m, y=10, z=z_cm, x0=x_e + 1, x1=x_e + 4, net=cm_net)
    route_wire_z(m, x=x_e + 4, y=10, z0=z_cm + 1, z1=z_xor - 1, net=cm_net)
    route_wire_x(m, y=4, z=z_p, x0=x_e + 1, x1=x_e + 4, net=p_net)
    route_wire_z(m, x=x_e + 4, y=4, z0=z_p + 1, z1=z_xor - 1, net=p_net)

    xo_ovf = place_3wide_xor_ha(
        m, x=x_e + 4, y_f=10, z0=z_xor, a_net=cm_net, b_net=cout_net, prefix="ovf", with_and_nxor=False
    )
    place_3wide_xor_ha(
        m, x=x_e + 4, y_f=4, z0=z_xor, a_net=p_net, b_net=cout_net, prefix="slt", with_and_nxor=False
    )
    m.allow_net_coupling("ovf_p", ovf_net)
    m.allow_net_coupling("slt_p", slt_net)

    z_xo = xo_ovf["xor"].z  # 73
    m.set_block((x_e + 4, 9, z_xo + 1), Block.glass())
    m.set_block((x_e + 4, 10, z_xo + 1), Block.dust(), net=ovf_net)
    route_wire_x(m, y=10, z=z_xo + 1, x0=x_e + 5, x1=x_e + 10, net=ovf_net)
    m.set_block((x_e + 11, 9, z_xo + 1), Block.glass())
    m.set_block((x_e + 11, 10, z_xo + 1), Block.repeater(Direction.EAST, delay=1), net=ovf_net)

    m.set_block((x_e + 4, 3, z_xo + 1), Block.glass())
    m.set_block((x_e + 4, 4, z_xo + 1), Block.repeater(Direction.SOUTH, delay=1), net=slt_net)
    m.set_block((x_e + 4, 3, z_xo + 2), Block.glass())
    m.set_block((x_e + 4, 4, z_xo + 2), Block.repeater(Direction.SOUTH, delay=1), net=slt_net)
    place_1x1_riser(m, x=x_e + 4, z=z_xo + 3, y_bot=4, y_top=12, net=slt_net)
    m.set_block((x_e + 4, 11, z_xo + 4), Block.glass())
    m.set_block((x_e + 4, 12, z_xo + 4), Block.dust(), net=slt_net)
    m.set_block((x_e + 4, 12, z_xo + 5), Block.glass())
    m.set_block((x_e + 4, 13, z_xo + 5), Block.dust(), net=slt_net)
    m.set_block((x_e + 4, 13, z_xo + 6), Block.glass())
    m.set_block((x_e + 4, 14, z_xo + 6), Block.dust(), net=slt_net)
    m.set_block((x_e + 3, 13, z_xo + 6), Block.glass())
    m.set_block((x_e + 3, 14, z_xo + 6), Block.repeater(Direction.WEST, delay=1), net=slt_net)
    route_wire_x(m, y=14, z=z_xo + 6, x0=x_e + 2, x1=-2, net=slt_net)

    return (
        Vec3(x_e + 11, 8, z_c),
        Vec3(x_e + 11, 10, z_xo + 1),
        Vec3(-2, 14, z_xo + 6),
        Vec3(-2, 14, z_c + 8),
    )


def wire_alu_controls(
    m: Module,
    *,
    width: int,
    ctrl,
    core,
    sh,
    en_s_pin: Vec3,
    en_g_pin: Vec3,
    en_sh_pin: Vec3 | None,
    slt_w_pos: Vec3,
    sltu_w_pos: Vec3,
    z_merge: int,
) -> None:
    """Connect the 9 West ALU control PLA outputs to every datapath stage cleanly."""
    x_c = ctrl.port("is_sub").pos.x

    # (1) is_sub -> core.cin (-1, 8, 56) AND muxb.sel (-5, 0, 16)
    p_sub = ctrl.port("is_sub").pos
    sub_net = "ctrl.is_sub"
    m.allow_net_coupling(sub_net, "core.c_0")
    m.allow_net_coupling(sub_net, "muxb.sel_in")
    m.set_block((x_c + 1, 6, p_sub.z), Block.glass())
    m.set_block((x_c + 1, 7, p_sub.z), Block.dust(), net=sub_net)
    m.set_block((x_c + 1, 7, p_sub.z + 1), Block.glass())
    m.set_block((x_c + 1, 8, p_sub.z + 1), Block.dust(), net=sub_net)
    route_wire_x(m, y=8, z=p_sub.z + 1, x0=x_c + 2, x1=-2, net=sub_net)
    x_sub_n = -11
    m.set_block((x_sub_n, 7, p_sub.z), Block.glass())
    m.set_block((x_sub_n, 8, p_sub.z), Block.repeater(Direction.NORTH, delay=1), net=sub_net)
    route_wire_z(m, x=x_sub_n, y=8, z0=p_sub.z - 1, z1=26, net=sub_net)
    m.set_block((x_sub_n, 7, 25), Block.glass())
    m.set_block((x_sub_n, 8, 25), Block.repeater(Direction.NORTH, delay=1), net=sub_net)
    for s in range(8):
        m.set_block((x_sub_n, 7 - s, 24 - s), Block.solid(), net=sub_net, allow_shared_solid=True)
        m.set_block((x_sub_n, 8 - s, 24 - s), Block.dust(), net=sub_net)
    route_wire_x(m, y=0, z=16, x0=x_sub_n, x1=-6, net=sub_net)

    # (2) en_carry -> core.en_carry (-1, 7, 70)
    p_ec = ctrl.port("en_carry").pos
    ec_net = "ctrl.en_carry"
    m.allow_net_coupling(ec_net, "core.en_carry_rail")
    route_wire_x(m, y=7, z=p_ec.z, x0=x_c + 1, x1=-3, net=ec_net)
    m.set_block((-3, 6, p_ec.z + 1), Block.glass())
    m.set_block((-3, 7, p_ec.z + 1), Block.repeater(Direction.SOUTH, delay=1), net=ec_net)
    route_wire_z(m, x=-3, y=7, z0=p_ec.z + 2, z1=core.port("en_carry").pos.z, net=ec_net)
    m.set_block((-2, 6, core.port("en_carry").pos.z), Block.glass())
    m.set_block((-2, 7, core.port("en_carry").pos.z), Block.dust(), net=ec_net)

    # (3) en_s -> en_s_pin (-1, -3, z_merge + 1)
    p_es = ctrl.port("en_s").pos
    es_net = "ctrl.en_s"
    m.allow_net_coupling(es_net, "alu_en_s")
    route_wire_x(m, y=7, z=p_es.z, x0=x_c + 1, x1=-5, net=es_net)
    z_es_drop = en_s_pin.z - 10
    m.set_block((-5, 6, p_es.z + 1), Block.glass())
    m.set_block((-5, 7, p_es.z + 1), Block.repeater(Direction.SOUTH, delay=1), net=es_net)
    route_wire_z(m, x=-5, y=7, z0=p_es.z + 2, z1=z_es_drop - 2, net=es_net)
    m.set_block((-5, 6, z_es_drop - 1), Block.glass())
    m.set_block((-5, 7, z_es_drop - 1), Block.repeater(Direction.SOUTH, delay=1), net=es_net)
    for s in range(10):
        m.set_block((-5, 6 - s, z_es_drop + s), Block.solid(), net=es_net, allow_shared_solid=True)
        m.set_block((-5, 7 - s, z_es_drop + s), Block.dust(), net=es_net)
    route_wire_x(m, y=-3, z=en_s_pin.z, x0=-5, x1=-2, net=es_net)

    # (4) en_g -> en_g_pin (-1, 2, z_merge + 3)
    p_eg = ctrl.port("en_g").pos
    eg_net = "ctrl.en_g"
    m.allow_net_coupling(eg_net, "alu_en_g")
    route_wire_x(m, y=7, z=p_eg.z, x0=x_c + 1, x1=-7, net=eg_net)
    z_eg_drop = en_g_pin.z - 5
    m.set_block((-7, 6, p_eg.z + 1), Block.glass())
    m.set_block((-7, 7, p_eg.z + 1), Block.repeater(Direction.SOUTH, delay=1), net=eg_net)
    route_wire_z(m, x=-7, y=7, z0=p_eg.z + 2, z1=z_eg_drop - 2, net=eg_net)
    m.set_block((-7, 6, z_eg_drop - 1), Block.glass())
    m.set_block((-7, 7, z_eg_drop - 1), Block.repeater(Direction.SOUTH, delay=1), net=eg_net)
    for s in range(5):
        m.set_block((-7, 6 - s, z_eg_drop + s), Block.solid(), net=eg_net, allow_shared_solid=True)
        m.set_block((-7, 7 - s, z_eg_drop + s), Block.dust(), net=eg_net)
    route_wire_x(m, y=2, z=en_g_pin.z, x0=-7, x1=-2, net=eg_net)

    # (5) en_shift -> en_sh_pin (-1, 10, z_merge + 3)
    if en_sh_pin is not None:
        p_esh = ctrl.port("en_shift").pos
        esh_net = "ctrl.en_shift"
        m.allow_net_coupling(esh_net, "alu_en_sh")
        route_wire_x(m, y=7, z=p_esh.z, x0=x_c + 1, x1=-9, net=esh_net)
        for s in range(1, 4):
            m.set_block((-9, 6 + s, p_esh.z + s), Block.glass())
            m.set_block((-9, 7 + s, p_esh.z + s), Block.dust(), net=esh_net)
        m.set_block((-9, 9, p_esh.z + 4), Block.glass())
        m.set_block((-9, 10, p_esh.z + 4), Block.repeater(Direction.SOUTH, delay=1), net=esh_net)
        route_wire_z(m, x=-9, y=10, z0=p_esh.z + 5, z1=en_sh_pin.z, net=esh_net)
        m.set_block((-8, 9, en_sh_pin.z), Block.glass())
        m.set_block((-8, 10, en_sh_pin.z), Block.repeater(Direction.EAST, delay=1), net=esh_net)
        route_wire_x(m, y=10, z=en_sh_pin.z, x0=-7, x1=-2, net=esh_net)

    # (6) cmp_bit = (en_slt & slt_val) | (en_sltu & sltu_val) on y = 14 -> drops to (-1, 0, z_merge + 18) -> res_0
    #     - en_sltu (~en_sltu) approaches COMP(-4, 14, 64) from NORTH (z = 62 -> 63) -> zero crossing!
    #     - en_slt  (~en_slt)  crosses OVER x=-6 on y = 16 at z = 82, drops 16->14 along x=-4 (z=82->80) -> REP(N)(79)!
    m.allow_net_coupling("alu_cmp_bit", "res_0")

    # (6a) en_sltu -> (-4, 14, 64) from North
    p_sltu = ctrl.port("en_sltu").pos
    m.allow_net_coupling("ctrl.en_sltu", "alu_nen_sltu")
    m.allow_net_coupling("alu_sltu_raw", "alu_cmp_sltu")
    m.allow_net_coupling("alu_nen_sltu", "alu_cmp_sltu")
    m.allow_net_coupling("alu_cmp_sltu", "alu_cmp_bit")
    route_wire_x(m, y=7, z=p_sltu.z, x0=x_c + 1, x1=-15, net="ctrl.en_sltu")
    m.set_block((-14, 6, p_sltu.z), Block.glass())
    m.set_block((-14, 7, p_sltu.z), Block.repeater(Direction.EAST, delay=1), net="ctrl.en_sltu")
    m.set_block((-13, 7, p_sltu.z), Block.solid(), net="ctrl.en_sltu")
    m.set_block((-13, 8, p_sltu.z), Block.torch(Direction.DOWN), net="alu_nen_sltu")
    m.set_block((-13, 9, p_sltu.z), Block.solid(), net="alu_nen_sltu")
    m.set_block((-13, 10, p_sltu.z), Block.dust(), net="alu_nen_sltu")
    m.set_block((-13, 9, p_sltu.z + 1), Block.glass())
    m.set_block((-13, 10, p_sltu.z + 1), Block.repeater(Direction.SOUTH, delay=1), net="alu_nen_sltu")
    z_tw_u = p_sltu.z + 2
    place_1x1_riser(m, x=-13, z=z_tw_u, y_bot=10, y_top=14, net="alu_nen_sltu")
    z_gu = sltu_w_pos.z  # 64
    m.set_block((-13, 13, z_tw_u - 1), Block.glass())
    m.set_block((-13, 14, z_tw_u - 1), Block.repeater(Direction.NORTH, delay=1), net="alu_nen_sltu")
    route_wire_z(m, x=-13, y=14, z0=z_tw_u - 2, z1=z_gu - 2, net="alu_nen_sltu")
    m.set_block((-12, 13, z_gu - 2), Block.glass())
    m.set_block((-12, 14, z_gu - 2), Block.repeater(Direction.EAST, delay=1), net="alu_nen_sltu")
    route_wire_x(m, y=14, z=z_gu - 2, x0=-11, x1=-4, net="alu_nen_sltu")
    m.set_block((-4, 13, z_gu - 1), Block.glass())
    m.set_block((-4, 14, z_gu - 1), Block.repeater(Direction.SOUTH, delay=1), net="alu_nen_sltu")
    m.set_block((-3, 13, z_gu), Block.glass())
    m.set_block((-3, 14, z_gu), Block.repeater(Direction.WEST, delay=1), net="alu_sltu_raw")
    m.set_block((-4, 13, z_gu), Block.glass())
    m.set_block((-4, 14, z_gu), Block.comparator(Direction.WEST, ComparatorMode.SUBTRACT), net="alu_cmp_sltu")
    m.set_block((-5, 13, z_gu), Block.glass())
    m.set_block((-5, 14, z_gu), Block.repeater(Direction.WEST, delay=1), net="alu_cmp_sltu")

    # (6b) en_slt -> bridges OVER x=-6 on y = 16 at z = 82, drops 16->14 along x=-4 into COMP(-4, 14, 78) from South!
    p_slt = ctrl.port("en_slt").pos
    m.allow_net_coupling("ctrl.en_slt", "alu_nen_slt")
    m.allow_net_coupling("alu_slt_raw", "alu_cmp_slt")
    m.allow_net_coupling("alu_nen_slt", "alu_cmp_slt")
    m.allow_net_coupling("alu_cmp_slt", "alu_cmp_bit")
    route_wire_x(m, y=7, z=p_slt.z, x0=x_c + 1, x1=-13, net="ctrl.en_slt")
    m.set_block((-12, 6, p_slt.z), Block.glass())
    m.set_block((-12, 7, p_slt.z), Block.repeater(Direction.EAST, delay=1), net="ctrl.en_slt")
    m.set_block((-11, 7, p_slt.z), Block.solid(), net="ctrl.en_slt")
    m.set_block((-11, 8, p_slt.z), Block.torch(Direction.DOWN), net="alu_nen_slt")
    m.set_block((-11, 9, p_slt.z), Block.solid(), net="alu_nen_slt")
    m.set_block((-11, 10, p_slt.z), Block.dust(), net="alu_nen_slt")
    m.set_block((-11, 9, p_slt.z + 1), Block.glass())
    m.set_block((-11, 10, p_slt.z + 1), Block.repeater(Direction.SOUTH, delay=1), net="alu_nen_slt")
    z_tw_s = p_slt.z + 2  # 72
    place_1x1_riser(m, x=-11, z=z_tw_s, y_bot=10, y_top=14, net="alu_nen_slt")
    m.set_block((-11, 13, z_tw_s + 1), Block.glass())
    m.set_block((-11, 14, z_tw_s + 1), Block.dust(), net="alu_nen_slt")
    m.set_block((-11, 14, z_tw_s + 2), Block.glass())
    m.set_block((-11, 15, z_tw_s + 2), Block.dust(), net="alu_nen_slt")
    m.set_block((-11, 15, z_tw_s + 3), Block.glass())
    m.set_block((-11, 16, z_tw_s + 3), Block.dust(), net="alu_nen_slt")
    z_gs = slt_w_pos.z  # 79
    z_br = z_gs + 4  # 83
    route_wire_z(m, x=-11, y=16, z0=z_tw_s + 4, z1=z_br, net="alu_nen_slt")
    m.set_block((-10, 15, z_br), Block.glass())
    m.set_block((-10, 16, z_br), Block.repeater(Direction.EAST, delay=1), net="alu_nen_slt")
    route_wire_x(m, y=16, z=z_br, x0=-9, x1=-5, net="alu_nen_slt")
    # Drop 16 -> 14 going North along x = -4 (z = 82 -> 81 -> 80) -> REP(N)(-4, 14, 79) -> COMP(-4, 14, 78)
    m.set_block((-4, 15, z_br), Block.solid(), net="alu_nen_slt", allow_shared_solid=True)
    m.set_block((-4, 16, z_br), Block.dust(), net="alu_nen_slt")
    m.set_block((-4, 14, z_br - 1), Block.solid(), net="alu_nen_slt", allow_shared_solid=True)
    m.set_block((-4, 15, z_br - 1), Block.dust(), net="alu_nen_slt")
    m.set_block((-4, 13, z_br - 2), Block.glass())
    m.set_block((-4, 14, z_br - 2), Block.dust(), net="alu_nen_slt")
    m.set_block((-4, 13, z_gs + 1), Block.glass())
    m.set_block((-4, 14, z_gs + 1), Block.repeater(Direction.NORTH, delay=1), net="alu_nen_slt")
    m.set_block((-3, 13, z_gs), Block.glass())
    m.set_block((-3, 14, z_gs), Block.repeater(Direction.WEST, delay=1), net="alu_slt_raw")
    m.set_block((-4, 13, z_gs), Block.glass())
    m.set_block((-4, 14, z_gs), Block.comparator(Direction.WEST, ComparatorMode.SUBTRACT), net="alu_cmp_slt")
    m.set_block((-5, 13, z_gs), Block.glass())
    m.set_block((-5, 14, z_gs), Block.repeater(Direction.WEST, delay=1), net="alu_cmp_slt")

    # Wire-OR along x = -6 on y = 14 -> drop 14->12 -> East to x=-2 -> drop 12->0 -> res_0
    route_wire_z(m, x=-6, y=14, z0=z_gu, z1=z_merge + 2, net="alu_cmp_bit")
    m.set_block((-6, 13, z_merge + 3), Block.glass())
    m.set_block((-6, 14, z_merge + 3), Block.repeater(Direction.SOUTH, delay=1), net="alu_cmp_bit")
    for s in range(2):
        m.set_block((-6, 13 - s, z_merge + 4 + s), Block.solid(), net="alu_cmp_bit", allow_shared_solid=True)
        m.set_block((-6, 14 - s, z_merge + 4 + s), Block.dust(), net="alu_cmp_bit")
    m.set_block((-6, 11, z_merge + 6), Block.glass())
    m.set_block((-6, 12, z_merge + 6), Block.dust(), net="alu_cmp_bit")
    route_wire_x(m, y=12, z=z_merge + 6, x0=-5, x1=-4, net="alu_cmp_bit")
    m.set_block((-3, 11, z_merge + 6), Block.glass())
    m.set_block((-3, 12, z_merge + 6), Block.repeater(Direction.EAST, delay=1), net="alu_cmp_bit")
    for s in range(12):
        sy = 12 - s
        sz = (z_merge + 6) + s
        m.set_block((-2, sy - 1, sz), Block.solid(), net="alu_cmp_bit", allow_shared_solid=True)
        m.set_block((-2, sy, sz), Block.dust(), net="alu_cmp_bit")
    m.set_block((-2, -1, z_merge + 18), Block.solid(), allow_shared_solid=True)
    m.set_block((-2, 0, z_merge + 18), Block.dust(), net="alu_cmp_bit")
    m.set_block((-1, -1, z_merge + 18), Block.solid(), allow_shared_solid=True)
    m.set_block((-1, 0, z_merge + 18), Block.repeater(Direction.EAST, delay=1), net="alu_cmp_bit")

    # (7) Shifter controls sh_right and sh_arith
    if sh is not None:
        p_sr = ctrl.port("sh_right").pos
        sr_net = "ctrl.sh_right"
        m.allow_net_coupling(sr_net, "sh.is_right_spine")
        route_wire_x(m, y=7, z=p_sr.z, x0=x_c + 1, x1=-16, net=sr_net)
        m.set_block((-15, 7, p_sr.z), Block.glass())
        m.set_block((-15, 8, p_sr.z), Block.dust(), net=sr_net)
        m.set_block((-15, 7, p_sr.z + 1), Block.glass())
        m.set_block((-15, 8, p_sr.z + 1), Block.repeater(Direction.SOUTH, delay=1), net=sr_net)
        z_sr_tw = p_sr.z + 2
        place_1x1_riser(m, x=-15, z=z_sr_tw, y_bot=8, y_top=24, net=sr_net)
        m.set_block((-15, 23, z_sr_tw - 1), Block.glass())
        m.set_block((-15, 24, z_sr_tw - 1), Block.repeater(Direction.NORTH, delay=1), net=sr_net)
        p_sh_ir = sh.port("is_right").pos
        route_wire_z(m, x=-15, y=24, z0=z_sr_tw - 2, z1=p_sh_ir.z - 1, net=sr_net)
        m.set_block((-14, 23, p_sh_ir.z - 1), Block.glass())
        m.set_block((-14, 24, p_sh_ir.z - 1), Block.repeater(Direction.EAST, delay=1), net=sr_net)
        route_wire_x(m, y=24, z=p_sh_ir.z - 1, x0=-13, x1=p_sh_ir.x, net=sr_net)

        p_sa = ctrl.port("sh_arith").pos
        sa_net = "ctrl.sh_arith"
        m.allow_net_coupling(sa_net, "sh.is_arith_in")
        route_wire_x(m, y=7, z=p_sa.z, x0=x_c + 1, x1=-16, net=sa_net)
        for zz in (p_sa.z + 1, p_sa.z + 2, p_sa.z + 3, p_sa.z + 4):
            m.set_block((-16, 6, zz), Block.glass())
            m.set_block((-16, 7, zz), Block.dust(), net=sa_net)
        m.set_block((-15, 7, p_sa.z + 4), Block.glass())
        m.set_block((-15, 8, p_sa.z + 4), Block.dust(), net=sa_net)
        m.set_block((-15, 7, p_sa.z + 5), Block.glass())
        m.set_block((-15, 8, p_sa.z + 5), Block.repeater(Direction.SOUTH, delay=1), net=sa_net)
        z_sa = p_sa.z + 6  # 85 (clears sh_right tower at 78 and alu_nen_slt bridge at 83!)
        place_1x1_riser(m, x=-15, z=z_sa, y_bot=8, y_top=16, net=sa_net)
        m.set_block((-14, 15, z_sa), Block.glass())
        m.set_block((-14, 16, z_sa), Block.repeater(Direction.EAST, delay=1), net=sa_net)
        m.set_block((-13, 15, z_sa), Block.glass())
        m.set_block((-13, 16, z_sa), Block.dust(), net=sa_net)
        m.set_block((-12, 16, z_sa), Block.glass())
        m.set_block((-12, 17, z_sa), Block.dust(), net=sa_net)
        m.set_block((-11, 17, z_sa), Block.glass())
        m.set_block((-11, 18, z_sa), Block.dust(), net=sa_net)
        x_sa_e = 2 * width + 10
        route_wire_x(m, y=18, z=z_sa, x0=-10, x1=x_sa_e - 4, net=sa_net)
        m.set_block((x_sa_e - 3, 18, z_sa), Block.glass())
        m.set_block((x_sa_e - 3, 19, z_sa), Block.dust(), net=sa_net)
        m.set_block((x_sa_e - 2, 19, z_sa), Block.glass())
        m.set_block((x_sa_e - 2, 20, z_sa), Block.dust(), net=sa_net)
        m.set_block((x_sa_e - 1, 19, z_sa), Block.glass())
        m.set_block((x_sa_e - 1, 20, z_sa), Block.repeater(Direction.EAST, delay=1), net=sa_net)
        place_1x1_riser(m, x=x_sa_e, z=z_sa, y_bot=20, y_top=36, net=sa_net)
        m.set_block((x_sa_e, 35, z_sa - 1), Block.glass())
        m.set_block((x_sa_e, 36, z_sa - 1), Block.repeater(Direction.NORTH, delay=1), net=sa_net)
        m.set_block((x_sa_e, 35, z_sa - 2), Block.glass())
        m.set_block((x_sa_e, 36, z_sa - 2), Block.dust(), net=sa_net)
        m.set_block((x_sa_e, 36, z_sa - 3), Block.glass())
        m.set_block((x_sa_e, 37, z_sa - 3), Block.dust(), net=sa_net)
        m.set_block((x_sa_e, 37, z_sa - 4), Block.glass())
        m.set_block((x_sa_e, 38, z_sa - 4), Block.dust(), net=sa_net)
        p_sh_ia = sh.port("is_arith").pos
        route_wire_z(m, x=x_sa_e, y=38, z0=z_sa - 5, z1=p_sh_ia.z, net=sa_net)
        m.set_block((x_sa_e - 1, 37, p_sh_ia.z), Block.glass())
        m.set_block((x_sa_e - 1, 38, p_sh_ia.z), Block.repeater(Direction.WEST, delay=1), net=sa_net)
        route_wire_x(m, y=38, z=p_sh_ia.z, x0=x_sa_e - 2, x1=p_sh_ia.x + 1, net=sa_net)


__all__ = ["place_east_flags", "route_wire_x", "route_wire_z", "wire_alu_controls"]
