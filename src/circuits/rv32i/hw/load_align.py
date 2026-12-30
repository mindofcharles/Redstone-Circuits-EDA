"""Compact 3D vertical bit-slice RV32I LoadAlign module (LB, LBU, LH, LHU, LW)."""

from __future__ import annotations

from circuits.lib.common.gates import build_and_gate
from circuits.lib.legacy.memory import build_rom
from circuits.rv32i.hw.slice_mux import (
    SliceGate,
    SliceShift,
    build_vertical_gate_and_merge,
    build_vertical_input_stage,
)
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _lift_rom_bit_to_y1(m: Module, p: Vec3, src_net: str, net: str) -> Vec3:
    """Step a South-facing ROM data bit at y=0 up to y=1 at ``z = p.z + 3``."""
    m.set_block((p.x, -1, p.z + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((p.x, 0, p.z + 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
    m.allow_net_coupling(src_net, net)
    m.set_block((p.x, -1, p.z + 2), Block.solid(), allow_shared_solid=True)
    m.set_block((p.x, 0, p.z + 2), Block.dust(), net=net)
    m.set_block((p.x, 0, p.z + 3), Block.glass())
    m.set_block((p.x, 1, p.z + 3), Block.dust(), net=net)
    return Vec3(p.x, 1, p.z + 3)


def _jump_south_over_z14(
    m: Module,
    *,
    out_pos: Vec3,
    src_net: str,
    net: str,
    z_turn: int,
    target_x: int,
) -> None:
    """Jump AND gate output South over z=-14 on y=3, drop to y=1 at z_turn, and run West to target_x."""
    m.set_block((out_pos.x + 1, 0, out_pos.z), Block.solid(), allow_shared_solid=True)
    m.set_block((out_pos.x + 1, 1, out_pos.z), Block.repeater(Direction.EAST, delay=1), net=net)
    m.allow_net_coupling(src_net, net)
    jx = out_pos.x + 2
    m.set_block((jx, 0, out_pos.z), Block.solid(), allow_shared_solid=True)
    m.set_block((jx, 1, out_pos.z), Block.dust(), net=net)
    m.set_block((jx, 1, out_pos.z + 1), Block.glass())
    m.set_block((jx, 2, out_pos.z + 1), Block.dust(), net=net)
    for z in (-15, -14):
        m.set_block((jx, 2, z), Block.glass())
        m.set_block((jx, 3, z), Block.dust(), net=net)
    m.set_block((jx, 2, -13), Block.solid(), net=net)
    m.set_block((jx, 3, -13), Block.dust(), net=net)
    m.set_block((jx, 1, -12), Block.solid(), net=net)
    m.set_block((jx, 2, -12), Block.dust(), net=net)
    m.set_block((jx, 0, -11), Block.solid(), allow_shared_solid=True)
    m.set_block((jx, 1, -11), Block.dust(), net=net)
    if z_turn > -11:
        route_straight(m, (jx, 1, -10), Direction.SOUTH, z_turn - (-10), repeater_interval=9, dust_since_refresh=9, net=net)
    if jx > target_x:
        route_straight(m, (jx - 1, 1, z_turn), Direction.WEST, (jx - 1) - target_x, repeater_interval=9, dust_since_refresh=9, net=net)
    if -6 >= z_turn + 1:
        route_straight(m, (target_x, 1, z_turn + 1), Direction.SOUTH, -6 - (z_turn + 1), repeater_interval=9, dust_since_refresh=9, net=net)
    m.set_block((target_x, 0, -5), Block.solid(), allow_shared_solid=True)
    m.set_block((target_x, 1, -5), Block.repeater(Direction.SOUTH, delay=1), net=net)


def _wire_sign_extension(
    m: Module,
    *,
    x_mid: int,
    f3_data: tuple[Vec3, ...],
) -> list[Vec3]:
    """Attach y=5 sign-extension comparators (data[7]&is_lb, data[15]&is_lh) and y=4 OR spine."""
    x_comp = x_mid + 2
    x_ext = x_mid + 7
    x_tap = x_ext + 2
    x_final = x_tap + 2

    # 1. Route dis_lb (f3_data[2]) on y=5 and dis_lh (f3_data[3]) on y=7 (clears ext_lo at z=30, y=5!).
    for f3_bit, net_dis, y_run, z_turn, x_lane, z_comp in (
        (2, "la_dis_lb", 5, -12, x_comp, 7 * 4 + 2),
        (3, "la_dis_lh", 7, -8, x_comp + 2, 15 * 4 + 2),
    ):
        p = f3_data[f3_bit]
        m.set_block((p.x, -1, p.z + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((p.x, 0, p.z + 1), Block.repeater(Direction.SOUTH, delay=1), net=net_dis)
        m.allow_net_coupling(f"la_f3_rom.bit_{f3_bit}", net_dis)
        m.set_block((p.x, -1, p.z + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((p.x, 0, p.z + 2), Block.dust(), net=net_dis)
        for s in range(1, y_run + 1):
            m.set_block((p.x, s - 1, p.z + 2 + s), Block.glass())
            m.set_block((p.x, s, p.z + 2 + s), Block.dust(), net=net_dis)
        z_cur = p.z + 2 + y_run
        if z_turn > z_cur:
            route_straight(
                m,
                (p.x, y_run, z_cur + 1),
                Direction.SOUTH,
                z_turn - (z_cur + 1),
                support=Block.glass(),
                repeater_interval=9,
                dust_since_refresh=y_run + 1,
                net=net_dis,
            )
        if x_lane != p.x:
            step_dir = Direction.EAST if x_lane > p.x else Direction.WEST
            route_straight(
                m,
                (p.x + step_dir.dx, y_run, z_turn),
                step_dir,
                abs(x_lane - p.x) - 1,
                support=Block.glass(),
                repeater_interval=9,
                dust_since_refresh=9,
                net=net_dis,
            )
        route_straight(
            m,
            (x_lane, y_run, z_turn + 1),
            Direction.SOUTH,
            (z_comp - 2) - (z_turn + 1),
            support=Block.glass(),
            repeater_interval=9,
            dust_since_refresh=9,
            net=net_dis,
        )
        if y_run == 7:
            # Drop West -2 in Y from (x_comp + 2, 7, z_comp - 2) -> (x_comp + 1, 6) -> (x_comp, 5).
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

    # Active-HIGH enable columns (0..6):
    #   0..3: bo==0..3, 4: b1_lo, 5: b1_hi, 6: is_lw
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

    # Split 5-bit ctrl into 4-entry bo_rom (cols 0..5) and 8-entry f3_rom (bit0=is_lhh, bit1=is_lw, bit2=dis_lb, bit3=dis_lh).
    bo_words = [(1 << bo) | ((1 << 4) if bo < 2 else (1 << 5)) for bo in range(4)]
    bo_rom_unit = build_rom(bo_words, width=6, col_pitch=4)

    f3_words = []
    for f3 in range(8):
        bits = 0
        if f3 in (1, 5):
            bits |= 1 << 0  # is_lhh (West-most bit -> goes West without crossing is_lw!)
        if f3 == 2:
            bits |= 1 << 1  # is_lw
        if f3 != 0:
            bits |= 1 << 2  # dis_lb
        if f3 != 1:
            bits |= 1 << 3  # dis_lh
        f3_words.append(bits)
    f3_rom_unit = build_rom(f3_words, width=4, col_pitch=4)

    bo_b = bo_rom_unit.bounds()
    f3_b = f3_rom_unit.bounds()
    assert bo_b is not None and f3_b is not None
    tmp = Module("_t_la")
    bo_t = tmp.place(bo_rom_unit, at=(0, 0, 0), name="bo")
    bo_d0_x = bo_t.bus_positions("data")[0].x

    z_f3_out = -22
    f3_oz = z_f3_out - f3_b[1].z
    z_north_addr = f3_oz + f3_b[0].z
    bo_oz = z_north_addr - bo_b[0].z

    bo_ox = en_col_xs[0] - bo_d0_x
    bo_rom = m.place(bo_rom_unit, at=(bo_ox, 0, bo_oz), name="la_bo_rom")
    bo_hi_x = bo_ox + bo_b[1].x

    f3_ox = bo_hi_x + 4 - f3_b[0].x
    f3_rom = m.place(f3_rom_unit, at=(f3_ox, 0, f3_oz), name="la_f3_rom")

    bo_data = bo_rom.bus_positions("data")
    f3_data = f3_rom.bus_positions("data")

    # Columns 0..3 align straight South from bo_rom.data[0..3].
    for r in range(4):
        p = _lift_rom_bit_to_y1(m, bo_data[r], f"la_bo_rom.bit_{r}", f"la_en_{r}")
        if -6 >= p.z + 1:
            route_straight(m, (p.x, 1, p.z + 1), Direction.SOUTH, -6 - (p.z + 1), repeater_interval=9, net=f"la_en_{r}")
        m.set_block((p.x, 0, -5), Block.solid(), allow_shared_solid=True)
        m.set_block((p.x, 1, -5), Block.repeater(Direction.SOUTH, delay=1), net=f"la_en_{r}")

    # Two AND gates at z = -18..-16 for b1_lo = is_lw | (is_lhh & bo_lt2) and b1_hi = is_lhh & bo_ge2.
    x_and_lo = en_col_xs[4]
    x_and_hi = x_and_lo + 8
    and_lo = m.place(build_and_gate(), at=(x_and_lo, 0, -18), name="la_and_b1lo")
    and_hi = m.place(build_and_gate(), at=(x_and_hi, 0, -18), name="la_and_b1hi")

    p_lt2 = _lift_rom_bit_to_y1(m, bo_data[4], "la_bo_rom.bit_4", "la_bo_lt2")
    if -20 > p_lt2.z:
        route_straight(m, (p_lt2.x, 1, p_lt2.z + 1), Direction.SOUTH, (-20) - (p_lt2.z + 1), repeater_interval=9, net="la_bo_lt2")
    route_straight(m, (p_lt2.x - 1, 1, -20), Direction.WEST, (p_lt2.x - 1) - (x_and_lo - 1), repeater_interval=9, net="la_bo_lt2")
    route_straight(m, (x_and_lo - 1, 1, -19), Direction.SOUTH, 1, repeater_interval=9, net="la_bo_lt2")
    m.allow_net_coupling("la_bo_lt2", "la_and_b1lo.in_a")

    p_ge2 = _lift_rom_bit_to_y1(m, bo_data[5], "la_bo_rom.bit_5", "la_bo_ge2")
    if -22 > p_ge2.z:
        route_straight(m, (p_ge2.x, 1, p_ge2.z + 1), Direction.SOUTH, (-22) - (p_ge2.z + 1), repeater_interval=9, net="la_bo_ge2")
    if (x_and_hi - 1) > p_ge2.x:
        route_straight(m, (p_ge2.x + 1, 1, -22), Direction.EAST, (x_and_hi - 1) - (p_ge2.x + 1), repeater_interval=9, net="la_bo_ge2")
    elif (x_and_hi - 1) < p_ge2.x:
        route_straight(m, (p_ge2.x - 1, 1, -22), Direction.WEST, (p_ge2.x - 1) - (x_and_hi - 1), repeater_interval=9, net="la_bo_ge2")
    route_straight(m, (x_and_hi - 1, 1, -21), Direction.SOUTH, 3, repeater_interval=9, net="la_bo_ge2")
    m.allow_net_coupling("la_bo_ge2", "la_and_b1hi.in_a")

    # is_lhh (f3_data[0], West-most) -> South to z=-14 -> West to x_and_lo - 1 -> North into both AND.b.
    p_lhh = _lift_rom_bit_to_y1(m, f3_data[0], "la_f3_rom.bit_0", "la_lhh")
    route_straight(m, (p_lhh.x, 1, p_lhh.z + 1), Direction.SOUTH, (-14) - (p_lhh.z + 1), repeater_interval=9, dust_since_refresh=4, net="la_lhh")
    tap_xs = {x_and_lo - 1, x_and_hi - 1}
    dist_lhh = 9
    for x in range(p_lhh.x - 1, x_and_lo - 2, -1):
        m.set_block((x, 0, -14), Block.solid(), allow_shared_solid=True)
        if x not in tap_xs and dist_lhh >= 8 and x > x_and_lo - 1:
            m.set_block((x, 1, -14), Block.repeater(Direction.WEST, delay=1), net="la_lhh")
            dist_lhh = 0
        else:
            m.set_block((x, 1, -14), Block.dust(), net="la_lhh")
            dist_lhh += 1
    for ax in (x_and_lo - 1, x_and_hi - 1):
        m.set_block((ax, 0, -15), Block.solid(), allow_shared_solid=True)
        m.set_block((ax, 1, -15), Block.repeater(Direction.NORTH, delay=1), net="la_lhh")
        m.set_block((ax, 0, -16), Block.solid(), allow_shared_solid=True)
        m.set_block((ax, 1, -16), Block.dust(), net="la_lhh")
    m.allow_net_coupling("la_lhh", "la_and_b1lo.in_b")
    m.allow_net_coupling("la_lhh", "la_and_b1hi.in_b")

    _jump_south_over_z14(
        m,
        out_pos=and_lo.port_pos("out"),
        src_net="la_and_b1lo.out",
        net="la_en_4",
        z_turn=-11,
        target_x=en_col_xs[4],
    )
    _jump_south_over_z14(
        m,
        out_pos=and_hi.port_pos("out"),
        src_net="la_and_b1hi.out",
        net="la_en_5",
        z_turn=-9,
        target_x=en_col_xs[5],
    )

    # is_lw (f3_data[1], East of is_lhh) -> South to z=-7 -> West to en_col_xs[6] -> South to -5.
    p_lw = _lift_rom_bit_to_y1(m, f3_data[1], "la_f3_rom.bit_1", "la_en_6")
    route_straight(m, (p_lw.x, 1, p_lw.z + 1), Direction.SOUTH, (-7) - (p_lw.z + 1), repeater_interval=9, dust_since_refresh=4, net="la_en_6")
    route_straight(m, (p_lw.x - 1, 1, -7), Direction.WEST, (p_lw.x - 1) - en_col_xs[6], repeater_interval=9, dust_since_refresh=9, net="la_en_6")
    m.set_block((en_col_xs[6], 0, -6), Block.solid(), allow_shared_solid=True)
    m.set_block((en_col_xs[6], 1, -6), Block.dust(), net="la_en_6")
    m.set_block((en_col_xs[6], 0, -5), Block.solid(), allow_shared_solid=True)
    m.set_block((en_col_xs[6], 1, -5), Block.repeater(Direction.SOUTH, delay=1), net="la_en_6")

    # Branch is_lw West on y=3 (GLASS bridge over en_col_xs[5]) at z=-7 into wired-OR of la_en_4 at z=-6!
    m.set_block((en_col_xs[6] - 1, 1, -7), Block.glass())
    m.set_block((en_col_xs[6] - 1, 2, -7), Block.dust(), net="la_lw_or")
    m.allow_net_coupling("la_en_6", "la_lw_or")
    m.set_block((en_col_xs[6] - 2, 2, -7), Block.glass())
    m.set_block((en_col_xs[6] - 2, 3, -7), Block.dust(), net="la_lw_or")
    route_straight(
        m,
        (en_col_xs[6] - 3, 3, -7),
        Direction.WEST,
        (en_col_xs[6] - 3) - (en_col_xs[4] + 2),
        support=Block.glass(),
        repeater_interval=8,
        net="la_lw_or",
    )
    m.set_block((en_col_xs[4] + 2, 2, -7), Block.solid(), net="la_lw_or", allow_overwrite=True)
    m.set_block((en_col_xs[4] + 2, 1, -6), Block.solid(), net="la_lw_or")
    m.set_block((en_col_xs[4] + 2, 2, -6), Block.dust(), net="la_lw_or")
    m.set_block((en_col_xs[4] + 1, 0, -6), Block.solid(), allow_shared_solid=True)
    m.set_block((en_col_xs[4] + 1, 1, -6), Block.repeater(Direction.WEST, delay=1), net="la_lw_or")
    m.allow_net_coupling("la_lw_or", "la_en_4")

    out_positions = _wire_sign_extension(m, x_mid=x_mid, f3_data=f3_data)
    m.add_bus("raw", in_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("ctrl", list(bo_rom.bus_positions("addr")) + list(f3_rom.bus_positions("addr")), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("data", out_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
