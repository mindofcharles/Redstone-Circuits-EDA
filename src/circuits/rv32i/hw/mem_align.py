"""Three-dimensional Redstone RV32I StoreAlign and LoadAlign modules for byte/halfword/word access."""

from __future__ import annotations

from circuits.lib.interconnect import build_crossbar
from circuits.lib.memory import build_rom
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _build_gated_matrix(
    m: Module,
    *,
    prefix: str,
    num_inputs: int,
    lanes: list[tuple[int, int, int | None]],
    dis_words: list[int],
    num_rows: int,
) -> tuple[list[Vec3], tuple[Vec3, ...], dict[int, list[int]], list[int], int]:
    """Build a shared crossbar + active-LOW disable ROM + comparator gating stage.

    Returns ``(in_positions, rom_addr_positions, group_to_lanes, out_zs, x_after)``.
    """
    in_zs = [i * 3 for i in range(num_inputs)]
    out_zs = [j * 5 for j in range(len(lanes))]
    routes = [(in_zs[src], out_zs[j], f"{prefix}_in_{src}") for j, (_, src, _) in enumerate(lanes)]
    cb = build_crossbar(m, x_in=0, y_base=1, routes=routes)
    x_cb_out = cb.exit_x

    rom_unit = build_rom(dis_words, width=num_rows, col_pitch=6)
    rb = rom_unit.bounds()
    assert rb is not None
    tmp = Module("_t")
    ti = tmp.place(rom_unit, at=(0, 0, 0), name="r")
    rom_ox = (x_cb_out + 6) - ti.bus_positions("data")[0].x
    rom_oz = -12 - rb[1].z
    rom = m.place(rom_unit, at=(rom_ox, 0, rom_oz), name=f"{prefix}_rom")
    x_sp = [p.x for p in rom.bus_positions("data")]
    x_after = x_sp[-1] + 6

    row_drop_zs: dict[int, set[int]] = {r: set() for r in range(num_rows)}
    for j, (_, _, r) in enumerate(lanes):
        if r is not None:
            row_drop_zs[r].add(out_zs[j] - 2)

    for r in range(num_rows):
        drop_zs = row_drop_zs[r]
        if not drop_zs:
            continue
        xr = x_sp[r]
        rnet = f"{prefix}_dis_{r}"
        max_z = max(drop_zs)
        m.set_block((xr, -1, -11), Block.solid(), allow_shared_solid=True)
        m.set_block((xr, 0, -11), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
        m.allow_net_coupling(f"{prefix}_rom.bit_{r}", rnet)
        m.set_block((xr, -1, -10), Block.solid(), allow_shared_solid=True)
        m.set_block((xr, 0, -10), Block.dust(), net=rnet)
        for s in range(1, 5):
            m.set_block((xr, s - 1, -10 + s), Block.glass())
            m.set_block((xr, s, -10 + s), Block.dust(), net=rnet)
        m.set_block((xr, 3, -5), Block.glass())
        m.set_block((xr, 4, -5), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
        dist = 0
        for z in range(-4, max_z + 1):
            if z in drop_zs:
                m.set_block((xr, 3, z), Block.solid(), net=rnet)
                m.set_block((xr, 4, z), Block.dust(), net=rnet)
                dist += 1
            elif dist >= 8 and z < max_z:
                m.set_block((xr, 3, z), Block.glass())
                m.set_block((xr, 4, z), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
                dist = 0
            else:
                m.set_block((xr, 3, z), Block.glass())
                m.set_block((xr, 4, z), Block.dust(), net=rnet)
                dist += 1

    group_to_lanes: dict[int, list[int]] = {}
    for j, (grp, src_i, r) in enumerate(lanes):
        zj = out_zs[j]
        group_to_lanes.setdefault(grp, []).append(j)
        post_net = f"{prefix}_post_{j}"
        if r is None:
            m.allow_net_coupling(f"{prefix}_in_{src_i}", post_net)
            m.set_block((x_cb_out + 1, 0, zj), Block.solid(), allow_shared_solid=True)
            m.set_block((x_cb_out + 1, 1, zj), Block.repeater(Direction.EAST, delay=1), net=post_net)
            route_straight(
                m,
                (x_cb_out + 2, 1, zj),
                Direction.EAST,
                (x_after - 1) - (x_cb_out + 2),
                repeater_interval=10,
                net=post_net,
            )
            continue

        xr = x_sp[r]
        xc = xr + 2
        pre_net = f"{prefix}_pre_{j}"
        rnet = f"{prefix}_dis_{r}"
        m.allow_net_coupling(f"{prefix}_in_{src_i}", pre_net)
        if xc - 2 >= x_cb_out + 1:
            route_straight(
                m,
                (x_cb_out + 1, 1, zj),
                Direction.EAST,
                (xc - 2) - (x_cb_out + 1),
                repeater_interval=10,
                net=pre_net,
            )
        m.set_block((xc - 1, 0, zj), Block.solid(), allow_shared_solid=True)
        m.set_block((xc - 1, 1, zj), Block.repeater(Direction.EAST, delay=1), net=pre_net)

        m.set_block((xr + 1, 2, zj - 2), Block.solid(), net=rnet)
        m.set_block((xr + 1, 3, zj - 2), Block.dust(), net=rnet)
        m.set_block((xc, 0, zj - 2), Block.solid(), allow_shared_solid=True)
        m.set_block((xc, 1, zj - 2), Block.solid(), net=rnet)
        m.set_block((xc, 2, zj - 2), Block.dust(), net=rnet)
        m.set_block((xc, 0, zj - 1), Block.solid(), allow_shared_solid=True)
        m.set_block((xc, 1, zj - 1), Block.repeater(Direction.SOUTH, delay=1), net=rnet)

        m.set_block((xc, 0, zj), Block.solid(), allow_shared_solid=True)
        m.set_block((xc, 1, zj), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net=post_net)
        m.allow_net_coupling(pre_net, post_net)
        m.allow_net_coupling(rnet, post_net)

        m.set_block((xc + 1, 0, zj), Block.solid(), allow_shared_solid=True)
        m.set_block((xc + 1, 1, zj), Block.repeater(Direction.EAST, delay=1), net=post_net)
        if x_after - 1 >= xc + 2:
            route_straight(
                m,
                (xc + 2, 1, zj),
                Direction.EAST,
                (x_after - 1) - (xc + 2),
                repeater_interval=10,
                net=post_net,
            )

    return (
        [Vec3(0, 1, z) for z in in_zs],
        rom.bus_positions("addr"),
        group_to_lanes,
        out_zs,
        x_after,
    )


def build_rv32i_store_align() -> Module:
    """Build 32-bit StoreAlign mapping ``rs2`` into 4 byte-bank write buses for SB/SH/SW.

    Inputs:
    - ``rs2`` (32-bit bus, ``signal_dir=EAST``)
    - ``funct3_lo`` (2-bit bus, ``signal_dir=SOUTH``): ``0=SB, 1=SH, 2=SW``

    Outputs (four 8-bit buses, ``signal_dir=EAST``):
    - ``bank0``, ``bank1``, ``bank2``, ``bank3``
    """
    m = Module("rv32i_store_align")

    dis_words: list[int] = []
    for f3 in range(4):
        is_sb = f3 == 0
        is_sh = f3 == 1
        is_sw = f3 >= 2
        active = [is_sb, is_sh or is_sw, is_sb or is_sh, is_sw, is_sh]
        bits = 0
        for r, on in enumerate(active):
            if not on:
                bits |= 1 << r
        dis_words.append(bits)

    lanes: list[tuple[int, int, int | None]] = []
    for b in range(8):
        lanes.append((b, b, None))
    for b in range(8):
        lanes.append((8 + b, b, 0))
        lanes.append((8 + b, 8 + b, 1))
    for b in range(8):
        lanes.append((16 + b, b, 2))
        lanes.append((16 + b, 16 + b, 3))
    for b in range(8):
        lanes.append((24 + b, b, 0))
        lanes.append((24 + b, 8 + b, 4))
        lanes.append((24 + b, 24 + b, 3))

    in_pos, rom_addr, grp_lanes, out_zs, x_after = _build_gated_matrix(
        m,
        prefix="sa",
        num_inputs=32,
        lanes=lanes,
        dis_words=dis_words,
        num_rows=5,
    )

    x_merge = x_after + 1
    x_out = x_merge + 2
    out_positions: list[Vec3] = []
    for k in range(32):
        ls = grp_lanes[k]
        out_net = f"sa_out_{k}"
        z_min = out_zs[ls[0]]
        z_max = out_zs[ls[-1]]
        for j in ls:
            zj = out_zs[j]
            m.set_block((x_after, 0, zj), Block.solid(), allow_shared_solid=True)
            m.set_block((x_after, 1, zj), Block.repeater(Direction.EAST, delay=1), net=f"sa_post_{j}")
            m.allow_net_coupling(f"sa_post_{j}", out_net)
        for z in range(z_min, z_max + 1):
            m.set_block((x_merge, 0, z), Block.solid(), allow_shared_solid=True)
            m.set_block((x_merge, 1, z), Block.dust(), net=out_net)
        m.set_block((x_merge + 1, 0, z_min), Block.solid(), allow_shared_solid=True)
        m.set_block((x_merge + 1, 1, z_min), Block.repeater(Direction.EAST, delay=1), net=out_net)
        m.set_block((x_out, 0, z_min), Block.solid(), allow_shared_solid=True)
        m.set_block((x_out, 1, z_min), Block.dust(), net=out_net)
        out_positions.append(Vec3(x_out, 1, z_min))

    m.add_bus("rs2", in_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("funct3_lo", rom_addr, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("bank0", out_positions[0:8], PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_bus("bank1", out_positions[8:16], PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_bus("bank2", out_positions[16:24], PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_bus("bank3", out_positions[24:32], PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_rv32i_load_align() -> Module:
    """Build 32-bit LoadAlign implementing LB, LBU, LH, LHU, and LW from a raw 32-bit word.

    Inputs:
    - ``raw`` (32-bit bus, ``signal_dir=EAST``): raw little-endian 32-bit word
    - ``ctrl`` (5-bit bus, ``signal_dir=SOUTH``): ``{funct3[2:0], byte_off[1:0]}``

    Output:
    - ``data`` (32-bit bus, ``signal_dir=EAST``): aligned and sign/zero-extended 32-bit word
    """
    m = Module("rv32i_load_align")

    num_rows = 13
    dis_words: list[int] = []
    for ctrl_val in range(32):
        bo = ctrl_val & 0x3
        f3 = (ctrl_val >> 2) & 0x7
        is_lb = f3 == 0
        is_lh = f3 == 1
        is_lw = f3 == 2
        is_lhu = f3 == 5
        active = [
            bo == 0,
            bo == 1,
            bo == 2,
            bo == 3,
            is_lw or ((is_lh or is_lhu) and (bo & 2) == 0),
            (is_lh or is_lhu) and (bo & 2) != 0,
            is_lb and bo == 0,
            is_lb and bo == 1,
            is_lb and bo == 2,
            is_lb and bo == 3,
            (is_lb and bo == 1) or (is_lh and (bo & 2) == 0),
            (is_lb and bo == 3) or (is_lh and (bo & 2) != 0),
            is_lw,
        ]
        bits = 0
        for r, on in enumerate(active):
            if not on:
                bits |= 1 << r
        dis_words.append(bits)

    lanes: list[tuple[int, int, int | None]] = []
    # Group 32 = ext_lo (LB sign for bits 8..15), Group 33 = ext_hi (LB/LH sign for bits 16..31)
    lanes.extend([(32, 7, 6), (32, 15, 7), (32, 23, 8), (32, 31, 9)])
    lanes.extend([(33, 7, 6), (33, 15, 10), (33, 23, 8), (33, 31, 11)])
    for b in range(8):
        for bo in range(4):
            lanes.append((b, bo * 8 + b, bo))
    for b in range(8):
        lanes.append((8 + b, 8 + b, 4))
        lanes.append((8 + b, 24 + b, 5))
    for b in range(16):
        lanes.append((16 + b, 16 + b, 12))

    in_pos, rom_addr, grp_lanes, out_zs, x_after = _build_gated_matrix(
        m,
        prefix="la",
        num_inputs=32,
        lanes=lanes,
        dis_words=dis_words,
        num_rows=num_rows,
    )

    x_merge = x_after + 1
    x_ext_hi = x_merge + 7   # Southern group (z_max=35) takes inner X so it never crosses ext_lo!
    x_ext_lo = x_merge + 13  # Northern group (z_max=15) climbs East first to outer X!
    x_out = x_ext_lo + 7

    bit_z_first = {k: out_zs[grp_lanes[k][0]] for k in range(32)}
    ext_lo_drop_zs = {bit_z_first[k] - 2 for k in range(8, 16)}
    ext_hi_drop_zs = {bit_z_first[k] - 2 for k in range(16, 32)}

    # Build ext_lo (y=4 along x_ext_lo) and ext_hi (y=4 along x_ext_hi) Southbound spines!
    for grp, x_ext, net_name, drop_zs in (
        (32, x_ext_lo, "la_ext_lo", ext_lo_drop_zs),
        (33, x_ext_hi, "la_ext_hi", ext_hi_drop_zs),
    ):
        ls = grp_lanes[grp]
        z_min = out_zs[ls[0]]
        z_max = out_zs[ls[-1]]
        for j in ls:
            zj = out_zs[j]
            m.set_block((x_after, 0, zj), Block.solid(), allow_shared_solid=True)
            m.set_block((x_after, 1, zj), Block.repeater(Direction.EAST, delay=1), net=f"la_post_{j}")
            m.allow_net_coupling(f"la_post_{j}", net_name)
        src_zs = {out_zs[j] for j in ls}
        dist_m = 0
        for z in range(z_min, z_max + 1):
            m.set_block((x_merge, 0, z), Block.solid(), allow_shared_solid=True)
            if z not in src_zs and dist_m >= 8 and z < z_max:
                m.set_block((x_merge, 1, z), Block.repeater(Direction.SOUTH, delay=1), net=net_name)
                dist_m = 0
            else:
                m.set_block((x_merge, 1, z), Block.dust(), net=net_name)
                dist_m += 1
        # Climb East +3 on GLASS from (x_merge, 1, z_max) to (x_merge + 5, 4, z_max), then East to x_ext!
        m.set_block((x_merge + 1, 0, z_max), Block.solid(), allow_shared_solid=True)
        m.set_block((x_merge + 1, 1, z_max), Block.repeater(Direction.EAST, delay=1), net=net_name)
        m.set_block((x_merge + 2, 0, z_max), Block.solid(), allow_shared_solid=True)
        m.set_block((x_merge + 2, 1, z_max), Block.dust(), net=net_name)
        for s in range(1, 4):
            m.set_block((x_merge + 2 + s, s, z_max), Block.glass())
            m.set_block((x_merge + 2 + s, 1 + s, z_max), Block.dust(), net=net_name)
        if x_ext > x_merge + 5:
            route_straight(
                m,
                (x_merge + 6, 4, z_max),
                Direction.EAST,
                x_ext - (x_merge + 6),
                support=Block.glass(),
                repeater_interval=8,
                dust_since_refresh=4,
                net=net_name,
            )
        m.set_block((x_ext, 3, z_max + 1), Block.glass())
        m.set_block((x_ext, 4, z_max + 1), Block.repeater(Direction.SOUTH, delay=1), net=net_name)
        max_dz = max(drop_zs)
        dist_s = 0
        for z in range(z_max + 2, max_dz + 1):
            if z in drop_zs:
                m.set_block((x_ext, 3, z), Block.solid(), net=net_name)
                m.set_block((x_ext, 4, z), Block.dust(), net=net_name)
                dist_s += 1
            elif dist_s >= 8 and z < max_dz:
                m.set_block((x_ext, 3, z), Block.glass())
                m.set_block((x_ext, 4, z), Block.repeater(Direction.SOUTH, delay=1), net=net_name)
                dist_s = 0
            else:
                m.set_block((x_ext, 3, z), Block.glass())
                m.set_block((x_ext, 4, z), Block.dust(), net=net_name)
                dist_s += 1

    # Merge each bit k = 0..31 at x_merge, run East to x_out, and OR in ext_lo (8..15) / ext_hi (16..31)!
    out_positions: list[Vec3] = []
    for k in range(32):
        ls = grp_lanes[k]
        out_net = f"la_out_{k}"
        z_min = out_zs[ls[0]]
        z_max = out_zs[ls[-1]]
        for j in ls:
            zj = out_zs[j]
            m.set_block((x_after, 0, zj), Block.solid(), allow_shared_solid=True)
            m.set_block((x_after, 1, zj), Block.repeater(Direction.EAST, delay=1), net=f"la_post_{j}")
            m.allow_net_coupling(f"la_post_{j}", out_net)
        src_zs = {out_zs[j] for j in ls}
        dist_m = 0
        for z in range(z_max, z_min - 1, -1):
            m.set_block((x_merge, 0, z), Block.solid(), allow_shared_solid=True)
            if z not in src_zs and dist_m >= 8 and z > z_min:
                m.set_block((x_merge, 1, z), Block.repeater(Direction.NORTH, delay=1), net=out_net)
                dist_m = 0
            else:
                m.set_block((x_merge, 1, z), Block.dust(), net=out_net)
                dist_m += 1

        # Route East at y = 1 along z_min from x_merge + 1 to x_out (never putting repeater on drop tap x!)
        m.set_block((x_merge + 1, 0, z_min), Block.solid(), allow_shared_solid=True)
        m.set_block((x_merge + 1, 1, z_min), Block.repeater(Direction.EAST, delay=1), net=out_net)

        tap_x: int | None = None
        if 8 <= k <= 15:
            tap_x = x_ext_lo + 2
            ext_x = x_ext_lo
            ext_net = "la_ext_lo"
        elif 16 <= k <= 31:
            tap_x = x_ext_hi + 2
            ext_x = x_ext_hi
            ext_net = "la_ext_hi"
        else:
            ext_x = 0
            ext_net = ""

        dist_e = 0
        for x in range(x_merge + 2, x_out + 1):
            m.set_block((x, 0, z_min), Block.solid(), allow_shared_solid=True)
            if x != tap_x and dist_e >= 8 and x < x_out:
                m.set_block((x, 1, z_min), Block.repeater(Direction.EAST, delay=1), net=out_net)
                dist_e = 0
            else:
                m.set_block((x, 1, z_min), Block.dust(), net=out_net)
                dist_e += 1

        if tap_x is not None:
            # Drop ext_net East from (ext_x, 4, z_min - 2) -> (ext_x + 1, 3, z_min - 2) ->
            # (tap_x, 2, z_min - 2) on SOLID(tap_x, 1, z_min - 2) -> REPEATER(SOUTH) at (tap_x, 1, z_min - 1) -> wired-OR onto out_net!
            m.set_block((ext_x + 1, 2, z_min - 2), Block.solid(), net=ext_net)
            m.set_block((ext_x + 1, 3, z_min - 2), Block.dust(), net=ext_net)
            m.set_block((tap_x, 0, z_min - 2), Block.solid(), allow_shared_solid=True)
            m.set_block((tap_x, 1, z_min - 2), Block.solid(), net=ext_net)
            m.set_block((tap_x, 2, z_min - 2), Block.dust(), net=ext_net)
            m.set_block((tap_x, 0, z_min - 1), Block.solid(), allow_shared_solid=True)
            m.set_block((tap_x, 1, z_min - 1), Block.repeater(Direction.SOUTH, delay=1), net=ext_net)
            m.allow_net_coupling(ext_net, out_net)

        out_positions.append(Vec3(x_out, 1, z_min))

    m.add_bus("raw", in_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("ctrl", rom_addr, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("data", out_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
