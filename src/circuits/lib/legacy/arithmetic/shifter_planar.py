"""Planar and S-folded logarithmic barrel shifters."""

from __future__ import annotations

from circuits.lib.arithmetic.ops import _build_torch_riser
from circuits.lib.common.gates import build_and_gate
from circuits.lib.common.interconnect import build_crossbar
from circuits.lib.legacy.layout import LayoutConfig, resolve_layout
from circuits.lib.legacy.mux import build_bus_mux2, build_mux2
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def _build_shift_stage(
    width: int,
    *,
    k: int,
    left: bool,
    pass_fill: bool,
    slice_pitch: int,
    layout: LayoutConfig,
) -> Module:
    """Build a single shift-by-``k`` stage (Crossbar + BusMux2) with clean rectangular I/O.

    Inputs enter on West (``x = 0``, ``y = 1``, ``signal_dir = EAST``) at ``z = i * slice_pitch``
    (plus ``z_fill_lane = width * slice_pitch + 3`` for right shifts); outputs exit on East
    at ``x = out_x``, ``y = 1`` at the exact same Z lanes so stages can be chained directly or
    mirrored via ``mirror_x=True`` for Westbound floors in a 3-floor S-folded shifter.
    """
    tag = "ls" if left else "rs"
    m = Module(f"{tag}_stage_{width}b_k{k}")
    z_fill_lane = width * slice_pitch + 3

    routes: list[tuple[int, int, str]] = []
    for i in range(width):
        net_i = f"d{i}"
        routes.append((i * slice_pitch, i * slice_pitch, net_i))
        if left:
            if i + k < width:
                routes.append((i * slice_pitch, (i + k) * slice_pitch + 2, net_i))
        else:
            if i >= k:
                routes.append((i * slice_pitch, (i - k) * slice_pitch + 2, net_i))

    if not left:
        for i in range(width - k, width):
            routes.append((z_fill_lane, i * slice_pitch + 2, "fill"))
        if pass_fill:
            routes.append((z_fill_lane, z_fill_lane, "fill"))

    cb = build_crossbar(mod=m, x_in=0, y_base=1, routes=routes, layout=layout)
    mux_inst = m.place(
        build_bus_mux2(width, slice_pitch=slice_pitch, layout=layout),
        at=(cb.exit_x + 1, 0, 0),
        name="mux",
    )

    for i in range(width):
        m.allow_net_coupling(f"d{i}", f"mux.bit{i}.path_a")
        if left:
            if i >= k:
                m.allow_net_coupling(f"d{i - k}", f"mux.bit{i}.path_b")
        else:
            src_b = f"d{i + k}" if (i + k) < width else "fill"
            m.allow_net_coupling(src_b, f"mux.bit{i}.path_b")

    out_positions = mux_inst.bus_positions("out")
    out_x = out_positions[0].x

    if not left and pass_fill:
        route_straight(
            m,
            (cb.exit_x + 1, 1, z_fill_lane),
            Direction.EAST,
            out_x - (cb.exit_x + 1),
            repeater_interval=10,
            net="fill",
        )

    m.add_bus(
        "a",
        [Vec3(0, 1, i * slice_pitch) for i in range(width)],
        PortDirection.INPUT,
        signal_dir=Direction.EAST,
    )
    m.add_port("sel", mux_inst.port_pos("sel"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("out", out_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    if not left:
        m.add_port("fill_in", Vec3(0, 1, z_fill_lane), PortDirection.INPUT, signal_dir=Direction.EAST)
        if pass_fill:
            m.add_port(
                "fill_out",
                Vec3(out_x, 1, z_fill_lane),
                PortDirection.OUTPUT,
                signal_dir=Direction.EAST,
            )
    return m


def _build_unidirectional_shifter(
    width: int,
    *,
    left: bool,
    slice_pitch: int = 4,
    folded: bool = False,
    layout: LayoutConfig | str | None = None,
) -> Module:
    """Build a compact unidirectional barrel shifter (pure SLL or pure SRL/SRA).

    When ``folded=True`` and ``log2(width) >= 3``, folds the shift stages into a 3-floor
    vertical S-curve (East on y=0, mirrored West on y=8, East on y=16) connected by
    non-inverting +8 single-column torch turnaround risers, cutting X span by up to 3x.
    """
    if width < 2 or (width & (width - 1)) != 0:
        raise ValueError("width must be a power of two >= 2")
    if slice_pitch < 4:
        raise ValueError("slice_pitch must be at least 4")

    cfg = resolve_layout(layout)
    shamt_bits = width.bit_length() - 1
    use_fold = folded and shamt_bits >= 3
    tag = "lsh" if left else "rsh"
    m = Module(f"{tag}_{width}b")

    in_a_zs = [i * slice_pitch for i in range(width)]
    z_fill_gate = width * slice_pitch + 2
    z_fill_lane = z_fill_gate + 1

    stage_mods = [
        _build_shift_stage(
            width,
            k=1 << s,
            left=left,
            pass_fill=(not left and s < shamt_bits - 1),
            slice_pitch=slice_pitch,
            layout=cfg,
        )
        for s in range(shamt_bits)
    ]

    if left:
        x_f0_start = 0
        arith_port: Vec3 | None = None
    else:
        # Compute fill_bit = a[W-1] AND arith BEFORE stage 0 at x=0..7 on y=0.
        z_msb = in_a_zs[width - 1]
        for i in range(width):
            za = in_a_zs[i]
            anet = f"in_a_{i}"
            m.set_block((0, 0, za), Block.solid(), allow_shared_solid=True)
            m.set_block((0, 1, za), Block.repeater(Direction.EAST, delay=1), net=anet)
            route_straight(m, (1, 1, za), Direction.EAST, 6, net=anet)

        m.set_block((1, 0, z_msb + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((1, 1, z_msb + 1), Block.repeater(Direction.SOUTH, delay=1), net="msb_tap")
        m.allow_net_coupling(f"in_a_{width - 1}", "msb_tap")
        route_straight(
            m,
            (1, 1, z_msb + 2),
            Direction.SOUTH,
            z_fill_gate - (z_msb + 2),
            repeater_interval=10,
            net="msb_tap",
        )
        m.set_block((2, 0, z_fill_gate), Block.solid(), allow_shared_solid=True)
        m.set_block((2, 1, z_fill_gate), Block.dust(), net="msb_tap")
        fill_and = m.place(build_and_gate(), at=(3, 0, z_fill_gate), name="fill_and")
        m.allow_net_coupling("msb_tap", "fill_and.in_a")
        m.set_block((7, 0, z_fill_lane), Block.solid(), allow_shared_solid=True)
        m.set_block((7, 1, z_fill_lane), Block.dust(), net="fill_pre")
        m.allow_net_coupling("fill_and.out", "fill_pre")

        x_f0_start = 8
        arith_port = fill_and.port_pos("b")

    shamt_ports: list[Vec3] = [Vec3(0, 0, 0)] * shamt_bits

    if not use_fold:
        x_cur = x_f0_start
        for s in range(shamt_bits):
            inst = m.place(stage_mods[s], at=(x_cur, 0, 0), name=f"sh{s}")
            shamt_ports[s] = inst.port_pos("sel")
            if s == 0:
                if not left:
                    for i in range(width):
                        m.allow_net_coupling(f"in_a_{i}", f"sh0.d{i}")
                    m.allow_net_coupling("fill_pre", "sh0.fill")
            else:
                for i in range(width):
                    m.allow_net_coupling(f"sh{s - 1}.mux.out_{i}", f"sh{s}.d{i}")
                if not left:
                    m.allow_net_coupling(f"sh{s - 1}.fill", f"sh{s}.fill")
            x_cur = inst.bus_positions("out")[0].x + 1
        last_inst = inst
    else:
        # 3-floor S-fold balanced by O(2^s) crossbar widths:
        #   Floor 0 (y=0,  East): stages 0 .. S-3  (1 + 2 + ... + W/8)
        #   Floor 1 (y=8,  West): stage  S-2       (W/4, single Westbound stage)
        #   Floor 2 (y=16, East): stage  S-1       (W/2)
        g0 = list(range(shamt_bits - 2))
        s1 = shamt_bits - 2
        s2 = shamt_bits - 1

        x_cur = x_f0_start
        for s in g0:
            inst = m.place(stage_mods[s], at=(x_cur, 0, 0), name=f"sh{s}")
            shamt_ports[s] = inst.port_pos("sel")
            if s == 0:
                if not left:
                    for i in range(width):
                        m.allow_net_coupling(f"in_a_{i}", f"sh0.d{i}")
                    m.allow_net_coupling("fill_pre", "sh0.fill")
            else:
                for i in range(width):
                    m.allow_net_coupling(f"sh{s - 1}.mux.out_{i}", f"sh{s}.d{i}")
                if not left:
                    m.allow_net_coupling(f"sh{s - 1}.fill", f"sh{s}.fill")
            x_cur = inst.bus_positions("out")[0].x + 1
        x_f0_end = x_cur - 1

        s1_out_local_x = stage_mods[s1].buses["out"].positions[0].x
        x_e_tw = max(x_f0_end + 2, 5 + s1_out_local_x + 3)
        x_f1_origin = x_e_tw - 3

        inst1 = m.place(stage_mods[s1], at=(x_f1_origin, 8, 0), mirror_x=True, name=f"sh{s1}")
        shamt_ports[s1] = inst1.port_pos("sel")
        x_f1_out = inst1.bus_positions("out")[0].x  # == x_f1_origin - s1_out_local_x >= 5

        inst2 = m.place(stage_mods[s2], at=(5, 16, 0), name=f"sh{s2}")
        shamt_ports[s2] = inst2.port_pos("sel")
        last_inst = inst2

        turn_lanes: list[tuple[int, str, str, str, str, str]] = [
            (
                i * slice_pitch,
                f"sh{s1 - 1}.mux.out_{i}",
                f"sh{s1}.d{i}",
                f"sh{s1}.mux.out_{i}",
                f"sh{s2}.d{i}",
                f"bit{i}",
            )
            for i in range(width)
        ]
        if not left:
            turn_lanes.append(
                (
                    z_fill_lane,
                    f"sh{s1 - 1}.fill",
                    f"sh{s1}.fill",
                    f"sh{s1}.fill",
                    f"sh{s2}.fill",
                    "fill",
                )
            )

        for z, prev0, next1, prev1, next2, lbl in turn_lanes:
            # East turnaround riser (y=1 -> y=9, +8 non-inverting torch column at x_e_tw)
            et_net = f"eturn_{lbl}"
            if x_e_tw - 2 >= x_f0_end + 1:
                route_straight(
                    m,
                    (x_f0_end + 1, 1, z),
                    Direction.EAST,
                    (x_e_tw - 2) - (x_f0_end + 1),
                    repeater_interval=10,
                    net=et_net,
                )
            m.set_block((x_e_tw - 1, 0, z), Block.solid(), allow_shared_solid=True)
            m.set_block((x_e_tw - 1, 1, z), Block.repeater(Direction.EAST, delay=1), net=et_net)
            m.set_block((x_e_tw, 1, z), Block.solid(), net=et_net)
            for ys in range(1, 9, 2):
                m.set_block((x_e_tw, ys + 1, z), Block.torch(Direction.DOWN), net=et_net)
                m.set_block((x_e_tw, ys + 2, z), Block.solid(), net=et_net)
            m.set_block((x_e_tw - 1, 8, z), Block.solid(), allow_shared_solid=True)
            m.set_block((x_e_tw - 1, 9, z), Block.repeater(Direction.WEST, delay=1), net=et_net)
            m.set_block((x_e_tw - 2, 8, z), Block.solid(), allow_shared_solid=True)
            m.set_block((x_e_tw - 2, 9, z), Block.dust(), net=et_net)
            m.allow_net_coupling(prev0, et_net)
            m.allow_net_coupling(et_net, next1)

            # West turnaround riser (y=9 -> y=17, +8 non-inverting torch column at x=2)
            wt_net = f"wturn_{lbl}"
            if x_f1_out - 1 >= 4:
                route_straight(
                    m,
                    (x_f1_out - 1, 9, z),
                    Direction.WEST,
                    (x_f1_out - 1) - 4,
                    repeater_interval=10,
                    net=wt_net,
                )
            m.set_block((3, 8, z), Block.solid(), allow_shared_solid=True)
            m.set_block((3, 9, z), Block.repeater(Direction.WEST, delay=1), net=wt_net)
            m.set_block((2, 9, z), Block.solid(), net=wt_net)
            for ys in range(9, 17, 2):
                m.set_block((2, ys + 1, z), Block.torch(Direction.DOWN), net=wt_net)
                m.set_block((2, ys + 2, z), Block.solid(), net=wt_net)
            m.set_block((3, 16, z), Block.solid(), allow_shared_solid=True)
            m.set_block((3, 17, z), Block.repeater(Direction.EAST, delay=1), net=wt_net)
            m.set_block((4, 16, z), Block.solid(), allow_shared_solid=True)
            m.set_block((4, 17, z), Block.dust(), net=wt_net)
            m.allow_net_coupling(prev1, wt_net)
            m.allow_net_coupling(wt_net, next2)

    m.add_bus(
        "a",
        [Vec3(0, 1, z) for z in in_a_zs],
        PortDirection.INPUT,
        signal_dir=Direction.EAST,
    )
    m.add_bus("shamt", shamt_ports, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    if arith_port is not None:
        m.add_port("arith", arith_port, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("out", last_inst.bus_positions("out"), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_barrel_shifter(
    width: int,
    *,
    layout: LayoutConfig | str | None = None,
) -> Module:
    """Build a compact 3D unified ``width``-bit Barrel Shifter supporting SLL, SRL, and SRA.

    Stacks a dedicated left shifter (y=0) and right shifter (y=12) vertically to eliminate
    pre/post bit-reversal crossbars, selecting between them at the output via ``dir_right``.
    """
    if width < 2 or (width & (width - 1)) != 0:
        raise ValueError("width must be a power of two >= 2")

    cfg = resolve_layout(layout)
    slice_pitch = cfg.mux2_slice_pitch
    shamt_bits = width.bit_length() - 1
    m = Module(f"barrel_shifter_{width}b")

    if cfg.alu_unified_core:
        from circuits.lib.legacy.arithmetic.shifter_compact import build_compact_shifter_3d

        sh_l_unit = build_compact_shifter_3d(
            width, left=True, slice_pitch=slice_pitch, folded=False
        )
        sh_r_unit = build_compact_shifter_3d(
            width, left=False, slice_pitch=slice_pitch, folded=False
        )
        y_top = 8
    else:
        sh_l_unit = _build_unidirectional_shifter(
            width, left=True, slice_pitch=slice_pitch, folded=False, layout=cfg
        )
        sh_r_unit = _build_unidirectional_shifter(
            width, left=False, slice_pitch=slice_pitch, folded=False, layout=cfg
        )
        y_top = 12
    y_top_in = y_top + 1
    y_top_shamt = y_top + 4

    x_l_start = 16
    x_r_start = 8
    sh_l = m.place(sh_l_unit, at=(x_l_start, 0, 0), name="sh_l")
    sh_r = m.place(sh_r_unit, at=(x_r_start, y_top, 0), name="sh_r")
    x_sh_end = max(sh_l.bus_positions("out")[0].x, sh_r.bus_positions("out")[0].x)

    # West vertical torch risers lifting a[i] from y=1 -> y_top_in (non-inverting +8 or +12!)
    a_positions: list[Vec3] = []
    for i in range(width):
        za = i * slice_pitch
        a_positions.append(Vec3(0, 1, za))
        _build_torch_riser(
            m,
            x_in=0,
            y_start=1,
            z=za,
            target_ys=[1, y_top_in],
            x_out=7,
            net=f"in_a_{i}",
        )
        route_straight(m, (8, 1, za), Direction.EAST, x_l_start - 1 - 8, net=f"in_a_{i}")
        m.allow_net_coupling(f"in_a_{i}", f"sh_l.sh0.d{i}")
        m.allow_net_coupling(f"in_a_{i}", f"sh_r.in_a_{i}")

    # Shared shamt[k] towers at z = -5 lifting y=4 -> y_top_shamt (non-inverting +8 or +12!)
    shamt_positions: list[Vec3] = []
    l_shamt = sh_l.bus_positions("shamt")
    r_shamt = sh_r.bus_positions("shamt")
    for k in range(shamt_bits):
        sx = l_shamt[k].x
        rx = r_shamt[k].x
        snet = f"shamt_{k}"
        m.set_block((sx, 3, -7), Block.glass())
        m.set_block((sx, 4, -7), Block.dust(), net=snet)
        m.set_block((sx, 3, -6), Block.glass())
        m.set_block((sx, 4, -6), Block.repeater(Direction.SOUTH, delay=1), net=snet)
        m.set_block((sx, 4, -5), Block.solid(), net=snet)
        for ys in range(4, y_top_shamt, 2):
            m.set_block((sx, ys + 1, -5), Block.torch(Direction.DOWN), net=snet)
            m.set_block((sx, ys + 2, -5), Block.solid(), net=snet)

        # Floor y=4 -> sh_l.sh{k}.mux.sel_spine straight South at x = sx
        m.set_block((sx, 3, -4), Block.glass())
        m.set_block((sx, 4, -4), Block.repeater(Direction.SOUTH, delay=1), net=snet)
        for z_s in (-3, -2):
            m.set_block((sx, 3, z_s), Block.glass())
            m.set_block((sx, 4, z_s), Block.dust(), net=snet)
        m.set_block((sx, 3, -1), Block.glass())
        m.set_block((sx, 4, -1), Block.repeater(Direction.SOUTH, delay=1), net=snet)
        m.allow_net_coupling(snet, f"sh_l.sh{k}.mux.sel_spine")

        # Floor y_top_shamt -> sh_r.sh{k}.mux.sel_spine (jog horizontally along z=-3 from sx to rx)
        m.set_block((sx, y_top_shamt - 1, -4), Block.glass())
        m.set_block((sx, y_top_shamt, -4), Block.repeater(Direction.SOUTH, delay=1), net=snet)
        m.set_block((sx, y_top_shamt - 1, -3), Block.glass())
        m.set_block((sx, y_top_shamt, -3), Block.dust(), net=snet)
        if rx != sx:
            h_dir = Direction.WEST if rx < sx else Direction.EAST
            dx = -1 if rx < sx else 1
            route_straight(
                m,
                (sx + dx, y_top_shamt, -3),
                h_dir,
                abs(rx - sx) - 1,
                support=Block.glass(),
                repeater_interval=10,
                dust_since_refresh=1,
                net=snet,
            )
        m.set_block((rx, y_top_shamt - 1, -2), Block.glass())
        m.set_block((rx, y_top_shamt, -2), Block.dust(), net=snet)
        m.set_block((rx, y_top_shamt - 1, -1), Block.glass())
        m.set_block((rx, y_top_shamt, -1), Block.repeater(Direction.SOUTH, delay=1), net=snet)
        m.allow_net_coupling(snet, f"sh_r.sh{k}.mux.sel_spine")

        shamt_positions.append(Vec3(sx, 4, -7))

    # East output merge: descend sh_r.out (y_top_in) down along z = i*pitch + 2 into dir_mux.b,
    # while sh_l.out (y=1) runs straight East along z = i*pitch into dir_mux.a.
    need_mid_rep = y_top_in > 10
    x_merge = x_sh_end + 4 + y_top_in + (2 if need_mid_rep else 0)
    dir_mux = m.place(
        build_bus_mux2(width, slice_pitch=slice_pitch, layout=cfg),
        at=(x_merge, 0, 0),
        name="dir_mux",
    )
    last_s = shamt_bits - 1
    for i in range(width):
        za = i * slice_pitch
        zb = za + 2
        l_out = sh_l.bus_positions("out")[i]
        r_out = sh_r.bus_positions("out")[i]

        l_net = f"out_l_{i}"
        m.set_block((l_out.x + 1, 0, za), Block.solid(), allow_shared_solid=True)
        m.set_block((l_out.x + 1, 1, za), Block.repeater(Direction.EAST, delay=1), net=l_net)
        route_straight(
            m,
            (l_out.x + 2, 1, za),
            Direction.EAST,
            (x_merge - 1) - (l_out.x + 2),
            repeater_interval=10,
            net=l_net,
        )
        m.allow_net_coupling(f"sh_l.sh{last_s}.mux.out_{i}", l_net)
        m.allow_net_coupling(l_net, f"dir_mux.bit{i}.path_a")

        r_net = f"out_r_{i}"
        m.set_block((r_out.x + 1, y_top, za), Block.glass())
        m.set_block((r_out.x + 1, y_top_in, za), Block.repeater(Direction.EAST, delay=1), net=r_net)
        m.allow_net_coupling(f"sh_r.sh{last_s}.mux.out_{i}", r_net)
        if x_sh_end + 2 > r_out.x + 2:
            route_straight(
                m,
                (r_out.x + 2, y_top_in, za),
                Direction.EAST,
                (x_sh_end + 2) - (r_out.x + 2),
                support=Block.glass(),
                repeater_interval=9,
                net=r_net,
            )
        else:
            m.set_block((x_sh_end + 2, y_top, za), Block.glass())
            m.set_block((x_sh_end + 2, y_top_in, za), Block.dust(), net=r_net)
        m.set_block((x_sh_end + 2, y_top, za + 1), Block.glass())
        m.set_block((x_sh_end + 2, y_top_in, za + 1), Block.dust(), net=r_net)
        m.set_block((x_sh_end + 2, y_top, zb), Block.glass())
        m.set_block((x_sh_end + 2, y_top_in, zb), Block.dust(), net=r_net)
        m.set_block((x_sh_end + 3, y_top, zb), Block.glass())
        m.set_block((x_sh_end + 3, y_top_in, zb), Block.repeater(Direction.EAST, delay=1), net=r_net)

        cx = x_sh_end + 4
        for y in range(y_top_in, 0, -1):
            if need_mid_rep and y == 7:
                m.set_block((cx, y - 1, zb), Block.solid(), net=r_net, allow_shared_solid=True)
                m.set_block((cx, y, zb), Block.dust(), net=r_net)
                m.set_block((cx + 1, y - 1, zb), Block.solid(), allow_shared_solid=True)
                m.set_block((cx + 1, y, zb), Block.repeater(Direction.EAST, delay=1), net=r_net)
                m.set_block((cx + 2, y - 1, zb), Block.solid(), net=r_net, allow_shared_solid=True)
                m.set_block((cx + 2, y, zb), Block.dust(), net=r_net)
                cx += 3
            else:
                m.set_block((cx, y - 1, zb), Block.solid(), net=r_net, allow_shared_solid=True)
                m.set_block((cx, y, zb), Block.dust(), net=r_net)
                cx += 1
        assert cx == x_merge
        m.allow_net_coupling(r_net, f"dir_mux.bit{i}.path_b")

    m.add_bus("a", a_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("shamt", shamt_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("dir_right", dir_mux.port_pos("sel"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("arith", sh_r.port_pos("arith"), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("out", dir_mux.bus_positions("out"), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
