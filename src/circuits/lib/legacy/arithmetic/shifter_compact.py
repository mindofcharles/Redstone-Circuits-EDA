"""Compact three-dimensional unidirectional barrel shifter."""

from __future__ import annotations

from circuits.lib.legacy.arithmetic.shifter_compact_stage import _build_compact_shift_stage
from circuits.lib.common.gates import build_and_gate
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def build_compact_shifter_3d(
    width: int,
    *,
    left: bool,
    slice_pitch: int = 4,
    folded: bool = True,
) -> Module:
    """Build a hold-bypass 3D unidirectional barrel shifter (pure SLL or pure SRL/SRA).

    Each stage is only 5 blocks tall (``y = 0..4``).
    When ``folded=True`` and ``log2(width) >= 3``, folds stages into a 3-floor vertical
    S-curve (``y = 0..4`` East, ``y = 6..10`` West, ``y = 12..16`` East) connected by
    zero-delay +6 alternating GLASS ladders, giving a total height of only 17 blocks.
    """
    if width < 2 or (width & (width - 1)) != 0:
        raise ValueError("width must be a power of two >= 2")
    if slice_pitch < 4:
        raise ValueError("slice_pitch must be at least 4")

    shamt_bits = width.bit_length() - 1
    use_fold = folded and shamt_bits >= 3
    tag = "lsh3d" if left else "rsh3d"
    m = Module(f"{tag}_{width}b")

    in_a_zs = [i * slice_pitch for i in range(width)]
    z_fill_gate = width * slice_pitch + 2
    z_fill_lane = z_fill_gate + 1

    stage_mods = [
        _build_compact_shift_stage(
            width,
            k=1 << s,
            left=left,
            pass_fill=(not left and s < shamt_bits - 1),
            slice_pitch=slice_pitch,
        )
        for s in range(shamt_bits)
    ]

    if left:
        x_f0_start = 0
        arith_port: Vec3 | None = None
    else:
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
        # 3-floor S-fold at pitch = 6 (y=0..4 East, y=6..10 West, y=12..16 East):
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
        x_e_turn = max(x_f0_end + 2, 3 + s1_out_local_x + 2)
        x_f1_origin = x_e_turn - 2

        inst1 = m.place(stage_mods[s1], at=(x_f1_origin, 6, 0), mirror_x=True, name=f"sh{s1}")
        shamt_ports[s1] = inst1.port_pos("sel")
        x_f1_out = inst1.bus_positions("out")[0].x  # >= 3

        inst2 = m.place(stage_mods[s2], at=(3, 12, 0), name=f"sh{s2}")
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
            # East turnaround: zero-delay +6 alternating GLASS ladder (y=1 -> y=7) at x_e_turn..x_e_turn+1
            et_net = f"eturn_{lbl}"
            if x_e_turn - 2 >= x_f0_end + 1:
                route_straight(
                    m,
                    (x_f0_end + 1, 1, z),
                    Direction.EAST,
                    (x_e_turn - 2) - (x_f0_end + 1),
                    repeater_interval=10,
                    dust_since_refresh=5,
                    net=et_net,
                )
            m.set_block((x_e_turn - 1, 0, z), Block.solid(), allow_shared_solid=True)
            m.set_block((x_e_turn - 1, 1, z), Block.repeater(Direction.EAST, delay=1), net=et_net)
            m.set_block((x_e_turn, 0, z), Block.solid(), allow_shared_solid=True)
            m.set_block((x_e_turn, 1, z), Block.dust(), net=et_net)
            for step in range(1, 7):
                lx = x_e_turn + (step % 2)
                ly = 1 + step
                m.set_block((lx, ly - 1, z), Block.glass())
                m.set_block((lx, ly, z), Block.dust(), net=et_net)
            m.set_block((x_e_turn - 1, 6, z), Block.solid(), allow_shared_solid=True)
            m.set_block((x_e_turn - 1, 7, z), Block.repeater(Direction.WEST, delay=1), net=et_net)
            m.allow_net_coupling(prev0, et_net)
            m.allow_net_coupling(et_net, next1)

            # West turnaround: zero-delay +6 alternating GLASS ladder (y=7 -> y=13) at x=0..1
            wt_net = f"wturn_{lbl}"
            if x_f1_out - 1 >= 3:
                route_straight(
                    m,
                    (x_f1_out - 1, 7, z),
                    Direction.WEST,
                    (x_f1_out - 1) - 3,
                    repeater_interval=10,
                    dust_since_refresh=5,
                    net=wt_net,
                )
            m.set_block((2, 6, z), Block.solid(), allow_shared_solid=True)
            m.set_block((2, 7, z), Block.repeater(Direction.WEST, delay=1), net=wt_net)
            m.set_block((1, 6, z), Block.solid(), allow_shared_solid=True)
            m.set_block((1, 7, z), Block.dust(), net=wt_net)
            for step in range(1, 7):
                lx = 1 - (step % 2)
                ly = 7 + step
                m.set_block((lx, ly - 1, z), Block.glass())
                m.set_block((lx, ly, z), Block.dust(), net=wt_net)
            m.set_block((2, 12, z), Block.solid(), allow_shared_solid=True)
            m.set_block((2, 13, z), Block.repeater(Direction.EAST, delay=1), net=wt_net)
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
