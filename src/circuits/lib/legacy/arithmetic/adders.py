"""Half-adder, full-adder, and multi-bit ripple-carry adder builders."""

from __future__ import annotations

from circuits.lib.arithmetic.ops import _build_torch_riser, _set_if_air
from circuits.lib.common.gates import build_and_gate, build_or_gate, build_xor_gate
from circuits.lib.legacy.layout import LayoutConfig, resolve_layout
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def build_half_adder() -> Module:
    """Build a compact 7x4x3 1-bit Half Adder (``a``, ``b`` -> ``sum``, ``cout``).

    Reuses the central ``a AND b`` signal of the 6x3x3 subtract-comparator XOR
    so ``cout`` exits on y=1 while ``sum`` merges overhead on y=3 inside a 3-wide strip.
    Inputs: ``a`` at (0, 1, 0), ``b`` at (0, 1, 2).
    Outputs: ``cout`` at (6, 1, 1), ``sum`` at (6, 3, 1).
    """
    m = Module("half_adder")
    m.fill((0, 0, 0), (6, 0, 2), Block.solid())

    # Shared input capture + De Morgan AND stage (x=0..2, 2 rt)
    m.set_block((0, 1, 0), Block.dust(), net="in_a")
    m.set_block((0, 1, 2), Block.dust(), net="in_b")
    m.set_block((1, 1, 0), Block.target(), net="in_a")
    m.set_block((1, 1, 1), Block.solid(), net="nand_bus")
    m.set_block((1, 1, 2), Block.target(), net="in_b")
    m.set_block((1, 2, 0), Block.torch(Direction.DOWN), net="nand_bus")
    m.set_block((1, 2, 1), Block.dust(), net="nand_bus")
    m.set_block((1, 2, 2), Block.torch(Direction.DOWN), net="nand_bus")

    # Delay-matched rails (2 rt) flanking central (a AND b) wall torch
    m.set_block((2, 1, 0), Block.repeater(Direction.EAST, delay=2), net="a_dly")
    m.set_block((2, 1, 1), Block.torch(Direction.WEST), net="and_sig")
    m.set_block((2, 1, 2), Block.repeater(Direction.EAST, delay=2), net="b_dly")

    # Parallel subtract comparators: (a - a&b) and (b - a&b)
    m.set_block((3, 1, 0), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net="sum")
    m.set_block((3, 1, 1), Block.dust(), net="and_sig")
    m.set_block((3, 1, 2), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net="sum")

    # Separate sum (climbs on GLASS to y=3) and cout (isolated repeaters on y=1, z=1)
    m.set_block((4, 1, 0), Block.dust(), net="sum")
    m.set_block((4, 1, 1), Block.repeater(Direction.EAST, delay=1), net="cout")
    m.set_block((4, 1, 2), Block.dust(), net="sum")

    m.set_block((5, 1, 0), Block.glass())
    m.set_block((5, 2, 0), Block.dust(), net="sum")
    m.set_block((5, 1, 1), Block.repeater(Direction.EAST, delay=1), net="cout")
    m.set_block((5, 1, 2), Block.glass())
    m.set_block((5, 2, 2), Block.dust(), net="sum")

    m.set_block((6, 1, 1), Block.dust(), net="cout")
    for z in (0, 1, 2):
        m.set_block((6, 2, z), Block.glass())
        m.set_block((6, 3, z), Block.dust(), net="sum")

    m.allow_net_coupling("in_a", "a_dly")
    m.allow_net_coupling("in_b", "b_dly")
    m.allow_net_coupling("a_dly", "sum")
    m.allow_net_coupling("b_dly", "sum")
    m.allow_net_coupling("and_sig", "sum")
    m.allow_net_coupling("and_sig", "cout")

    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("cout", (6, 1, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("sum", (6, 3, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_full_adder() -> Module:
    """Build a compact 22x6x5 3D 1-bit Full Adder (``a``, ``b``, ``cin`` -> ``sum``, ``cout``).

    Stacks the second Half Adder at y=2 directly aligned with ``ha1.sum`` (y=3),
    allowing bit slices to tile cleanly at ``slice_pitch = 6``.
    Inputs: ``a`` at (0, 1, 0), ``b`` at (0, 1, 2), ``cin`` at (0, 1, 4).
    Outputs: ``cout`` at (21, 1, 1), ``sum`` at (21, 1, 3).
    """
    m = Module("full_adder")
    ha = build_half_adder()

    ha1 = m.place(ha, at=(0, 0, 0), name="ha1")
    ha2 = m.place(ha, at=(9, 2, 1), name="ha2")

    # 1. ha1.sum (6, 3, 1) -> ha2.a (9, 3, 1) straight across y=3
    m.set_block((7, 2, 1), Block.glass())
    m.set_block((7, 3, 1), Block.repeater(Direction.EAST, delay=1), net="p_wire")
    m.set_block((8, 2, 1), Block.glass())
    m.set_block((8, 3, 1), Block.dust(), net="p_wire")
    m.allow_net_coupling("ha1.sum", "p_wire")
    m.allow_net_coupling("p_wire", "ha2.in_a")

    # 2. cin (0, 1, 4) -> climb along z=4 to y=3 -> step North into ha2.b (9, 3, 3)
    m.fill((0, 0, 4), (5, 0, 4), Block.solid(), allow_shared_solid=True)
    m.set_block((0, 1, 4), Block.repeater(Direction.EAST, delay=1), net="cin")
    for x in range(1, 6):
        m.set_block((x, 1, 4), Block.dust(), net="cin")
    m.set_block((6, 1, 4), Block.glass())
    m.set_block((6, 2, 4), Block.dust(), net="cin")
    m.set_block((7, 2, 4), Block.glass())
    m.set_block((7, 3, 4), Block.dust(), net="cin")
    m.set_block((8, 2, 4), Block.glass())
    m.set_block((8, 3, 4), Block.dust(), net="cin")
    m.set_block((8, 2, 3), Block.glass())
    m.set_block((8, 3, 3), Block.dust(), net="cin")
    m.allow_net_coupling("cin", "ha2.in_b")

    # 3. ha1.cout (6, 1, 1) -> run East along open z=0 lane (y=1) to merge at (18, 1, 1)
    m.set_block((7, 0, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((7, 1, 1), Block.dust(), net="c1")
    m.set_block((7, 0, 0), Block.solid(), allow_shared_solid=True)
    m.set_block((7, 1, 0), Block.dust(), net="c1")
    route_straight(
        m,
        (8, 1, 0),
        Direction.EAST,
        8,
        repeater_interval=8,
        dust_since_refresh=2,
        net="c1",
    )
    m.set_block((17, 0, 0), Block.solid(), allow_shared_solid=True)
    m.set_block((17, 1, 0), Block.repeater(Direction.EAST, delay=1), net="c1")
    m.set_block((18, 0, 0), Block.solid(), allow_shared_solid=True)
    m.set_block((18, 1, 0), Block.dust(), net="cout")
    for x in range(18, 22):
        m.set_block((x, 0, 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 1, 1), Block.dust(), net="cout")
    m.allow_net_coupling("ha1.cout", "c1")
    m.allow_net_coupling("c1", "cout")

    # 4. ha2.cout (15, 3, 2) -> step North to (16, 3, 1) -> descend East onto (18, 1, 1)
    m.set_block((16, 2, 2), Block.glass())
    m.set_block((16, 3, 2), Block.dust(), net="c2")
    m.set_block((16, 2, 1), Block.solid(), net="c2")
    m.set_block((16, 3, 1), Block.dust(), net="c2")
    m.set_block((17, 0, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((17, 1, 1), Block.solid(), net="c2")
    m.set_block((17, 2, 1), Block.dust(), net="c2")
    m.allow_net_coupling("ha2.cout", "c2")
    m.allow_net_coupling("c2", "cout")

    # 5. ha2.sum (15, 5, 2) -> boost East, step South to z=3, descend to (21, 1, 3)
    m.set_block((16, 4, 2), Block.glass())
    m.set_block((16, 5, 2), Block.repeater(Direction.EAST, delay=1), net="sum_out")
    m.set_block((17, 4, 2), Block.glass())
    m.set_block((17, 5, 2), Block.dust(), net="sum_out")
    m.set_block((17, 4, 3), Block.solid(), net="sum_out")
    m.set_block((17, 5, 3), Block.dust(), net="sum_out")
    for step in range(1, 5):
        sx = 17 + step
        sy = 5 - step
        m.set_block((sx, sy - 1, 3), Block.solid(), net="sum_out", allow_shared_solid=True)
        m.set_block((sx, sy, 3), Block.dust(), net="sum_out")
    m.allow_net_coupling("ha2.sum", "sum_out")

    m.add_port("a", ha1.port_pos("a"), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", ha1.port_pos("b"), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("cin", (0, 1, 4), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("cout", (21, 1, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("sum", (21, 1, 3), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_ripple_carry_adder(
    width: int,
    *,
    slice_pitch: int | None = None,
    layout: LayoutConfig | str | None = None,
    include_zero: bool = True,
) -> Module:
    """Build a ``width``-bit Ripple-Carry Adder with ``cout``, ``zero``, ``negative``, and ``overflow``.

    Under compact layout (``slice_pitch = 4``), delegates to the three-dimensional
    lateral-carry adder with direct +Z carry propagation and zero carry loopback.
    Under spacious layout (``slice_pitch >= 6``), uses explicit per-slice Full Adders
    for step-by-step visual inspection.
    """
    if width < 1:
        raise ValueError("width must be at least 1")
    cfg = resolve_layout(layout)
    eff_pitch = cfg.adder_slice_pitch if slice_pitch is None else slice_pitch
    if eff_pitch < 4:
        raise ValueError("slice_pitch must be at least 4")
    if eff_pitch < 6 or (slice_pitch is None and cfg.alu_unified_core):
        from circuits.lib.legacy.arithmetic.adder_lateral import build_lateral_adder

        return build_lateral_adder(width, slice_pitch=eff_pitch, include_zero=include_zero)
    slice_pitch = eff_pitch

    m = Module(f"ripple_adder_{width}b")
    fa_unit = build_full_adder()

    a_positions: list[Vec3] = []
    b_positions: list[Vec3] = []
    sum_positions: list[Vec3] = []

    fa_instances = []
    for i in range(width):
        z_base = i * slice_pitch
        inst = m.place(fa_unit, at=(3, 0, z_base), name=f"fa{i}")
        fa_instances.append(inst)
        a_positions.append(inst.port_pos("a"))
        b_positions.append(inst.port_pos("b"))
        sum_positions.append(inst.port_pos("sum"))

    # Connect fa[i].cout (24, 1, z_base + 1) -> fa[i+1].cin (3, 1, z_next + 4)
    # Climb South along x=26 to y=5 at z_corr = z_base + 5 (open inter-slice air gap!),
    # fly West on y=5 over GLASS to x=-3, fly South to z_cin_next, descend East into fa[i+1].cin.
    for i in range(width - 1):
        z_cout = fa_instances[i].port_pos("cout").z
        z_cin_next = fa_instances[i + 1].port_pos("cin").z
        z_corr = i * slice_pitch + 5
        c_net = f"carry_{i}"

        m.set_block((25, 0, z_cout), Block.solid(), allow_shared_solid=True)
        m.set_block((25, 1, z_cout), Block.repeater(Direction.EAST, delay=1), net=c_net)
        m.set_block((26, 0, z_cout), Block.solid(), allow_shared_solid=True)
        m.set_block((26, 1, z_cout), Block.dust(), net=c_net)
        m.allow_net_coupling(f"fa{i}.cout", c_net)

        # Climb on z_cout (2 blocks North of sum!) to y=3: (26, 1) -> (27, 2) -> (26, 3),
        # then step South to (26, 4, z_cout+1) -> (26, 5, z_cout+2) cleanly above sum (y=1)!
        m.set_block((27, 1, z_cout), Block.glass())
        m.set_block((27, 2, z_cout), Block.dust(), net=c_net)
        m.set_block((26, 2, z_cout), Block.glass())
        m.set_block((26, 3, z_cout), Block.dust(), net=c_net)
        m.set_block((26, 3, z_cout + 1), Block.glass())
        m.set_block((26, 4, z_cout + 1), Block.dust(), net=c_net)
        m.set_block((26, 4, z_cout + 2), Block.glass())
        m.set_block((26, 5, z_cout + 2), Block.dust(), net=c_net)
        route_straight(
            m,
            (26, 5, z_cout + 3),
            Direction.SOUTH,
            z_corr - (z_cout + 3),
            support=Block.glass(),
            repeater_interval=8,
            dust_since_refresh=5,
            net=c_net,
        )

        # Travel West along z_corr at y=5 over GLASS from x=25 to x=-2
        m.set_block((25, 4, z_corr), Block.glass())
        m.set_block((25, 5, z_corr), Block.repeater(Direction.WEST, delay=1), net=c_net)
        route_straight(
            m,
            (24, 5, z_corr),
            Direction.WEST,
            26,
            support=Block.glass(),
            repeater_interval=10,
            net=c_net,
        )

        # Travel South along x=-2 at y=5 to z_cin_next - 2, then drop 2 steps South to (-2, 3, z_cin_next)
        # (2 full blocks below next slice's Westbound carry at (-2, 5, z_cin_next + 1)!)
        m.set_block((-2, 4, z_corr + 1), Block.glass())
        m.set_block((-2, 5, z_corr + 1), Block.repeater(Direction.SOUTH, delay=1), net=c_net)
        if (z_cin_next - 2) >= (z_corr + 2):
            route_straight(
                m,
                (-2, 5, z_corr + 2),
                Direction.SOUTH,
                (z_cin_next - 2) - (z_corr + 2),
                support=Block.glass(),
                repeater_interval=10,
                net=c_net,
            )
        m.set_block((-2, 4, z_cin_next - 2), Block.solid(), net=c_net, allow_overwrite=True)
        m.set_block((-2, 3, z_cin_next - 1), Block.solid(), net=c_net, allow_shared_solid=True)
        m.set_block((-2, 4, z_cin_next - 1), Block.dust(), net=c_net)
        m.set_block((-2, 2, z_cin_next), Block.solid(), net=c_net, allow_shared_solid=True)
        m.set_block((-2, 3, z_cin_next), Block.dust(), net=c_net)
        # Descend 2 more steps East from (-2, 3, z_cin_next) -> (0, 1, z_cin_next) -> (2, 1, z_cin_next)
        m.set_block((-1, 1, z_cin_next), Block.solid(), net=c_net, allow_shared_solid=True)
        m.set_block((-1, 2, z_cin_next), Block.dust(), net=c_net)
        for sx in (0, 1, 2):
            m.set_block((sx, 0, z_cin_next), Block.solid(), allow_shared_solid=True)
            m.set_block((sx, 1, z_cin_next), Block.dust(), net=c_net)
        m.allow_net_coupling(c_net, f"fa{i + 1}.cin")

    # Extend sum outputs to x=30 and tap each into zero-OR rail at x=31, y=4
    # (x=27 stays empty air separating carry ladders at x=26 from ztap ladders at x=28..29)
    final_sum_positions: list[Vec3] = []
    z_first_sum = sum_positions[0].z
    z_last_sum = sum_positions[-1].z
    sum_zs = {p.z for p in sum_positions}

    for i, sp in enumerate(sum_positions):
        s_net = f"sum_{i}"
        route_straight(m, (25, 1, sp.z), Direction.EAST, 3, net=s_net)
        m.allow_net_coupling(f"fa{i}.sum_out", s_net)
        m.set_block((29, 0, sp.z), Block.solid(), allow_shared_solid=True)
        m.set_block((29, 1, sp.z), Block.repeater(Direction.EAST, delay=1), net=s_net)
        m.set_block((30, 0, sp.z), Block.solid(), allow_shared_solid=True)
        m.set_block((30, 1, sp.z), Block.dust(), net=s_net)
        final_sum_positions.append(Vec3(30, 1, sp.z))

        if include_zero:
            t_net = f"ztap_{i}"
            m.set_block((28, 0, sp.z + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((28, 1, sp.z + 1), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
            m.set_block((28, 0, sp.z + 2), Block.solid(), allow_shared_solid=True)
            m.set_block((28, 1, sp.z + 2), Block.dust(), net=t_net)
            m.set_block((29, 1, sp.z + 2), Block.glass())
            m.set_block((29, 2, sp.z + 2), Block.dust(), net=t_net)
            m.set_block((28, 2, sp.z + 2), Block.glass())
            m.set_block((28, 3, sp.z + 2), Block.dust(), net=t_net)
            m.set_block((29, 3, sp.z + 2), Block.glass())
            m.set_block((29, 4, sp.z + 2), Block.dust(), net=t_net)
            m.set_block((30, 3, sp.z + 2), Block.glass())
            m.set_block((30, 4, sp.z + 2), Block.repeater(Direction.EAST, delay=1), net=t_net)
            m.allow_net_coupling(s_net, t_net)
            m.allow_net_coupling(t_net, "zero_or")

    z_zero_end = z_last_sum + 4
    if include_zero:
        zero_tap_zs = {z + 2 for z in sum_zs}
        z_zero_start = z_first_sum + 2
        dist = 0
        for z in range(z_zero_start, z_zero_end + 1):
            m.set_block((31, 3, z), Block.glass())
            if z not in zero_tap_zs and dist >= 10 and z < z_zero_end:
                m.set_block((31, 4, z), Block.repeater(Direction.SOUTH, delay=1), net="zero_or")
                dist = 0
            else:
                m.set_block((31, 4, z), Block.dust(), net="zero_or")
                dist += 1
        m.set_block((31, 3, z_zero_end + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((31, 4, z_zero_end + 1), Block.target(), net="zero_or")
        m.set_block((31, 3, z_zero_end + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((31, 4, z_zero_end + 2), Block.torch(Direction.NORTH), net="flag_zero")
        m.set_block((31, 3, z_zero_end + 3), Block.solid(), allow_shared_solid=True)
        m.set_block((31, 4, z_zero_end + 3), Block.dust(), net="flag_zero")

    # Signed overflow = cin_msb XOR cout_msb
    z_ovf = width * slice_pitch + 2
    ovf_xor = m.place(build_xor_gate(), at=(28, 0, z_ovf), name="ovf_xor")

    z_msb_cout = fa_instances[-1].port_pos("cout").z
    z_msb_cin = fa_instances[-1].port_pos("cin").z
    z_msb_sum = final_sum_positions[-1].z

    route_straight(m, (25, 1, z_msb_cout), Direction.EAST, 5, net="cout_out")
    m.allow_net_coupling(f"fa{width - 1}.cout", "cout_out")

    # Tap cout_out via z_msb_cout - 1 onto y = 3 at x = 25 (cleanly between sum at y = 1 and carry at y = 5!)
    m.set_block((26, 1, z_msb_cout - 1), Block.glass())
    m.set_block((26, 2, z_msb_cout - 1), Block.dust(), net="ovf_c")
    m.set_block((25, 2, z_msb_cout - 1), Block.glass())
    m.set_block((25, 3, z_msb_cout - 1), Block.dust(), net="ovf_c")
    route_straight(
        m,
        (25, 3, z_msb_cout),
        Direction.SOUTH,
        (z_ovf - 2) - z_msb_cout,
        support=Block.glass(),
        repeater_interval=6,
        dust_since_refresh=5,
        net="ovf_c",
    )
    m.set_block((25, 2, z_ovf - 2), Block.solid(), net="ovf_c", allow_overwrite=True)
    for step in range(1, 3):
        sz = (z_ovf - 2) + step
        sy = 3 - step
        m.set_block((25, sy - 1, sz), Block.solid(), net="ovf_c", allow_shared_solid=True)
        m.set_block((25, sy, sz), Block.dust(), net="ovf_c")
    m.set_block((26, 0, z_ovf), Block.solid(), allow_shared_solid=True)
    m.set_block((26, 1, z_ovf), Block.repeater(Direction.EAST, delay=1), net="ovf_c")
    m.set_block((27, 0, z_ovf), Block.solid(), allow_shared_solid=True)
    m.set_block((27, 1, z_ovf), Block.dust(), net="ovf_c")
    m.allow_net_coupling("cout_out", "ovf_c")
    m.allow_net_coupling("ovf_c", "ovf_xor.in_a")

    tap_cin_x = 3 if width == 1 else 2
    m.set_block((tap_cin_x, 0, z_msb_cin + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((tap_cin_x, 1, z_msb_cin + 1), Block.repeater(Direction.SOUTH, delay=1), net="ovf_cin")
    res_cin_s = route_straight(
        m,
        (tap_cin_x, 1, z_msb_cin + 2),
        Direction.SOUTH,
        (z_ovf + 2) - (z_msb_cin + 2),
        repeater_interval=11,
        net="ovf_cin",
    )
    route_straight(
        m,
        (tap_cin_x + 1, 1, z_ovf + 2),
        Direction.EAST,
        27 - (tap_cin_x + 1),
        repeater_interval=11,
        dust_since_refresh=res_cin_s.dust_since_refresh,
        net="ovf_cin",
    )
    if width == 1:
        m.allow_net_coupling("fa0.cin", "ovf_cin")
    else:
        m.allow_net_coupling(f"carry_{width - 2}", "ovf_cin")
    m.allow_net_coupling("ovf_cin", "ovf_xor.in_b")

    m.add_bus("a", a_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("b", b_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("cin", fa_instances[0].port_pos("cin"), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("sum", final_sum_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("cout", (30, 1, z_msb_cout), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    if include_zero:
        m.add_port("zero", (31, 4, z_zero_end + 3), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("negative", (30, 1, z_msb_sum), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("overflow", ovf_xor.port_pos("out"), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
