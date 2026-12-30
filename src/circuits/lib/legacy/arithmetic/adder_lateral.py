"""True-3D lateral-carry adder with direct +Z carry propagation."""

from __future__ import annotations

from circuits.lib.legacy.arithmetic.adders import build_half_adder
from circuits.lib.common.gates import build_xor_gate
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def build_lateral_adder(
    width: int,
    *,
    slice_pitch: int = 4,
    include_zero: bool = True,
) -> Module:
    """Build a true-3D lateral-carry adder with direct +Z carry propagation and zero carry loopback.

    Every bit slice computes ``P_i = a_i ^ b_i`` and ``G_i = a_i & b_i`` in parallel, then
    propagates carry directly South (``+Z``) at ``x = 12, y = 1`` via one comparator and one
    booster repeater per bit (2 Redstone ticks per bit, infinite bit-width range).

    Inputs:
    - ``a[i]`` at ``(0, 1, i * slice_pitch)`` (``signal_dir = EAST``)
    - ``b[i]`` at ``(0, 1, i * slice_pitch + 2)`` (``signal_dir = EAST``)
    - ``cin`` at ``(7, 1, -1)`` (``signal_dir = EAST``)

    Outputs:
    - ``sum[i]`` at ``(23, 1, i * slice_pitch)`` (``signal_dir = EAST``)
    - ``cout`` at ``(23, 1, width * slice_pitch - 1)`` (``signal_dir = EAST``)
    - ``overflow`` at ``(23, 1, width * slice_pitch + 2)`` (``signal_dir = EAST``)
    - ``negative`` at ``sum[width - 1]`` (``signal_dir = EAST``)
    - ``zero`` (when ``include_zero=True``) at ``(27, 4, ...)`` (``signal_dir = SOUTH``)
    """
    if width < 1:
        raise ValueError("width must be at least 1")
    if slice_pitch < 4:
        raise ValueError("slice_pitch must be at least 4")

    p = slice_pitch
    m = Module(f"lateral_adder_{width}b")
    ha_unit = build_half_adder()
    xor_unit = build_xor_gate()

    a_positions: list[Vec3] = []
    b_positions: list[Vec3] = []
    sum_positions: list[Vec3] = []

    # External cin entry at (7, 1, -1) -> DUST(8..12, 1, -1) feeds carry chain at (12, 1, -1)
    m.set_block((7, 0, -1), Block.solid(), allow_shared_solid=True)
    m.set_block((7, 1, -1), Block.repeater(Direction.EAST, delay=1), net="cin_0")
    for x in range(8, 13):
        m.set_block((x, 0, -1), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 1, -1), Block.dust(), net="cin_0")

    for i in range(width):
        z0 = i * p
        ha = m.place(ha_unit, at=(0, 0, z0), name=f"ha1_{i}")
        a_positions.append(ha.port_pos("a"))
        b_positions.append(ha.port_pos("b"))

        g_net = f"g_{i}"
        p_net = f"p_{i}"
        np_net = f"np_{i}"
        cin_net = f"cin_{i}"
        cout_net = f"cout_{i}"
        next_cin_net = f"cin_{i + 1}"
        ctap_net = f"ctap_{i}"

        # 1. G_i = a_i & b_i: ha1.cout (6, 1, z0 + 1) -> REPEATER(EAST) at (11, 1, z0 + 1) -> carry OR node
        for x in range(7, 11):
            m.set_block((x, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0 + 1), Block.dust(), net=g_net)
        m.set_block((11, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((11, 1, z0 + 1), Block.repeater(Direction.EAST, delay=1), net=g_net)
        m.allow_net_coupling(f"ha1_{i}.cout", g_net)
        m.allow_net_coupling(g_net, cout_net)

        # 2. P_i = a_i ^ b_i: ha1.sum (6, 3, z0 + 1) flies East on y = 3 over carry chain -> xor2.in_b (18, 1, z0 + 1)
        m.set_block((7, 2, z0 + 1), Block.glass())
        m.set_block((7, 3, z0 + 1), Block.repeater(Direction.EAST, delay=1), net=p_net)
        m.allow_net_coupling(f"ha1_{i}.sum", p_net)
        for x in range(8, 13):
            m.set_block((x, 2, z0 + 1), Block.glass())
            m.set_block((x, 3, z0 + 1), Block.dust(), net=p_net)
        m.set_block((13, 2, z0 + 1), Block.glass())
        m.set_block((13, 3, z0 + 1), Block.repeater(Direction.EAST, delay=1), net=p_net)
        for x in (14, 15):
            m.set_block((x, 2, z0 + 1), Block.glass())
            m.set_block((x, 3, z0 + 1), Block.dust(), net=p_net)
        m.set_block((16, 2, z0 + 1), Block.solid(), net=p_net)
        m.set_block((16, 3, z0 + 1), Block.dust(), net=p_net)
        m.set_block((17, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((17, 1, z0 + 1), Block.solid(), net=p_net)
        m.set_block((17, 2, z0 + 1), Block.dust(), net=p_net)

        # 3. ~P_i on East side of carry chain (x = 13..16, z = z0):
        #    (16, 3, z0) -> (15, 2, z0) on SOLID(15, 1, z0) -> TORCH(EAST) at (14, 1, z0) ->
        #    REPEATER(WEST) at (13, 1, z0) -> side subtract of COMPARATOR(SOUTH) at (12, 1, z0)!
        m.set_block((16, 2, z0), Block.solid(), net=p_net)
        m.set_block((16, 3, z0), Block.dust(), net=p_net)
        m.set_block((15, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((15, 1, z0), Block.solid(), net=p_net)
        m.set_block((15, 2, z0), Block.dust(), net=p_net)
        m.set_block((14, 1, z0), Block.torch(Direction.EAST), net=np_net)
        m.set_block((13, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((13, 1, z0), Block.repeater(Direction.WEST, delay=1), net=np_net)

        # 4. Lateral carry cell at x = 12, y = 1:
        #    (12, 1, z0): COMPARATOR(SOUTH, SUBTRACT) computes P_i & cin_i
        #    (12, 1, z0 + 1): DUST wired-OR with G_i = cout_i
        #    (12, 1, z0 + 2): REPEATER(SOUTH, 1) refreshes to strength 15 -> next_cin_net
        m.set_block((12, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (12, 1, z0),
            Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
            net=cout_net,
        )
        m.set_block((12, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((12, 1, z0 + 1), Block.dust(), net=cout_net)
        m.set_block((12, 0, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((12, 1, z0 + 2), Block.repeater(Direction.SOUTH, delay=1), net=next_cin_net)
        for zc in range(z0 + 3, z0 + p):
            m.set_block((12, 0, zc), Block.solid(), allow_shared_solid=True)
            m.set_block((12, 1, zc), Block.dust(), net=next_cin_net)
        m.allow_net_coupling(cin_net, cout_net)
        m.allow_net_coupling(np_net, cout_net)
        m.allow_net_coupling(cout_net, next_cin_net)

        # 5. Tap cin_i East from (12, 1, z0 - 1) past ~P_i (repeaters at x=13..15 ignore side z0!) -> xor2.in_a
        for x in (13, 14, 15):
            m.set_block((x, 0, z0 - 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0 - 1), Block.repeater(Direction.EAST, delay=1), net=ctap_net)
        for x in (16, 17):
            m.set_block((x, 0, z0 - 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0 - 1), Block.dust(), net=ctap_net)
        m.allow_net_coupling(cin_net, ctap_net)

        # 6. Second XOR at (18, 0, z0 - 1): sum_i = cin_i ^ P_i -> boost to clean strength-15 output at (25, 1, z0)
        xor2 = m.place(xor_unit, at=(18, 0, z0 - 1), name=f"xor2_{i}")
        m.allow_net_coupling(ctap_net, f"xor2_{i}.in_a")
        m.allow_net_coupling(p_net, f"xor2_{i}.in_b")
        s_net = f"sum_{i}"
        m.set_block((24, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((24, 1, z0), Block.repeater(Direction.EAST, delay=1), net=s_net)
        m.set_block((25, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((25, 1, z0), Block.dust(), net=s_net)
        m.allow_net_coupling(f"xor2_{i}.out", s_net)
        sum_positions.append(Vec3(25, 1, z0))

    # Final cout runs East along z_cout = width * p - 1 from x = 13 to x = 25
    z_cout = width * p - 1
    cout_final_net = f"cin_{width}"
    m.set_block((13, 0, z_cout), Block.solid(), allow_shared_solid=True)
    m.set_block((13, 1, z_cout), Block.repeater(Direction.EAST, delay=1), net="cout_out")
    route_straight(m, (14, 1, z_cout), Direction.EAST, 25 - 14, net="cout_out")
    m.allow_net_coupling(cout_final_net, "cout_out")

    # Signed overflow = cin_{W-1} XOR cout
    z_ovf = width * p + 1
    ovf_xor = m.place(xor_unit, at=(18, 0, z_ovf), name="ovf_xor")
    m.set_block((24, 0, z_ovf + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((24, 1, z_ovf + 1), Block.repeater(Direction.EAST, delay=1), net="ovf_out")
    m.set_block((25, 0, z_ovf + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((25, 1, z_ovf + 1), Block.dust(), net="ovf_out")
    m.allow_net_coupling("ovf_xor.out", "ovf_out")

    # Tap cout South at (16, 1, z_cout) -> ovf_xor.in_a (18, 1, z_ovf)
    m.set_block((16, 0, z_cout + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((16, 1, z_cout + 1), Block.repeater(Direction.SOUTH, delay=1), net="ovf_c")
    m.set_block((16, 0, z_ovf), Block.solid(), allow_shared_solid=True)
    m.set_block((16, 1, z_ovf), Block.dust(), net="ovf_c")
    m.set_block((17, 0, z_ovf), Block.solid(), allow_shared_solid=True)
    m.set_block((17, 1, z_ovf), Block.dust(), net="ovf_c")
    m.allow_net_coupling("cout_out", "ovf_c")
    m.allow_net_coupling("ovf_c", "ovf_xor.in_a")

    # Tap cin_{W-1} -> climb over P_{W-1} (y=3) to (12, 5, z_ovf_ladder) ->
    # South along x = 12, y = 5 to z_ovf + 2 -> descend East into ovf_xor.in_b (18, 1, z_ovf + 2)
    z_msb_cin = (width - 1) * p - 1
    if width > 1:
        z_lad = z_msb_cin
        m.set_block((11, 0, z_lad), Block.solid(), allow_shared_solid=True)
        m.set_block((11, 1, z_lad), Block.repeater(Direction.WEST, delay=1), net="ovf_cin")
        m.allow_net_coupling(f"cin_{width - 1}", "ovf_cin")
        m.set_block((10, 0, z_lad), Block.solid(), allow_shared_solid=True)
        m.set_block((10, 1, z_lad), Block.dust(), net="ovf_cin")
    else:
        z_lad = z_msb_cin - 2
        m.set_block((10, 0, z_msb_cin - 1), Block.solid(), allow_shared_solid=True)
        m.set_block((10, 1, z_msb_cin - 1), Block.repeater(Direction.NORTH, delay=1), net="ovf_cin")
        m.allow_net_coupling("cin_0", "ovf_cin")
        m.set_block((10, 0, z_lad), Block.solid(), allow_shared_solid=True)
        m.set_block((10, 1, z_lad), Block.dust(), net="ovf_cin")
    m.set_block((9, 1, z_lad), Block.glass())
    m.set_block((9, 2, z_lad), Block.dust(), net="ovf_cin")
    m.set_block((10, 2, z_lad), Block.glass())
    m.set_block((10, 3, z_lad), Block.dust(), net="ovf_cin")
    m.set_block((9, 3, z_lad), Block.glass())
    m.set_block((9, 4, z_lad), Block.dust(), net="ovf_cin")
    m.set_block((10, 4, z_lad), Block.glass())
    m.set_block((10, 5, z_lad), Block.dust(), net="ovf_cin")
    m.set_block((11, 4, z_lad), Block.glass())
    m.set_block((11, 5, z_lad), Block.repeater(Direction.EAST, delay=1), net="ovf_cin")
    m.set_block((12, 4, z_lad), Block.glass())
    m.set_block((12, 5, z_lad), Block.dust(), net="ovf_cin")
    route_straight(
        m,
        (12, 5, z_lad + 1),
        Direction.SOUTH,
        (z_ovf + 2) - (z_lad + 1),
        support=Block.glass(),
        repeater_interval=8,
        dust_since_refresh=1,
        net="ovf_cin",
    )
    # Descend 4 steps East from (12, 5, z_ovf + 2) -> (16, 1, z_ovf + 2) -> (17, 1, z_ovf + 2) -> ovf_xor.in_b
    m.set_block((12, 4, z_ovf + 2), Block.solid(), net="ovf_cin", allow_overwrite=True)
    for step in range(1, 5):
        sx = 12 + step
        sy = 5 - step
        m.set_block((sx, sy - 1, z_ovf + 2), Block.solid(), net="ovf_cin", allow_shared_solid=True)
        m.set_block((sx, sy, z_ovf + 2), Block.dust(), net="ovf_cin")
    m.set_block((17, 0, z_ovf + 2), Block.solid(), allow_shared_solid=True)
    m.set_block((17, 1, z_ovf + 2), Block.dust(), net="ovf_cin")
    m.allow_net_coupling("ovf_cin", "ovf_xor.in_b")

    if include_zero:
        z_zero_start = sum_positions[0].z - 2
        z_zero_end = sum_positions[-1].z - 1
        zero_taps: set[int] = set()
        for i, sp in enumerate(sum_positions):
            zt = sp.z - 2
            zero_taps.add(zt)
            z_net = f"ztap_{i}"
            # Tap sum[i] at (25, 1, z0) North -> (25, 1, z0 - 2) -> climb East on z0 - 2 -> zero_or at x = 28, y = 4
            m.set_block((25, 0, sp.z - 1), Block.solid(), allow_shared_solid=True)
            m.set_block((25, 1, sp.z - 1), Block.repeater(Direction.NORTH, delay=1), net=z_net)
            m.set_block((25, 0, zt), Block.solid(), allow_shared_solid=True)
            m.set_block((25, 1, zt), Block.dust(), net=z_net)
            m.set_block((26, 1, zt), Block.glass())
            m.set_block((26, 2, zt), Block.dust(), net=z_net)
            m.set_block((25, 2, zt), Block.glass())
            m.set_block((25, 3, zt), Block.dust(), net=z_net)
            m.set_block((26, 3, zt), Block.glass())
            m.set_block((26, 4, zt), Block.dust(), net=z_net)
            m.set_block((27, 3, zt), Block.glass())
            m.set_block((27, 4, zt), Block.repeater(Direction.EAST, delay=1), net=z_net)
            m.allow_net_coupling(f"sum_{i}", z_net)
            m.allow_net_coupling(z_net, "zero_or")

        dist = 0
        for z in range(z_zero_start, z_zero_end + 1):
            m.set_block((28, 3, z), Block.glass())
            if z not in zero_taps and dist >= 10 and z < z_zero_end:
                m.set_block((28, 4, z), Block.repeater(Direction.SOUTH, delay=1), net="zero_or")
                dist = 0
            else:
                m.set_block((28, 4, z), Block.dust(), net="zero_or")
                dist += 1
        m.set_block((28, 3, z_zero_end + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((28, 4, z_zero_end + 1), Block.target(), net="zero_or")
        m.set_block((28, 3, z_zero_end + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((28, 4, z_zero_end + 2), Block.torch(Direction.NORTH), net="flag_zero")
        m.set_block((28, 3, z_zero_end + 3), Block.solid(), allow_shared_solid=True)
        m.set_block((28, 4, z_zero_end + 3), Block.dust(), net="flag_zero")
        m.add_port("zero", (28, 4, z_zero_end + 3), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)

    m.add_bus("a", a_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("b", b_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("cin", (7, 1, -1), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("sum", sum_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("cout", (25, 1, z_cout), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("overflow", (25, 1, z_ovf + 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("negative", sum_positions[-1], PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
