"""Unified seven-operation true-3D ALU bit-slice core."""

from __future__ import annotations

from circuits.lib.legacy.arithmetic.adders import build_half_adder
from circuits.lib.legacy.arithmetic.alu_core_flags import wire_core_south_flags
from circuits.lib.common.gates import build_not_gate, build_xor_gate
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def build_unified_alu_core(
    width: int,
    *,
    slice_pitch: int = 4,
) -> Module:
    """Build a true-3D unified 7-operation ALU core (ADD, SUB, XOR, AND, OR, SLT, SLTU).

    Computes all seven non-shift RV32I ALU operations inside a single compact 4-wide
    three-dimensional slab using one controlled B-inverter, one HalfAdder (computing
    ``P_i = a_i ^ b'_i`` and ``G_i = a_i & b'_i``), a direct +Z lateral carry chain,
    carry-gated second XOR (``S_i = P_i ^ (en_cin & cin_i)``), and vertical wired-OR
    output masking:
        ``out_i = (en_s & S_i) | (en_g & G_i) | (bit0_only: en_slt & slt | en_sltu & sltu)``.

    When all output enables are disabled (``n_en_s = n_en_g = n_en_slt = n_en_sltu = 1``),
    every ``out[i]`` cleanly outputs 0 so an overhead 3D barrel shifter can wired-OR
    directly onto the same output bus.

    Control inputs (all on the North edge, ``signal_dir = SOUTH``):
    - ``is_sub`` (active-high): inverts ``b`` and asserts ``cin_0 = 1``
    - ``n_en_cin`` (active-low): 0 enables carry into ``xor2`` (ADD/SUB/SLT/SLTU), 1 kills it
    - ``n_en_s`` (active-low): 0 enables ``S_i`` onto ``out`` (ADD/SUB/XOR/OR)
    - ``n_en_g`` (active-low): 0 enables ``G_i`` onto ``out`` (AND/OR)
    - ``n_en_slt`` (active-low): 0 enables signed ``SLT`` onto ``out[0]``
    - ``n_en_sltu`` (active-low): 0 enables unsigned ``SLTU`` onto ``out[0]``
    """
    if width < 2 or (width & (width - 1)) != 0:
        raise ValueError("width must be a power of two >= 2")
    if slice_pitch < 4:
        raise ValueError("slice_pitch must be at least 4")

    p = slice_pitch
    m = Module(f"unified_alu_core_{width}b")
    ha_unit = build_half_adder()
    xor_unit = build_xor_gate()
    not_unit = build_not_gate()

    a_positions: list[Vec3] = []
    b_positions: list[Vec3] = []
    out_positions: list[Vec3] = []

    # --- Overhead control spines running along +Z (all enter at z = -2, signal_dir = SOUTH) ---
    # 1. is_sub spine at x = 0, y = 4 (taps at z0 + 1 for binv, plus z = -2 for cin_0!)
    z_sub_end = (width - 1) * p + 1
    sub_tap_zs = {-2} | {i * p + 1 for i in range(width)}
    m.set_block((0, 3, -3), Block.glass())
    m.set_block((0, 4, -3), Block.repeater(Direction.SOUTH, delay=1), net="is_sub")
    dist = 0
    for z in range(-2, z_sub_end + 1):
        if z in sub_tap_zs:
            m.set_block((0, 3, z), Block.solid(), net="is_sub")
            m.set_block((0, 4, z), Block.dust(), net="is_sub")
            dist += 1
        elif dist >= 9 and z < z_sub_end:
            m.set_block((0, 3, z), Block.glass())
            m.set_block((0, 4, z), Block.repeater(Direction.SOUTH, delay=1), net="is_sub")
            dist = 0
        else:
            m.set_block((0, 3, z), Block.glass())
            m.set_block((0, 4, z), Block.dust(), net="is_sub")
            dist += 1

    # Tap is_sub East from (0, 4, -2) -> drop along z = -2 -> cin_0 at (21, 1, -1)
    m.set_block((1, 3, -2), Block.glass())
    m.set_block((1, 4, -2), Block.repeater(Direction.EAST, delay=1), net="cin_0")
    m.allow_net_coupling("is_sub", "cin_0")
    route_straight(m, (2, 4, -2), Direction.EAST, 14, support=Block.glass(), repeater_interval=10, net="cin_0")
    m.set_block((16, 3, -2), Block.solid(), net="cin_0", allow_overwrite=True)
    for step in range(1, 4):
        sx = 16 + step
        sy = 4 - step
        m.set_block((sx, sy - 1, -2), Block.solid(), net="cin_0", allow_shared_solid=True)
        m.set_block((sx, sy, -2), Block.dust(), net="cin_0")
    m.set_block((20, 0, -2), Block.solid(), allow_shared_solid=True)
    m.set_block((20, 1, -2), Block.dust(), net="cin_0")
    m.set_block((21, 0, -2), Block.solid(), allow_shared_solid=True)
    m.set_block((21, 1, -2), Block.dust(), net="cin_0")
    m.set_block((21, 0, -1), Block.solid(), allow_shared_solid=True)
    m.set_block((21, 1, -1), Block.dust(), net="cin_0")

    # 2. n_en_cin spine at x = 30, y = 4 (above xor2 at y=0..2, cleanly below g_hi at y=6!)
    z_ncin_end = (width - 1) * p - 2
    ncin_tap_zs = {i * p - 2 for i in range(width)}
    m.set_block((30, 3, -3), Block.glass())
    m.set_block((30, 4, -3), Block.repeater(Direction.SOUTH, delay=1), net="n_en_cin")
    dist = 0
    for z in range(-2, z_ncin_end + 1):
        if z in ncin_tap_zs:
            m.set_block((30, 3, z), Block.solid(), net="n_en_cin")
            m.set_block((30, 4, z), Block.dust(), net="n_en_cin")
            dist += 1
        elif dist >= 9 and z < z_ncin_end:
            m.set_block((30, 3, z), Block.glass())
            m.set_block((30, 4, z), Block.repeater(Direction.SOUTH, delay=1), net="n_en_cin")
            dist = 0
        else:
            m.set_block((30, 3, z), Block.glass())
            m.set_block((30, 4, z), Block.dust(), net="n_en_cin")
            dist += 1

    # 3. n_en_s spine at x = 39, y = 3 (drops West -> REPEATER(WEST) at x=37 -> DUST(15) at (36, 1, z0 + 1))
    z_mask_end = (width - 1) * p + 1
    mask_tap_zs = {i * p + 1 for i in range(width)}
    m.set_block((39, 2, -3), Block.glass())
    m.set_block((39, 3, -3), Block.repeater(Direction.SOUTH, delay=1), net="n_en_s")
    dist = 0
    for z in range(-2, z_mask_end + 1):
        if z in mask_tap_zs:
            m.set_block((39, 2, z), Block.solid(), net="n_en_s")
            m.set_block((39, 3, z), Block.dust(), net="n_en_s")
            dist += 1
        elif dist >= 9 and z < z_mask_end:
            m.set_block((39, 2, z), Block.glass())
            m.set_block((39, 3, z), Block.repeater(Direction.SOUTH, delay=1), net="n_en_s")
            dist = 0
        else:
            m.set_block((39, 2, z), Block.glass())
            m.set_block((39, 3, z), Block.dust(), net="n_en_s")
            dist += 1

    # 4. n_en_g spine at x = 39, y = 8 (drops West -> REPEATER(WEST) at x=37 -> DUST(15) at (36, 6, z0 + 1))
    m.set_block((39, 7, -3), Block.glass())
    m.set_block((39, 8, -3), Block.repeater(Direction.SOUTH, delay=1), net="n_en_g")
    dist = 0
    for z in range(-2, z_mask_end + 1):
        if z in mask_tap_zs:
            m.set_block((39, 7, z), Block.solid(), net="n_en_g")
            m.set_block((39, 8, z), Block.dust(), net="n_en_g")
            dist += 1
        elif dist >= 9 and z < z_mask_end:
            m.set_block((39, 7, z), Block.glass())
            m.set_block((39, 8, z), Block.repeater(Direction.SOUTH, delay=1), net="n_en_g")
            dist = 0
        else:
            m.set_block((39, 7, z), Block.glass())
            m.set_block((39, 8, z), Block.dust(), net="n_en_g")
            dist += 1

    # --- Per-bit slices (i = 0 .. width - 1) ---
    for i in range(width):
        z0 = i * p
        a_net = f"in_a_{i}"
        b_net = f"in_b_{i}"
        nb_net = f"nb_{i}"
        bp_net = f"bp_{i}"
        nis_net = f"nis_{i}"
        g_net = f"g_{i}"
        ghi_net = f"ghi_{i}"
        p_net = f"p_{i}"
        np_net = f"np_{i}"
        cin_net = f"cin_{i}"
        cout_net = f"cout_{i}"
        next_cin_net = f"cin_{i + 1}"
        ctap_net = f"ctap_{i}"
        ceff_net = f"ceff_{i}"
        sraw_net = f"sraw_{i}"
        sgate_net = f"sgate_{i}"
        ggate_net = f"ggate_{i}"
        out_net = f"core_out_{i}"

        # A. Input a[i] straight East along z0 (repeaters at x=1..5 isolate from z0 + 1!)
        m.set_block((0, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((0, 1, z0), Block.dust(), net=a_net)
        for x in range(1, 6):
            m.set_block((x, 0, z0), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0), Block.repeater(Direction.EAST, delay=1), net=a_net)
        for x in (6, 7, 8):
            m.set_block((x, 0, z0), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0), Block.dust(), net=a_net)
        a_positions.append(Vec3(0, 1, z0))

        # B. 1-Wide Controlled B-Inverter along z0 + 2: b'_i = b_i ^ is_sub
        m.set_block((0, 0, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((0, 1, z0 + 2), Block.dust(), net=b_net)
        b_positions.append(Vec3(0, 1, z0 + 2))
        for x in (1, 2):
            m.set_block((x, 0, z0 + 2), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0 + 2), Block.repeater(Direction.EAST, delay=1), net=b_net)
        m.set_block((3, 0, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((3, 1, z0 + 2), Block.solid(), net=b_net)
        m.set_block((4, 0, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((4, 1, z0 + 2), Block.repeater(Direction.EAST, delay=1), net=b_net)
        m.set_block((5, 0, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((5, 1, z0 + 2), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net=bp_net)
        m.set_block((6, 0, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((6, 1, z0 + 2), Block.repeater(Direction.EAST, delay=1), net=bp_net)
        m.set_block((3, 2, z0 + 2), Block.torch(Direction.DOWN), net=nb_net)
        m.set_block((3, 3, z0 + 2), Block.solid(), net=nb_net)
        m.set_block((4, 2, z0 + 2), Block.glass())
        m.set_block((4, 3, z0 + 2), Block.repeater(Direction.EAST, delay=1), net=nb_net)
        m.set_block((5, 2, z0 + 2), Block.glass())
        m.set_block((5, 3, z0 + 2), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net=bp_net)
        m.set_block((6, 2, z0 + 2), Block.solid(), net=bp_net)
        m.set_block((6, 3, z0 + 2), Block.dust(), net=bp_net)
        m.set_block((7, 0, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((7, 1, z0 + 2), Block.solid(), net=bp_net)
        m.set_block((7, 2, z0 + 2), Block.dust(), net=bp_net)
        m.set_block((8, 0, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((8, 1, z0 + 2), Block.repeater(Direction.EAST, delay=1), net=bp_net)
        m.allow_net_coupling(b_net, bp_net)
        m.allow_net_coupling(nb_net, bp_net)
        m.allow_net_coupling("is_sub", bp_net)
        m.allow_net_coupling(nis_net, bp_net)

        m.set_block((1, 2, z0 + 1), Block.solid(), net="is_sub")
        m.set_block((1, 3, z0 + 1), Block.dust(), net="is_sub")
        m.set_block((2, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((2, 1, z0 + 1), Block.solid(), net="is_sub")
        m.set_block((2, 2, z0 + 1), Block.dust(), net="is_sub")
        m.set_block((3, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((3, 1, z0 + 1), Block.repeater(Direction.EAST, delay=1), net="is_sub")
        m.set_block((4, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((4, 1, z0 + 1), Block.solid(), net="is_sub")
        m.set_block((5, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((5, 1, z0 + 1), Block.dust(), net="is_sub")
        m.set_block((4, 2, z0 + 1), Block.torch(Direction.DOWN), net=nis_net)
        m.set_block((4, 3, z0 + 1), Block.solid(), net=nis_net)
        m.set_block((5, 2, z0 + 1), Block.glass())
        m.set_block((5, 3, z0 + 1), Block.dust(), net=nis_net)

        # C. HalfAdder ha1 at (9, 0, z0): computes G_i (15, 1, z0+1) and P_i (15, 3, z0+1)
        m.place(ha_unit, at=(9, 0, z0), name=f"ha1_{i}")
        m.allow_net_coupling(a_net, f"ha1_{i}.in_a")
        m.allow_net_coupling(bp_net, f"ha1_{i}.in_b")

        # G_i -> carry OR at (21, 1, z0 + 1) AND 1x1 +4 torch tower at (18, 1..5, z0 + 2) -> y=6 East!
        # REPEATER at (18, 1, z0 + 1) isolates g_net from strongly-powered SOLID(18, 1, z0 + 2) of ghi tower!
        for x in (16, 17):
            m.set_block((x, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0 + 1), Block.dust(), net=g_net)
        m.set_block((18, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((18, 1, z0 + 1), Block.repeater(Direction.EAST, delay=1), net=g_net)
        m.set_block((19, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((19, 1, z0 + 1), Block.dust(), net=g_net)
        m.set_block((20, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((20, 1, z0 + 1), Block.repeater(Direction.EAST, delay=1), net=g_net)
        m.allow_net_coupling(f"ha1_{i}.cout", g_net)
        m.allow_net_coupling(g_net, cout_net)

        # 1x1 non-inverting torch tower at (18, 1..5, z0 + 2) -> step +1 to y=6 at (20, 6, z0 + 1) -> East to x=35
        m.set_block((16, 0, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((16, 1, z0 + 2), Block.dust(), net=ghi_net)
        m.allow_net_coupling(g_net, ghi_net)
        m.set_block((17, 0, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((17, 1, z0 + 2), Block.repeater(Direction.EAST, delay=1), net=ghi_net)
        m.set_block((18, 1, z0 + 2), Block.solid(), net=ghi_net)
        for ys in (1, 3):
            m.set_block((18, ys + 1, z0 + 2), Block.torch(Direction.DOWN), net=ghi_net)
            m.set_block((18, ys + 2, z0 + 2), Block.solid(), net=ghi_net)
        m.set_block((19, 4, z0 + 2), Block.glass())
        m.set_block((19, 5, z0 + 2), Block.repeater(Direction.EAST, delay=1), net=ghi_net)
        m.set_block((20, 4, z0 + 2), Block.glass())
        m.set_block((20, 5, z0 + 2), Block.dust(), net=ghi_net)
        m.set_block((21, 5, z0 + 2), Block.glass())
        m.set_block((21, 6, z0 + 2), Block.dust(), net=ghi_net)
        m.set_block((21, 5, z0 + 1), Block.glass())
        m.set_block((21, 6, z0 + 1), Block.dust(), net=ghi_net)
        m.set_block((22, 5, z0 + 1), Block.glass())
        m.set_block((22, 6, z0 + 1), Block.repeater(Direction.EAST, delay=1), net=ghi_net)
        route_straight(
            m,
            (23, 6, z0 + 1),
            Direction.EAST,
            34 - 23,
            support=Block.glass(),
            repeater_interval=10,
            net=ghi_net,
        )
        m.set_block((34, 5, z0), Block.glass())
        m.set_block((34, 6, z0), Block.dust(), net=ghi_net)
        m.set_block((35, 5, z0), Block.glass())
        m.set_block((35, 6, z0), Block.repeater(Direction.EAST, delay=1), net=ghi_net)

        # P_i flies East on y = 3, z0 + 1 (REPEATER at x=18 isolates from ghi torch tower at (18, 3, z0+2)!)
        # Drops at x = 24..25 -> REPEATER(EAST) at x = 26, 27, 28 (isolates from n_en_cin drop on z0 + 2!) -> xor2.in_b (29)
        m.set_block((16, 2, z0 + 1), Block.glass())
        m.set_block((16, 3, z0 + 1), Block.repeater(Direction.EAST, delay=1), net=p_net)
        m.allow_net_coupling(f"ha1_{i}.sum", p_net)
        m.set_block((17, 2, z0 + 1), Block.glass())
        m.set_block((17, 3, z0 + 1), Block.dust(), net=p_net)
        m.set_block((18, 2, z0 + 1), Block.glass())
        m.set_block((18, 3, z0 + 1), Block.repeater(Direction.EAST, delay=1), net=p_net)
        for x in (19, 20, 21):
            m.set_block((x, 2, z0 + 1), Block.glass())
            m.set_block((x, 3, z0 + 1), Block.dust(), net=p_net)
        m.set_block((22, 2, z0 + 1), Block.glass())
        m.set_block((22, 3, z0 + 1), Block.repeater(Direction.EAST, delay=1), net=p_net)
        m.set_block((23, 2, z0 + 1), Block.glass())
        m.set_block((23, 3, z0 + 1), Block.dust(), net=p_net)
        m.set_block((24, 2, z0 + 1), Block.solid(), net=p_net)
        m.set_block((24, 3, z0 + 1), Block.dust(), net=p_net)
        m.set_block((25, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((25, 1, z0 + 1), Block.solid(), net=p_net)
        m.set_block((25, 2, z0 + 1), Block.dust(), net=p_net)
        for x in (26, 27, 28):
            m.set_block((x, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0 + 1), Block.repeater(Direction.EAST, delay=1), net=p_net)

        # ~P_i on East side of carry chain (x = 22..25, z = z0)
        m.set_block((25, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((25, 1, z0), Block.solid(), net=p_net)
        m.set_block((25, 2, z0), Block.dust(), net=p_net)
        m.set_block((24, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((24, 1, z0), Block.solid(), net=p_net)
        m.set_block((24, 2, z0), Block.dust(), net=p_net)
        m.set_block((23, 1, z0), Block.torch(Direction.EAST), net=np_net)
        m.set_block((22, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((22, 1, z0), Block.repeater(Direction.WEST, delay=1), net=np_net)

        # D. Lateral carry cell at x = 21, y = 1
        m.set_block((21, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (21, 1, z0),
            Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
            net=cout_net,
        )
        m.set_block((21, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((21, 1, z0 + 1), Block.dust(), net=cout_net)
        m.set_block((21, 0, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((21, 1, z0 + 2), Block.repeater(Direction.SOUTH, delay=1), net=next_cin_net)
        for zc in range(z0 + 3, z0 + p):
            m.set_block((21, 0, zc), Block.solid(), allow_shared_solid=True)
            m.set_block((21, 1, zc), Block.dust(), net=next_cin_net)
        m.allow_net_coupling(cin_net, cout_net)
        m.allow_net_coupling(np_net, cout_net)
        m.allow_net_coupling(cout_net, next_cin_net)

        # E. Carry tap East at z0 - 1, gated by n_en_cin at (26, 1, z0 - 1) -> xor2.in_a (29, 1, z0 - 1)
        for x in (22, 23, 24, 25):
            m.set_block((x, 0, z0 - 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0 - 1), Block.repeater(Direction.EAST, delay=1), net=ctap_net)
        m.set_block((26, 0, z0 - 1), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (26, 1, z0 - 1),
            Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
            net=ceff_net,
        )
        for x in (27, 28):
            m.set_block((x, 0, z0 - 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0 - 1), Block.repeater(Direction.EAST, delay=1), net=ceff_net)
        m.allow_net_coupling(cin_net, ctap_net)
        m.allow_net_coupling(ctap_net, ceff_net)
        m.allow_net_coupling("n_en_cin", ceff_net)

        # Drop n_en_cin West from spine (30, 4, z0 - 2) -> (29, 3) -> (28, 2) on SOLID(28, 1) ->
        # REPEATER(WEST) at (27, 1) -> DUST(power=15) at (26, 1, z0 - 2)!
        m.set_block((29, 2, z0 - 2), Block.solid(), net="n_en_cin")
        m.set_block((29, 3, z0 - 2), Block.dust(), net="n_en_cin")
        m.set_block((28, 0, z0 - 2), Block.solid(), allow_shared_solid=True)
        m.set_block((28, 1, z0 - 2), Block.solid(), net="n_en_cin")
        m.set_block((28, 2, z0 - 2), Block.dust(), net="n_en_cin")
        m.set_block((27, 0, z0 - 2), Block.solid(), allow_shared_solid=True)
        m.set_block((27, 1, z0 - 2), Block.repeater(Direction.WEST, delay=1), net="n_en_cin")
        m.set_block((26, 0, z0 - 2), Block.solid(), allow_shared_solid=True)
        m.set_block((26, 1, z0 - 2), Block.dust(), net="n_en_cin")

        # F. Second XOR at (29, 0, z0 - 1): S_i = P_i ^ (en_cin & cin_i) -> out at (34, 1, z0)
        m.place(xor_unit, at=(29, 0, z0 - 1), name=f"xor2_{i}")
        m.allow_net_coupling(ceff_net, f"xor2_{i}.in_a")
        m.allow_net_coupling(p_net, f"xor2_{i}.in_b")

        m.set_block((35, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((35, 1, z0), Block.repeater(Direction.EAST, delay=1), net=sraw_net)
        m.allow_net_coupling(f"xor2_{i}.out", sraw_net)

        # G. Dual vertical output mask at x = 36: (en_s & S_i) on y=1, (en_g & G_i) on y=6
        # Both side-gating controls refresh via REPEATER(WEST) at x=37 -> DUST(power=15) at x=36!
        m.set_block((38, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((38, 1, z0 + 1), Block.solid(), net="n_en_s")
        m.set_block((38, 2, z0 + 1), Block.dust(), net="n_en_s")
        m.set_block((37, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((37, 1, z0 + 1), Block.repeater(Direction.WEST, delay=1), net="n_en_s")
        m.set_block((36, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((36, 1, z0 + 1), Block.dust(), net="n_en_s")

        m.set_block((38, 5, z0 + 1), Block.glass())
        m.set_block((38, 6, z0 + 1), Block.solid(), net="n_en_g")
        m.set_block((38, 7, z0 + 1), Block.dust(), net="n_en_g")
        m.set_block((37, 5, z0 + 1), Block.glass())
        m.set_block((37, 6, z0 + 1), Block.repeater(Direction.WEST, delay=1), net="n_en_g")
        m.set_block((36, 5, z0 + 1), Block.glass())
        m.set_block((36, 6, z0 + 1), Block.dust(), net="n_en_g")

        m.set_block((36, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (36, 1, z0),
            Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
            net=sgate_net,
        )
        for x in (37, 38):
            m.set_block((x, 0, z0), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0), Block.repeater(Direction.EAST, delay=1), net=sgate_net)
        for x in (39, 40, 41):
            m.set_block((x, 0, z0), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0), Block.dust(), net=sgate_net)
        m.set_block((42, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((42, 1, z0), Block.repeater(Direction.EAST, delay=1), net=sgate_net)

        m.set_block((36, 5, z0), Block.glass())
        m.set_block(
            (36, 6, z0),
            Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
            net=ggate_net,
        )
        for x in (37, 38):
            m.set_block((x, 5, z0), Block.glass())
            m.set_block((x, 6, z0), Block.repeater(Direction.EAST, delay=1), net=ggate_net)
        # Descend G_i gated from (39, 6, z0) -> (43, 2, z0) on SOLID(43, 1, z0)
        m.set_block((39, 5, z0), Block.solid(), net=ggate_net)
        m.set_block((39, 6, z0), Block.dust(), net=ggate_net)
        for step in range(1, 5):
            sx = 39 + step
            sy = 6 - step
            m.set_block((sx, sy - 1, z0), Block.solid(), net=ggate_net, allow_shared_solid=True)
            m.set_block((sx, sy, z0), Block.dust(), net=ggate_net)

        # Merge SOLID at (43, 1, z0) -> clean output at (45, 1, z0)
        m.set_block((43, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((43, 1, z0), Block.solid(), net=out_net, allow_overwrite=True)
        m.set_block((44, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((44, 1, z0), Block.repeater(Direction.EAST, delay=1), net=out_net)
        m.set_block((45, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((45, 1, z0), Block.dust(), net=out_net)

        m.allow_net_coupling(sraw_net, sgate_net)
        m.allow_net_coupling("n_en_s", sgate_net)
        m.allow_net_coupling(ghi_net, ggate_net)
        m.allow_net_coupling("n_en_g", ggate_net)
        m.allow_net_coupling(sgate_net, ggate_net)
        m.allow_net_coupling(sgate_net, out_net)
        m.allow_net_coupling(ggate_net, out_net)
        out_positions.append(Vec3(45, 1, z0))

    z_cout, z_ovf = wire_core_south_flags(
        m, width=width, p=p, xor_unit=xor_unit, not_unit=not_unit
    )

    m.add_bus("a", a_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("b", b_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("is_sub", (0, 4, -3), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("n_en_cin", (30, 4, -3), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("n_en_s", (39, 3, -3), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("n_en_g", (39, 8, -3), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("n_en_sltu", (41, 8, -3), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("n_en_slt", (43, 8, -3), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("out", out_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("cout", (33, 1, z_cout), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("overflow", (36, 1, z_ovf + 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("negative", out_positions[-1], PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
