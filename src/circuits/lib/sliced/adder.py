"""2-wide (col_pitch=2) pure-binary bit-sliced ripple-carry adder and 3-wide XOR/HA cells."""

from __future__ import annotations

from circuits.lib.sliced.mux import place_2wide_gate_rail
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _floor_for(y: int) -> Block:
    return Block.solid() if y <= 0 else Block.glass()


def place_3wide_xor_ha(
    m: Module,
    *,
    x: int,
    y_f: int,
    z0: int,
    a_net: str,
    b_net: str,
    prefix: str,
    with_and_nxor: bool = True,
    with_or: bool = False,
) -> dict[str, Vec3]:
    """Place a 3-wide (``x .. x+2``, leaving ``x+3`` AIR), 3-tall (``y_f .. y_f+2``) binary XOR/HA cell.

    Inputs at ``z = z0`` on ``y_f`` (``signal_dir=SOUTH``):
    - ``a`` at ``(x + 0, y_f, z0)``
    - ``b`` at ``(x + 2, y_f, z0)``

    Outputs at ``z = z0 + 9`` (``or`` at ``z0 + 10`` if ``with_or``):
    - ``xor`` (`P = A ^ B`): ``(x + 0, y_f, z0 + 9)``
    - ``nxor`` (`~P = ~(A ^ B)`, if ``with_and_nxor`` or ``with_or``): ``(x + 2, y_f, z0 + 9)``
    - ``and`` (`G = A & B = A & ~P`, if ``with_and_nxor`` or ``with_or``): ``(x + 0, y_f + 2, z0 + 9)``
    - ``or`` (`A | B = A | P`, if ``with_or``): ``(x + 2, y_f + 2, z0 + 10)``
    """
    fl = _floor_for(y_f)
    anb = f"{prefix}_anb"
    bna = f"{prefix}_bna"
    p_net = f"{prefix}_p"
    np_net = f"{prefix}_np"
    g_net = f"{prefix}_g"
    or_net = f"{prefix}_or"

    # z0: input repeaters
    m.set_block((x, y_f - 1, z0), fl, allow_shared_solid=True)
    m.set_block((x, y_f, z0), Block.repeater(Direction.SOUTH, delay=1), net=a_net)
    m.set_block((x + 2, y_f - 1, z0), fl, allow_shared_solid=True)
    m.set_block((x + 2, y_f, z0), Block.repeater(Direction.SOUTH, delay=1), net=b_net)

    # A rises onto y_f + 2 over z0 + 1 .. z0 + 4 (boosted at z0 + 3), then drops orthogonally to (x+1, y_f, z0+5).
    m.set_block((x, y_f, z0 + 1), Block.solid(), net=a_net)
    m.set_block((x, y_f + 1, z0 + 1), Block.dust(), net=a_net)
    m.set_block((x, y_f + 1, z0 + 2), Block.glass())
    m.set_block((x, y_f + 2, z0 + 2), Block.dust(), net=a_net)
    m.set_block((x, y_f + 1, z0 + 3), Block.glass())
    m.set_block((x, y_f + 2, z0 + 3), Block.repeater(Direction.SOUTH, delay=1), net=a_net)
    m.set_block((x, y_f + 1, z0 + 4), Block.solid(), net=a_net)
    m.set_block((x, y_f + 2, z0 + 4), Block.dust(), net=a_net)
    m.set_block((x + 1, y_f, z0 + 4), Block.solid(), net=a_net)
    m.set_block((x + 1, y_f + 1, z0 + 4), Block.dust(), net=a_net)
    m.set_block((x + 1, y_f - 1, z0 + 5), fl, allow_shared_solid=True)
    m.set_block((x + 1, y_f, z0 + 5), Block.dust(), net=a_net)

    # B branch and a_nb = A & ~B comparator at z0 + 2 (side B boosted to 15 via REPEATER(WEST))
    m.set_block((x + 2, y_f - 1, z0 + 1), fl, allow_shared_solid=True)
    m.set_block((x + 2, y_f, z0 + 1), Block.dust(), net=b_net)
    m.set_block((x + 2, y_f - 1, z0 + 2), fl, allow_shared_solid=True)
    m.set_block((x + 2, y_f, z0 + 2), Block.dust(), net=b_net)
    m.set_block((x + 1, y_f - 1, z0 + 2), fl, allow_shared_solid=True)
    m.set_block((x + 1, y_f, z0 + 2), Block.repeater(Direction.WEST, delay=1), net=b_net)
    m.set_block((x, y_f - 1, z0 + 2), fl, allow_shared_solid=True)
    m.set_block(
        (x, y_f, z0 + 2),
        Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
        net=anb,
    )
    m.allow_net_coupling(a_net, anb)
    m.allow_net_coupling(b_net, anb)

    # Isolate a_nb and B over z0 + 3 .. z0 + 5; compute b_na = B & ~A at (x + 2, y_f, z0 + 5).
    # B decays to 13 at z0 + 3 and passes via COMP(COMPARE) at z0 + 4 (preserving 13), matching side A = 13.
    for zz in (z0 + 3, z0 + 4, z0 + 5, z0 + 6):
        m.set_block((x, y_f - 1, zz), fl, allow_shared_solid=True)
        m.set_block((x, y_f, zz), Block.repeater(Direction.SOUTH, delay=1), net=anb)
    m.set_block((x + 2, y_f - 1, z0 + 3), fl, allow_shared_solid=True)
    m.set_block((x + 2, y_f, z0 + 3), Block.dust(), net=b_net)
    m.set_block((x + 2, y_f - 1, z0 + 4), fl, allow_shared_solid=True)
    m.set_block(
        (x + 2, y_f, z0 + 4),
        Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
        net=b_net,
    )
    m.set_block((x + 2, y_f - 1, z0 + 5), fl, allow_shared_solid=True)
    m.set_block(
        (x + 2, y_f, z0 + 5),
        Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
        net=bna,
    )
    m.allow_net_coupling(b_net, bna)
    m.allow_net_coupling(a_net, bna)
    m.set_block((x + 2, y_f - 1, z0 + 6), fl, allow_shared_solid=True)
    m.set_block((x + 2, y_f, z0 + 6), Block.repeater(Direction.SOUTH, delay=1), net=bna)

    # Wire-OR P = a_nb | b_na at z0 + 7
    for dx in (0, 1, 2):
        m.set_block((x + dx, y_f - 1, z0 + 7), fl, allow_shared_solid=True)
        m.set_block((x + dx, y_f, z0 + 7), Block.dust(), net=p_net)
    m.allow_net_coupling(anb, p_net)
    m.allow_net_coupling(bna, p_net)

    # Exit P at (x, y_f, z0 + 9)
    m.set_block((x, y_f - 1, z0 + 8), fl, allow_shared_solid=True)
    m.set_block((x, y_f, z0 + 8), Block.repeater(Direction.SOUTH, delay=1), net=p_net)
    m.set_block((x, y_f - 1, z0 + 9), fl, allow_shared_solid=True)
    m.set_block((x, y_f, z0 + 9), Block.repeater(Direction.SOUTH, delay=1), net=p_net)

    outputs: dict[str, Vec3] = {"xor": Vec3(x, y_f, z0 + 9)}

    if with_and_nxor or with_or:
        # ~P via TARGET(x + 2, y_f, z0 + 8) -> TORCH(NORTH)(x + 2, y_f, z0 + 9)
        m.set_block((x + 2, y_f, z0 + 8), Block.target(), net=p_net)
        m.set_block((x + 2, y_f - 1, z0 + 9), fl, allow_shared_solid=True)
        m.set_block((x + 2, y_f, z0 + 9), Block.torch(Direction.NORTH), net=np_net)
        m.allow_net_coupling(p_net, np_net)
        outputs["nxor"] = Vec3(x + 2, y_f, z0 + 9)

        # Continue A along (x, y_f + 2, z0 + 5 .. z0 + 7) decaying to 12, then COMP(COMPARE) at z0 + 8
        # (preserves 12 with diode isolation against P climbing at (x+1, y_f+1, z0+8); 12 - 12 = 0!).
        for zz in range(z0 + 5, z0 + 8):
            m.set_block((x, y_f + 1, zz), Block.glass())
            m.set_block((x, y_f + 2, zz), Block.dust(), net=a_net)
        m.set_block((x, y_f + 1, z0 + 8), Block.glass())
        m.set_block(
            (x, y_f + 2, z0 + 8),
            Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
            net=a_net,
        )
        m.set_block((x, y_f + 1, z0 + 9), Block.glass())
        m.set_block(
            (x, y_f + 2, z0 + 9),
            Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
            net=g_net,
        )
        m.allow_net_coupling(a_net, g_net)
        m.allow_net_coupling(p_net, g_net)
        m.set_block((x + 1, y_f, z0 + 8), Block.glass())
        m.set_block((x + 1, y_f + 1, z0 + 8), Block.dust(), net=p_net)
        m.set_block((x + 1, y_f + 1, z0 + 9), Block.glass())
        m.set_block((x + 1, y_f + 2, z0 + 9), Block.dust(), net=p_net)
        outputs["and"] = Vec3(x, y_f + 2, z0 + 9)

    if with_or:
        # OR = A | B = A | P via backfeed-free dual-weak-power TARGET at (x+2, y_f+2, z0+9).
        m.set_block((x + 1, y_f + 1, z0 + 7), Block.glass())
        m.set_block((x + 1, y_f + 2, z0 + 7), Block.repeater(Direction.EAST, delay=1), net=a_net)
        m.set_block((x + 2, y_f + 1, z0 + 7), Block.glass())
        m.set_block((x + 2, y_f + 2, z0 + 7), Block.dust(), net=a_net)
        m.set_block((x + 2, y_f + 1, z0 + 8), Block.glass())
        m.set_block((x + 2, y_f + 2, z0 + 8), Block.dust(), net=a_net)
        m.set_block((x + 2, y_f + 2, z0 + 9), Block.target(), net=or_net)
        m.set_block((x + 2, y_f + 1, z0 + 10), Block.glass())
        m.set_block((x + 2, y_f + 2, z0 + 10), Block.repeater(Direction.SOUTH, delay=1), net=or_net)
        m.allow_net_coupling(a_net, or_net)
        m.allow_net_coupling(p_net, or_net)
        outputs["or"] = Vec3(x + 2, y_f + 2, z0 + 10)

    return outputs


def place_input_align(m: Module, *, i: int, anet: str, bnet: str) -> None:
    """Align ``a[i] @ (2*i, 4, 0)`` and ``b[i] @ (2*i, 0, 0)`` into Stage 1 HA at ``z = 10``."""
    x = 2 * i
    if i % 2 == 0:
        # Even bit -> HA on y_f = 0 at z = 10: a at (x, 0, 10), b at (x + 2, 0, 10).
        for zz in range(5):
            m.set_block((x, 3, zz), Block.glass())
            m.set_block((x, 4, zz), Block.repeater(Direction.SOUTH, delay=1), net=anet)
        for s in range(4):
            sy = 4 - s
            sz = 5 + s
            m.set_block((x, sy - 1, sz), Block.solid(), net=anet, allow_shared_solid=True)
            m.set_block((x, sy, sz), Block.dust(), net=anet)
        m.set_block((x, -1, 9), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 9), Block.dust(), net=anet)

        for zz in range(3):
            m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, zz), Block.repeater(Direction.SOUTH, delay=1), net=bnet)
        for dx in (0, 1, 2):
            m.set_block((x + dx, -1, 3), Block.solid(), allow_shared_solid=True)
            m.set_block((x + dx, 0, 3), Block.dust(), net=bnet)
        m.set_block((x + 2, -1, 4), Block.solid(), allow_shared_solid=True)
        m.set_block((x + 2, 0, 4), Block.repeater(Direction.SOUTH, delay=1), net=bnet)
        for zz in range(5, 10):
            m.set_block((x + 2, -1, zz), Block.solid(), allow_shared_solid=True)
            m.set_block((x + 2, 0, zz), Block.dust(), net=bnet)
    else:
        # Odd bit -> HA on y_f = 4 at z = 10: a at (x, 4, 10), b at (x + 2, 4, 10).
        for zz in range(9):
            m.set_block((x, 3, zz), Block.glass())
            m.set_block((x, 4, zz), Block.repeater(Direction.SOUTH, delay=1), net=anet)
        m.set_block((x, 3, 9), Block.glass())
        m.set_block((x, 4, 9), Block.dust(), net=anet)

        m.set_block((x, -1, 0), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 0), Block.repeater(Direction.SOUTH, delay=1), net=bnet)
        m.set_block((x, 0, 1), Block.solid(), net=bnet)
        m.set_block((x, 1, 1), Block.dust(), net=bnet)
        m.set_block((x, 1, 2), Block.glass())
        m.set_block((x, 2, 2), Block.dust(), net=bnet)
        m.set_block((x + 1, 1, 2), Block.glass())
        m.set_block((x + 1, 2, 2), Block.dust(), net=bnet)
        m.set_block((x + 1, 2, 3), Block.glass())
        m.set_block((x + 1, 3, 3), Block.dust(), net=bnet)
        m.set_block((x + 1, 3, 4), Block.glass())
        m.set_block((x + 1, 4, 4), Block.dust(), net=bnet)
        for zz in (5, 6, 7):
            m.set_block((x + 1, 3, zz), Block.glass())
            m.set_block((x + 1, 4, zz), Block.repeater(Direction.SOUTH, delay=1), net=bnet)
        m.set_block((x + 1, 3, 8), Block.glass())
        m.set_block((x + 1, 4, 8), Block.dust(), net=bnet)
        m.set_block((x + 2, 3, 8), Block.glass())
        m.set_block((x + 2, 4, 8), Block.dust(), net=bnet)
        m.set_block((x + 2, 3, 9), Block.glass())
        m.set_block((x + 2, 4, 9), Block.repeater(Direction.SOUTH, delay=1), net=bnet)


def place_carry_stage(
    m: Module,
    *,
    width: int,
    z_ha: int,
    ha_prefix: str = "ha",
    enable_carry_rail: bool = False,
) -> tuple[int, Vec3, Vec3]:
    """Place the 2-wide carry chain at ``y = 8, z = z_ha + 13`` and route ``P`` and ``carry`` to Stage 2.

    Assumes Stage 1 ``place_3wide_xor_ha`` cells sit at ``z = z_ha`` (even ``y_f=0``, odd ``y_f=4``)
    with net prefix ``f"{ha_prefix}{i}"``.

    If ``enable_carry_rail`` is True, each bit's dropped carry passes through a 2-wide subtract
    comparator at ``z = z_xor2 - 2`` gated by ``~en_carry`` (so the ALU can disable carry for XOR).

    Returns ``(z_xor2, cin_pos, cout_pos)`` where Stage 2 XOR inputs ``(P, carry)`` land at
    ``((2*i, y_f, z_xor2), (2*i + 2, y_f, z_xor2))``.
    """
    z_out = z_ha + 9  # 19
    z_np_tw = z_out + 4  # 23 (~P 1x1 tower, isolated from G jog at z=21 and P/G turns at z=25)
    z_c = z_out + 7  # 26 (horizontal 2-wide carry chain at y = 8)
    z_gate = z_c + 15 if enable_carry_rail else 0  # 41 when enabled (clears G lifts at z=34/37)
    z_drop = (z_gate + 2) if enable_carry_rail else (z_c + 6)  # 43 or 32
    z_xor2 = z_drop + 11  # 54 or 43

    if enable_carry_rail:
        place_2wide_gate_rail(
            m,
            width=width,
            y_gate=10,
            z_gate=z_gate,
            x_start=-1,
            rail_net="en_carry_rail",
            gate_net="nen_carry_gate",
            x_offset=1,
        )

    # cin entry on West side of carry[0] = SOLID(1, 8, z_c)
    m.set_block((-1, 7, z_c), Block.glass())
    m.set_block((-1, 8, z_c), Block.repeater(Direction.EAST, delay=1), net="c_0")
    m.set_block((0, 7, z_c), Block.glass())
    m.set_block((0, 8, z_c), Block.repeater(Direction.EAST, delay=1), net="c_0")
    m.set_block((1, 8, z_c), Block.solid(), net="c_0")

    for i in range(width):
        x = 2 * i
        cx = x + 2
        y_f = 4 if (i % 2 == 1) else 0
        fl = _floor_for(y_f)
        p_net = f"{ha_prefix}{i}_p"
        np_net = f"{ha_prefix}{i}_np"
        g_net = f"{ha_prefix}{i}_g"
        c_in = f"c_{i}"
        c_prop = f"c_prop_{i}"
        c_out = f"c_{i + 1}"

        # 1. ~P[i] 1x1 non-inverting torch riser at (cx, y_f .. 8, z_np_tw = 23) -> REP(S)(cx, 8, 24..25)
        for zz in (z_out + 1, z_out + 2, z_out + 3):
            m.set_block((cx, y_f - 1, zz), fl, allow_shared_solid=True)
            m.set_block((cx, y_f, zz), Block.repeater(Direction.SOUTH, delay=1), net=np_net)
        m.set_block((cx, y_f, z_np_tw), Block.solid(), net=np_net)
        for yt in range(y_f + 1, 8, 2):
            m.set_block((cx, yt, z_np_tw), Block.torch(Direction.DOWN), net=np_net)
            m.set_block((cx, yt + 1, z_np_tw), Block.solid(), net=np_net)
        for zz in (z_np_tw + 1, z_c - 1):
            m.set_block((cx, 7, zz), Block.glass())
            m.set_block((cx, 8, zz), Block.repeater(Direction.SOUTH, delay=1), net=np_net)

        # 2. Horizontal carry cell at (cx, 8, z_c) and carry[i+1] at SOLID(cx + 1, 8, z_c)
        m.set_block((cx, 7, z_c), Block.glass())
        m.set_block(
            (cx, 8, z_c),
            Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
            net=c_prop,
        )
        m.allow_net_coupling(c_in, c_prop)
        m.allow_net_coupling(np_net, c_prop)
        m.set_block((cx + 1, 8, z_c), Block.solid(), net=c_out)
        m.allow_net_coupling(c_prop, c_out)
        m.allow_net_coupling(g_net, c_out)

        # 3. G[i] from (x, y_f + 2, 19) -> REP(S)(z=20) -> jog to x+1 at z=21 -> past ~P tower (z=22..24)
        y_g = y_f + 2
        m.set_block((x, y_g - 1, z_out + 1), Block.glass())
        m.set_block((x, y_g, z_out + 1), Block.repeater(Direction.SOUTH, delay=1), net=g_net)
        m.set_block((x, y_g - 1, z_out + 2), Block.glass())
        m.set_block((x, y_g, z_out + 2), Block.dust(), net=g_net)
        m.set_block((x + 1, y_g - 1, z_out + 2), Block.glass())
        m.set_block((x + 1, y_g, z_out + 2), Block.dust(), net=g_net)
        for zz in (z_np_tw - 1, z_np_tw, z_np_tw + 1):
            m.set_block((x + 1, y_g - 1, zz), Block.glass())
            m.set_block((x + 1, y_g, zz), Block.repeater(Direction.SOUTH, delay=1), net=g_net)

        if i % 2 == 0:
            # Even G[i] (y_g = 2): step East to x+3 at z=25, climb 2->4 at z=27..28, 1x1 tower at z=30!
            z_g_turn = z_np_tw + 2  # 25
            for xx in (x + 1, x + 2, x + 3):
                m.set_block((xx, 1, z_g_turn), Block.glass())
                m.set_block((xx, 2, z_g_turn), Block.dust(), net=g_net)
            m.set_block((x + 3, 1, z_g_turn + 1), Block.glass())
            m.set_block((x + 3, 2, z_g_turn + 1), Block.dust(), net=g_net)
            m.set_block((x + 3, 2, z_g_turn + 2), Block.glass())
            m.set_block((x + 3, 3, z_g_turn + 2), Block.dust(), net=g_net)
            m.set_block((x + 3, 3, z_g_turn + 3), Block.glass())
            m.set_block((x + 3, 4, z_g_turn + 3), Block.dust(), net=g_net)
            m.set_block((x + 3, 3, z_g_turn + 4), Block.glass())
            m.set_block((x + 3, 4, z_g_turn + 4), Block.repeater(Direction.SOUTH, delay=1), net=g_net)
            # 1x1 non-inverting torch tower at (x + 3, 4..8, z_g_tw = 30)
            z_g_tw = z_g_turn + 5  # 30
            m.set_block((x + 3, 4, z_g_tw), Block.solid(), net=g_net)
            for yt in (5, 7):
                m.set_block((x + 3, yt, z_g_tw), Block.torch(Direction.DOWN), net=g_net)
                m.set_block((x + 3, yt + 1, z_g_tw), Block.solid(), net=g_net)
            for zz in range(z_g_tw - 1, z_c, -1):
                m.set_block((x + 3, 7, zz), Block.glass())
                m.set_block((x + 3, 8, zz), Block.repeater(Direction.NORTH, delay=1), net=g_net)
        else:
            # Odd G[i] (y_g = 6): run along x+1 to z=28, climb East 6->7->8 at z=28 -> REP(N)(x+3, 8, 27)!
            z_g_climb = z_c + 2  # 28 (2 blocks North of even G tower at z=30!)
            for zz in range(z_np_tw + 2, z_g_climb + 1):
                m.set_block((x + 1, 5, zz), Block.glass())
                m.set_block((x + 1, 6, zz), Block.dust(), net=g_net)
            m.set_block((x + 2, 6, z_g_climb), Block.glass())
            m.set_block((x + 2, 7, z_g_climb), Block.dust(), net=g_net)
            m.set_block((x + 3, 7, z_g_climb), Block.glass())
            m.set_block((x + 3, 8, z_g_climb), Block.dust(), net=g_net)
            m.set_block((x + 3, 7, z_c + 1), Block.glass())
            m.set_block((x + 3, 8, z_c + 1), Block.repeater(Direction.NORTH, delay=1), net=g_net)

        # 4. P[i] dodges ~P tower at z=22..24 via x+1, returns to x at z=25, runs South to z_xor2
        m.set_block((x, y_f - 1, z_out + 1), fl, allow_shared_solid=True)
        m.set_block((x, y_f, z_out + 1), Block.dust(), net=p_net)
        m.set_block((x + 1, y_f - 1, z_out + 1), fl, allow_shared_solid=True)
        m.set_block((x + 1, y_f, z_out + 1), Block.dust(), net=p_net)
        for zz in (z_out + 2, z_np_tw - 1, z_np_tw, z_np_tw + 1):
            m.set_block((x + 1, y_f - 1, zz), fl, allow_shared_solid=True)
            m.set_block((x + 1, y_f, zz), Block.repeater(Direction.SOUTH, delay=1), net=p_net)
        z_p_ret = z_np_tw + 2  # 25
        m.set_block((x + 1, y_f - 1, z_p_ret), fl, allow_shared_solid=True)
        m.set_block((x + 1, y_f, z_p_ret), Block.dust(), net=p_net)
        m.set_block((x, y_f - 1, z_p_ret), fl, allow_shared_solid=True)
        m.set_block((x, y_f, z_p_ret), Block.dust(), net=p_net)

        # Repeaters at all z adjacent to even G climb/tower (25..31), mid-run refresh, and carry drop
        rep_zs = set(range(z_c, z_c + 6)) | set(range(z_drop + 4, z_xor2))
        if enable_carry_rail:
            rep_zs |= {z_c + 12}
        for zz in range(z_p_ret + 1, z_xor2):
            m.set_block((x, y_f - 1, zz), fl, allow_shared_solid=True)
            if zz in rep_zs:
                m.set_block((x, y_f, zz), Block.repeater(Direction.SOUTH, delay=1), net=p_net)
            else:
                m.set_block((x, y_f, zz), Block.dust(), net=p_net)

        # 5. Tap carry[i] from SOLID(x + 1, 8, z_c) over y = 10 past risers, drop along x + 1 to (x + 2, y_f, z_xor2 - 1)
        m.set_block((x + 1, 9, z_c), Block.dust(), net=c_in)
        m.set_block((x + 1, 9, z_c + 1), Block.glass())
        m.set_block((x + 1, 10, z_c + 1), Block.dust(), net=c_in)
        m.set_block((x + 1, 9, z_c + 2), Block.glass())
        m.set_block((x + 1, 10, z_c + 2), Block.repeater(Direction.SOUTH, delay=1), net=c_in)
        c_net_post = f"cg_{i}" if enable_carry_rail else c_in
        if enable_carry_rail:
            m.allow_net_coupling(c_in, c_net_post)
            m.allow_net_coupling("nen_carry_gate", c_net_post)
            for zz in range(z_c + 3, z_gate):
                m.set_block((x + 1, 9, zz), Block.glass())
                if zz in (z_c + 8, z_c + 11, z_gate - 1):
                    m.set_block((x + 1, 10, zz), Block.repeater(Direction.SOUTH, delay=1), net=c_in)
                else:
                    m.set_block((x + 1, 10, zz), Block.dust(), net=c_in)
            m.set_block((x + 1, 9, z_gate), Block.glass())
            m.set_block(
                (x + 1, 10, z_gate),
                Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
                net=c_net_post,
            )
            m.set_block((x + 1, 9, z_gate + 1), Block.glass())
            m.set_block((x + 1, 10, z_gate + 1), Block.repeater(Direction.SOUTH, delay=1), net=c_net_post)
        else:
            for zz in range(z_c + 3, z_drop):
                m.set_block((x + 1, 9, zz), Block.glass())
                m.set_block((x + 1, 10, zz), Block.dust(), net=c_in)
        # Drop along x + 1 starting at z_drop down to y_f
        n_drop = 10 - y_f
        for s in range(n_drop):
            sy = 10 - s
            sz = z_drop + s
            m.set_block((x + 1, sy - 1, sz), Block.solid(), net=c_net_post, allow_shared_solid=True)
            m.set_block((x + 1, sy, sz), Block.dust(), net=c_net_post)
        z_land = z_drop + n_drop
        for zz in range(z_land, z_xor2):
            m.set_block((x + 1, y_f - 1, zz), fl, allow_shared_solid=True)
            if zz == z_xor2 - 3 and zz > z_land:
                m.set_block((x + 1, y_f, zz), Block.repeater(Direction.SOUTH, delay=1), net=c_net_post)
            else:
                m.set_block((x + 1, y_f, zz), Block.dust(), net=c_net_post)
        m.set_block((x + 2, y_f - 1, z_xor2 - 1), fl, allow_shared_solid=True)
        m.set_block((x + 2, y_f, z_xor2 - 1), Block.dust(), net=c_net_post)

    # cout output repeater East of SOLID(2*width + 1, 8, z_c)
    cout_x = 2 * width + 2
    m.set_block((cout_x, 7, z_c), Block.glass())
    m.set_block((cout_x, 8, z_c), Block.repeater(Direction.EAST, delay=1), net=f"c_{width}")

    _ = enable_carry_rail
    return z_xor2, Vec3(-1, 8, z_c), Vec3(cout_x, 8, z_c)


def build_sliced_adder(width: int) -> Module:
    """Build a 2-wide (col_pitch=2) pure-binary bit-sliced ripple-carry adder.

    - ``a`` inputs: ``(2*i, 4, 0)``, ``signal_dir=SOUTH``
    - ``b`` inputs: ``(2*i, 0, 0)``, ``signal_dir=SOUTH``
    - ``cin`` input: West side at ``(-1, 8, 23)``, ``signal_dir=EAST``
    - ``sum`` outputs: ``(2*i, 0, 53)``, ``signal_dir=SOUTH``
    - ``cout`` output: East side at ``(2*width + 2, 8, 23)``, ``signal_dir=EAST``
    """
    if width < 1:
        raise ValueError("width must be at least 1")

    m = Module(f"sliced_adder_{width}")
    z_ha = 10

    a_pos: list[Vec3] = []
    b_pos: list[Vec3] = []
    sum_pos: list[Vec3] = []

    for i in range(width):
        x = 2 * i
        anet = f"a_{i}"
        bnet = f"b_{i}"
        a_pos.append(Vec3(x, 4, 0))
        b_pos.append(Vec3(x, 0, 0))

        place_input_align(m, i=i, anet=anet, bnet=bnet)
        y_f = 4 if (i % 2 == 1) else 0
        place_3wide_xor_ha(
            m, x=x, y_f=y_f, z0=z_ha, a_net=anet, b_net=bnet, prefix=f"ha{i}", with_and_nxor=True
        )

    z_xor2, cin_pos, cout_pos = place_carry_stage(m, width=width, z_ha=z_ha, ha_prefix="ha")
    z_sum_out = z_xor2 + 14  # 53

    for i in range(width):
        x = 2 * i
        y_f = 4 if (i % 2 == 1) else 0
        s_net = f"sum{i}_p"
        xor2 = place_3wide_xor_ha(
            m,
            x=x,
            y_f=y_f,
            z0=z_xor2,
            a_net=f"ha{i}_p",
            b_net=f"c_{i}",
            prefix=f"sum{i}",
            with_and_nxor=False,
        )
        z_x2_out = xor2["xor"].z  # 48
        if y_f == 0:
            for zz in range(z_x2_out + 1, z_sum_out):
                m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
                m.set_block((x, 0, zz), Block.dust(), net=s_net)
        else:
            for s in range(4):
                sy = 4 - s
                sz = (z_x2_out + 1) + s
                m.set_block((x, sy - 1, sz), Block.solid(), net=s_net, allow_shared_solid=True)
                m.set_block((x, sy, sz), Block.dust(), net=s_net)
        m.set_block((x, -1, z_sum_out), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_sum_out), Block.repeater(Direction.SOUTH, delay=1), net=s_net)
        sum_pos.append(Vec3(x, 0, z_sum_out))

    m.add_bus("a", a_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("b", b_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("cin", cin_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("sum", sum_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("cout", cout_pos, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


__all__ = ["build_sliced_adder", "place_3wide_xor_ha", "place_carry_stage", "place_input_align"]
