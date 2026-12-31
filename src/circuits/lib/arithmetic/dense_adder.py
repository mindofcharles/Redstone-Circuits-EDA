"""Ultra-dense 3D vertical-stack binary ripple-carry adder and arithmetic/logic core.

Architecture (100% pure deterministic Redstone subset: no pistons, no observers):
- Stacks 1-bit full-adder slices vertically at ``y_pitch = 4`` using compact ``HA`` and
  ``XOR2`` standard cells from ``circuits.stdcells`` with zero horizontal bloat.
- Carry propagates straight upward (``+4 Y`` per bit, exact non-inverting polarity) via
  alternating 1x1 vertical torch towers at ``z = 2`` (even bits) and ``z = 0`` (odd bits),
  keeping total depth to 5 blocks (``z = 0..4``) for the adder and ~9 blocks for the
  multi-operation ALU core (``ADD, SUB, XOR, OR, AND`` + ``cout, slt, sltu``).
"""

from __future__ import annotations

from circuits.lib.arithmetic.dense_alu_lsb import place_decoded_lsb
from circuits.stdcells.library import build_default_stdcell_library
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _place_fa_slice(
    m: Module,
    *,
    ha_mod: Module,
    bit: int,
    y_s: int,
    x_off: int,
    width: int,
    cin_from_west: bool,
) -> dict[str, Vec3]:
    """Place one 1-bit full-adder slice at ``y = y_s .. y_s + 3, x = x_off .. x_off + 16``."""
    h1 = m.place(ha_mod, at=(x_off, y_s, 1), name=f"ha1_{bit}")
    h2 = m.place(ha_mod, at=(x_off + 8, y_s, 1), name=f"ha2_{bit}")

    p_net = f"p_{bit}"
    g_net = f"g_{bit}"
    c_in = f"c_{bit}"
    c_out = f"c_{bit + 1}"
    s_net = f"s_{bit}"

    m.allow_net_coupling(f"ha1_{bit}.sum", p_net)
    m.allow_net_coupling(p_net, f"ha2_{bit}.in_a")
    m.allow_net_coupling(f"ha1_{bit}.cout", g_net)
    m.allow_net_coupling(g_net, c_out)
    m.allow_net_coupling(f"ha2_{bit}.cout", c_out)
    m.allow_net_coupling(c_in, f"ha2_{bit}.in_b")
    m.allow_net_coupling(f"ha2_{bit}.sum", s_net)

    # 1. HA1.sum (x_off+4, y_s+2, 1) -> North to z=0 -> East to x_off+7 -> drop to (x_off+7, y_s+1, 1) -> HA2.a
    m.set_block((x_off + 4, y_s + 1, 0), Block.glass())
    m.set_block((x_off + 4, y_s + 2, 0), Block.dust(), net=p_net)
    m.set_block((x_off + 5, y_s + 1, 0), Block.glass())
    m.set_block((x_off + 5, y_s + 2, 0), Block.repeater(Direction.EAST, delay=1), net=p_net)
    m.set_block((x_off + 6, y_s + 1, 0), Block.solid(), net=p_net)
    m.set_block((x_off + 6, y_s + 2, 0), Block.dust(), net=p_net)
    m.set_block((x_off + 7, y_s, 0), Block.glass())
    m.set_block((x_off + 7, y_s + 1, 0), Block.dust(), net=p_net)
    m.set_block((x_off + 7, y_s, 1), Block.glass())
    m.set_block((x_off + 7, y_s + 1, 1), Block.dust(), net=p_net)

    # 2. HA1.cout (x_off+5, y_s+1, 2) -> climb to y_s+3, z=4 -> East to x_off+14 -> drop onto OR(x_off+14, y_s+1, 2)
    m.set_block((x_off + 6, y_s + 1, 2), Block.solid(), net=g_net)
    m.set_block((x_off + 6, y_s + 2, 2), Block.dust(), net=g_net)
    m.set_block((x_off + 6, y_s + 2, 3), Block.glass())
    m.set_block((x_off + 6, y_s + 3, 3), Block.dust(), net=g_net)
    m.set_block((x_off + 6, y_s + 2, 4), Block.glass())
    m.set_block((x_off + 6, y_s + 3, 4), Block.dust(), net=g_net)
    for xx in range(x_off + 7, x_off + 15):
        is_drop = xx == x_off + 14
        m.set_block(
            (xx, y_s + 2, 4),
            Block.solid() if is_drop else Block.glass(),
            net=g_net if is_drop else None,
        )
        if xx in (x_off + 8, x_off + 12):
            m.set_block((xx, y_s + 3, 4), Block.repeater(Direction.EAST, delay=1), net=g_net)
        else:
            m.set_block((xx, y_s + 3, 4), Block.dust(), net=g_net)
    m.set_block((x_off + 14, y_s + 1, 3), Block.solid(), net=g_net)
    m.set_block((x_off + 14, y_s + 2, 3), Block.dust(), net=g_net)

    # 3. Carry OR node at (x_off+14, y_s+1, 2) receiving HA2.cout (x_off+13, y_s+1, 2) + HA1.cout drop
    m.set_block((x_off + 14, y_s, 2), Block.glass())
    m.set_block((x_off + 14, y_s + 1, 2), Block.dust(), net=c_out)

    # 4. Carry propagation: even bit -> tower at (x_off+16, z=2); odd bit -> tower at (x_off+16, z=0)
    if bit < width - 1:
        if bit % 2 == 0:
            m.set_block((x_off + 15, y_s, 2), Block.glass())
            m.set_block((x_off + 15, y_s + 1, 2), Block.repeater(Direction.EAST, delay=1), net=c_out)
            z_tw = 2
        else:
            # Turn North at x_off+14: z=2 -> z=1 -> z=0, then East to (x_off+16, z=0)!
            m.set_block((x_off + 14, y_s, 1), Block.glass())
            m.set_block((x_off + 14, y_s + 1, 1), Block.dust(), net=c_out)
            m.set_block((x_off + 14, y_s, 0), Block.glass())
            m.set_block((x_off + 14, y_s + 1, 0), Block.dust(), net=c_out)
            m.set_block((x_off + 15, y_s, 0), Block.glass())
            m.set_block((x_off + 15, y_s + 1, 0), Block.repeater(Direction.EAST, delay=1), net=c_out)
            z_tw = 0
        # 1x1 non-inverting torch tower from y_s+1 up +4 to y_s+5 (next slice's y+1!)
        m.set_block((x_off + 16, y_s + 1, z_tw), Block.solid(), net=c_out)
        m.set_block((x_off + 16, y_s + 2, z_tw), Block.torch(Direction.DOWN), net=c_out)
        m.set_block((x_off + 16, y_s + 3, z_tw), Block.solid(), net=c_out)
        m.set_block((x_off + 16, y_s + 4, z_tw), Block.torch(Direction.DOWN), net=c_out)
        m.set_block((x_off + 16, y_s + 5, z_tw), Block.solid(), net=c_out)
        cout_pos = Vec3(x_off + 16, y_s + 5, z_tw)
    else:
        if bit % 2 == 0:
            m.set_block((x_off + 15, y_s, 2), Block.glass())
            m.set_block((x_off + 15, y_s + 1, 2), Block.repeater(Direction.EAST, delay=1), net=c_out)
            cout_pos = Vec3(x_off + 15, y_s + 1, 2)
        else:
            m.set_block((x_off + 14, y_s, 1), Block.glass())
            m.set_block((x_off + 14, y_s + 1, 1), Block.dust(), net=c_out)
            m.set_block((x_off + 14, y_s, 0), Block.glass())
            m.set_block((x_off + 14, y_s + 1, 0), Block.dust(), net=c_out)
            m.set_block((x_off + 15, y_s, 0), Block.glass())
            m.set_block((x_off + 15, y_s + 1, 0), Block.repeater(Direction.EAST, delay=1), net=c_out)
            cout_pos = Vec3(x_off + 15, y_s + 1, 0)

    # 5. Carry-in routing into HA2.b at (x_off+8, y_s+1, 3)
    if cin_from_west:
        # Bit 0 external cin enters on z = 4 at (x_off, y_s+1, 4) facing EAST -> runs to x_off+7 -> (x_off+7, y_s+1, 3)
        for xx in range(x_off, x_off + 8):
            m.set_block((xx, y_s, 4), Block.solid() if y_s == 0 else Block.glass(), allow_shared_solid=True)
            if xx in (x_off, x_off + 1, x_off + 3, x_off + 4):
                m.set_block((xx, y_s + 1, 4), Block.repeater(Direction.EAST, delay=1), net=c_in)
            else:
                m.set_block((xx, y_s + 1, 4), Block.dust(), net=c_in)
        m.set_block((x_off + 7, y_s, 3), Block.solid() if y_s == 0 else Block.glass(), allow_shared_solid=True)
        m.set_block((x_off + 7, y_s + 1, 3), Block.dust(), net=c_in)
        cin_pos = Vec3(x_off, y_s + 1, 4)
    else:
        # Bit > 0 receives carry from previous tower at (x_off+16, y_s+1, z_prev) where z_prev = 2 (odd bit) or 0 (even bit)
        z_prev = 2 if (bit % 2 == 1) else 0
        # Exit South along x_off+16 from z_prev + 1 .. 4!
        # Wait: at z_prev=0 (even bit), z=1..2 on x_off+16 has THIS slice's tower at z=2!
        # So step West to x_off+15 at z=0? No, for even bit, (x_off+15, y_s+1, 0) is FREE!
        if z_prev == 2:
            # Odd bit: z_prev=2 -> exit South at (x_off+16, y_s+1, 3) REP(S) -> (x_off+16, y_s+1, 4) DUST -> West to x_off+7!
            m.set_block((x_off + 16, y_s, 3), Block.glass())
            m.set_block((x_off + 16, y_s + 1, 3), Block.repeater(Direction.SOUTH, delay=1), net=c_in)
            m.set_block((x_off + 16, y_s, 4), Block.glass())
            m.set_block((x_off + 16, y_s + 1, 4), Block.dust(), net=c_in)
            m.set_block((x_off + 15, y_s, 4), Block.glass())
            m.set_block((x_off + 15, y_s + 1, 4), Block.dust(), net=c_in)
        else:
            # Even bit (>0): z_prev=0 -> exit South-East on x_off+17? Keep width compact: exit West at (x_off+15, y_s+1, 0) REP(W)?
            # Wait: at even bit, (x_off+14..15, y_s+1, 0..1) is FREE (no turn to z=0)!
            # Actually at even bit, x_off+15, z=0..1 is AIR, and x_off+15, z=2 has REP(E) (c_out).
            # Even cleaner: put the 2nd tower at (x_off+17, z=2)? NO! Put odd-bit tower at (x_off+16, z=4)!
            # Check (x_off+16, z=4): for odd bit, c_in arrived at (x_off+16, y_s+1, 4) -> wait, odd bit's c_in used z=4!
            # So for even bit (>0), z_prev=0 exits East? No, x_off+16 z=0 -> West to (x_off+15, y_s+1, 0) REP(W)
            # -> (x_off+14, y_s+1, 0) DUST -> (x_off+13, y_s+1, 0) DUST? No, HA2.sum is at (x_off+12, y_s+2, 1)!
            # Simply put z_prev=0 exit SOUTH at x_off+17 (only +1 X) -> z=1..4 -> West into (x_off+15, y_s+1, 4)!
            for zz in range(0, 5):
                m.set_block((x_off + 17, y_s, zz), Block.glass())
                if zz == 2:
                    m.set_block((x_off + 17, y_s + 1, zz), Block.repeater(Direction.SOUTH, delay=1), net=c_in)
                else:
                    m.set_block((x_off + 17, y_s + 1, zz), Block.dust(), net=c_in)
            m.set_block((x_off + 16, y_s, 4), Block.glass())
            m.set_block((x_off + 16, y_s + 1, 4), Block.dust(), net=c_in)
            m.set_block((x_off + 15, y_s, 4), Block.glass())
            m.set_block((x_off + 15, y_s + 1, 4), Block.dust(), net=c_in)

        for xx in range(x_off + 14, x_off + 6, -1):
            m.set_block((xx, y_s, 4), Block.glass())
            if xx in (x_off + 12, x_off + 11, x_off + 9):
                m.set_block((xx, y_s + 1, 4), Block.repeater(Direction.WEST, delay=1), net=c_in)
            else:
                m.set_block((xx, y_s + 1, 4), Block.dust(), net=c_in)
        m.set_block((x_off + 7, y_s, 3), Block.glass())
        m.set_block((x_off + 7, y_s + 1, 3), Block.dust(), net=c_in)
        cin_pos = Vec3(x_off + 16, y_s + 1, z_prev)

    # 6. Output sum[bit] exits NORTH at (x_off+12, y_s+2, 0) REP(NORTH)
    m.set_block((x_off + 12, y_s + 1, 0), Block.glass())
    m.set_block((x_off + 12, y_s + 2, 0), Block.repeater(Direction.NORTH, delay=1), net=s_net)

    return {
        "a": h1.port_pos("a"),
        "b": h1.port_pos("b"),
        "cin": cin_pos,
        "sum": Vec3(x_off + 12, y_s + 2, 0),
        "cout": cout_pos,
        "p": Vec3(x_off + 5, y_s + 2, 0),
        "g": Vec3(x_off + 10, y_s + 3, 4),
    }


def build_dense_adder(width: int = 8) -> Module:
    """Build an ultra-dense ``y_pitch = 4`` vertical-stack ripple-carry binary adder.

    - ``a`` (``width``-bit INPUT, ``signal_dir=EAST``)
    - ``b`` (``width``-bit INPUT, ``signal_dir=EAST``)
    - ``cin`` (1-bit INPUT, ``signal_dir=EAST``)
    - ``sum`` (``width``-bit OUTPUT, ``signal_dir=NORTH``)
    - ``cout`` (1-bit OUTPUT, ``signal_dir=EAST``)
    """
    if width < 1:
        raise ValueError("width must be >= 1")

    lib = build_default_stdcell_library()
    ha_mod = lib.get("HA").module
    m = Module(f"dense_adder_{width}")

    a_pos: list[Vec3] = []
    b_pos: list[Vec3] = []
    sum_pos: list[Vec3] = []
    cin_pos = Vec3(0, 1, 4)
    cout_pos = Vec3(15, 1, 2)

    for bit in range(width):
        info = _place_fa_slice(
            m,
            ha_mod=ha_mod,
            bit=bit,
            y_s=4 * bit,
            x_off=0,
            width=width,
            cin_from_west=(bit == 0),
        )
        a_pos.append(info["a"])
        b_pos.append(info["b"])
        sum_pos.append(info["sum"])
        if bit == 0:
            cin_pos = info["cin"]
        if bit == width - 1:
            cout_pos = info["cout"]

    m.add_bus("a", a_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("b", b_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("cin", cin_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("sum", sum_pos, PortDirection.OUTPUT, signal_dir=Direction.NORTH)
    m.add_port("cout", cout_pos, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def _place_vertical_4tower(
    m: Module,
    *,
    x: int,
    z: int,
    y_bot: int,
    num_slices: int,
    net: str,
) -> None:
    """Build a 1x1 non-inverting vertical torch tower spanning ``y_bot + 4*i`` for ``0..num_slices-1``."""
    m.set_block((x, y_bot, z), Block.solid(), net=net)
    for bit in range(num_slices - 1):
        yb = y_bot + 4 * bit
        m.set_block((x, yb + 1, z), Block.torch(Direction.DOWN), net=net)
        m.set_block((x, yb + 2, z), Block.solid(), net=net)
        m.set_block((x, yb + 3, z), Block.torch(Direction.DOWN), net=net)
        m.set_block((x, yb + 4, z), Block.solid(), net=net)


def build_dense_alu_core(
    width: int = 8, *, decoded_lsb: bool = False, external_carry: bool = False,
) -> Module:
    """Build an ultra-dense ``y_pitch = 4`` vertical-stack ALU core (``ADD, SUB, XOR, OR, AND``).

    Control inputs (all ``signal_dir=EAST`` or ``NORTH``):
    - ``is_sub`` (active-high): inverts ``b`` and supplies the initial carry for subtraction.
    - ``cin`` (present with ``external_carry=True``): receives the carry from a lower slice.
    - ``nen_sum``, ``nen_p``, ``nen_g`` (active-low enables for ``sum``, ``a^b``, ``a&b``;
      setting ``nen_p=0, nen_g=0`` computes ``(a^b)|(a&b) = a|b``; setting all three ``1``
      forces ``y = 0`` for shift/compare wire-OR).

    With ``decoded_lsb=True``, the least-significant slice shares its XOR
    output between arithmetic and logic. This requires the logic enables
    to be inactive whenever ``is_sub`` is asserted.

    Outputs:
    - ``y`` (``width``-bit, ``signal_dir=NORTH``)
    - ``cout`` (1-bit, ``signal_dir=EAST``): unsigned carry-out (``a >=u b`` on subtract)
    """
    if width < 1:
        raise ValueError("width must be >= 1")
    if decoded_lsb and external_carry:
        raise ValueError("The decoded least-significant bit computes its own carry")

    lib = build_default_stdcell_library()
    ha_mod = lib.get("HA").module
    xor_mod = lib.get("XOR2").module
    m = Module(f"dense_alu_core_{width}")

    x_off = 7
    a_pos: list[Vec3] = []
    b_pos: list[Vec3] = []
    y_pos: list[Vec3] = []
    cout_pos = Vec3(x_off + 15, 1, 2)

    # 1. Four 1x1 non-inverting vertical control towers (is_sub at (-2,1,4); nen_p/g/sum at z=-2)
    _place_vertical_4tower(m, x=-2, z=4, y_bot=1, num_slices=width, net="is_sub")
    m.set_block((-3, 0, 4), Block.solid(), allow_shared_solid=True)
    m.set_block((-3, 1, 4), Block.repeater(Direction.EAST, delay=1), net="is_sub")

    if not decoded_lsb:
        # The initial carry enters the full adder through the row at z = 5.
        carry_net = "c_0" if external_carry else "is_sub"
        first_x = 1 if external_carry else -2
        if not external_carry:
            m.allow_net_coupling(carry_net, "c_0")
        for xx in range(first_x, x_off + 1):
            m.set_block((xx, 0, 5), Block.solid(), allow_shared_solid=True)
            if xx in (1, 3, 4):
                m.set_block((xx, 1, 5), Block.repeater(Direction.EAST, delay=1), net=carry_net)
            else:
                m.set_block((xx, 1, 5), Block.dust(), net=carry_net)
        if external_carry:
            m.add_port("cin", (first_x, 1, 5), PortDirection.INPUT, signal_dir=Direction.EAST)

    for tx, tnet in ((9, "nen_p"), (17, "nen_g"), (21, "nen_sum")):
        _place_vertical_4tower(m, x=tx, z=-2, y_bot=2, num_slices=width, net=tnet)
        m.set_block((tx, 1, -1), Block.glass())
        m.set_block((tx, 2, -1), Block.repeater(Direction.NORTH, delay=1), net=tnet)

    # 2. Stack all bit slices vertically at y_pitch = 4
    for bit in range(width):
        y_s = 4 * bit
        fl = Block.solid() if y_s == 0 else Block.glass()

        if bit == 0 and decoded_lsb:
            b_pin, last_carry = place_decoded_lsb(m, ha_mod, lib.get("SUB").module, width)
        else:
            # XOR2(b[bit], is_sub) at (0, y_s, 2) -> b_eff[bit] -> HA1.b (7, y_s+1, 3)
            xo = m.place(xor_mod, at=(0, y_s, 2), name=f"bx_{bit}")
            beff_net = f"beff_{bit}"
            m.allow_net_coupling("is_sub", f"bx_{bit}.in_b")
            m.allow_net_coupling(f"bx_{bit}.out", beff_net)
            m.allow_net_coupling(beff_net, f"ha1_{bit}.in_b")

            m.set_block((-1, y_s, 4), fl, allow_shared_solid=True)
            m.set_block((-1, y_s + 1, 4), Block.repeater(Direction.EAST, delay=1), net="is_sub")

            m.set_block((5, y_s + 1, 3), Block.solid(), net=beff_net)
            m.set_block((5, y_s + 2, 3), Block.dust(), net=beff_net)
            m.set_block((6, y_s, 3), fl, allow_shared_solid=True)
            m.set_block((6, y_s + 1, 3), Block.dust(), net=beff_net)

            # Route a[bit] from (0, y_s+1, 0) East to (6, y_s+1, 0) -> (6, y_s+1, 1) -> HA1.a (7, y_s+1, 1)
            anet = f"a_{bit}"
            m.allow_net_coupling(anet, f"ha1_{bit}.in_a")
            for xx in range(0, 7):
                m.set_block((xx, y_s, 0), fl, allow_shared_solid=True)
                if xx == 0:
                    m.set_block((xx, y_s + 1, 0), Block.repeater(Direction.EAST, delay=1), net=anet)
                else:
                    m.set_block((xx, y_s + 1, 0), Block.dust(), net=anet)
            m.set_block((6, y_s, 1), fl, allow_shared_solid=True)
            m.set_block((6, y_s + 1, 1), Block.dust(), net=anet)

            # Full adder slice at x_off = 7
            info = _place_fa_slice(
                m,
                ha_mod=ha_mod,
                bit=bit,
                y_s=y_s,
                x_off=x_off,
                width=width,
                cin_from_west=(bit == 0),
            )
            if bit == 0:
                m.set_block((x_off, 1, 4), Block.dust(), net="c_0", allow_overwrite=True)
            b_pin = xo.port_pos("a")
            last_carry = info["cout"]
        if bit == width - 1:
            cout_pos = last_carry

        # Output selector at z = -3 .. -1, y = y_s + 2:
        #   p[bit]   at x = 11 (from (11, y_s+2, 0)) -> REP(N)(z=-1) -> COMP(N,SUB)(z=-2), side from x=9->10
        #   g[bit]   at x = 15 (from (13, y_s+3, 3) -> (14,y_s+3,3..1) -> (15,y_s+3,1..0) -> SOLID(15,y_s+2,0) -> REP(N)(z=-1)) -> COMP(N,SUB)(z=-2), side from x=17->16
        #   sum[bit] at x = 19 (from (19, y_s+2, 0)) -> REP(N)(z=-1) -> COMP(N,SUB)(z=-2), side from x=21->20
        pnet = f"p_{bit}"
        gnet = f"g_{bit}"
        snet = f"s_{bit}"
        onet = f"y_{bit}"
        for src_n in (pnet, gnet, snet, "nen_p", "nen_g", "nen_sum"):
            m.allow_net_coupling(src_n, onet)

        if bit != 0 or not decoded_lsb:
            # Tap g[bit] from (13, y_s+3, 3) -> North/East to SOLID(15, y_s+2, 0)
            m.set_block((14, y_s + 2, 3), Block.glass())
            m.set_block((14, y_s + 3, 3), Block.dust(), net=gnet)
            m.set_block((14, y_s + 2, 2), Block.glass())
            m.set_block((14, y_s + 3, 2), Block.repeater(Direction.NORTH, delay=1), net=gnet)
            m.set_block((14, y_s + 2, 1), Block.glass())
            m.set_block((14, y_s + 3, 1), Block.dust(), net=gnet)
            m.set_block((15, y_s + 2, 1), Block.glass())
            m.set_block((15, y_s + 3, 1), Block.dust(), net=gnet)
            m.set_block((15, y_s + 2, 0), Block.solid(), net=gnet)
            m.set_block((15, y_s + 3, 0), Block.dust(), net=gnet)

        # Three gated comparators at (11, y_s+2, -2), (15, y_s+2, -2), (19, y_s+2, -2)
        for cx, cnet, side_x, side_dir, en_net in (
            (11, pnet, 10, Direction.EAST, "nen_p"),
            (15, gnet, 16, Direction.WEST, "nen_g"),
            (19, snet, 20, Direction.WEST, "nen_sum"),
        ):
            m.set_block((cx, y_s + 1, -1), Block.glass())
            m.set_block((cx, y_s + 2, -1), Block.repeater(Direction.NORTH, delay=1), net=cnet)
            m.set_block((cx, y_s + 1, -2), Block.glass())
            m.set_block(
                (cx, y_s + 2, -2),
                Block.comparator(Direction.NORTH, ComparatorMode.SUBTRACT),
                net=onet,
            )
            m.set_block((side_x, y_s + 1, -2), Block.glass())
            m.set_block((side_x, y_s + 2, -2), Block.repeater(side_dir, delay=1), net=en_net)

        # Wired-OR output bar at z = -3, x = 11..19 (REP(W) at x=17 isolates nen_g tower at (17,-2)!)
        for xx in range(11, 20):
            m.set_block((xx, y_s + 1, -3), Block.glass())
            if xx == 17:
                m.set_block((xx, y_s + 2, -3), Block.repeater(Direction.WEST, delay=1), net=onet)
            else:
                m.set_block((xx, y_s + 2, -3), Block.dust(), net=onet)
        m.set_block((15, y_s + 1, -4), Block.glass())
        m.set_block((15, y_s + 2, -4), Block.repeater(Direction.NORTH, delay=1), net=onet)

        a_pos.append(Vec3(0, y_s + 1, 0))
        b_pos.append(b_pin)
        y_pos.append(Vec3(15, y_s + 2, -4))

    m.add_bus("a", a_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("b", b_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("is_sub", Vec3(-3, 1, 4), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("nen_p", Vec3(9, 2, -1), PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_port("nen_g", Vec3(17, 2, -1), PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_port("nen_sum", Vec3(21, 2, -1), PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_bus("y", y_pos, PortDirection.OUTPUT, signal_dir=Direction.NORTH)
    m.add_port("cout", cout_pos, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


__all__ = ["build_dense_adder", "build_dense_alu_core"]
