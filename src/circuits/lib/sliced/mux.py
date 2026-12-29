"""2-wide (col_pitch=2) pure-binary bit-sliced 2:1, 3:1, and 4:1 bus multiplexers."""

from __future__ import annotations

from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _floor_for(y: int) -> Block:
    return Block.solid() if y <= 0 else Block.glass()


def place_2wide_gate_rail(
    m: Module,
    *,
    width: int,
    y_gate: int,
    z_gate: int,
    x_start: int,
    rail_net: str,
    gate_net: str,
    x_offset: int = 0,
) -> Vec3:
    """Build a 2-wide zero-crosstalk control rail gating ``COMPARATOR(SOUTH, SUBTRACT)`` at ``(2*i + x_offset, y_gate, z_gate)``.

    The inverted rail ``rail_net`` runs completely flat at ``(x_start .. 2*width - 1 + x_offset, y_gate - 3, z_gate - 1)``.
    Every 4 blocks (``x = 4*p + 1 + x_offset``), a ``TARGET`` redirects ``rail_net`` into a ``TORCH(DOWN)`` at
    ``y_gate - 2``, strongly powering ``SOLID`` at ``y_gate - 1`` which feeds ``DUST`` at
    ``(4*p + 1 + x_offset, y_gate, z_gate)`` — simultaneously side-gating BOTH bit ``2*p`` and bit ``2*p + 1``!

    Returns the West input pin position ``Vec3(x_start, y_gate - 3, z_gate - 1)`` (``signal_dir=EAST``).
    """
    y_rail = y_gate - 3
    fl_rail = _floor_for(y_rail)
    m.allow_net_coupling(rail_net, gate_net)

    # West entry repeater at x_start
    m.set_block((x_start, y_rail - 1, z_gate - 1), fl_rail, allow_shared_solid=True)
    m.set_block((x_start, y_rail, z_gate - 1), Block.repeater(Direction.EAST, delay=1), net=rail_net)

    tap_xs = {4 * p + 1 + x_offset for p in range((width + 1) // 2)}
    max_x = max(tap_xs) + 1
    dist = 0
    for x in range(x_start + 1, max_x):
        m.set_block((x, y_rail - 1, z_gate - 1), fl_rail, allow_shared_solid=True)
        if x not in tap_xs and dist >= 10 and x < max_x - 1:
            m.set_block((x, y_rail, z_gate - 1), Block.repeater(Direction.EAST, delay=1), net=rail_net)
            dist = 0
        else:
            m.set_block((x, y_rail, z_gate - 1), Block.dust(), net=rail_net)
            dist += 1

        if x in tap_xs:
            m.set_block((x, y_rail - 1, z_gate), fl_rail, allow_shared_solid=True)
            m.set_block((x, y_rail, z_gate), Block.target(), net=rail_net)
            m.set_block((x, y_rail + 1, z_gate), Block.torch(Direction.DOWN), net=gate_net)
            m.set_block((x, y_rail + 2, z_gate), Block.solid(), net=gate_net)
            m.set_block((x, y_gate, z_gate), Block.dust(), net=gate_net)

    return Vec3(x_start, y_rail, z_gate - 1)


def build_sliced_mux2(width: int) -> Module:
    """Build a 2-wide pure-binary 2:1 bus multiplexer (``sel ? b : a``).

    - ``a`` inputs: ``(2*i, 0, 0)``, ``signal_dir=SOUTH``
    - ``b`` inputs: ``(2*i, 4, 0)``, ``signal_dir=SOUTH`` (stacked directly above ``a``)
    - ``sel`` input: West side at ``(-5, 0, 0)``, ``signal_dir=EAST``
    - ``y`` outputs: ``(2*i, 0, 11)``, ``signal_dir=SOUTH``
    """
    if width < 1:
        raise ValueError("width must be at least 1")

    m = Module(f"sliced_mux2_{width}")

    # Gate rail for `a` at (2*i, 0, 2): wants gate_net = sel (so a passes when sel=0, blocked when sel=1).
    # Since place_2wide_gate_rail inverts rail_net -> gate_net, rail_a carries ~sel at y = -3, z = 1!
    rail_a_in = place_2wide_gate_rail(
        m,
        width=width,
        y_gate=0,
        z_gate=2,
        x_start=-1,
        rail_net="nsel_rail",
        gate_net="sel_gate",
    )

    # Gate rail for `b` at (2*i, 5, 4): wants gate_net = ~sel (so b passes when sel=1, blocked when sel=0).
    # Therefore rail_b carries sel at y = 2, z = 3!
    rail_b_in = place_2wide_gate_rail(
        m,
        width=width,
        y_gate=5,
        z_gate=4,
        x_start=-1,
        rail_net="sel_rail",
        gate_net="nsel_gate",
    )

    # West sel driver at (-5, 0, 0) facing EAST -> feeds:
    # (1) sel_rail at (-1, 2, 3) (climbs +2 over z=1..3 at x=-4..-2)
    # (2) nsel_rail at (-1, -3, 1) (inverts via torch at (-4, 0, 0) -> drops -3 to (-1, -3, 1))
    m.set_block((-5, -1, 0), Block.solid(), allow_shared_solid=True)
    m.set_block((-5, 0, 0), Block.repeater(Direction.EAST, delay=1), net="sel_in")
    m.set_block((-4, -1, 0), Block.solid(), allow_shared_solid=True)
    m.set_block((-4, 0, 0), Block.dust(), net="sel_in")

    # Branch 1 (sel -> y = 2, z = 3): (-4,0,1) -> (-4,1,2) -> (-4,2,3) -> (-2,2,3) into rail_b_in (-1, 2, 3)
    m.allow_net_coupling("sel_in", "sel_rail")
    m.set_block((-4, -1, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((-4, 0, 1), Block.dust(), net="sel_in")
    m.set_block((-4, 0, 2), Block.glass())
    m.set_block((-4, 1, 2), Block.dust(), net="sel_in")
    m.set_block((-4, 1, 3), Block.glass())
    m.set_block((-4, 2, 3), Block.dust(), net="sel_in")
    for xx in (-3, -2):
        m.set_block((xx, 1, 3), Block.glass())
        m.set_block((xx, 2, 3), Block.dust(), net="sel_in")
    assert rail_b_in == Vec3(-1, 2, 3)

    # Branch 2 (~sel -> y = -3, z = 1): TARGET(-3, 0, 0) -> TORCH(WEST)(-2, 0, 0) -> step South & drop -3 to (-2, -3, 1)
    m.set_block((-3, 0, 0), Block.target(), net="sel_in")
    m.set_block((-2, -1, 0), Block.solid(), allow_shared_solid=True)
    m.set_block((-2, 0, 0), Block.torch(Direction.WEST), net="nsel_rail")
    m.allow_net_coupling("sel_in", "nsel_rail")
    # Drop from (-2, 0, 0) -> (-2, 0, 1) -> (-3, -1, 1) -> (-3, -2, 2)? Simpler: drop West then South then East!
    # (-2, 0, -1) DUST -> (-3, -1, -1) -> (-4, -2, -1) -> (-5, -3, -1) -> South to z=1 -> East to (-2, -3, 1)!
    m.set_block((-2, -1, -1), Block.solid(), allow_shared_solid=True)
    m.set_block((-2, 0, -1), Block.dust(), net="nsel_rail")
    m.set_block((-3, -2, -1), Block.solid(), allow_shared_solid=True)
    m.set_block((-3, -1, -1), Block.dust(), net="nsel_rail")
    m.set_block((-4, -3, -1), Block.solid(), allow_shared_solid=True)
    m.set_block((-4, -2, -1), Block.dust(), net="nsel_rail")
    m.set_block((-5, -4, -1), Block.solid(), allow_shared_solid=True)
    m.set_block((-5, -3, -1), Block.dust(), net="nsel_rail")
    for zz in (0, 1):
        m.set_block((-5, -4, zz), Block.solid(), allow_shared_solid=True)
        m.set_block((-5, -3, zz), Block.dust(), net="nsel_rail")
    for xx in (-4, -3, -2):
        m.set_block((xx, -4, 1), Block.solid(), allow_shared_solid=True)
        m.set_block((xx, -3, 1), Block.dust(), net="nsel_rail")
    assert rail_a_in == Vec3(-1, -3, 1)

    a_pos: list[Vec3] = []
    b_pos: list[Vec3] = []
    y_pos: list[Vec3] = []

    for i in range(width):
        x = 2 * i
        anet = f"a_{i}"
        bnet = f"b_{i}"
        ynet = f"y_{i}"
        m.allow_net_coupling(anet, ynet)
        m.allow_net_coupling(bnet, ynet)
        m.allow_net_coupling("sel_gate", ynet)
        m.allow_net_coupling("nsel_gate", ynet)

        # a[i] along y = 0: REPEATER(z=0, 1) -> COMP(SOUTH, SUBTRACT)(z=2) -> REPEATER(z=3) -> DUST(z=4..10) -> REPEATER(z=11)
        m.set_block((x, -1, 0), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 0), Block.repeater(Direction.SOUTH, delay=1), net=anet)
        m.set_block((x, -1, 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 1), Block.repeater(Direction.SOUTH, delay=1), net=anet)
        m.set_block((x, -1, 2), Block.glass())
        m.set_block((x, 0, 2), Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT), net=ynet)
        m.set_block((x, -1, 3), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 3), Block.repeater(Direction.SOUTH, delay=1), net=ynet)
        for zz in range(4, 8):
            m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, zz), Block.dust(), net=ynet)
        m.set_block((x, -1, 8), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 8), Block.repeater(Direction.SOUTH, delay=1), net=ynet)
        # (x, 0, 9) SOLID is strongly powered by a_gated AND supports b_gated's DUST(x, 1, 9) -> OR merge!
        m.set_block((x, -1, 10), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 10), Block.dust(), net=ynet)
        m.set_block((x, -1, 11), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 11), Block.repeater(Direction.SOUTH, delay=1), net=ynet)

        # b[i] along y = 4 -> climb to y = 5 at z = 2 -> COMP(SOUTH, SUBTRACT)(z=4) -> drop 5->0 over z = 5..10 into ynet!
        m.set_block((x, 3, 0), Block.glass())
        m.set_block((x, 4, 0), Block.repeater(Direction.SOUTH, delay=1), net=bnet)
        m.set_block((x, 3, 1), Block.glass())
        m.set_block((x, 4, 1), Block.dust(), net=bnet)
        m.set_block((x, 4, 2), Block.glass())
        m.set_block((x, 5, 2), Block.dust(), net=bnet)
        m.set_block((x, 4, 3), Block.glass())
        m.set_block((x, 5, 3), Block.repeater(Direction.SOUTH, delay=1), net=bnet)
        m.set_block((x, 4, 4), Block.glass())
        m.set_block((x, 5, 4), Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT), net=ynet)
        # Drop 5 -> 0 over z = 5..10 using SOLID staircase directly onto ynet DUST at (x, 0, 10)!
        for s in range(5):
            sy = 5 - s
            sz = 5 + s
            m.set_block((x, sy - 1, sz), Block.solid(), net=ynet, allow_shared_solid=True)
            m.set_block((x, sy, sz), Block.dust(), net=ynet)

        a_pos.append(Vec3(x, 0, 0))
        b_pos.append(Vec3(x, 4, 0))
        y_pos.append(Vec3(x, 0, 11))

    m.add_bus("a", a_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("b", b_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("sel", (-5, 0, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("y", y_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


def build_sliced_mux3(width: int) -> Module:
    """Build a 2-wide pure-binary 3:1 bus mux (``sel1 ? c : (sel0 ? b : a)``).

    - ``a`` at ``(2*i, 0, 0)``, ``b`` at ``(2*i, 4, 0)``, ``c`` at ``(2*i, 8, 0)``
    - ``sel0`` and ``sel1`` on West face (``signal_dir=EAST``)
    - ``y`` at ``(2*i, 0, 23)``
    """
    m = Module(f"sliced_mux3_{width}")
    m2 = build_sliced_mux2(width)
    u0 = m.place(m2, at=(0, 0, 0), name="m01")
    u1 = m.place(m2, at=(0, 0, 12), name="mtop")

    # Connect u0.y (2*i, 0, 11) directly into u1.a (2*i, 0, 12) (adjacent, 0 extra blocks!)
    # Route c from (2*i, 8, 0) South to z=7, drop 8->4 over z=8..11 into u1.b (2*i, 4, 12)!
    c_pos: list[Vec3] = []
    for i in range(width):
        x = 2 * i
        m.allow_net_coupling(f"m01.y_{i}", f"mtop.a_{i}")
        cnet = f"c_{i}"
        m.allow_net_coupling(cnet, f"mtop.b_{i}")
        m.set_block((x, 7, 0), Block.glass())
        m.set_block((x, 8, 0), Block.repeater(Direction.SOUTH, delay=1), net=cnet)
        for zz in range(1, 7):
            m.set_block((x, 7, zz), Block.glass())
            m.set_block((x, 8, zz), Block.dust(), net=cnet)
        m.set_block((x, 7, 7), Block.glass())
        m.set_block((x, 8, 7), Block.repeater(Direction.SOUTH, delay=1), net=cnet)
        for s in range(4):
            sy = 8 - s
            sz = 8 + s
            m.set_block((x, sy - 1, sz), Block.solid(), net=cnet, allow_shared_solid=True)
            m.set_block((x, sy, sz), Block.dust(), net=cnet)
        c_pos.append(Vec3(x, 8, 0))

    m.add_bus("a", u0.bus("a").positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("b", u0.bus("b").positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("c", c_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("sel0", u0.port("sel").pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("sel1", u1.port("sel").pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("y", u1.bus("y").positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


def build_sliced_mux4(width: int) -> Module:
    """Build a 2-wide pure-binary 4:1 bus mux (``sel1 ? (sel0 ? d : c) : (sel0 ? b : a)``).

    - ``a`` at ``y=0``, ``b`` at ``y=4``, ``c`` at ``y=12``, ``d`` at ``y=16`` (all ``x=2*i, z=0``)
    - ``sel0`` and ``sel1`` on West face (``signal_dir=EAST``)
    - ``y`` at ``(2*i, 0, 32)``
    """
    m2 = build_sliced_mux2(width)
    m_out = Module(f"sliced_mux4_{width}")
    u01 = m_out.place(m2, at=(0, 0, 0), name="m01")
    u23 = m_out.place(m2, at=(0, 12, 0), name="m23")
    utop = m_out.place(m2, at=(0, 0, 21), name="mtop")
    m_out.set_block((-8, -1, 0), Block.solid(), allow_shared_solid=True)
    m_out.set_block((-8, 0, 0), Block.repeater(Direction.EAST, delay=1), net="sel0_in")
    m_out.set_block((-7, 0, 0), Block.solid(), net="sel0_in")
    for yt in range(1, 12, 2):
        m_out.set_block((-7, yt, 0), Block.torch(Direction.DOWN), net="sel0_in")
        m_out.set_block((-7, yt + 1, 0), Block.solid(), net="sel0_in")
    m_out.set_block((-6, -1, 0), Block.solid(), allow_shared_solid=True)
    m_out.set_block((-6, 0, 0), Block.repeater(Direction.EAST, delay=1), net="sel0_in")
    m_out.set_block((-6, 11, 0), Block.glass())
    m_out.set_block((-6, 12, 0), Block.repeater(Direction.EAST, delay=1), net="sel0_in")
    m_out.allow_net_coupling("sel0_in", "m01.sel_in")
    m_out.allow_net_coupling("sel0_in", "m23.sel_in")

    for i in range(width):
        x = 2 * i
        n0 = f"m01_link_{i}"
        n1 = f"m23_link_{i}"
        m_out.allow_net_coupling(f"m01.y_{i}", n0)
        m_out.allow_net_coupling(n0, f"mtop.a_{i}")
        m_out.allow_net_coupling(f"m23.y_{i}", n1)
        m_out.allow_net_coupling(n1, f"mtop.b_{i}")
        for zz in range(12, 21):
            m_out.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
            m_out.set_block((x, 0, zz), Block.dust(), net=n0)
        for s in range(8):
            sy = 12 - s
            sz = 12 + s
            m_out.set_block((x, sy - 1, sz), Block.solid(), net=n1, allow_shared_solid=True)
            m_out.set_block((x, sy, sz), Block.dust(), net=n1)
        m_out.set_block((x, 3, 20), Block.glass())
        m_out.set_block((x, 4, 20), Block.dust(), net=n1)

    m_out.add_bus("a", u01.bus("a").positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m_out.add_bus("b", u01.bus("b").positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m_out.add_bus("c", u23.bus("a").positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m_out.add_bus("d", u23.bus("b").positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m_out.add_port("sel0", (-8, 0, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m_out.add_port("sel1", utop.port("sel").pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m_out.add_bus("y", utop.bus("y").positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m_out


__all__ = [
    "build_sliced_mux2",
    "build_sliced_mux3",
    "build_sliced_mux4",
    "place_2wide_gate_rail",
]
