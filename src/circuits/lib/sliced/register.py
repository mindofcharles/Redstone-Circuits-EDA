"""2-wide (col_pitch=2) pure-binary rising-edge master-slave locked-repeater register."""

from __future__ import annotations

from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _place_staggered_lock_rail(
    m: Module,
    *,
    width: int,
    parity: int,
    y_data: int,
    z_lock: int,
    x_start: int,
    net: str,
) -> None:
    """Route a lock rail at ``y_data + 2`` dipping to ``y_data + 1`` at ``x = 2*i + 2`` for bits of ``parity``."""
    max_x = 2 * width + 1
    tap_xs = {2 * i + 2 for i in range(width) if i % 2 == parity}
    drop_xs = {tx - 1 for tx in tap_xs}
    dist = 0
    for x in range(x_start, max_x):
        if x in tap_xs:
            m.set_block((x, y_data, z_lock), Block.solid(), net=net)
            m.set_block((x, y_data + 1, z_lock), Block.dust(), net=net)
            dist += 1
        elif x in drop_xs:
            m.set_block((x, y_data + 1, z_lock), Block.solid(), net=net)
            m.set_block((x, y_data + 2, z_lock), Block.dust(), net=net)
            dist += 1
        elif dist >= 9 and (x + 1) not in tap_xs and (x - 1) not in tap_xs and x < max_x - 1:
            m.set_block((x, y_data + 1, z_lock), Block.glass())
            m.set_block((x, y_data + 2, z_lock), Block.repeater(Direction.EAST, delay=1), net=net)
            dist = 0
        else:
            m.set_block((x, y_data + 1, z_lock), Block.glass())
            m.set_block((x, y_data + 2, z_lock), Block.dust(), net=net)
            dist += 1


def build_sliced_register(width: int) -> Module:
    """Build a 2-wide bit-sliced rising-edge binary register using locked repeaters.

    - ``d`` inputs: ``(2*i, 0, 0)``, ``signal_dir=SOUTH`` (uniform ``col_pitch = 2``)
    - ``q`` outputs: ``(2*i, 0, 14)``, ``signal_dir=SOUTH`` (uniform ``col_pitch = 2``)
    - ``clk`` input: West side at ``(-8, 0, 3)``, ``signal_dir=EAST``
    - ``we`` input: West side at ``(-8, 0, 10)``, ``signal_dir=EAST``

    Even bits sit on ``y = 0`` and odd bits climb to ``y = 4`` over ``z = 1..4`` so every
    bit slice has 4 blocks of horizontal space for side-locking Master (``z = 5``) and Slave
    (``z = 9``) repeaters while staying within ``2*width`` X.
    """
    if width < 1:
        raise ValueError("width must be at least 1")

    m = Module(f"sliced_reg_{width}")
    z_m = 5
    z_s = 9

    # 1. West control generator (x = -8 .. -1, z = 3 .. 10):
    #    clk at (-8, 0, 3) -> Master lock (clk_m) at z_m = 5 + rising-edge 8-gt pulse -> ~w_lock at z_s = 9.
    m.set_block((-8, -1, 3), Block.solid(), allow_shared_solid=True)
    m.set_block((-8, 0, 3), Block.repeater(Direction.EAST, delay=1), net="clk_in")
    m.set_block((-7, -1, 3), Block.solid(), allow_shared_solid=True)
    m.set_block((-7, 0, 3), Block.dust(), net="clk_in")

    # Branch (a): Master lock (clk_m) steps North to z = 2 (2 full blocks away from clk_in at z = 4!)
    m.set_block((-7, -1, 2), Block.solid(), allow_shared_solid=True)
    m.set_block((-7, 0, 2), Block.dust(), net="clk_in")
    m.set_block((-6, -1, 2), Block.solid(), allow_shared_solid=True)
    m.set_block((-6, 0, 2), Block.repeater(Direction.EAST, delay=1), net="clk_m")
    m.allow_net_coupling("clk_in", "clk_m")
    m.set_block((-5, -1, 2), Block.solid(), allow_shared_solid=True)
    m.set_block((-5, 0, 2), Block.dust(), net="clk_m")
    m.set_block((-4, 0, 2), Block.glass())
    m.set_block((-4, 1, 2), Block.dust(), net="clk_m")
    m.set_block((-3, 1, 2), Block.glass())
    m.set_block((-3, 2, 2), Block.dust(), net="clk_m")
    for zz in (3, 4, z_m):
        m.set_block((-3, 1, zz), Block.glass())
        m.set_block((-3, 2, zz), Block.dust(), net="clk_m")
    m.set_block((-2, 1, z_m), Block.glass())
    m.set_block((-2, 2, z_m), Block.dust(), net="clk_m")
    m.set_block((-1, 1, z_m), Block.glass())
    m.set_block((-1, 2, z_m), Block.repeater(Direction.EAST, delay=1), net="clk_m")
    if width > 1:
        # 4-step glass climb y=2 -> y=6 at x = -3..-2, z = z_m + 1 (= 6)
        for dy, px in ((1, -3), (2, -2), (3, -3), (4, -2)):
            m.set_block((px, 1 + dy, z_m + 1), Block.glass())
            m.set_block((px, 2 + dy, z_m + 1), Block.dust(), net="clk_m")
        m.set_block((-2, 5, z_m), Block.glass())
        m.set_block((-2, 6, z_m), Block.dust(), net="clk_m")
        m.set_block((-1, 5, z_m), Block.glass())
        m.set_block((-1, 6, z_m), Block.repeater(Direction.EAST, delay=1), net="clk_m")

    # Branch (b): Rising-edge 8-gt pulse generator on y = 0 (z = 4 .. 10)
    m.set_block((-7, -1, 4), Block.solid(), allow_shared_solid=True)
    m.set_block((-7, 0, 4), Block.dust(), net="clk_in")
    m.set_block((-7, -1, 5), Block.solid(), allow_shared_solid=True)
    m.set_block((-7, 0, 5), Block.repeater(Direction.SOUTH, delay=2), net="clk_f")
    m.allow_net_coupling("clk_in", "clk_f")
    m.set_block((-7, -1, 6), Block.solid(), allow_shared_solid=True)
    m.set_block((-7, 0, 6), Block.repeater(Direction.SOUTH, delay=1), net="clk_f")

    m.set_block((-6, -1, 4), Block.solid(), allow_shared_solid=True)
    m.set_block((-6, 0, 4), Block.dust(), net="clk_in")
    m.set_block((-5, -1, 4), Block.solid(), allow_shared_solid=True)
    m.set_block((-5, 0, 4), Block.dust(), net="clk_in")
    m.set_block((-5, -1, 5), Block.solid(), allow_shared_solid=True)
    m.set_block((-5, 0, 5), Block.repeater(Direction.SOUTH, delay=4), net="clk_d")
    m.allow_net_coupling("clk_in", "clk_d")
    m.set_block((-5, -1, 6), Block.solid(), allow_shared_solid=True)
    m.set_block((-5, 0, 6), Block.repeater(Direction.SOUTH, delay=2), net="clk_d")
    m.set_block((-5, -1, 7), Block.solid(), allow_shared_solid=True)
    m.set_block((-5, 0, 7), Block.dust(), net="clk_d")
    m.set_block((-6, -1, 7), Block.solid(), allow_shared_solid=True)
    m.set_block((-6, 0, 7), Block.repeater(Direction.WEST, delay=1), net="clk_d")

    m.set_block((-7, -1, 7), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (-7, 0, 7),
        Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
        net="clk_p",
    )
    m.allow_net_coupling("clk_f", "clk_p")
    m.allow_net_coupling("clk_d", "clk_p")

    # we input at (-8, 0, 10) -> ~we into East side of (-7, 0, 8)
    m.set_block((-8, -1, 10), Block.solid(), allow_shared_solid=True)
    m.set_block((-8, 0, 10), Block.repeater(Direction.EAST, delay=1), net="we_in")
    m.set_block((-7, 0, 10), Block.solid(), net="we_in")
    m.set_block((-6, -1, 10), Block.solid(), allow_shared_solid=True)
    m.set_block((-6, 0, 10), Block.torch(Direction.WEST), net="nwe")
    m.allow_net_coupling("we_in", "nwe")
    m.set_block((-5, -1, 10), Block.solid(), allow_shared_solid=True)
    m.set_block((-5, 0, 10), Block.dust(), net="nwe")
    m.set_block((-4, -1, 10), Block.solid(), allow_shared_solid=True)
    m.set_block((-4, 0, 10), Block.dust(), net="nwe")
    m.set_block((-4, -1, 9), Block.solid(), allow_shared_solid=True)
    m.set_block((-4, 0, 9), Block.repeater(Direction.NORTH, delay=1), net="nwe")
    m.set_block((-4, -1, 8), Block.solid(), allow_shared_solid=True)
    m.set_block((-4, 0, 8), Block.dust(), net="nwe")
    m.set_block((-5, -1, 8), Block.solid(), allow_shared_solid=True)
    m.set_block((-5, 0, 8), Block.repeater(Direction.WEST, delay=1), net="nwe")
    m.set_block((-6, -1, 8), Block.solid(), allow_shared_solid=True)
    m.set_block((-6, 0, 8), Block.repeater(Direction.WEST, delay=1), net="nwe")

    # w_pulse = max(0, clk_p - ~we) at (-7, 0, 8) -> SOLID(-7, 0, 9) -> TORCH(DOWN)(-7, 1, 9) [~w_lock]
    m.set_block((-7, -1, 8), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (-7, 0, 8),
        Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
        net="w_pulse",
    )
    m.allow_net_coupling("clk_p", "w_pulse")
    m.allow_net_coupling("nwe", "w_pulse")
    m.set_block((-7, 0, 9), Block.solid(), net="w_pulse")
    m.set_block((-7, 1, 9), Block.torch(Direction.DOWN), net="nw_lock")
    m.allow_net_coupling("w_pulse", "nw_lock")

    # Route ~w_lock to (-1, 2, z_s) and (-1, 6, z_s)
    m.set_block((-7, 2, z_s), Block.solid(), net="nw_lock")
    m.set_block((-6, 1, z_s), Block.glass())
    m.set_block((-6, 2, z_s), Block.repeater(Direction.EAST, delay=1), net="nw_lock")
    for xx in (-5, -4, -3, -2):
        m.set_block((xx, 1, z_s), Block.glass())
        m.set_block((xx, 2, z_s), Block.dust(), net="nw_lock")
    m.set_block((-1, 1, z_s), Block.glass())
    m.set_block((-1, 2, z_s), Block.repeater(Direction.EAST, delay=1), net="nw_lock")
    if width > 1:
        for dy, px in ((1, -3), (2, -2), (3, -3), (4, -2)):
            m.set_block((px, 1 + dy, z_s + 1), Block.glass())
            m.set_block((px, 2 + dy, z_s + 1), Block.dust(), net="nw_lock")
        m.set_block((-2, 5, z_s), Block.glass())
        m.set_block((-2, 6, z_s), Block.dust(), net="nw_lock")
        m.set_block((-1, 5, z_s), Block.glass())
        m.set_block((-1, 6, z_s), Block.repeater(Direction.EAST, delay=1), net="nw_lock")

    # 2. Horizontal lock rails across all bit slices on y = 2 (even) and y = 6 (odd).
    _place_staggered_lock_rail(m, width=width, parity=0, y_data=0, z_lock=z_m, x_start=0, net="clk_m")
    _place_staggered_lock_rail(m, width=width, parity=0, y_data=0, z_lock=z_s, x_start=0, net="nw_lock")
    if width > 1:
        _place_staggered_lock_rail(m, width=width, parity=1, y_data=4, z_lock=z_m, x_start=0, net="clk_m")
        _place_staggered_lock_rail(m, width=width, parity=1, y_data=4, z_lock=z_s, x_start=0, net="nw_lock")

    # 3. Bit slices: even bits on y = 0, odd bits climb y=0->4 over z=1..4 and drop y=4->0 over z=10..13.
    d_pos: list[Vec3] = []
    q_pos: list[Vec3] = []
    for i in range(width):
        x = 2 * i
        dnet = f"d_{i}"
        mnet = f"m_{i}"
        qnet = f"q_{i}"
        m.allow_net_coupling(dnet, mnet)
        m.allow_net_coupling("clk_m", mnet)
        m.allow_net_coupling(mnet, qnet)
        m.allow_net_coupling("nw_lock", qnet)

        y_d = 4 if (i % 2 == 1) else 0
        fl_d = Block.glass() if y_d > 0 else Block.solid()

        # Input d[i] at (x, 0, 0)
        m.set_block((x, -1, 0), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 0), Block.repeater(Direction.SOUTH, delay=1), net=dnet)
        if y_d == 0:
            for zz in range(1, z_m):
                m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
                m.set_block((x, 0, zz), Block.dust(), net=dnet)
        else:
            # 4-step glass climb (x, 0, 1) -> (x, 1, 1)? Wait: climb South over z = 1..4:
            # z=1: y=1 on GLASS(y=0); z=2: y=2; z=3: y=3; z=4: y=4!
            # Wait: REPEATER(SOUTH) at (x, 0, 0) needs DUST at (x, 0, 1) before climbing!
            # Wait: REPEATER(SOUTH) at (x, 0, 0) strongly powers SOLID(x, 0, 1) -> DUST(x, 1, 1) -> climb z=2,3,4 to y=4!
            m.set_block((x, 0, 1), Block.solid(), net=dnet)
            m.set_block((x, 1, 1), Block.dust(), net=dnet)
            for s in (1, 2, 3):
                m.set_block((x, s, 1 + s), Block.glass())
                m.set_block((x, 1 + s, 1 + s), Block.dust(), net=dnet)

        # Master locked repeater at (x, y_d, z_m) locked from East by (x + 1, y_d, z_m)
        m.set_block((x, y_d - 1, z_m), fl_d, allow_shared_solid=True)
        m.set_block((x, y_d, z_m), Block.repeater(Direction.SOUTH, delay=1), net=mnet)
        m.set_block((x + 1, y_d - 1, z_m), fl_d, allow_shared_solid=True)
        m.set_block((x + 1, y_d, z_m), Block.repeater(Direction.WEST, delay=1), net="clk_m")

        for zz in range(z_m + 1, z_s):
            m.set_block((x, y_d - 1, zz), fl_d, allow_shared_solid=True)
            m.set_block((x, y_d, zz), Block.dust(), net=mnet)

        # Slave locked repeater at (x, y_d, z_s) locked from East by (x + 1, y_d, z_s)
        m.set_block((x, y_d - 1, z_s), fl_d, allow_shared_solid=True)
        m.set_block((x, y_d, z_s), Block.repeater(Direction.SOUTH, delay=1), net=qnet)
        m.set_block((x + 1, y_d - 1, z_s), fl_d, allow_shared_solid=True)
        m.set_block((x + 1, y_d, z_s), Block.repeater(Direction.WEST, delay=1), net="nw_lock")

        # Output q[i] at (x, 0, 14)
        if y_d == 0:
            for zz in range(z_s + 1, 14):
                m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
                m.set_block((x, 0, zz), Block.dust(), net=qnet)
        else:
            for s in range(4):
                sy = 4 - s
                sz = (z_s + 1) + s
                m.set_block((x, sy - 1, sz), Block.solid(), net=qnet, allow_shared_solid=True)
                m.set_block((x, sy, sz), Block.dust(), net=qnet)
            m.set_block((x, -1, 14), Block.solid(), allow_shared_solid=True)
        m.set_block((x, -1, 14), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 14), Block.repeater(Direction.SOUTH, delay=1), net=qnet)

        d_pos.append(Vec3(x, 0, 0))
        q_pos.append(Vec3(x, 0, 14))

    m.add_bus("d", d_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("clk", (-8, 0, 3), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("we", (-8, 0, 10), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("q", q_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


__all__ = ["build_sliced_register"]
