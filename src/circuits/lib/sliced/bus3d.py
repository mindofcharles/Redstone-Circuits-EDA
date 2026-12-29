"""3D bit-sliced vertical bus shafts, active-high-lock latch, and synchronous reset register."""

from __future__ import annotations

from circuits.lib.sliced.mux import place_2wide_gate_rail
from circuits.lib.sliced.register import _place_staggered_lock_rail, build_sliced_register
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def place_bus_run_z(
    m: Module,
    *,
    width: int,
    x0: int = 0,
    y: int,
    z0: int,
    z1: int,
    nets: list[str],
    pitch: int = 2,
    floor: Block | None = None,
) -> None:
    """Route a ``width``-bit parallel bus along Z at ``(x0 + pitch*i, y, z0..z1)``."""
    fl = floor if floor is not None else (Block.solid() if y <= 0 else Block.glass())
    step = 1 if z1 >= z0 else -1
    zdir = Direction.SOUTH if step > 0 else Direction.NORTH
    for i in range(width):
        x = x0 + pitch * i
        net = nets[i]
        dist = 5
        z = z0
        while True:
            m.set_block((x, y - 1, z), fl, allow_shared_solid=True)
            if z != z0 and z != z1 and dist >= 8:
                m.set_block((x, y, z), Block.repeater(zdir, delay=1), net=net)
                dist = 0
            else:
                m.set_block((x, y, z), Block.dust(), net=net)
                dist += 1
            if z == z1:
                break
            z += step


def place_bus_up_shaft(
    m: Module,
    *,
    width: int,
    x0: int = 0,
    z: int,
    y_bot: int,
    y_top: int,
    nets: list[str],
    pitch: int = 2,
    entry_dir: Direction = Direction.SOUTH,
    exit_dir: Direction = Direction.SOUTH,
) -> None:
    """Place a 1-deep ``1x1`` non-inverting torch up-shaft for a ``width``-bit bus.

    Requires ``y_top >= y_bot`` and ``(y_top - y_bot) % 4 == 0``.
    Places an input ``REPEATER(entry_dir)`` directly behind ``(x, y_bot, z)`` and an
    output ``REPEATER(exit_dir)`` directly ahead of ``(x, y_top, z)``.
    """
    if y_top < y_bot or (y_top - y_bot) % 4 != 0:
        raise ValueError(f"y_top={y_top} must be y_bot={y_bot} + 4*k")
    fl_bot = Block.solid() if y_bot <= 0 else Block.glass()
    fl_top = Block.solid() if y_top <= 0 else Block.glass()
    dz_in = -1 if entry_dir is Direction.SOUTH else 1
    dz_out = 1 if exit_dir is Direction.SOUTH else -1

    for i in range(width):
        x = x0 + pitch * i
        net = nets[i]
        m.set_block((x, y_bot - 1, z + dz_in), fl_bot, allow_shared_solid=True)
        m.set_block((x, y_bot, z + dz_in), Block.repeater(entry_dir, delay=1), net=net)
        m.set_block((x, y_bot, z), Block.solid(), net=net)
        for yt in range(y_bot + 1, y_top, 2):
            m.set_block((x, yt, z), Block.torch(Direction.DOWN), net=net)
            m.set_block((x, yt + 1, z), Block.solid(), net=net)
        m.set_block((x, y_top - 1, z + dz_out), fl_top, allow_shared_solid=True)
        m.set_block((x, y_top, z + dz_out), Block.repeater(exit_dir, delay=1), net=net)


def place_bus_shift_x(
    m: Module,
    *,
    width: int,
    x0: int,
    x1: int,
    y: int,
    z_start: int,
    nets: list[str],
    pitch: int = 2,
    z_dir: Direction = Direction.SOUTH,
) -> int:
    """Shift a ``width``-bit parallel bus horizontally from ``x0`` to ``x1`` on a single Y plane.

    Uses a planar 2-block-pitch staircase moving in ``z_dir`` (``SOUTH`` or ``NORTH``),
    occupying ``z_start .. z_end`` where ``abs(z_end - z_start) == 2 * (width - 1) + 2``.
    Returns ``z_end`` (the final Z coordinate reached on ``x1 + pitch * i``).
    """
    if x1 == x0:
        return z_start
    dz = 1 if z_dir is Direction.SOUTH else -1
    dx = 1 if x1 > x0 else -1
    hdir = Direction.EAST if dx > 0 else Direction.WEST
    fl = Block.solid() if y <= 0 else Block.glass()
    z_end = z_start + dz * (2 * width)

    # Outer bit turns first so inner bits run straight past without crossing!
    order = range(width - 1, -1, -1) if dx > 0 else range(width)
    for rank, i in enumerate(order):
        xs = x0 + pitch * i
        xd = x1 + pitch * i
        zt = z_start + dz * (2 * rank + 1)
        net = nets[i]

        # Run along xs from z_start to zt inclusive
        dist = 0
        z = z_start
        while True:
            m.set_block((xs, y - 1, z), fl, allow_shared_solid=True)
            if z == z_start or (z != zt and dist >= 9):
                m.set_block((xs, y, z), Block.repeater(z_dir, delay=1), net=net)
                dist = 0
            else:
                m.set_block((xs, y, z), Block.dust(), net=net)
                dist += 1
            if z == zt:
                break
            z += dz

        # Run horizontally along zt from xs + dx to xd inclusive (repeater right at xs + dx!)
        dist = 0
        x = xs + dx
        while True:
            m.set_block((x, y - 1, zt), fl, allow_shared_solid=True)
            if x == xs + dx or (x != xd and dist >= 9):
                m.set_block((x, y, zt), Block.repeater(hdir, delay=1), net=net)
                dist = 0
            else:
                m.set_block((x, y, zt), Block.dust(), net=net)
                dist += 1
            if x == xd:
                break
            x += dx

        # Turn into z_dir along xd from zt + dz to z_end inclusive (refresh at entry AND z_end!)
        dist = 0
        z = zt + dz
        while True:
            m.set_block((xd, y - 1, z), fl, allow_shared_solid=True)
            if z == zt + dz or z == z_end or dist >= 8:
                m.set_block((xd, y, z), Block.repeater(z_dir, delay=1), net=net)
                dist = 0
            else:
                m.set_block((xd, y, z), Block.dust(), net=net)
                dist += 1
            if z == z_end:
                break
            z += dz

    return z_end


def place_bus_down_shaft(
    m: Module,
    *,
    width: int,
    x0: int = 0,
    z: int,
    y_top: int,
    y_bot: int,
    nets: list[str],
    pitch: int = 2,
    entry_dir: Direction = Direction.SOUTH,
    exit_dir: Direction = Direction.SOUTH,
) -> None:
    """Place a 2-deep ``1x2`` non-inverting vertical downward torch ladder for a ``width``-bit bus.

    Occupies Z columns ``z`` and ``z + 1`` across ``y_bot .. y_top`` (requires
    ``y_top >= y_bot`` and ``(y_top - y_bot) % 4 == 0``).
    - Entry repeater drives ``SOLID(x, y_top, z)`` from North (``entry_dir=SOUTH``, at ``z - 1``).
    - Exit repeater reads ``SOLID(x, y_bot, z)`` heading North (``z - 1``) or South (Wait: ``z + 1``
      at ``y_bot`` is AIR, so exiting South places ``REPEATER(SOUTH)`` at ``(x, y_bot, z + 1)``!).
    """
    if y_top < y_bot or (y_top - y_bot) % 4 != 0:
        raise ValueError(f"y_top={y_top} must be y_bot={y_bot} + 4*k")
    fl_top = Block.solid() if y_top <= 0 else Block.glass()
    fl_bot = Block.solid() if y_bot <= 0 else Block.glass()

    for i in range(width):
        x = x0 + pitch * i
        net = nets[i]
        inv_net = f"{net}_dn_inv"
        m.allow_net_coupling(net, inv_net)

        if entry_dir is Direction.SOUTH:
            m.set_block((x, y_top - 1, z - 1), fl_top, allow_shared_solid=True)
            m.set_block((x, y_top, z - 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
        elif entry_dir is Direction.NORTH:
            # Entering North into (x, y_top, z): step via (x, y_top, z + 2) -> SOLID? No, z+1 has TORCH!
            # Climb over to y_top + 1? Better: mirror shaft (put first SOLID at z + 1)!
            raise ValueError("place_bus_down_shaft requires entry_dir=SOUTH (use z-1 entry)")
        else:
            raise ValueError("entry_dir must be SOUTH")

        m.set_block((x, y_top, z), Block.solid(), net=net)
        for ys in range(y_top, y_bot, -4):
            # Half-stage 1: SOLID(z, ys) -> TORCH(NORTH)(z+1, ys) -> DUST(z+1, ys-1) -> SOLID(z+1, ys-2)
            m.set_block((x, ys, z + 1), Block.torch(Direction.NORTH), net=inv_net)
            m.set_block((x, ys - 1, z + 1), Block.dust(), net=inv_net)
            m.set_block((x, ys - 2, z + 1), Block.solid(), net=inv_net)
            # Half-stage 2: SOLID(z+1, ys-2) -> TORCH(SOUTH)(z, ys-2) -> DUST(z, ys-3) -> SOLID(z, ys-4)
            m.set_block((x, ys - 2, z), Block.torch(Direction.SOUTH), net=net)
            m.set_block((x, ys - 3, z), Block.dust(), net=net)
            m.set_block((x, ys - 4, z), Block.solid(), net=net)

        if exit_dir is Direction.SOUTH:
            m.set_block((x, y_bot - 1, z + 1), fl_bot, allow_shared_solid=True)
            m.set_block((x, y_bot, z + 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
        elif exit_dir is Direction.NORTH:
            m.set_block((x, y_bot - 1, z - 1), fl_bot, allow_shared_solid=True)
            m.set_block((x, y_bot, z - 1), Block.repeater(Direction.NORTH, delay=1), net=net)
        else:
            raise ValueError("exit_dir must be SOUTH or NORTH")


def build_sliced_latch(width: int) -> Module:
    """Build a 2-wide active-high-lock transparent latch (transparent when ``lock=0``, held when ``lock=1``).

    - ``d`` inputs: ``(2*i, 0, 0)``, ``signal_dir=SOUTH``
    - ``q`` outputs: ``(2*i, 0, 10)``, ``signal_dir=SOUTH``
    - ``lock`` input: West side at ``(-4, 2, 5)``, ``signal_dir=EAST``
    """
    if width < 1:
        raise ValueError("width must be at least 1")

    m = Module(f"sliced_latch_{width}")
    z_l = 5

    # Lock input on West side feeds y = 2 (even bits) and y = 6 (odd bits)
    m.set_block((-4, 1, z_l), Block.glass())
    m.set_block((-4, 2, z_l), Block.repeater(Direction.EAST, delay=1), net="lock_in")
    for xx in (-3, -2):
        m.set_block((xx, 1, z_l), Block.glass())
        m.set_block((xx, 2, z_l), Block.dust(), net="lock_in")
    m.set_block((-1, 1, z_l), Block.glass())
    m.set_block((-1, 2, z_l), Block.repeater(Direction.EAST, delay=1), net="lock_in")
    if width > 1:
        for dy, px in ((1, -3), (2, -2), (3, -3), (4, -2)):
            m.set_block((px, 1 + dy, z_l + 1), Block.glass())
            m.set_block((px, 2 + dy, z_l + 1), Block.dust(), net="lock_in")
        m.set_block((-2, 5, z_l), Block.glass())
        m.set_block((-2, 6, z_l), Block.dust(), net="lock_in")
        m.set_block((-1, 5, z_l), Block.glass())
        m.set_block((-1, 6, z_l), Block.repeater(Direction.EAST, delay=1), net="lock_in")

    _place_staggered_lock_rail(m, width=width, parity=0, y_data=0, z_lock=z_l, x_start=0, net="lock_in")
    if width > 1:
        _place_staggered_lock_rail(m, width=width, parity=1, y_data=4, z_lock=z_l, x_start=0, net="lock_in")

    d_pos: list[Vec3] = []
    q_pos: list[Vec3] = []
    for i in range(width):
        x = 2 * i
        dnet = f"d_{i}"
        qnet = f"q_{i}"
        m.allow_net_coupling(dnet, qnet)
        m.allow_net_coupling("lock_in", qnet)
        y_d = 4 if (i % 2 == 1) else 0
        fl_d = Block.glass() if y_d > 0 else Block.solid()

        m.set_block((x, -1, 0), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 0), Block.repeater(Direction.SOUTH, delay=1), net=dnet)
        if y_d == 0:
            for zz in range(1, z_l):
                m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
                m.set_block((x, 0, zz), Block.dust(), net=dnet)
        else:
            m.set_block((x, 0, 1), Block.solid(), net=dnet)
            m.set_block((x, 1, 1), Block.dust(), net=dnet)
            for s in (1, 2, 3):
                m.set_block((x, s, 1 + s), Block.glass())
                m.set_block((x, 1 + s, 1 + s), Block.dust(), net=dnet)

        m.set_block((x, y_d - 1, z_l), fl_d, allow_shared_solid=True)
        m.set_block((x, y_d, z_l), Block.repeater(Direction.SOUTH, delay=1), net=qnet)
        m.set_block((x + 1, y_d - 1, z_l), fl_d, allow_shared_solid=True)
        m.set_block((x + 1, y_d, z_l), Block.repeater(Direction.WEST, delay=1), net="lock_in")

        if y_d == 0:
            for zz in range(z_l + 1, 10):
                m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
                m.set_block((x, 0, zz), Block.dust(), net=qnet)
        else:
            for s in range(4):
                m.set_block((x, 3 - s, z_l + 1 + s), Block.solid(), net=qnet, allow_shared_solid=True)
                m.set_block((x, 4 - s, z_l + 1 + s), Block.dust(), net=qnet)
        m.set_block((x, -1, 10), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 10), Block.repeater(Direction.SOUTH, delay=1), net=qnet)
        d_pos.append(Vec3(x, 0, 0))
        q_pos.append(Vec3(x, 0, 10))

    m.add_bus("d", d_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("lock", (-4, 2, z_l), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("q", q_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


def build_sliced_reset_register(width: int, *, reset_value: int = 0) -> Module:
    """Build a 2-wide rising-edge binary register with synchronous reset to ``reset_value``.

    - ``d`` inputs: ``(2*i, 0, 0)``, ``signal_dir=SOUTH``
    - ``q`` outputs: ``(2*i, 0, 20)``, ``signal_dir=SOUTH``
    - ``clk`` input: ``(-13, 0, 9)``, ``signal_dir=EAST``
    - ``we`` input: ``(-13, 0, 16)``, ``signal_dir=EAST``
    - ``rst`` input: ``(-13, 0, 1)``, ``signal_dir=EAST``
    """
    if width < 1:
        raise ValueError("width must be at least 1")

    m = Module(f"sliced_rst_reg_{width}")
    z_reg = 6
    reg = m.place(build_sliced_register(width), at=(0, 0, z_reg), name="reg")

    # Zero-reset gate rail at y_gate = 0, z_gate = 2: rail carries ~rst so gate = rst!
    place_2wide_gate_rail(
        m,
        width=width,
        y_gate=0,
        z_gate=2,
        x_start=-1,
        rail_net="nrst_rail",
        gate_net="rst_gate",
    )

    # rst input at (-13, 0, 1):
    #   (a) invert to nrst_rail at (-1, -3, 1)
    #   (b) route South along x = -11 on y = 0 to z = 18 -> wire-OR into reg.we (-8, 0, 16)
    #   (c) if reset_value != 0, route rst along y = 2, z = 4 to OR-inject into 1-bits of reset_value!
    m.set_block((-13, -1, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((-13, 0, 1), Block.repeater(Direction.EAST, delay=1), net="rst_in")
    for xx in (-12, -11, -10, -9):
        m.set_block((xx, -1, 1), Block.solid(), allow_shared_solid=True)
        m.set_block((xx, 0, 1), Block.dust(), net="rst_in")

    # Invert rst -> nrst_rail at (-8, 0, 1) -> drop 0 -> -3 along z = 1 (-6..-2) -> (-1, -3, 1)
    m.allow_net_coupling("rst_in", "nrst_rail")
    m.set_block((-8, 0, 1), Block.target(), net="rst_in")
    m.set_block((-7, -1, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((-7, 0, 1), Block.torch(Direction.WEST), net="nrst_rail")
    m.set_block((-6, -1, 1), Block.solid(), net="nrst_rail", allow_shared_solid=True)
    m.set_block((-6, 0, 1), Block.dust(), net="nrst_rail")
    for s in range(3):
        m.set_block((-5 + s, -2 - s, 1), Block.solid(), net="nrst_rail", allow_shared_solid=True)
        m.set_block((-5 + s, -1 - s, 1), Block.dust(), net="nrst_rail")
    m.set_block((-2, -4, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((-2, -3, 1), Block.dust(), net="nrst_rail")

    # Route rst South along x = -11 (avoiding clk at z=9 by bridging over at y=2!) to we OR-merge at z=16
    m.allow_net_coupling("rst_in", "we_eff")
    m.allow_net_coupling("we_in", "we_eff")
    m.allow_net_coupling("we_eff", "reg.we_in")
    for zz in range(2, 7):
        m.set_block((-11, -1, zz), Block.solid(), allow_shared_solid=True)
        m.set_block((-11, 0, zz), Block.dust(), net="rst_in")
    m.set_block((-11, 0, 7), Block.glass())
    m.set_block((-11, 1, 7), Block.dust(), net="rst_in")
    for zz in (8, 9, 10):
        m.set_block(
            (-11, 1, zz),
            Block.solid() if zz == 10 else Block.glass(),
            net="rst_in" if zz == 10 else None,
            allow_shared_solid=True,
        )
        m.set_block((-11, 2, zz), Block.dust(), net="rst_in")
    m.set_block((-11, 0, 11), Block.solid(), net="rst_in", allow_shared_solid=True)
    m.set_block((-11, 1, 11), Block.dust(), net="rst_in")
    m.set_block((-11, -1, 12), Block.solid(), allow_shared_solid=True)
    m.set_block((-11, 0, 12), Block.dust(), net="rst_in")
    m.set_block((-11, -1, 13), Block.solid(), allow_shared_solid=True)
    m.set_block((-11, 0, 13), Block.repeater(Direction.SOUTH, delay=1), net="rst_in")
    m.set_block((-11, 0, 14), Block.solid(), net="rst_in")
    m.set_block((-11, 1, 14), Block.dust(), net="rst_in")
    for zz in (15, 16, 17):
        m.set_block(
            (-11, 1, zz),
            Block.solid() if zz == 17 else Block.glass(),
            net="rst_in" if zz == 17 else None,
            allow_shared_solid=True,
        )
        m.set_block((-11, 2, zz), Block.dust(), net="rst_in")
    m.set_block((-11, 0, 18), Block.solid(), net="rst_in", allow_shared_solid=True)
    m.set_block((-11, 1, 18), Block.dust(), net="rst_in")
    m.set_block((-11, -1, 19), Block.solid(), allow_shared_solid=True)
    m.set_block((-11, 0, 19), Block.dust(), net="rst_in")
    m.set_block((-10, -1, 19), Block.solid(), allow_shared_solid=True)
    m.set_block((-10, 0, 19), Block.repeater(Direction.EAST, delay=1), net="rst_in")
    for zz in (19, 18, 17, 16):
        m.set_block((-9, -1, zz), Block.solid(), allow_shared_solid=True)
        m.set_block((-9, 0, zz), Block.dust(), net="we_eff")

    # clk at (-13, 0, 9) straight East into reg.clk (-8, 0, 9)
    m.allow_net_coupling("clk_in", "reg.clk_in")
    m.set_block((-13, -1, 9), Block.solid(), allow_shared_solid=True)
    m.set_block((-13, 0, 9), Block.repeater(Direction.EAST, delay=1), net="clk_in")
    for xx in (-12, -11, -10, -9):
        m.set_block((xx, -1, 9), Block.solid(), allow_shared_solid=True)
        m.set_block((xx, 0, 9), Block.dust(), net="clk_in")

    # we at (-13, 0, 16) straight East -> REP(E)(-10, 0, 16) -> we_eff(-9, 0, 16) -> reg.we(-8, 0, 16)
    m.set_block((-13, -1, 16), Block.solid(), allow_shared_solid=True)
    m.set_block((-13, 0, 16), Block.repeater(Direction.EAST, delay=1), net="we_in")
    for xx in (-12, -11):
        m.set_block((xx, -1, 16), Block.solid(), allow_shared_solid=True)
        m.set_block((xx, 0, 16), Block.dust(), net="we_in")
    m.set_block((-10, -1, 16), Block.solid(), allow_shared_solid=True)
    m.set_block((-10, 0, 16), Block.repeater(Direction.EAST, delay=1), net="we_in")

    # Optional rst_one rail on y = 2, z = 3 for any 1-bits in reset_value (e.g. RV32I 0x80000000)
    one_bits = [i for i in range(width) if (reset_value >> i) & 1]
    if one_bits:
        max_ox = 2 * max(one_bits)
        one_xs = {2 * i for i in one_bits}
        # Climb rst_in from (-10, 0, 1) -> (-10, 1, 2) -> (-10, 2, 3) -> East along z = 3 on y = 2!
        m.set_block((-10, 0, 2), Block.glass())
        m.set_block((-10, 1, 2), Block.dust(), net="rst_in")
        m.set_block((-10, 1, 3), Block.glass())
        m.set_block((-10, 2, 3), Block.dust(), net="rst_in")
        m.set_block((-9, 1, 3), Block.glass())
        m.set_block((-9, 2, 3), Block.repeater(Direction.EAST, delay=1), net="rst_in")
        dist = 0
        for xx in range(-8, max_ox + 1):
            is_tap = xx in one_xs
            m.set_block(
                (xx, 1, 3),
                Block.solid() if is_tap else Block.glass(),
                net="rst_in" if is_tap else None,
                allow_shared_solid=True,
            )
            if not is_tap and dist >= 9 and xx < max_ox and (xx + 1) not in one_xs:
                m.set_block((xx, 2, 3), Block.repeater(Direction.EAST, delay=1), net="rst_in")
                dist = 0
            else:
                m.set_block((xx, 2, 3), Block.dust(), net="rst_in")
                dist += 1

    d_pos: list[Vec3] = []
    for i in range(width):
        x = 2 * i
        dnet = f"d_{i}"
        enet = f"deff_{i}"
        m.allow_net_coupling(dnet, enet)
        m.allow_net_coupling("rst_gate", enet)
        m.allow_net_coupling(enet, f"reg.d_{i}")

        m.set_block((x, -1, 0), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 0), Block.repeater(Direction.SOUTH, delay=1), net=dnet)
        m.set_block((x, -1, 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 1), Block.repeater(Direction.SOUTH, delay=1), net=dnet)
        m.set_block((x, -1, 2), Block.glass())
        m.set_block((x, 0, 2), Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT), net=enet)
        m.set_block((x, -1, 3), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 3), Block.repeater(Direction.SOUTH, delay=1), net=enet)
        if (reset_value >> i) & 1:
            m.allow_net_coupling("rst_in", enet)
            m.set_block((x, 0, 4), Block.solid(), net=enet)
            m.set_block((x, 1, 4), Block.dust(), net="rst_in")
        else:
            m.set_block((x, -1, 4), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, 4), Block.dust(), net=enet)
        m.set_block((x, -1, 5), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 5), Block.dust(), net=enet)
        d_pos.append(Vec3(x, 0, 0))

    m.add_bus("d", d_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("clk", (-13, 0, 9), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("we", (-13, 0, 16), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("rst", (-13, 0, 1), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("q", reg.bus("q").positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


__all__ = [
    "build_sliced_latch",
    "build_sliced_reset_register",
    "place_bus_down_shaft",
    "place_bus_run_z",
    "place_bus_shift_x",
    "place_bus_up_shaft",
]
