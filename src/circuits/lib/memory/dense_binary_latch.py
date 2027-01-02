"""Ultra-dense 3D vertical-stack binary D-latch and master-slave reset register.

Architecture (100% pure deterministic Redstone subset: no pistons, no observers):
- Mirrored bit pairs stack vertically at ``y_pitch = 2`` inside a razor-thin 5-wide data
  column (bit ``2r`` at ``x = 0``, shared lock/control Z-zigzag spine at ``x = 2``, bit
  ``2r + 1`` at ``x = 4``).
- ``build_dense_binary_latch(width)`` packs up to 16 bits in ``5 x 16 x 4 = 320`` voxels
  (~70% occupancy) with 1-rt lock response and zero refresh overhead.
- ``build_dense_binary_register(width, has_reset=True)`` packs a full rising-edge
  master-slave binary register with optional synchronous clear-to-zero reset inside
  ``~10 x 11 x 10`` voxels (~50% occupancy), tucking the glitch-free rising-edge strobe
  directly underneath on ``y = 0..2``.
"""

from __future__ import annotations

from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, BlockType, ComparatorMode, Direction, Vec3


def _place_z_zigzag_spine(
    m: Module,
    *,
    x: int,
    y_base: int,
    z_even: int,
    z_odd: int,
    num_rows: int,
    net: str,
) -> None:
    """Build a 1-wide non-inverting Z-zigzag ``GLASS`` spine from ``SOLID(x, y_base, z_even)``.

    Drives ``DUST(x, y_base + 2*r, z_odd)`` on every row ``r in 0..num_rows - 1``.
    Supports up to 8 rows (16 bits) from a single strength-15 source without repeaters.
    """
    if num_rows > 8:
        raise ValueError(f"Single Z-zigzag spine supports at most 8 rows (16 bits), got {num_rows}")
    for r in range(num_rows):
        yr = y_base + 2 * r
        fl = Block.solid() if yr == 1 else Block.glass()
        if m.get_block((x, yr - 1, z_odd)).kind is BlockType.AIR:
            m.set_block((x, yr - 1, z_odd), fl, allow_shared_solid=True)
        m.set_block((x, yr, z_odd), Block.dust(), net=net)
        if r < num_rows - 1:
            if m.get_block((x, yr, z_even)).kind is BlockType.AIR:
                m.set_block((x, yr, z_even), Block.glass())
            m.set_block((x, yr + 1, z_even), Block.dust(), net=net)


def _build_latch_slice(width: int, *, expose_locked: bool = False) -> Module:
    m = Module(f"dense_latch_{width}")
    num_rows = (width + 1) // 2

    # Lock input at (2, 1, -1) -> SOLID(2, 1, 0) -> Z-zigzag spine along z=0..1!
    m.set_block((2, 0, -1), Block.solid(), allow_shared_solid=True)
    m.set_block((2, 1, -1), Block.repeater(Direction.SOUTH, delay=1), net="lock_in")
    m.set_block((2, 1, 0), Block.solid(), net="lock_in")
    _place_z_zigzag_spine(
        m, x=2, y_base=1, z_even=0, z_odd=1, num_rows=num_rows, net="lock_in"
    )

    d_pos: list[Vec3] = []
    q_pos: list[Vec3] = []
    for r in range(num_rows):
        yr = 1 + 2 * r
        fl = Block.solid() if yr == 1 else Block.glass()
        for side in (0, 1):
            bit = 2 * r + side
            if bit >= width:
                continue
            xb = 0 if side == 0 else 4
            xl = 1 if side == 0 else 3
            ldir = Direction.WEST if side == 0 else Direction.EAST
            dnet = f"d_{bit}"
            qnet = f"q_{bit}"
            m.allow_net_coupling(dnet, qnet)
            m.allow_net_coupling("lock_in", qnet)

            m.set_block((xl, yr - 1, 1), fl, allow_shared_solid=True)
            m.set_block((xl, yr, 1), Block.repeater(ldir, delay=1), net="lock_in")

            m.set_block((xb, yr - 1, 0), fl, allow_shared_solid=True)
            m.set_block((xb, yr, 0), Block.repeater(Direction.SOUTH, delay=1), net=dnet)
            m.set_block((xb, yr - 1, 1), fl, allow_shared_solid=True)
            m.set_block((xb, yr, 1), Block.repeater(Direction.SOUTH, delay=1), net=qnet)
            m.set_block((xb, yr - 1, 2), fl, allow_shared_solid=True)
            m.set_block((xb, yr, 2), Block.repeater(Direction.SOUTH, delay=1), net=qnet)

            d_pos.append(Vec3(xb, yr, 0))
            q_pos.append(Vec3(xb, yr, 2))

    m.add_bus("d", d_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("lock", Vec3(2, 1, -1), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("q", q_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    if expose_locked:
        y_top = 1 + 2 * (num_rows - 1)
        m.set_block((2, y_top - 1, 2), Block.glass() if y_top > 1 else Block.solid(), allow_shared_solid=True)
        m.set_block((2, y_top, 2), Block.repeater(Direction.SOUTH, delay=4), net="locked_out")
        m.allow_net_coupling("lock_in", "locked_out")
        m.add_port("locked", Vec3(2, y_top, 2), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


def build_dense_binary_latch(width: int, *, expose_locked: bool = False) -> Module:
    """Build an ultra-dense 3D vertical-stack level-sensitive D-latch (arbitrary width >= 1).

    Widths up to 16 fit inside one 5-wide column; wider latches tile 16-bit columns along
    X at pitch 6 with a shared North lock rail.

    - ``d`` (``width``-bit INPUT, ``signal_dir=SOUTH``): transparent when ``lock = 0``
    - ``lock`` (1-bit INPUT, ``signal_dir=SOUTH``): freezes ``q`` when ``1``
    - ``q`` (``width``-bit OUTPUT, ``signal_dir=SOUTH``)
    - ``locked`` (optional 1-bit OUTPUT, ``signal_dir=SOUTH``): rises after all bits lock
    """
    if width < 1:
        raise ValueError(f"dense_binary_latch requires width >= 1, got {width}")
    if width <= 16:
        return _build_latch_slice(width, expose_locked=expose_locked)

    m = Module(f"dense_latch_{width}")
    chunks = [min(16, width - i) for i in range(0, width, 16)]
    d_pos: list[Vec3] = []
    q_pos: list[Vec3] = []
    tap_xs: list[int] = []
    last_inst = None
    for idx, cw in enumerate(chunks):
        inst = m.place(
            _build_latch_slice(cw, expose_locked=(expose_locked and idx == len(chunks) - 1)),
            at=(6 * idx, 0, 0),
            name=f"slice{idx}",
        )
        last_inst = inst
        d_pos.extend(inst.bus_positions("d"))
        q_pos.extend(inst.bus_positions("q"))
        tap_xs.append(inst.port_pos("lock").x)
        m.allow_net_coupling("lock_bus", f"slice{idx}.lock_in")

    # Shared North lock rail at z = -3, y = 1 (leaves z = -1/-2 clear for slice d[0] drivers).
    x_first, x_last = tap_xs[0], tap_xs[-1]
    x_entry = (x_first + x_last) // 2 if len(tap_xs) == 2 else x_first
    m.set_block((x_entry, 0, -4), Block.solid(), allow_shared_solid=True)
    m.set_block((x_entry, 1, -4), Block.repeater(Direction.SOUTH, delay=1), net="lock_bus")
    tap_set = set(tap_xs)
    dist = 0
    for x in range(x_first, x_last + 1):
        m.set_block((x, 0, -3), Block.solid(), allow_shared_solid=True)
        if len(tap_xs) > 2 and x not in tap_set and dist >= 9 and x < x_last:
            m.set_block((x, 1, -3), Block.repeater(Direction.EAST, delay=1), net="lock_bus")
            dist = 0
        else:
            m.set_block((x, 1, -3), Block.dust(), net="lock_bus")
            dist += 1
    for xt in tap_xs:
        m.set_block((xt, 0, -2), Block.solid(), allow_shared_solid=True)
        m.set_block((xt, 1, -2), Block.repeater(Direction.SOUTH, delay=1), net="lock_bus")

    m.add_bus("d", d_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("lock", Vec3(x_entry, 1, -4), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("q", q_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    if expose_locked and last_inst is not None:
        m.add_port("locked", last_inst.port_pos("locked"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


def _place_reg_ctrl_underbase(m: Module, *, has_reset: bool) -> tuple[Vec3, Vec3, Vec3 | None]:
    """Place the inline rising-edge master-slave strobe + reset controller on ``y = 0..2``.

    Drives three upward ``TORCH(DOWN)`` feeds into ``y = 3`` along ``x = 2``:
    - ``(2, 3, 0)``: ``rst`` (if ``has_reset``)
    - ``(2, 3, 3)``: ``clk`` (master lock)
    - ``(2, 3, 6)``: ``~w_pulse`` (slave lock; active-low 10-gt pulse on rising ``clk`` when ``we | rst``)
    """
    # 1. clk input at (-2, 1, 3) facing EAST -> feeds:
    #    (a) master lock via ~clk at (2, 1, 3) -> TORCH(DOWN)(2, 2, 3) -> SOLID(2, 3, 3) [clk]
    #    (b) fast_clk (delay 4 rt) & delayed_clk (delay 9 rt) -> clk_p at (1, 1, 6)
    m.allow_net_coupling("clk_in", "nclk")
    m.allow_net_coupling("nclk", "m_lock")
    m.allow_net_coupling("clk_in", "clk_f")
    m.allow_net_coupling("clk_in", "clk_d")
    m.allow_net_coupling("clk_f", "clk_p")
    m.allow_net_coupling("clk_d", "clk_p")
    m.allow_net_coupling("clk_p", "w_pulse")
    m.allow_net_coupling("nwe_eff", "w_pulse")
    m.allow_net_coupling("w_pulse", "nw_lock")

    m.set_block((-2, 0, 3), Block.solid(), allow_shared_solid=True)
    m.set_block((-2, 1, 3), Block.dust(), net="clk_in")
    m.set_block((-3, 0, 3), Block.solid(), allow_shared_solid=True)
    m.set_block((-3, 1, 3), Block.repeater(Direction.EAST, delay=1), net="clk_in")

    # (a) Zero-torch master lock climb: (-2,1,3) -> (-1,1,3) -> REP(E)(0,1,3) -> (1,1,3) -> (2,2,3) -> (2,3,4)
    #     Locks master repeaters at t = 3 rt with zero power-on glitch and zero collision with y = 2 floors!
    m.allow_net_coupling("clk_in", "m_lock")
    m.set_block((-1, 0, 3), Block.solid(), allow_shared_solid=True)
    m.set_block((-1, 1, 3), Block.dust(), net="clk_in")
    m.set_block((0, 0, 3), Block.solid(), allow_shared_solid=True)
    m.set_block((0, 1, 3), Block.repeater(Direction.EAST, delay=1), net="m_lock")
    m.set_block((1, 0, 3), Block.solid(), allow_shared_solid=True)
    m.set_block((1, 1, 3), Block.dust(), net="m_lock")
    m.set_block((2, 1, 3), Block.glass())
    m.set_block((2, 2, 3), Block.dust(), net="m_lock")

    # (b) Rising-edge 10-gt pulse generator on z = 4..8, x = -2..2:
    #     Fast path along x = -2: z=4 REP(S,2) -> z=5 REP(S,2) -> z=6 DUST -> (-1,1,6) REP(E,1) -> (0,1,6) COMP(E,SUB) [clk_p]
    #     Wait: fast delay = 2 + 2 + 1 = 5 rt (after clk_in at -3).
    #     Delayed path along x = -1: (-2,1,4) can't touch (-1,1,4), so branch at (-2,1,3) -> (-2,1,4) REP(S,2) AND (-3,1,4)?
    #     Branch cleanly at (-2,1,3):
    #       Fast:    (-2,1,4) REP(S,2) -> (-2,1,5) REP(S,2) -> (-2,1,6) DUST -> (-1,1,6) REP(E,1) -> (0,1,6) COMP(E,SUB)  [delay = 5 rt]
    #       Delayed: (-2,1,3) -> (-2,1,4) already taken! Use (-3,1,3) -> (-2,1,3) -> (-1,1,4) via (-2,1,4) no, branch West at (-2,1,3)?
    #       Let's branch at (-2,1,4): put DUST at (-2,1,4), then:
    #         Fast:    (-1,1,4) REP(E,2) -> (0,1,4) DUST -> (0,1,5) REP(S,2) -> (0,1,6) COMP(SOUTH,SUB) [delay = 4 rt]
    #         Delayed: (-2,1,5) REP(S,4) -> (-2,1,6) REP(S,4) -> (-2,1,7) DUST -> (-1,1,7) REP(E,2)?
    #         Put COMP(E, SUB) at (0, 1, 6): rear = (-1,1,6) [fast], South side = (0,1,7) [delayed]!
    #         Check:
    #           (-2,1,4) DUST [clk_in]
    #           Fast:    (-2,1,5) REP(S,2) -> (-2,1,6) DUST -> (-1,1,6) REP(E,2) -> (0,1,6) COMP(E,SUB) [4 rt]
    #           Delayed: (-1,1,4) REP(E,1) -> (0,1,4) DUST? Touching (0,1,3) nclk! Keep z=4 empty at x=0!
    #         Put Delayed on x = -3 (WEST of x = -2)!
    #           (-2,1,4) DUST -> (-3,1,4) DUST -> (-3,1,5) REP(S,4) -> (-3,1,6) REP(S,4) -> (-3,1,7) DUST
    #           -> (-2,1,7) REP(E,1) -> (-1,1,7) DUST -> (0,1,7) REP(N,1) into South side of (0,1,6) COMP(E,SUB)!!
    #         Check distances:
    #           Fast: (-2,1,5) REP(S,2) -> (-2,1,6) DUST -> (-1,1,6) REP(E,2) = 4 rt!
    #           Delayed: (-3,1,5) REP(S,4) -> (-3,1,6) REP(S,4) -> (-2,1,7) REP(E,1) -> (0,1,7) REP(N,1) = 10 rt!
    #           Wait: (-2,1,6) DUST vs (-2,1,7) REP(E) -> REP(E) ignores North/South sides! ZERO coupling!
    #           Wait: (-1,1,6) REP(E) vs (-1,1,7) DUST -> REP(E) ignores South dust! ZERO coupling!
    #           Wait: (-3,1,4) DUST vs (-3,1,3) REP(E) -> REP(E) ignores South dust! ZERO coupling!
    #           Pulse width = 10 - 4 = 6 rt = 12 gt, starting at t = 4 + 1 (clk_p) + 1 (w_pulse) + 1 (torch) = 7 rt
    #           (master locked at t = 1+1+1+1 = 4 rt -> 3 rt safety margin!!).
    for zz in (4,):
        m.set_block((-2, 0, zz), Block.solid(), allow_shared_solid=True)
        m.set_block((-2, 1, zz), Block.dust(), net="clk_in")
    # Fast branch
    m.set_block((-2, 0, 5), Block.solid(), allow_shared_solid=True)
    m.set_block((-2, 1, 5), Block.repeater(Direction.SOUTH, delay=2), net="clk_f")
    m.set_block((-2, 0, 6), Block.solid(), allow_shared_solid=True)
    m.set_block((-2, 1, 6), Block.dust(), net="clk_f")
    m.set_block((-1, 0, 6), Block.solid(), allow_shared_solid=True)
    m.set_block((-1, 1, 6), Block.repeater(Direction.EAST, delay=2), net="clk_f")
    # Delayed branch
    m.set_block((-3, 0, 4), Block.solid(), allow_shared_solid=True)
    m.set_block((-3, 1, 4), Block.dust(), net="clk_in")
    m.set_block((-3, 0, 5), Block.solid(), allow_shared_solid=True)
    m.set_block((-3, 1, 5), Block.repeater(Direction.SOUTH, delay=4), net="clk_d")
    m.set_block((-3, 0, 6), Block.solid(), allow_shared_solid=True)
    m.set_block((-3, 1, 6), Block.repeater(Direction.SOUTH, delay=4), net="clk_d")
    m.set_block((-3, 0, 7), Block.solid(), allow_shared_solid=True)
    m.set_block((-3, 1, 7), Block.dust(), net="clk_d")
    m.set_block((-2, 0, 7), Block.solid(), allow_shared_solid=True)
    m.set_block((-2, 1, 7), Block.repeater(Direction.EAST, delay=1), net="clk_d")
    m.set_block((-1, 0, 7), Block.solid(), allow_shared_solid=True)
    m.set_block((-1, 1, 7), Block.repeater(Direction.EAST, delay=1), net="clk_d")
    m.set_block((0, 0, 7), Block.solid(), allow_shared_solid=True)
    m.set_block((0, 1, 7), Block.dust(), net="clk_d")

    # clk_p at (0, 1, 6) -> w_pulse at (1, 1, 6) -> SOLID(2, 1, 6) -> TORCH(DOWN)(2, 2, 6) -> SOLID(2, 3, 6) [~w_lock]
    m.set_block((0, 0, 6), Block.solid(), allow_shared_solid=True)
    m.set_block((0, 1, 6), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net="clk_p")
    m.set_block((1, 0, 6), Block.solid(), allow_shared_solid=True)
    m.set_block((1, 1, 6), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net="w_pulse")
    m.set_block((2, 1, 6), Block.solid(), net="w_pulse")
    m.set_block((2, 2, 6), Block.torch(Direction.DOWN), net="nw_lock")
    m.set_block((2, 3, 6), Block.solid(), net="nw_lock")

    # 2. we input on East side at (4, 1, 8) facing WEST -> wire-ORs with rst into SOLID(3, 1, 8) -> ~(we|rst)
    #    at (2, 1, 8) TORCH(EAST) -> (1, 1, 8) DUST -> (1, 1, 7) REP(NORTH) into South side of (1, 1, 6)!!
    m.allow_net_coupling("we_in", "we_eff")
    m.allow_net_coupling("we_eff", "nwe_eff")
    m.set_block((4, 0, 8), Block.solid(), allow_shared_solid=True)
    m.set_block((4, 1, 8), Block.repeater(Direction.WEST, delay=1), net="we_in")
    m.set_block((3, 1, 8), Block.target(), net="we_eff")
    m.set_block((2, 0, 8), Block.solid(), allow_shared_solid=True)
    m.set_block((2, 1, 8), Block.torch(Direction.EAST), net="nwe_eff")
    m.set_block((1, 0, 8), Block.solid(), allow_shared_solid=True)
    m.set_block((1, 1, 8), Block.dust(), net="nwe_eff")
    m.set_block((1, 0, 7), Block.solid(), allow_shared_solid=True)
    m.set_block((1, 1, 7), Block.repeater(Direction.NORTH, delay=1), net="nwe_eff")
    we_pos = Vec3(4, 1, 8)

    # 3. Optional rst input on East side at (5, 1, 0) facing WEST -> feeds:
    #    (a) ~rst at (4, 1, 0) SOLID -> (3, 1, 0) TORCH(EAST) -> (2, 1, 0)? Torch doesn't power SOLID(2,1,0)!
    #        Put: (5,1,0) REP(W) -> (4,1,0) DUST -> (4,1,1) SOLID [rst] -> (3,1,1) TORCH(EAST) [~rst]
    #        -> (3,1,0) DUST -> (2,1,0) SOLID? No, use REP(W) into SOLID(2,1,0):
    #        (5,1,0) REP(W) -> (4,1,0) DUST -> (4,1,-1) SOLID [rst] -> (3,1,-1) TORCH(EAST) [~rst]
    #        -> (3,1,0) DUST? No, put (5,1,1) REP(W) -> (4,1,1) DUST:
    #        North: (4,1,0) SOLID -> (3,1,0) TORCH(E) -> (2,1,0) no! Use x = 5..2:
    #        rst enters at (5, 1, 1) REP(W):
    #          (4,1,1) DUST [rst_in]
    #          North: (4,1,0) SOLID -> (3,1,0) TORCH(EAST) [~rst]? No, (3,1,0) -> (2,1,0) needs 1 rep in between!
    #          Shift rst input 1 block East to (6, 1, 1) REP(W):
    #            (5,1,1) DUST [rst_in] -> (5,1,0) SOLID -> (4,1,0) TORCH(EAST) [~rst] -> (3,1,0) REP(WEST,1) -> (2,1,0) SOLID [~rst] -> (2,2,0) TORCH(DOWN) -> (2,3,0) SOLID [rst]!!
    #          South: (5,1,2..7) along x=5 -> (5,1,7) REP(W,1)? Wait: (4,1,8) is we_in! So route along x = 3 at z = 2..7!
    #            Wait: (4,1,1) DUST -> (4,1,2) REP(S,1) -> (4,1,3..6) DUST -> (4,1,7) DUST -> (3,1,7) REP(S,1) into SOLID(3,1,8)!!
    #          Check neighbors of (4,1,2..7): x=3 is AIR (z=2..7), x=2 is SOLID(2,1,3) and SOLID(2,1,6) -> dz=0, dx=2 -> ZERO coupling!
    #          Check (3,1,7) REP(SOUTH) into SOLID(3,1,8): powers SOLID(3,1,8) [we_eff] -> wire-ORs with we_in!
    rst_pos: Vec3 | None = None
    if has_reset:
        m.allow_net_coupling("rst_in", "nrst")
        m.allow_net_coupling("nrst", "rst_sp")
        m.allow_net_coupling("rst_in", "we_eff")
        rst_pos = Vec3(6, 1, 0)
        m.set_block((6, 0, 0), Block.solid(), allow_shared_solid=True)
        m.set_block((6, 1, 0), Block.repeater(Direction.WEST, delay=1), net="rst_in")
        m.set_block((5, 0, 0), Block.solid(), allow_shared_solid=True)
        m.set_block((5, 1, 0), Block.dust(), net="rst_in")
        # Invert into (2, 1, 0) -> (2, 2, 0) TORCH -> (2, 3, 0) SOLID [rst_sp]
        m.set_block((4, 1, 0), Block.solid(), net="rst_in")
        m.set_block((3, 0, 0), Block.solid(), allow_shared_solid=True)
        m.set_block((3, 1, 0), Block.torch(Direction.EAST), net="nrst")
        # Wait: TORCH(EAST)(3,1,0) powers DUST/REP at (2,1,0), NOT SOLID(2,1,0)!
        # So put (4,1,0) SOLID -> (4,1,1) TORCH(NORTH) -> (3,1,1) DUST -> (3,1,0) REP(W) -> (2,1,0) SOLID!
        # Let's check: (4,1,1) TORCH(NORTH) attached to SOLID(4,1,0) [rst_in] -> outputs to (3,1,1) DUST [~rst]
        # -> (3,1,0) REP(WEST,1)?? No, DUST at (3,1,1) points North into (3,1,0) only if (3,1,0) is REP(NORTH)!
        # Put REP(WEST) at (3,1,0) fed from (4,1,0)? Then put torch at (4,1,0):
        #   (6,1,0) REP(W) -> (5,1,0) SOLID [rst_in] -> (4,1,0) TORCH(EAST) [~rst] -> (3,1,0) REP(WEST,1) -> (2,1,0) SOLID [~rst]!!
        #   AND for the South branch to we_eff: (5,1,0) SOLID [rst_in] -> (5,1,1) REP(SOUTH,1) -> (5,1,2..6) DUST -> (4,1,6) DUST -> (3,1,6) DUST -> (3,1,7) REP(SOUTH,1) -> SOLID(3,1,8)!!
        #   Check (5,1,0) SOLID: strongly powered by (6,1,0) REP(W)!! So it drives BOTH (4,1,0) TORCH(EAST) AND (5,1,1) REP(SOUTH)!!
        #   Check (3,1,6) DUST vs (2,1,6) SOLID(w_pulse): dx = 1! Don't touch (2,1,6)! Route South along x = 5 to z = 7, then West (4,1,7) -> (3,1,7) REP(SOUTH) -> SOLID(3,1,8)!
        #   Check (4,1,7) DUST vs (4,1,8) REP(WEST)(we_in): REP(WEST) ignores North dust! ZERO coupling!
        #   Check (3,1,7) REP(SOUTH) vs (2,1,8) TORCH(EAST) & (2,1,6) SOLID: diagonal, ZERO coupling!
        m.set_block((5, 1, 0), Block.solid(), net="rst_in", allow_overwrite=True)
        m.set_block((4, 0, 0), Block.solid(), allow_shared_solid=True)
        m.set_block((4, 1, 0), Block.torch(Direction.EAST), net="nrst", allow_overwrite=True)
        m.set_block((3, 1, 0), Block.repeater(Direction.WEST, delay=1), net="nrst", allow_overwrite=True)
        m.set_block((2, 1, 0), Block.solid(), net="nrst")
        m.set_block((2, 2, 0), Block.torch(Direction.DOWN), net="rst_sp")
        m.set_block((2, 3, 0), Block.solid(), net="rst_sp")

        m.set_block((5, 0, 1), Block.solid(), allow_shared_solid=True)
        m.set_block((5, 1, 1), Block.repeater(Direction.SOUTH, delay=1), net="rst_in")
        for zz in range(2, 8):
            m.set_block((5, 0, zz), Block.solid(), allow_shared_solid=True)
            m.set_block((5, 1, zz), Block.dust(), net="rst_in")
        m.set_block((4, 0, 7), Block.solid(), allow_shared_solid=True)
        m.set_block((4, 1, 7), Block.repeater(Direction.WEST, delay=1), net="rst_in")
        m.set_block((3, 0, 7), Block.solid(), allow_shared_solid=True)
        m.set_block((3, 1, 7), Block.dust(), net="we_eff")

    return Vec3(-3, 1, 3), we_pos, rst_pos


def _build_register_slice(width: int, *, has_reset: bool) -> Module:
    m = Module(f"dense_reg_{width}" + ("_rst" if has_reset else ""))
    num_rows = (width + 1) // 2

    clk_pos, we_pos, rst_pos = _place_reg_ctrl_underbase(m, has_reset=has_reset)

    if has_reset:
        _place_z_zigzag_spine(m, x=2, y_base=3, z_even=0, z_odd=1, num_rows=num_rows, net="rst_sp")
    _place_z_zigzag_spine(m, x=2, y_base=3, z_even=3, z_odd=4, num_rows=num_rows, net="m_lock")
    _place_z_zigzag_spine(m, x=2, y_base=3, z_even=6, z_odd=7, num_rows=num_rows, net="nw_lock")

    d_pos: list[Vec3] = []
    q_pos: list[Vec3] = []
    for r in range(num_rows):
        yr = 3 + 2 * r
        for side in (0, 1):
            bit = 2 * r + side
            if bit >= width:
                continue
            xb = 0 if side == 0 else 4
            xl = 1 if side == 0 else 3
            ldir = Direction.WEST if side == 0 else Direction.EAST

            dnet = f"d_{bit}"
            drnet = f"dr_{bit}" if has_reset else dnet
            mnet = f"m_{bit}"
            qnet = f"q_{bit}"
            m.allow_net_coupling(dnet, drnet)
            if has_reset:
                m.allow_net_coupling("rst_sp", drnet)
            m.allow_net_coupling(drnet, mnet)
            m.allow_net_coupling("m_lock", mnet)
            m.allow_net_coupling(mnet, qnet)
            m.allow_net_coupling("nw_lock", qnet)

            if has_reset:
                m.set_block((xl, yr - 1, 1), Block.glass())
                m.set_block((xl, yr, 1), Block.repeater(ldir, delay=1), net="rst_sp")
            m.set_block((xl, yr - 1, 4), Block.glass())
            m.set_block((xl, yr, 4), Block.repeater(ldir, delay=1), net="m_lock")
            m.set_block((xl, yr - 1, 7), Block.glass())
            m.set_block((xl, yr, 7), Block.repeater(ldir, delay=1), net="nw_lock")

            for zz in range(9):
                m.set_block((xb, yr - 1, zz), Block.glass())
            m.set_block((xb, yr, 0), Block.repeater(Direction.SOUTH, delay=1), net=dnet)
            if has_reset:
                m.set_block(
                    (xb, yr, 1),
                    Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
                    net=drnet,
                )
            else:
                m.set_block((xb, yr, 1), Block.dust(), net=drnet)
            m.set_block((xb, yr, 2), Block.dust(), net=drnet)
            m.set_block((xb, yr, 3), Block.repeater(Direction.SOUTH, delay=1), net=drnet)
            m.set_block((xb, yr, 4), Block.repeater(Direction.SOUTH, delay=1), net=mnet)
            m.set_block((xb, yr, 5), Block.dust(), net=mnet)
            m.set_block((xb, yr, 6), Block.repeater(Direction.SOUTH, delay=1), net=mnet)
            m.set_block((xb, yr, 7), Block.repeater(Direction.SOUTH, delay=1), net=qnet)
            m.set_block((xb, yr, 8), Block.repeater(Direction.SOUTH, delay=1), net=qnet)

            d_pos.append(Vec3(xb, yr, 0))
            q_pos.append(Vec3(xb, yr, 8))

    m.add_bus("d", d_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("clk", clk_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("we", we_pos, PortDirection.INPUT, signal_dir=Direction.WEST)
    if rst_pos is not None:
        m.add_port("rst", rst_pos, PortDirection.INPUT, signal_dir=Direction.WEST)
    m.add_bus("q", q_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


def _place_under_rail(
    m: Module,
    *,
    tap_xs: list[int],
    z_rail: int,
    z_dir: Direction,
    net: str,
    target_nets: list[str],
) -> tuple[Vec3, Direction]:
    """Run a ``y = -2`` control rail under tiled register slices and climb +3 Y to ``y = 1``."""
    x_first, x_last = tap_xs[0], tap_xs[-1]
    if len(tap_xs) == 2 and (x_last - x_first) <= 16:
        x_entry = (x_first + x_last) // 2
        entry_dir = z_dir
        entry = Vec3(x_entry, -2, z_rail - z_dir.dz)
        m.set_block(entry.down(), Block.glass())
        m.set_block(entry, Block.repeater(entry_dir, delay=1), net=net)
        for x in range(x_first, x_last + 1):
            m.set_block((x, -3, z_rail), Block.glass())
            m.set_block((x, -2, z_rail), Block.dust(), net=net)
    else:
        entry_dir = Direction.EAST
        entry = Vec3(x_first - 1, -2, z_rail)
        m.set_block(entry.down(), Block.glass())
        m.set_block(entry, Block.repeater(Direction.EAST, delay=1), net=net)
        tap_set = set(tap_xs)
        dist = 0
        for x in range(x_first, x_last + 1):
            m.set_block((x, -3, z_rail), Block.glass())
            if x not in tap_set and dist >= 9 and x < x_last:
                m.set_block((x, -2, z_rail), Block.repeater(Direction.EAST, delay=1), net=net)
                dist = 0
            else:
                m.set_block((x, -2, z_rail), Block.dust(), net=net)
                dist += 1

    for xt, tnet in zip(tap_xs, target_nets, strict=True):
        for step in (1, 2, 3):
            pos = Vec3(xt, -2 + step, z_rail + step * z_dir.dz)
            m.set_block(pos.down(), Block.glass())
            m.set_block(pos, Block.dust(), net=net)
        m.allow_net_coupling(net, tnet)
    return entry, entry_dir


def build_dense_binary_register(width: int, *, has_reset: bool = True) -> Module:
    """Build an ultra-dense 3D vertical-stack rising-edge master-slave binary register (width >= 1).

    Widths up to 16 fit inside one column; wider registers (such as 32-bit RV32I PC/IO)
    tile 16-bit slices along X at pitch 14 with zero-skew under-floor control rails.
    """
    if width < 1:
        raise ValueError(f"dense_binary_register requires width >= 1, got {width}")
    if width <= 16:
        return _build_register_slice(width, has_reset=has_reset)

    m = Module(f"dense_reg_{width}" + ("_rst" if has_reset else ""))
    chunks = [min(16, width - i) for i in range(0, width, 16)]
    d_pos: list[Vec3] = []
    q_pos: list[Vec3] = []
    clk_xs, we_xs, rst_xs = [], [], []
    clk_nets, we_nets, rst_nets = [], [], []
    for idx, cw in enumerate(chunks):
        inst = m.place(_build_register_slice(cw, has_reset=has_reset), at=(15 * idx, 0, 0), name=f"slice{idx}")
        d_pos.extend(inst.bus_positions("d"))
        q_pos.extend(inst.bus_positions("q"))
        clk_p = inst.port_pos("clk")
        # Buffer clk one block West of slice.clk so clk_bus climb stays clear of slice.clk_in dust at z=4.
        m.set_block((clk_p.x - 1, 0, clk_p.z), Block.glass())
        m.set_block((clk_p.x - 1, 1, clk_p.z), Block.repeater(Direction.EAST, delay=1), net="clk_bus")
        clk_xs.append(clk_p.x - 2)
        we_p = inst.port_pos("we")
        # Isolate we_bus from slice.rst_in at (we.x + 1, 1, 7) with a West-facing repeater at (we.x + 1, 1, 8).
        m.set_block((we_p.x + 1, 0, we_p.z), Block.glass())
        m.set_block((we_p.x + 1, 1, we_p.z), Block.repeater(Direction.WEST, delay=1), net="we_bus")
        we_xs.append(we_p.x + 2)
        clk_nets.append(f"slice{idx}.clk_in")
        we_nets.append(f"slice{idx}.we_in")
        if has_reset:
            rst_xs.append(inst.port_pos("rst").x + 1)
            rst_nets.append(f"slice{idx}.rst_in")

    clk_pos, clk_dir = _place_under_rail(
        m, tap_xs=clk_xs, z_rail=6, z_dir=Direction.NORTH, net="clk_bus", target_nets=clk_nets
    )
    we_pos, we_dir = _place_under_rail(
        m, tap_xs=we_xs, z_rail=11, z_dir=Direction.NORTH, net="we_bus", target_nets=we_nets
    )
    rst_pos_dir = (
        _place_under_rail(
            m, tap_xs=rst_xs, z_rail=-3, z_dir=Direction.SOUTH, net="rst_bus", target_nets=rst_nets
        )
        if has_reset
        else None
    )

    m.add_bus("d", d_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("clk", clk_pos, PortDirection.INPUT, signal_dir=clk_dir)
    m.add_port("we", we_pos, PortDirection.INPUT, signal_dir=we_dir)
    if rst_pos_dir is not None:
        m.add_port("rst", rst_pos_dir[0], PortDirection.INPUT, signal_dir=rst_pos_dir[1])
    m.add_bus("q", q_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


__all__ = [
    "build_dense_binary_latch",
    "build_dense_binary_register",
]
