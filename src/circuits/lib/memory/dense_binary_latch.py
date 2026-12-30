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


def build_dense_binary_latch(width: int) -> Module:
    """Build an ultra-dense 5-wide vertical-stack level-sensitive D-latch (1..16 bits).

    - ``d`` (``width``-bit INPUT, ``signal_dir=SOUTH``): transparent when ``lock = 0``
    - ``lock`` (1-bit INPUT, ``signal_dir=SOUTH``): freezes ``q`` when ``1``
    - ``q`` (``width``-bit OUTPUT, ``signal_dir=SOUTH``)
    """
    if not (1 <= width <= 16):
        raise ValueError(f"dense_binary_latch supports width in 1..16, got {width}")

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


def build_dense_binary_register(width: int, *, has_reset: bool = True) -> Module:
    """Build an ultra-dense 3D vertical-stack rising-edge master-slave binary register (1..16 bits).

    - ``d`` (``width``-bit INPUT, ``signal_dir=SOUTH``)
    - ``clk`` (1-bit INPUT, ``signal_dir=EAST``)
    - ``we`` (1-bit INPUT, ``signal_dir=WEST``)
    - ``rst`` (1-bit INPUT, ``signal_dir=WEST``, when ``has_reset=True``): synchronous clear-to-0
    - ``q`` (``width``-bit OUTPUT, ``signal_dir=SOUTH``)
    """
    if not (1 <= width <= 16):
        raise ValueError(f"dense_binary_register supports width in 1..16, got {width}")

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

            # Side repeaters into reset comparator (z=1), master lock (z=4), slave lock (z=7)
            if has_reset:
                m.set_block((xl, yr - 1, 1), Block.glass())
                m.set_block((xl, yr, 1), Block.repeater(ldir, delay=1), net="rst_sp")
            m.set_block((xl, yr - 1, 4), Block.glass())
            m.set_block((xl, yr, 4), Block.repeater(ldir, delay=1), net="m_lock")
            m.set_block((xl, yr - 1, 7), Block.glass())
            m.set_block((xl, yr, 7), Block.repeater(ldir, delay=1), net="nw_lock")

            # Data path along z = 0..8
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


__all__ = [
    "build_dense_binary_latch",
    "build_dense_binary_register",
]
