"""Ultra-dense 3D vertical-stack binary locking-repeater RAM (>65-75% core occupancy).

Architecture (100% pure deterministic Redstone subset: no pistons, no observers):
- Words stack vertically at ``y_pitch = 2`` (with a compact 2-block ``R_bus`` refresh
  slice inserted every 6 words so vertical signal strength stays exact for any depth).
- Data bits pack in mirrored pairs along X (``6`` blocks per 2 bits = ``3`` blocks/bit:
  bit ``2p`` at ``x = 6p``, shared ``~WR``/``~RD`` spine at ``6p + 2``, bit ``2p + 1`` at
  ``6p + 4``, 1-block air separator at ``6p + 5``).
- Write bus ``W_bus`` runs vertically up ``1x1`` torch towers at ``z = 0``. Even-polarity
  words store ``+Q`` and read via ``COMPARATOR(SOUTH, SUBTRACT)``; odd-polarity words
  store ``~Q`` and read via a 1-block ``SOLID + TORCH(NORTH)`` NOR gate — keeping exact
  ``y_pitch = 2`` with zero extra inverters.
- Read bus ``R_bus`` wire-ORs every word vertically up a 1-deep X-zigzag ``GLASS`` diode
  ladder at ``z = 4`` (occupying ``x = 6p..6p+1`` and ``6p+3..6p+4``).
- A flush ``x_pitch = 1``, ``y_pitch = 2`` vertical torch-tower NOR decoder and 2-wide
  write-OR gate sit on ``x < 0`` inside the exact same ``z = -1..5`` footprint (zero
  L-shaped air corners).
"""

from __future__ import annotations

from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _place_inline_write_strobe(m: Module) -> tuple[Vec3, Vec3]:
    """Place a glitch-free 20-gt active-high rising-edge write strobe on ``y = 0..1``.

    Sits inside ``x = -2 .. 2, z = -1 .. 5`` directly underneath the RAM blade (zero
    extra X, Y, or Z footprint), leaving ``(0, 1, -1..0)`` untouched for ``wdata[0]``
    and ``x <= -3`` untouched for the ``x_pitch = 1`` address decoder.
    Drives ``SOLID(-1, 1, 1)`` (active-high ``w_strobe`` -> ``TORCH(DOWN)(-1, 2, 1)`` ->
    ``SOLID(-1, 3, 1)`` active-low ``~w_strobe``).
    Returns ``(clk_pos, we_pos)``.
    """
    m.allow_net_coupling("clk_in", "st_dclk")
    m.allow_net_coupling("clk_in", "st_cpulse")
    m.allow_net_coupling("st_dclk", "st_cpulse")
    m.allow_net_coupling("we_in", "st_nwe")
    m.allow_net_coupling("st_cpulse", "wst_tw")
    m.allow_net_coupling("st_nwe", "wst_tw")

    # Fast clk path along x = -2 (all REP(S, 1) for complete isolation from x=-3 and x=-1)
    for zz in (-1, 0, 1, 2, 3, 4):
        m.set_block((-2, 0, zz), Block.solid(), allow_shared_solid=True)
        m.set_block((-2, 1, zz), Block.repeater(Direction.SOUTH, delay=1), net="clk_in")
    m.set_block((-2, 0, 5), Block.solid(), allow_shared_solid=True)
    m.set_block((-2, 1, 5), Block.dust(), net="clk_in")
    m.set_block((-1, 0, 5), Block.solid(), allow_shared_solid=True)
    m.set_block((-1, 1, 5), Block.dust(), net="clk_in")
    m.set_block((-1, 0, 4), Block.solid(), allow_shared_solid=True)
    m.set_block((-1, 1, 4), Block.repeater(Direction.NORTH, delay=1), net="clk_in")

    # Delayed clk path: (0,1,5) REP(E,4) -> (1,1,5) DUST -> (1,1,4) REP(N,4) -> (1,1,3) SOLID
    # -> (0,1,3) REP(W,3) into East side of (-1,1,3) (17 - 7 = 10 rt = 20-gt pulse)
    m.set_block((0, 0, 5), Block.solid(), allow_shared_solid=True)
    m.set_block((0, 1, 5), Block.repeater(Direction.EAST, delay=4), net="st_dclk")
    m.set_block((1, 0, 5), Block.solid(), allow_shared_solid=True)
    m.set_block((1, 1, 5), Block.dust(), net="st_dclk")
    m.set_block((1, 0, 4), Block.solid(), allow_shared_solid=True)
    m.set_block((1, 1, 4), Block.repeater(Direction.NORTH, delay=4), net="st_dclk")
    m.set_block((1, 1, 3), Block.solid(), net="st_dclk")
    m.set_block((0, 0, 3), Block.solid(), allow_shared_solid=True)
    m.set_block((0, 1, 3), Block.repeater(Direction.WEST, delay=3), net="st_dclk")

    # ~we branch entering at (2, 1, -1) -> inverted at (2, 1, 1) -> West along z = 2
    m.set_block((2, 0, -1), Block.solid(), allow_shared_solid=True)
    m.set_block((2, 1, -1), Block.repeater(Direction.SOUTH, delay=1), net="we_in")
    m.set_block((2, 1, 0), Block.solid(), net="we_in")
    m.set_block((2, 0, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((2, 1, 1), Block.torch(Direction.NORTH), net="st_nwe")
    m.set_block((2, 0, 2), Block.solid(), allow_shared_solid=True)
    m.set_block((2, 1, 2), Block.dust(), net="st_nwe")
    for xx in (1, 0):
        m.set_block((xx, 0, 2), Block.solid(), allow_shared_solid=True)
        m.set_block((xx, 1, 2), Block.repeater(Direction.WEST, delay=1), net="st_nwe")

    # Glitch-free comparator outputs: cpulse at (-1, 1, 3) -> w_strobe at (-1, 1, 2) -> tower (-1, 1, 1)
    m.set_block((-1, 0, 3), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (-1, 1, 3),
        Block.comparator(Direction.NORTH, ComparatorMode.SUBTRACT),
        net="st_cpulse",
    )
    m.set_block((-1, 0, 2), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (-1, 1, 2),
        Block.comparator(Direction.NORTH, ComparatorMode.SUBTRACT),
        net="wst_tw",
    )
    m.set_block((-1, 1, 1), Block.solid(), net="wst_tw")
    m.set_block((-1, 2, 1), Block.torch(Direction.DOWN), net="wst_tw")
    return Vec3(-2, 1, -1), Vec3(2, 1, -1)


def _place_r_refresh_slice(
    m: Module,
    *,
    num_pairs: int,
    width: int,
    y_ref: int,
    x_dec0: int,
    addr_bits: int,
) -> None:
    """Insert a 2-block-tall (``y_ref .. y_ref + 1``) vertical refresh slice for ``R_bus``.

    Refreshes each bit's vertical ``GLASS`` zigzag at ``z = 4`` back to strength 15 inside
    ``z = 2..4`` without extending X or Z, while continuing all vertical ``1x1`` torch towers
    (``W_bus``, decoder ``A_k`` / ``~A_k``, and ``w_strobe``) cleanly through ``y_ref .. y_ref + 1``.
    """
    # Continue decoder A_k / ~A_k vertical torch towers through y_ref (SOLID) and y_ref + 1 (TORCH)
    for k in range(addr_bits):
        xk = x_dec0 + k
        for zt, net in ((0, f"addr_t_{k}"), (4, f"addr_c_{k}")):
            m.set_block((xk, y_ref, zt), Block.solid(), net=net)
            m.set_block((xk, y_ref + 1, zt), Block.torch(Direction.DOWN), net=net)

    # Continue ~w_strobe vertical torch tower at (-1, y, 1)
    m.set_block((-1, y_ref, 1), Block.solid(), net="wst_tw")
    m.set_block((-1, y_ref + 1, 1), Block.torch(Direction.DOWN), net="wst_tw")

    # Continue W_bus towers and refresh R_bus zigzags for every active bit
    for p in range(num_pairs):
        for side in (0, 1):
            bit = 2 * p + side
            if bit >= width:
                continue
            xb = 6 * p + (0 if side == 0 else 4)
            xi = 6 * p + (1 if side == 0 else 3)  # inner zigzag column
            wnet = f"wbus_{bit}"
            rnet = f"rbus_{bit}"

            # Continue W_bus tower at (xb, y, 0)
            m.set_block((xb, y_ref, 0), Block.solid(), net=wnet)
            m.set_block((xb, y_ref + 1, 0), Block.torch(Direction.DOWN), net=wnet)

            # Loop-free R_bus refresh inside z = 2..4, y = y_ref..y_ref+1:
            # (xb, y_ref, 4) DUST (climbed from (xi, y_ref-1, 4)) -> REP(NORTH)(xb, y_ref, 3)
            # -> SOLID(xb, y_ref, 2) [15] -> DUST(xi, y_ref, 2) [15]
            # -> climbs onto GLASS(xi, y_ref, 3) to DUST(xi, y_ref+1, 3) [14]
            # -> DUST(xi, y_ref+1, 4) [13] on GLASS(xi, y_ref, 4) [one-way diode blocks downward loop!]
            # -> climbs to (xb, y_ref+2, 4) [12]!
            m.set_block((xb, y_ref - 1, 4), Block.glass(), allow_overwrite=True)
            m.set_block((xb, y_ref, 4), Block.dust(), net=rnet)
            m.set_block((xb, y_ref - 1, 3), Block.glass())
            m.set_block((xb, y_ref, 3), Block.repeater(Direction.NORTH, delay=1), net=rnet)
            m.set_block((xb, y_ref, 2), Block.solid(), net=rnet)
            m.set_block((xi, y_ref - 1, 2), Block.glass())
            m.set_block((xi, y_ref, 2), Block.dust(), net=rnet)
            m.set_block((xi, y_ref, 3), Block.glass())
            m.set_block((xi, y_ref + 1, 3), Block.dust(), net=rnet)
            m.set_block((xi, y_ref, 4), Block.glass())
            m.set_block((xi, y_ref + 1, 4), Block.dust(), net=rnet)


def _place_word_layer(
    m: Module,
    *,
    w: int,
    y_w: int,
    polarity: int,
    num_pairs: int,
    width: int,
    x_dec0: int,
    addr_bits: int,
    is_top_word: bool,
) -> None:
    """Place one complete word slice (decoder + write-OR + all bit cells) on ``y_w .. y_w + 1``."""
    sel_net = f"nsel_{w}"
    wr_net = f"nwr_{w}"
    rd_net = f"nrd_{w}"
    m.allow_net_coupling(sel_net, wr_net)
    m.allow_net_coupling(sel_net, rd_net)
    m.allow_net_coupling("wst_tw", wr_net)

    # 1. Flush x_pitch = 1 vertical torch-tower NOR decoder at x = x_dec0 .. -3, z = 0..4
    for k in range(addr_bits):
        xk = x_dec0 + k
        t_net = f"addr_t_{k}"
        c_net = f"addr_c_{k}"
        m.set_block((xk, y_w, 0), Block.solid(), net=t_net)
        m.set_block((xk, y_w, 4), Block.solid(), net=c_net)
        if not is_top_word:
            m.set_block((xk, y_w + 1, 0), Block.torch(Direction.DOWN), net=t_net)
            m.set_block((xk, y_w + 1, 4), Block.torch(Direction.DOWN), net=c_net)

        bit_val = (w >> k) & 1
        # Tower at z = 0 carries A_k when polarity == 0 and ~A_k when polarity == 1.
        # Compactly: tap z = 0 iff bit_val == polarity.
        if bit_val == polarity:
            m.set_block((xk, y_w - 1, 1), Block.glass())
            m.set_block((xk, y_w, 1), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
            m.allow_net_coupling(t_net, sel_net)
        else:
            m.set_block((xk, y_w - 1, 3), Block.glass())
            m.set_block((xk, y_w, 3), Block.repeater(Direction.NORTH, delay=1), net=c_net)
            m.allow_net_coupling(c_net, sel_net)

    # NOR bar ~sel_w running East along z = 2 from x_dec0 to -2
    for xx in range(x_dec0, -2):
        m.set_block((xx, y_w - 1, 2), Block.glass())
        m.set_block((xx, y_w, 2), Block.dust(), net=sel_net)

    # 2. 2-wide row write-OR and read-fanout at x = -2 .. -1, z = -1 .. 5
    m.set_block((-2, y_w - 1, 2), Block.glass())
    m.set_block((-2, y_w, 2), Block.dust(), net=sel_net)

    # Read branch: (-2, y_w, 3..4) REP(S) (isolating from addr_c tower at x=-3,z=4) -> (-2..-1, y_w, 5)
    for zz in (3, 4):
        m.set_block((-2, y_w - 1, zz), Block.glass())
        m.set_block((-2, y_w, zz), Block.repeater(Direction.SOUTH, delay=1), net=rd_net)
    for xx in (-2, -1):
        m.set_block((xx, y_w - 1, 5), Block.glass())
        m.set_block((xx, y_w, 5), Block.dust(), net=rd_net)

    # Write branch: (-2, y_w, 1) REP(N) -> (-2, y_w, 0) REP(N) -> (-2..-1, y_w, -1) OR-node
    for zz in (1, 0):
        m.set_block((-2, y_w - 1, zz), Block.glass())
        m.set_block((-2, y_w, zz), Block.repeater(Direction.NORTH, delay=1), net=sel_net)
    for xx in (-2, -1):
        m.set_block((xx, y_w - 1, -1), Block.glass())
        m.set_block((xx, y_w, -1), Block.dust(), net=wr_net)

    # ~w_strobe vertical 1x1 tower at (-1, y_w, 1):
    #   polarity == 1 (y = 3, 7, ...) -> SOLID carries ~w_strobe -> REP(N) at (-1, y_w, 0)
    #   polarity == 0 (y = 5, 9, ...) -> SOLID carries w_strobe  -> TORCH(SOUTH) at (-1, y_w, 0)
    m.set_block((-1, y_w, 1), Block.solid(), net="wst_tw")
    if not is_top_word:
        m.set_block((-1, y_w + 1, 1), Block.torch(Direction.DOWN), net="wst_tw")
    if polarity == 1:
        m.set_block((-1, y_w - 1, 0), Block.glass())
        m.set_block((-1, y_w, 0), Block.repeater(Direction.NORTH, delay=1), net="wst_tw")
    else:
        m.set_block((-1, y_w, 0), Block.torch(Direction.SOUTH), net=wr_net)

    # 3. Mirrored 2-bit locking-repeater cells across x = 0 .. 6*num_pairs - 1, z = -1 .. 5
    for p in range(num_pairs):
        xp = 6 * p
        has_hi = (2 * p + 1) < width
        last_pair = p == num_pairs - 1

        # ~WR[w] horizontal rail at z = -1: REP(E) over W_bus (xp+0, xp+4), DUST at xp+1..3 (and xp+5 if not last)
        for dx in range(6):
            if dx == 5 and last_pair:
                continue
            m.set_block((xp + dx, y_w - 1, -1), Block.glass())
            if dx in (0, 4):
                m.set_block((xp + dx, y_w, -1), Block.repeater(Direction.EAST, delay=1), net=wr_net)
            else:
                m.set_block((xp + dx, y_w, -1), Block.dust(), net=wr_net)
        # Tap ~WR[w] South at xp + 2 into shared SOLID(xp + 2, y_w, 1)
        m.set_block((xp + 2, y_w - 1, 0), Block.glass())
        m.set_block((xp + 2, y_w, 0), Block.repeater(Direction.SOUTH, delay=1), net=wr_net)
        m.set_block((xp + 2, y_w, 1), Block.solid(), net=wr_net)

        # ~RD[w] horizontal rail at z = 5: REP(E) at xp+0,1,3,4 (isolating R_bus zigzag at z=4!), DUST at xp+2 (and xp+5)
        for dx in range(6):
            if dx == 5 and last_pair:
                continue
            m.set_block((xp + dx, y_w - 1, 5), Block.glass())
            if dx in (0, 1, 3, 4):
                m.set_block((xp + dx, y_w, 5), Block.repeater(Direction.EAST, delay=1), net=rd_net)
            else:
                m.set_block((xp + dx, y_w, 5), Block.dust(), net=rd_net)
        # Tap ~RD[w] North at xp + 2 through z = 4, 3 into shared SOLID(xp + 2, y_w, 2)
        m.set_block((xp + 2, y_w - 1, 4), Block.glass())
        m.set_block((xp + 2, y_w, 4), Block.repeater(Direction.NORTH, delay=1), net=rd_net)
        m.set_block((xp + 2, y_w - 1, 3), Block.glass())
        m.set_block((xp + 2, y_w, 3), Block.repeater(Direction.NORTH, delay=1), net=rd_net)
        m.set_block((xp + 2, y_w, 2), Block.solid(), net=rd_net)

        for side in (0, 1):
            if side == 1 and not has_hi:
                continue
            bit = 2 * p + side
            xb = xp + (0 if side == 0 else 4)
            xi = xp + (1 if side == 0 else 3)
            sdir = Direction.WEST if side == 0 else Direction.EAST
            wnet = f"wbus_{bit}"
            qnet = f"q_w{w}_b{bit}"
            gnet = f"g_w{w}_b{bit}"
            rnet = f"rbus_{bit}"

            m.allow_net_coupling(wnet, qnet)
            m.allow_net_coupling(wr_net, qnet)
            m.allow_net_coupling(qnet, gnet)
            m.allow_net_coupling(rd_net, gnet)
            m.allow_net_coupling(gnet, rnet)

            # W_bus 1x1 tower at (xb, y_w, 0)
            m.set_block((xb, y_w, 0), Block.solid(), net=wnet)
            if not is_top_word:
                m.set_block((xb, y_w + 1, 0), Block.torch(Direction.DOWN), net=wnet)

            # Locking repeater L at (xb, y_w, 1) + side lock repeater at (xi, y_w, 1)
            m.set_block((xb, y_w - 1, 1), Block.glass())
            m.set_block((xb, y_w, 1), Block.repeater(Direction.SOUTH, delay=1), net=qnet)
            m.set_block((xi, y_w - 1, 1), Block.glass())
            m.set_block((xi, y_w, 1), Block.repeater(sdir, delay=1), net=wr_net)

            # Read gate at (xb, y_w, 2) + side ~RD repeater at (xi, y_w, 2) + output into R_bus(xb, y_w, 4)
            m.set_block((xi, y_w - 1, 2), Block.glass())
            m.set_block((xi, y_w, 2), Block.repeater(sdir, delay=1), net=rd_net)
            if polarity == 0:
                # Even polarity: L stores +Q -> COMP(SOUTH, SUBTRACT) at z=2 -> SOLID(z=3) -> DUST(z=4)
                m.set_block((xb, y_w - 1, 2), Block.glass())
                m.set_block(
                    (xb, y_w, 2),
                    Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
                    net=gnet,
                )
                m.set_block((xb, y_w, 3), Block.solid(), net=gnet)
            else:
                # Odd polarity: L stores ~Q -> SOLID_NOR(z=2) + TORCH(NORTH)(z=3) = NOR(~Q, ~RD) = Q & RD!
                m.set_block((xb, y_w, 2), Block.solid(), net=gnet)
                m.set_block((xb, y_w, 3), Block.torch(Direction.NORTH), net=rnet)

            # R_bus 1-deep X-zigzag GLASS diode ladder at z = 4: (xb, y_w, 4) -> (xi, y_w + 1, 4)
            m.set_block((xb, y_w - 1, 4), Block.glass())
            m.set_block((xb, y_w, 4), Block.dust(), net=rnet)
            if not is_top_word:
                m.set_block((xi, y_w, 4), Block.glass())
                m.set_block((xi, y_w + 1, 4), Block.dust(), net=rnet)


def build_dense_binary_ram(
    num_words: int,
    width: int,
    *,
    has_enable: bool = False,
) -> Module:
    """Build an ultra-dense 3D vertical-stack binary locking-repeater RAM.

    Ports:
    - ``clk`` (INPUT, SOUTH), ``we`` (INPUT, SOUTH): rising-edge synchronous write
    - ``en`` (optional INPUT, SOUTH, when ``has_enable=True``): active-high bank enable
      gating both writes and reads (outputs 0 on ``rdata`` when ``en == 0``)
    - ``addr`` (INPUT bus, SOUTH, ``x_pitch = 1``)
    - ``wdata`` (INPUT bus, SOUTH)
    - ``rdata`` (OUTPUT bus, SOUTH, at top edge of RAM blade)
    """
    if num_words < 2 or (num_words & (num_words - 1)) != 0:
        raise ValueError("num_words must be a power of two >= 2")
    if width < 1:
        raise ValueError("width must be at least 1")

    addr_bits = num_words.bit_length() - 1
    total_dec_bits = addr_bits + (1 if has_enable else 0)
    if total_dec_bits > 12:
        raise ValueError("num_words up to 4096 supported per vertical blade")
    num_pairs = (width + 1) // 2
    x_dec0 = -2 - total_dec_bits  # x_pitch=1 decoder occupies x_dec0..-3; gating occupies -2..-1

    m = Module(f"dense_bin_ram_{num_words}x{width}")

    # 1. Base input stage on y = 0..1 directly underneath the RAM blade (zero extra X, Y, or Z).
    #    1a. Inline rising-edge write strobe driving SOLID(-1, 1, 1) -> TORCH(-1, 2, 1) -> SOLID(-1, 3, 1) (~w_strobe).
    clk_pos, we_pos = _place_inline_write_strobe(m)

    # 1b. Address (and optional bank-enable) input base at y = 1 (x = x_dec0 + k, x_pitch = 1):
    #     When has_enable=True, column k = 0 (x = x_dec0) is active-high ``en`` (matched to 1 on every word),
    #     and columns k = 1 .. addr_bits are ``addr[0 .. addr_bits - 1]``.
    dec_positions: list[Vec3] = []
    for k in range(total_dec_bits):
        xk = x_dec0 + k
        t_net = f"addr_t_{k}"
        c_net = f"addr_c_{k}"
        m.allow_net_coupling(t_net, c_net)
        m.set_block((xk, 0, -1), Block.solid(), allow_shared_solid=True)
        m.set_block((xk, 1, -1), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
        m.set_block((xk, 1, 0), Block.solid(), net=t_net)
        m.set_block((xk, 2, 0), Block.torch(Direction.DOWN), net=t_net)
        # Complement branch South along xk at y = 1: TORCH(NORTH)(z=1) -> REP(S)(z=2) -> REP(S)(z=3) -> SOLID(z=4)
        m.set_block((xk, 1, 1), Block.torch(Direction.NORTH), net=c_net)
        m.set_block((xk, 0, 2), Block.solid(), allow_shared_solid=True)
        m.set_block((xk, 1, 2), Block.repeater(Direction.SOUTH, delay=1), net=c_net)
        m.set_block((xk, 0, 3), Block.solid(), allow_shared_solid=True)
        m.set_block((xk, 1, 3), Block.repeater(Direction.SOUTH, delay=1), net=c_net)
        m.set_block((xk, 1, 4), Block.solid(), net=c_net)
        m.set_block((xk, 2, 4), Block.torch(Direction.DOWN), net=c_net)
        dec_positions.append(Vec3(xk, 1, -1))

    en_pos = dec_positions[0] if has_enable else None
    addr_positions = dec_positions[1:] if has_enable else dec_positions

    # 1c. Write data input base at y = 1: (xb, 1, -1) REP(SOUTH) -> SOLID(xb, 1, 0) [+W]
    #     -> TORCH(DOWN)(xb, 2, 0) [~W] -> SOLID(xb, 3, 0) [~W] (EXACTLY polarity = 1 at y = 3!!).
    wdata_positions: list[Vec3] = []
    for p in range(num_pairs):
        for side in (0, 1):
            bit = 2 * p + side
            if bit >= width:
                continue
            xb = 6 * p + (0 if side == 0 else 4)
            wnet = f"wbus_{bit}"
            m.set_block((xb, 0, -1), Block.solid(), allow_shared_solid=True)
            m.set_block((xb, 1, -1), Block.repeater(Direction.SOUTH, delay=1), net=wnet)
            m.set_block((xb, 1, 0), Block.solid(), net=wnet)
            m.set_block((xb, 2, 0), Block.torch(Direction.DOWN), net=wnet)
            wdata_positions.append(Vec3(xb, 1, -1))

    # 2. Stack all words vertically at y_pitch = 2, inserting a 2-block R_bus refresh
    #    after the first 7 words (which start at strength 15) and every 5 words thereafter.
    y_cur = 3
    words_since_ref = 0
    ref_limit = 7
    for w in range(num_words):
        if words_since_ref == ref_limit:
            _place_r_refresh_slice(
                m,
                num_pairs=num_pairs,
                width=width,
                y_ref=y_cur,
                x_dec0=x_dec0,
                addr_bits=total_dec_bits,
            )
            y_cur += 2
            words_since_ref = 0
            ref_limit = 5

        pol = ((y_cur - 1) // 2) % 2
        match_code = ((w << 1) | 1) if has_enable else w
        _place_word_layer(
            m,
            w=match_code,
            y_w=y_cur,
            polarity=pol,
            num_pairs=num_pairs,
            width=width,
            x_dec0=x_dec0,
            addr_bits=total_dec_bits,
            is_top_word=(w == num_words - 1),
        )
        y_top_word = y_cur
        y_cur += 2
        words_since_ref += 1

    # 3. Top R_bus output repeaters at y = y_top_word + 1 (climbed from (xb, y_top_word, 4) onto (xb, y_top_word + 1, 5)!)
    y_out = y_top_word + 1
    rdata_positions: list[Vec3] = []
    for p in range(num_pairs):
        for side in (0, 1):
            bit = 2 * p + side
            if bit >= width:
                continue
            xb = 6 * p + (0 if side == 0 else 4)
            xi = 6 * p + (1 if side == 0 else 3)
            rnet = f"rbus_{bit}"
            m.set_block((xi, y_top_word, 4), Block.glass())
            m.set_block((xi, y_out, 4), Block.dust(), net=rnet)
            m.set_block((xb, y_out, 4), Block.glass())
            m.set_block((xb, y_out + 1, 4), Block.dust(), net=rnet)
            m.set_block((xb, y_out, 5), Block.glass())
            m.set_block((xb, y_out + 1, 5), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
            rdata_positions.append(Vec3(xb, y_out + 1, 5))

    m.add_port("clk", clk_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("we", we_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    if en_pos is not None:
        m.add_port("en", en_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("addr", addr_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("wdata", wdata_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("rdata", rdata_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


__all__ = ["build_dense_binary_ram"]
