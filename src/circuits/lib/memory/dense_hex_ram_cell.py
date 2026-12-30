"""Ultra-compact 2-comparator Hex (0..15) memory cell, row decoder, and write-gating primitives."""

from __future__ import annotations

from rsceda.hdl.module import Module
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def rotate_module_180_xz(mod: Module, *, glass_floor: bool = False) -> Module:
    """Return a 180-degree XZ-rotated copy of ``mod`` preserving exact Redstone physics.

    Maps ``(x, y, z) -> (max_x - x, y, max_z - z)`` so the resulting bounding box has
    ``lo.x == 0`` and ``lo.z == 0`` (with ``y`` unchanged), and flips ``N<->S``, ``E<->W``.
    When ``glass_floor=True``, replaces all ``y == -1`` floor ``SOLID`` blocks with ``GLASS``.
    """
    lo, hi = mod.bounds()
    ox, oz = lo.x + hi.x, lo.z + hi.z
    out = Module(f"{mod.name}_r180")

    for pos, blk in mod._blocks.items():
        new_pos = Vec3(ox - pos.x, pos.y, oz - pos.z)
        new_blk = blk.transformed(rot_cw=2)
        if glass_floor and new_pos.y == -1 and new_blk == Block.solid():
            new_blk = Block.glass()
        out.set_block(new_pos, new_blk, net=mod._nets.get(pos), allow_shared_solid=True)

    for pair in mod._allowed_net_pairs:
        a, b = tuple(pair)
        out.allow_net_coupling(a, b)

    for name, port in mod.ports.items():
        new_pos = Vec3(ox - port.pos.x, port.pos.y, oz - port.pos.z)
        new_dir = port.signal_dir.rotate_cw(2) if port.signal_dir is not None else None
        out.add_port(name, new_pos, port.direction, signal_dir=new_dir)

    for name, bus in mod.buses.items():
        new_positions = [Vec3(ox - p.x, p.y, oz - p.z) for p in bus.positions]
        new_dir = bus.signal_dir.rotate_cw(2) if bus.signal_dir is not None else None
        out.add_bus(name, new_positions, bus.direction, signal_dir=new_dir)

    return out


def place_dense_hex_cell_row(
    m: Module,
    *,
    deck: int,
    row_idx: int,
    y_c: int,
    z_r: int,
    col_x0: int,
    num_nibbles: int,
    w_row_net: str,
    nw_row_net: str,
    nr_net: str,
) -> None:
    """Place one word row of 2-comparator lossless 4-bit Hex cells (8 x 4 x 5 = 160 vox/nibble).

    Each nibble occupies ``col_pitch = 8`` (``x_c .. x_c + 7``, 1:1 aligned with 8-wide DACs/ADCs)
    and ``row_pitch = 5`` (``z_r .. z_r + 4``), stacking cleanly at ``y_step = 4``.
    Row control rails enter on ``y_c + 2`` at ``col_x0 - 1``:
    - ``nr_net`` at ``z_r + 0``
    - ``nw_row_net`` at ``z_r + 2``
    - ``w_row_net`` at ``z_r + 4`` (exact zero-skew 4-repeater/nibble match with ``nw_row_net``)
    """
    fl_c = Block.glass()
    col_pitch = 8

    for n in range(num_nibbles):
        x_c = col_x0 + n * col_pitch
        last_nib = n == num_nibbles - 1
        wbus = f"wbus_d{deck}_n{n}"
        rbus = f"rbus_d{deck}_n{n}"
        cell = f"cell_d{deck}_r{row_idx}_n{n}"
        cwr = f"cwr_d{deck}_r{row_idx}_n{n}"
        crd = f"crd_d{deck}_r{row_idx}_n{n}"

        # 1. Analog W_bus along x_c + 0: COMP(S) at z_r+0,2,3,4; SOLID tap at z_r+1.
        for dz in (0, 2, 3, 4):
            m.set_block((x_c, y_c - 1, z_r + dz), fl_c)
            m.set_block(
                (x_c, y_c, z_r + dz),
                Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
                net=wbus,
            )
        m.set_block((x_c, y_c, z_r + 1), Block.solid(), net=wbus)

        # 2. Write gate C_wr at (x_c + 1, y_c, z_r + 1) + ~w_row side repeater at z_r + 2 <- SOLID(z_r + 3).
        m.set_block((x_c + 1, y_c - 1, z_r + 1), fl_c)
        m.set_block(
            (x_c + 1, y_c, z_r + 1),
            Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
            net=cwr,
        )
        m.allow_net_coupling(wbus, cwr)
        m.allow_net_coupling(nw_row_net, cwr)
        m.allow_net_coupling(cwr, cell)

        m.set_block((x_c + 1, y_c - 1, z_r + 2), fl_c)
        m.set_block(
            (x_c + 1, y_c, z_r + 2),
            Block.repeater(Direction.NORTH, delay=1),
            net=nw_row_net,
        )
        m.set_block((x_c + 1, y_c, z_r + 3), Block.solid(), net=nw_row_net)

        # 3. 2-Comparator lossless hex storage ring on x_c + 2..4, z_r + 1..2:
        #    SOLID(x+2, z+1) -> DUST(x+2, z+2) -> COMP(E, SUB)(x+3, z+2) -> SOLID(x+4, z+2)
        #    -> DUST(x+4, z+1) -> COMP(W, CMP)(x+3, z+1) -> SOLID(x+2, z+1)
        m.set_block((x_c + 2, y_c, z_r + 1), Block.solid(), net=cell)
        m.set_block((x_c + 2, y_c - 1, z_r + 2), fl_c)
        m.set_block((x_c + 2, y_c, z_r + 2), Block.dust(), net=cell)
        m.set_block((x_c + 3, y_c - 1, z_r + 2), fl_c)
        m.set_block(
            (x_c + 3, y_c, z_r + 2),
            Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
            net=cell,
        )
        m.set_block((x_c + 4, y_c, z_r + 2), Block.solid(), net=cell)
        m.set_block((x_c + 4, y_c - 1, z_r + 1), fl_c)
        m.set_block((x_c + 4, y_c, z_r + 1), Block.dust(), net=cell)
        m.set_block((x_c + 3, y_c - 1, z_r + 1), fl_c)
        m.set_block(
            (x_c + 3, y_c, z_r + 1),
            Block.comparator(Direction.WEST, ComparatorMode.COMPARE),
            net=cell,
        )
        m.allow_net_coupling(w_row_net, cell)

        # Erase gate w_row at (x_c + 3, y_c, z_r + 3) <- SOLID(x_c + 3, y_c, z_r + 4).
        m.set_block((x_c + 3, y_c - 1, z_r + 3), fl_c)
        m.set_block(
            (x_c + 3, y_c, z_r + 3),
            Block.repeater(Direction.NORTH, delay=1),
            net=w_row_net,
        )
        m.set_block((x_c + 3, y_c, z_r + 4), Block.solid(), net=w_row_net)

        # 4. Read tap (x_c + 5) -> Read gate C_rd at (x_c + 6, y_c, z_r + 2),
        #    side-gated by ~RD REP(S) at (x_c + 6, y_c, z_r + 1) <- SOLID(x_c + 6, y_c, z_r + 0).
        m.set_block((x_c + 5, y_c - 1, z_r + 2), fl_c)
        m.set_block(
            (x_c + 5, y_c, z_r + 2),
            Block.comparator(Direction.EAST, ComparatorMode.COMPARE),
            net=cell,
        )
        m.set_block((x_c + 6, y_c, z_r), Block.solid(), net=nr_net)
        m.set_block((x_c + 6, y_c - 1, z_r + 1), fl_c)
        m.set_block(
            (x_c + 6, y_c, z_r + 1),
            Block.repeater(Direction.SOUTH, delay=1),
            net=nr_net,
        )
        m.set_block((x_c + 6, y_c - 1, z_r + 2), fl_c)
        m.set_block(
            (x_c + 6, y_c, z_r + 2),
            Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
            net=crd,
        )
        m.allow_net_coupling(cell, crd)
        m.allow_net_coupling(nr_net, crd)
        m.allow_net_coupling(crd, rbus)

        # 5. Analog R_bus along x_c + 7: COMP(S) at z_r+0,1,3,4; OR-merge SOLID at z_r+2.
        for dz in (0, 1, 3, 4):
            m.set_block((x_c + 7, y_c - 1, z_r + dz), fl_c)
            m.set_block(
                (x_c + 7, y_c, z_r + dz),
                Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
                net=rbus,
            )
        m.set_block((x_c + 7, y_c, z_r + 2), Block.solid(), net=rbus)

        # 6. Three crosstalk-free upper rails on y_c + 1 .. y_c + 2 across dx = 0 .. 7:
        #    Rail A (~RD at z_r + 0): REP(E) at dx=0..4; step-down SOLID at dx=5; DUST(y1) at dx=6; climb DUST(y2) at dx=7!
        for dx in range(col_pitch):
            if last_nib and dx > 6:
                continue
            if dx == 5:
                m.set_block((x_c + 5, y_c + 1, z_r), Block.solid(), net=nr_net)
                m.set_block((x_c + 5, y_c + 2, z_r), Block.dust(), net=nr_net)
            elif dx == 6:
                m.set_block((x_c + 6, y_c + 1, z_r), Block.dust(), net=nr_net)
            elif dx in (0, 1, 2, 3, 4):
                m.set_block((x_c + dx, y_c + 1, z_r), Block.glass())
                m.set_block(
                    (x_c + dx, y_c + 2, z_r),
                    Block.repeater(Direction.EAST, delay=1),
                    net=nr_net,
                )
            else:
                m.set_block((x_c + dx, y_c + 1, z_r), Block.glass())
                m.set_block((x_c + dx, y_c + 2, z_r), Block.dust(), net=nr_net)

        #    Rail B (~w_row at z_r + 2): 4 REP(E) per nibble (dx=0,2,4,6); dips South at dx=1 onto SOLID(z_r+3).
        for dx in range(col_pitch):
            if last_nib and dx > 1:
                continue
            if dx == 1:
                m.set_block((x_c + 1, y_c + 1, z_r + 2), Block.solid(), net=nw_row_net)
                m.set_block((x_c + 1, y_c + 2, z_r + 2), Block.dust(), net=nw_row_net)
                m.set_block((x_c + 1, y_c + 1, z_r + 3), Block.dust(), net=nw_row_net)
            elif dx in (0, 2, 4, 6):
                m.set_block((x_c + dx, y_c + 1, z_r + 2), Block.glass())
                m.set_block(
                    (x_c + dx, y_c + 2, z_r + 2),
                    Block.repeater(Direction.EAST, delay=1),
                    net=nw_row_net,
                )
            else:
                m.set_block((x_c + dx, y_c + 1, z_r + 2), Block.glass())
                m.set_block((x_c + dx, y_c + 2, z_r + 2), Block.dust(), net=nw_row_net)

        #    Rail C (w_row at z_r + 4): 4 REP(E) per nibble (dx=1,5,6,7) -> exact 0-skew with ~w_row AND
        #    100% disjoint from next row's ~RD drop {5,6,7}!
        for dx in range(col_pitch):
            if last_nib and dx > 3:
                continue
            if dx == 2:
                m.set_block((x_c + 2, y_c + 1, z_r + 4), Block.solid(), net=w_row_net)
                m.set_block((x_c + 2, y_c + 2, z_r + 4), Block.dust(), net=w_row_net)
            elif dx == 3:
                m.set_block((x_c + 3, y_c + 1, z_r + 4), Block.dust(), net=w_row_net)
            elif dx in (1, 5, 6, 7):
                m.set_block((x_c + dx, y_c + 1, z_r + 4), Block.glass())
                m.set_block(
                    (x_c + dx, y_c + 2, z_r + 4),
                    Block.repeater(Direction.EAST, delay=1),
                    net=w_row_net,
                )
            else:
                m.set_block((x_c + dx, y_c + 1, z_r + 4), Block.glass())
                m.set_block((x_c + dx, y_c + 2, z_r + 4), Block.dust(), net=w_row_net)


def place_dense_row_write_gating(
    m: Module,
    *,
    deck: int,
    r_idx: int,
    dx0: int,
    y_c: int,
    z_r: int,
    dec_out_net: str,
    strobe_net: str,
    w_row_net: str,
    nw_row_net: str,
    nr_net: str,
) -> None:
    """Place a 6-wide (``dx0 + 1 .. dx0 + 6``) glitch-free row write/read gate at ``row_pitch = 5``.

    Expects active-low ``dec_out_net`` exiting ``REPEATER(EAST)`` at ``(dx0, y_c, z_r)`` and
    active-high ``strobe_net`` spine running South along ``x = dx0 + 6, y = y_c``.
    Emits ``nr_net`` (``z_r + 0``), ``nw_row_net`` (``z_r + 2``, +4 rt delayed), and
    ``w_row_net`` (``z_r + 4``) via ``REPEATER(EAST)`` at ``(dx0 + 6, y_c + 2, *)``.
    """
    fl_c = Block.glass()
    wsel = f"wsel_d{deck}_r{r_idx}"
    wdel = f"wdel_d{deck}_r{r_idx}"
    m.allow_net_coupling(dec_out_net, wsel)
    m.allow_net_coupling(dec_out_net, nr_net)
    m.allow_net_coupling(wsel, nr_net)

    # 1. Split ~sel at SOLID(dx0 + 1, y_c, z_r): up -> ~RD (z_r + 0), South -> wsel (z_r + 1..3).
    m.set_block((dx0 + 1, y_c, z_r), Block.solid(), net=wsel)

    # ~RD climbs (dx0+1, y+1) -> (dx0+2, y+2) -> REP(E) at dx0+3,4,6,7 (dx0+7 leaves y_c AIR isolating w_strobe from W_bus!)
    m.set_block((dx0 + 1, y_c + 1, z_r), Block.dust(), net=nr_net)
    m.set_block((dx0 + 2, y_c + 1, z_r), Block.glass())
    m.set_block((dx0 + 2, y_c + 2, z_r), Block.dust(), net=nr_net)
    for dx in (3, 4, 6, 7):
        m.set_block((dx0 + dx, y_c + 1, z_r), Block.glass())
        m.set_block(
            (dx0 + dx, y_c + 2, z_r),
            Block.repeater(Direction.EAST, delay=1),
            net=nr_net,
        )
    m.set_block((dx0 + 5, y_c + 1, z_r), Block.glass())
    m.set_block((dx0 + 5, y_c + 2, z_r), Block.dust(), net=nr_net)

    # wsel runs South to z_r + 1, East to dx0 + 4, South via 2 REP(S) into COMP(W, SUB) at z_r + 4.
    for dx in (1, 2, 3, 4):
        m.set_block((dx0 + dx, y_c - 1, z_r + 1), fl_c)
        m.set_block((dx0 + dx, y_c, z_r + 1), Block.dust(), net=wsel)
    for dz in (2, 3):
        m.set_block((dx0 + 4, y_c - 1, z_r + dz), fl_c)
        m.set_block(
            (dx0 + 4, y_c, z_r + dz),
            Block.repeater(Direction.SOUTH, delay=1),
            net=wsel,
        )

    # 2. Glitch-free comparator w_row = max(0, w_strobe - ~sel) at (dx0 + 4, y_c, z_r + 4).
    m.set_block((dx0 + 5, y_c - 1, z_r + 4), fl_c)
    m.set_block(
        (dx0 + 5, y_c, z_r + 4),
        Block.repeater(Direction.WEST, delay=1),
        net=strobe_net,
    )
    m.set_block((dx0 + 4, y_c - 1, z_r + 4), fl_c)
    m.set_block(
        (dx0 + 4, y_c, z_r + 4),
        Block.comparator(Direction.WEST, ComparatorMode.SUBTRACT),
        net=w_row_net,
    )
    m.allow_net_coupling(strobe_net, w_row_net)
    m.allow_net_coupling(wsel, w_row_net)

    # 3. w_row output at z_r + 4 (3 REP(E) at dx0 + 5, 6, 7; dx0 + 7 has y_c AIR isolating w_strobe from W_bus!).
    m.set_block((dx0 + 3, y_c, z_r + 4), Block.solid(), net=w_row_net)
    m.set_block((dx0 + 3, y_c + 1, z_r + 4), Block.dust(), net=w_row_net)
    m.set_block((dx0 + 4, y_c + 1, z_r + 4), Block.glass())
    m.set_block((dx0 + 4, y_c + 2, z_r + 4), Block.dust(), net=w_row_net)
    for dx in (5, 6, 7):
        m.set_block((dx0 + dx, y_c + 1, z_r + 4), Block.glass())
        m.set_block(
            (dx0 + dx, y_c + 2, z_r + 4),
            Block.repeater(Direction.EAST, delay=1),
            net=w_row_net,
        )

    # 4. ~w_row output at z_r + 2 (+4 rt delayed via REP(N, 3) + TORCH, plus 3 REP(E) at dx0 + 5, 6, 7).
    m.set_block((dx0 + 3, y_c, z_r + 3), Block.glass())
    m.set_block(
        (dx0 + 3, y_c + 1, z_r + 3),
        Block.repeater(Direction.NORTH, delay=3),
        net=wdel,
    )
    m.allow_net_coupling(w_row_net, wdel)
    m.set_block((dx0 + 3, y_c + 1, z_r + 2), Block.solid(), net=wdel)
    m.set_block((dx0 + 3, y_c + 2, z_r + 2), Block.torch(Direction.DOWN), net=nw_row_net)
    m.allow_net_coupling(wdel, nw_row_net)
    m.set_block((dx0 + 4, y_c + 1, z_r + 2), Block.glass())
    m.set_block((dx0 + 4, y_c + 2, z_r + 2), Block.dust(), net=nw_row_net)
    for dx in (5, 6, 7):
        m.set_block((dx0 + dx, y_c + 1, z_r + 2), Block.glass())
        m.set_block(
            (dx0 + dx, y_c + 2, z_r + 2),
            Block.repeater(Direction.EAST, delay=1),
            net=nw_row_net,
        )


def place_compact_hierarchical_decoder(
    m: Module,
    *,
    eff_decks: int,
    rows_per_deck: int,
    dx0: int,
) -> list[Vec3]:
    """Place a 2-stage compact decoder (vertical deck decoder + 4-wide/bit row decoder).

    - Row address bits ``0 .. row_bits - 1`` rise on ``1x1`` torch towers at ``z = -2`` and run
      South across ``z = 0 .. 5 * rows_per_deck - 1`` with shared torch gaps (``4`` wide/bit).
    - Deck address bits ``row_bits .. addr_bits - 1`` rise on ``x_pitch = 1`` vertical torch
      towers tucked in ``x = -4 .. -3 - deck_bits, z = -5 .. -1`` (zero extra X width!).
    - Outputs active-low ``dec_d{d}_r{r}`` via ``REPEATER(EAST)`` at ``(dx0, 4 + 4*d, 5*r)``.
    Returns ``addr_positions`` ordered LSB -> MSB (all on ``y = 0, z = -6``, facing SOUTH).
    """
    row_bits = rows_per_deck.bit_length() - 1
    deck_bits = eff_decks.bit_length() - 1
    row_dec_w = 4 * row_bits + (2 if deck_bits > 0 else 0)
    x_base = dx0 - row_dec_w
    z_max = 5 * rows_per_deck - 1
    top_rail_y = 4 + 4 * (eff_decks - 1) + 2
    addr_positions: list[Vec3] = []

    # 1. Row-bit base inverters (y = 0, z = -7..-2) and vertical 1x1 torch towers at z = -2.
    #    From y = 0 SOLID -> 3 torches (y=1,3,5) -> y = 6 SOLID is INVERTED (and every y_c + 2 thereafter).
    #    So straight tower at x_t carries ~A_b on y_c + 2, and inverted branch at x_t + 2 carries +A_b!
    for b in range(row_bits):
        x_t = x_base + 4 * b
        n_net = f"raddr_n_{b}"  # carries ~A_b at y_c + 2
        t_net = f"raddr_t_{b}"  # carries +A_b at y_c + 2
        m.allow_net_coupling(n_net, t_net)

        for zz in (-7, -6, -5):
            m.set_block((x_t, -1, zz), Block.solid(), allow_shared_solid=True)
            m.set_block((x_t, 0, zz), Block.repeater(Direction.SOUTH, delay=1), net=n_net)
        m.set_block((x_t, 0, -4), Block.solid(), net=n_net)
        m.set_block((x_t, -1, -3), Block.solid(), allow_shared_solid=True)
        m.set_block((x_t, 0, -3), Block.repeater(Direction.SOUTH, delay=1), net=n_net)
        m.set_block((x_t, 0, -2), Block.solid(), net=n_net)

        # Inverted branch East via TORCH(WEST) at (x_t + 1, 0, -4) -> (x_t + 2, 0, -2)
        m.set_block((x_t + 1, -1, -4), Block.solid(), allow_shared_solid=True)
        m.set_block((x_t + 1, 0, -4), Block.torch(Direction.WEST), net=t_net)
        m.set_block((x_t + 2, -1, -4), Block.solid(), allow_shared_solid=True)
        m.set_block((x_t + 2, 0, -4), Block.dust(), net=t_net)
        m.set_block((x_t + 2, -1, -3), Block.solid(), allow_shared_solid=True)
        m.set_block((x_t + 2, 0, -3), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
        m.set_block((x_t + 2, 0, -2), Block.solid(), net=t_net)

        for rx, rnet in ((x_t, n_net), (x_t + 2, t_net)):
            for yt in range(1, top_rail_y, 2):
                m.set_block((rx, yt, -2), Block.torch(Direction.DOWN), net=rnet)
                m.set_block((rx, yt + 1, -2), Block.solid(), net=rnet)
        addr_positions.append(Vec3(x_t, 0, -7))

    # 2. Deck-bit x_pitch = 1 vertical torch towers in x = dx0 + 3 .. dx0 + 3 - (deck_bits - 1), z = -6 and -2
    #    (leaving z = -1 completely AIR to isolate from row 0's z = 0 rails!).
    #    On y_c + 2 (= 6, 10, 14, ...): z = -6 carries ~A_k, z = -2 carries +A_k.
    x_deck0 = dx0 + 3  # -5 when dx0 = -8, leaving x = -4..-1 clear for strobe ladder and spine!
    for k in range(deck_bits):
        xk = x_deck0 - k
        dn_net = f"daddr_n_{k}"  # ~A_k at y_c + 2 (z = -6)
        dt_net = f"daddr_t_{k}"  # +A_k at y_c + 2 (z = -2)
        m.allow_net_coupling(dn_net, dt_net)

        m.set_block((xk, -1, -7), Block.solid(), allow_shared_solid=True)
        m.set_block((xk, 0, -7), Block.repeater(Direction.SOUTH, delay=1), net=dn_net)
        m.set_block((xk, 0, -6), Block.solid(), net=dn_net)
        m.set_block((xk, -1, -5), Block.solid(), allow_shared_solid=True)
        m.set_block((xk, 0, -5), Block.torch(Direction.NORTH), net=dt_net)
        for zz in (-4, -3):
            m.set_block((xk, -1, zz), Block.solid(), allow_shared_solid=True)
            m.set_block((xk, 0, zz), Block.repeater(Direction.SOUTH, delay=1), net=dt_net)
        m.set_block((xk, 0, -2), Block.solid(), net=dt_net)

        for zt, dnet in ((-6, dn_net), (-2, dt_net)):
            for yt in range(1, top_rail_y, 2):
                m.set_block((xk, yt, zt), Block.torch(Direction.DOWN), net=dnet)
                m.set_block((xk, yt + 1, zt), Block.solid(), net=dnet)
        addr_positions.append(Vec3(xk, 0, -7))

    # 3. Per-deck row rails, deck-select NOR gate, and row NOR bars.
    for d in range(eff_decks):
        y_c = 4 + 4 * d
        y_r = y_c + 2

        # 3a. Deck-select NOR bar at z = -4, y_r -> inverted at (x_ds, y_r, -2) -> +deck_sel rail at x_ds.
        if deck_bits > 0:
            nd_net = f"ndeck_{d}"
            ds_net = f"deck_sel_{d}"
            m.allow_net_coupling(nd_net, ds_net)
            x_ds = dx0 - 2
            for k in range(deck_bits):
                xk = x_deck0 - k
                bit_val = (d >> k) & 1
                # Want nd_net = 1 when actual deck bit != bit_val:
                #   bit_val == 1 -> tap ~A_k (z = -6, REP(S) at z = -5)
                #   bit_val == 0 -> tap +A_k (z = -2, REP(N) at z = -3)
                if bit_val == 1:
                    m.set_block((xk, y_r - 1, -5), Block.glass())
                    m.set_block((xk, y_r, -5), Block.repeater(Direction.SOUTH, delay=1), net=f"daddr_n_{k}")
                    m.allow_net_coupling(f"daddr_n_{k}", nd_net)
                else:
                    m.set_block((xk, y_r - 1, -3), Block.glass())
                    m.set_block((xk, y_r, -3), Block.repeater(Direction.NORTH, delay=1), net=f"daddr_t_{k}")
                    m.allow_net_coupling(f"daddr_t_{k}", nd_net)
            for xx in range(x_ds, x_deck0 + 1):
                m.set_block((xx, y_r - 1, -4), Block.glass())
                m.set_block((xx, y_r, -4), Block.dust(), net=nd_net)
            m.set_block((x_ds, y_r - 1, -3), Block.glass())
            m.set_block((x_ds, y_r, -3), Block.dust(), net=nd_net)
            m.set_block((x_ds, y_r, -2), Block.solid(), net=nd_net)
            m.set_block((x_ds, y_r - 1, -1), Block.glass())
            m.set_block((x_ds, y_r, -1), Block.torch(Direction.NORTH), net=ds_net)

            dist = 0
            for zz in range(0, z_max + 1):
                m.set_block((x_ds, y_c + 1, zz), Block.solid(), net=ds_net)
                if zz % 5 == 3 and dist >= 9 and zz < z_max:
                    m.set_block((x_ds, y_r, zz), Block.repeater(Direction.SOUTH, delay=1), net=ds_net)
                    dist = 0
                else:
                    m.set_block((x_ds, y_r, zz), Block.dust(), net=ds_net)
                    dist += 1

        # 3b. Row-bit rails running South on y_r (z = 0 .. z_max).
        for b in range(row_bits):
            x_t = x_base + 4 * b
            for rx, rnet in ((x_t, f"raddr_n_{b}"), (x_t + 2, f"raddr_t_{b}")):
                m.set_block((rx, y_r - 1, -1), Block.glass())
                m.set_block((rx, y_r, -1), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
                dist = 0
                for zz in range(0, z_max + 1):
                    m.set_block((rx, y_c + 1, zz), Block.solid(), net=rnet)
                    if zz % 5 == 3 and dist >= 9 and zz < z_max:
                        m.set_block((rx, y_r, zz), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
                        dist = 0
                    else:
                        m.set_block((rx, y_r, zz), Block.dust(), net=rnet)
                        dist += 1

        # 3c. Row NOR bars at y_c, z_r = 5 * r -> REPEATER(EAST) at (dx0, y_c, z_r).
        for r in range(rows_per_deck):
            z_r = 5 * r
            rnet = f"dec_d{d}_r{r}"
            for xx in range(x_base + 1, dx0):
                m.set_block((xx, y_c - 1, z_r), Block.glass())
                m.set_block((xx, y_c, z_r), Block.dust(), net=rnet)
            for b in range(row_bits):
                x_t = x_base + 4 * b
                bit_val = (r >> b) & 1
                if bit_val == 1:
                    m.set_block((x_t + 1, y_c + 1, z_r), Block.torch(Direction.EAST), net=rnet)
                    m.allow_net_coupling(f"raddr_t_{b}", rnet)
                else:
                    m.set_block((x_t + 1, y_c + 1, z_r), Block.torch(Direction.WEST), net=rnet)
                    m.allow_net_coupling(f"raddr_n_{b}", rnet)
            if deck_bits > 0:
                m.set_block((dx0 - 1, y_c + 1, z_r), Block.torch(Direction.WEST), net=rnet)
                m.allow_net_coupling(f"deck_sel_{d}", rnet)
            m.set_block((dx0, y_c - 1, z_r), Block.glass())
            m.set_block((dx0, y_c, z_r), Block.repeater(Direction.EAST, delay=1), net=rnet)

    return addr_positions


__all__ = [
    "place_compact_hierarchical_decoder",
    "place_dense_hex_cell_row",
    "place_dense_row_write_gating",
    "rotate_module_180_xz",
]
