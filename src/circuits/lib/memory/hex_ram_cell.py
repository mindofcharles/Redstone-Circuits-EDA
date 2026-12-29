"""4-bit Hex (Signal Strength 0..15) comparator memory cell and write-strobe primitives."""

from __future__ import annotations

from rsceda.hdl.module import Module
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _floor_for(y: int) -> Block:
    return Block.solid() if y <= 0 else Block.glass()


def place_hex_cell_row(
    m: Module,
    *,
    deck: int,
    row_idx: int,
    y_d: int,
    z_r: int,
    col_x0: int,
    num_nibbles: int,
    dual_read: bool,
    w_row_net: str,
    nw_row_net: str,
    nr1_net: str,
    nr2_net: str | None,
) -> None:
    """Place one full word row of ``num_nibbles`` 4-bit Hex comparator memory cells.

    Each nibble occupies ``col_pitch = 8`` (``x_c .. x_c + 7``) and ``row_pitch = 6``
    (``z_r .. z_r + 5``):
    - Single-read RAM (``dual_read=False``): cell sits at ``y_cell = y_d`` (total height 3, ``y_step = 4``).
    - Dual-read RF (``dual_read=True``): cell sits at ``y_cell = y_d + 4`` and read port 2 sits
      underneath at ``y_d .. y_d + 3`` (total height 7, compatible with ``y_step = 12`` 3-decoder stack).

    Row control inputs expected at ``x = col_x0 - 1``:
    - ``nr1_net``: ``REPEATER(EAST)`` at ``(col_x0 - 1, y_cell + 2, z_r + 0)``
    - ``nw_row_net``: ``REPEATER(EAST)`` at ``(col_x0 - 1, y_cell + 2, z_r + 2)``
    - ``w_row_net``: ``REPEATER(EAST)`` at ``(col_x0 - 1, y_cell + 1, z_r + 4)``
    - ``nr2_net`` (if ``dual_read``): ``REPEATER(EAST)`` at ``(col_x0 - 1, y_d + 1, z_r + 5)``
    """
    y_c = (y_d + 4) if dual_read else y_d
    fl_c = _floor_for(y_c)

    for n in range(num_nibbles):
        x_c = col_x0 + n * 8
        wbus = f"wbus_d{deck}_n{n}"
        r1bus = f"r1bus_d{deck}_n{n}"
        cell = f"cell_d{deck}_r{row_idx}_n{n}"
        cwr = f"cwr_d{deck}_r{row_idx}_n{n}"
        cr1 = f"cr1_d{deck}_r{row_idx}_n{n}"

        # ------------------------------------------------------------------
        # 1. Main 4-bit comparator ring + write gate + read port 1 on y_c
        # ------------------------------------------------------------------
        # w_bus along x_c + 0: SOLID(z_r+0) tap -> COMP(SOUTH) at z_r+1..5
        m.set_block((x_c, y_c, z_r), Block.solid(), net=wbus)
        for dz in range(1, 6):
            m.set_block((x_c, y_c - 1, z_r + dz), fl_c, allow_shared_solid=True)
            m.set_block(
                (x_c, y_c, z_r + dz),
                Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
                net=wbus,
            )

        # C_wr at (x_c + 1, y_c, z_r): passes D_in when ~w_row == 0, outputs 0 when ~w_row == 15.
        m.set_block((x_c + 1, y_c - 1, z_r), fl_c, allow_shared_solid=True)
        m.set_block(
            (x_c + 1, y_c, z_r),
            Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
            net=cwr,
        )
        m.allow_net_coupling(wbus, cwr)
        m.allow_net_coupling(nw_row_net, cwr)
        m.allow_net_coupling(cwr, cell)

        # ~w_row gate repeater at (x_c + 1, y_c, z_r + 1) <- SOLID(x_c + 1, y_c, z_r + 2)
        m.set_block((x_c + 1, y_c - 1, z_r + 1), fl_c, allow_shared_solid=True)
        m.set_block(
            (x_c + 1, y_c, z_r + 1),
            Block.repeater(Direction.NORTH, delay=1),
            net=nw_row_net,
        )
        m.set_block((x_c + 1, y_c, z_r + 2), Block.solid(), net=nw_row_net)

        # Lossless 4-comparator ring:
        # SOLID_B(x+2, z+0) -> C_store(EAST)(x+3, z+0) -> SOLID_A(x+4, z+0)
        # -> COMP(SOUTH)(x+4, z+1) -> SOLID_A2(x+4, z+2) -> C_fb(WEST,SUB)(x+3, z+2)
        # -> SOLID_B2(x+2, z+2) -> COMP(NORTH)(x+2, z+1) -> SOLID_B(x+2, z+0)
        m.set_block((x_c + 2, y_c, z_r), Block.solid(), net=cell)
        m.set_block((x_c + 3, y_c - 1, z_r), fl_c, allow_shared_solid=True)
        m.set_block(
            (x_c + 3, y_c, z_r),
            Block.comparator(Direction.EAST, ComparatorMode.COMPARE),
            net=cell,
        )
        m.set_block((x_c + 4, y_c, z_r), Block.solid(), net=cell)
        m.set_block((x_c + 4, y_c - 1, z_r + 1), fl_c, allow_shared_solid=True)
        m.set_block(
            (x_c + 4, y_c, z_r + 1),
            Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
            net=cell,
        )
        m.set_block((x_c + 4, y_c, z_r + 2), Block.solid(), net=cell)
        m.set_block((x_c + 3, y_c - 1, z_r + 2), fl_c, allow_shared_solid=True)
        m.set_block(
            (x_c + 3, y_c, z_r + 2),
            Block.comparator(Direction.WEST, ComparatorMode.SUBTRACT),
            net=cell,
        )
        m.set_block((x_c + 2, y_c, z_r + 2), Block.solid(), net=cell)
        m.set_block((x_c + 2, y_c - 1, z_r + 1), fl_c, allow_shared_solid=True)
        m.set_block(
            (x_c + 2, y_c, z_r + 1),
            Block.comparator(Direction.NORTH, ComparatorMode.COMPARE),
            net=cell,
        )
        m.allow_net_coupling(w_row_net, cell)

        # w_row gate repeater at (x_c + 3, y_c, z_r + 3) <- SOLID(x_c + 3, y_c, z_r + 4)
        m.set_block((x_c + 3, y_c - 1, z_r + 3), fl_c, allow_shared_solid=True)
        m.set_block(
            (x_c + 3, y_c, z_r + 3),
            Block.repeater(Direction.NORTH, delay=1),
            net=w_row_net,
        )
        m.set_block((x_c + 3, y_c, z_r + 4), Block.solid(), net=w_row_net)

        # Read Port 1: C_r1 at (x_c + 5, y_c, z_r + 2) reading SOLID_A2(x_c + 4, y_c, z_r + 2),
        # gated on North side by REPEATER(SOUTH) at (x_c + 5, y_c, z_r + 1) <- SOLID(x_c + 5, y_c, z_r + 0).
        m.set_block((x_c + 5, y_c, z_r), Block.solid(), net=nr1_net)
        m.set_block((x_c + 5, y_c - 1, z_r + 1), fl_c, allow_shared_solid=True)
        m.set_block(
            (x_c + 5, y_c, z_r + 1),
            Block.repeater(Direction.SOUTH, delay=1),
            net=nr1_net,
        )
        m.set_block((x_c + 5, y_c - 1, z_r + 2), fl_c, allow_shared_solid=True)
        m.set_block(
            (x_c + 5, y_c, z_r + 2),
            Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
            net=cr1,
        )
        m.allow_net_coupling(cell, cr1)
        m.allow_net_coupling(nr1_net, cr1)
        m.allow_net_coupling(cr1, r1bus)

        # r1_bus along x_c + 6: COMP(SOUTH) at z_r+0,1,3,4,5; OR-merge SOLID at z_r+2.
        # In dual_read mode, r2tap places its own SOLID at (x_c + 6, y_c - 1, z_r) which also supports the comparator above.
        for dz in (0, 1, 3, 4, 5):
            if not (dual_read and dz == 0):
                m.set_block((x_c + 6, y_c - 1, z_r + dz), fl_c, allow_shared_solid=True)
            m.set_block(
                (x_c + 6, y_c, z_r + dz),
                Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
                net=r1bus,
            )
        m.set_block((x_c + 6, y_c, z_r + 2), Block.solid(), net=r1bus)

        # ------------------------------------------------------------------
        # 2. Three upper row rails on y_c + 1 .. y_c + 2 (z_r + 0, +2, +4)
        # ------------------------------------------------------------------
        # Rail A: ~r1_sel at z_r + 0, y_c + 2, dipping at x_c + 5 (y_c + 1) onto SOLID(x_c+5, y_c, z_r).
        # Step down from SOLID(x_c+4, y_c+1, z_r) -> DUST(x_c+5, y_c+1, z_r) -> climb onto GLASS(x_c+6, y_c+1, z_r).
        for dx in range(8):
            if dx == 4:
                # Wait: (x_c + 4, y_c, z_r) is SOLID_A (cell)! Put SOLID(x_c+4, y_c+1, z_r)?
                # Adjacent SOLID blocks do not couple; DUST at y_c+2 weakly powers SOLID(x_c+4, y_c+1, z_r),
                # which allows diagonal descent East onto DUST(x_c+5, y_c+1, z_r)!
                m.set_block((x_c + 4, y_c + 1, z_r), Block.solid(), net=nr1_net)
                m.set_block((x_c + 4, y_c + 2, z_r), Block.dust(), net=nr1_net)
            elif dx == 5:
                m.set_block((x_c + 5, y_c + 1, z_r), Block.dust(), net=nr1_net)
            elif dx == 2:
                m.set_block((x_c + 2, y_c + 1, z_r), Block.glass())
                m.set_block(
                    (x_c + 2, y_c + 2, z_r),
                    Block.repeater(Direction.EAST, delay=1),
                    net=nr1_net,
                )
            elif dx == 7 and n == num_nibbles - 1:
                continue
            else:
                m.set_block((x_c + dx, y_c + 1, z_r), Block.glass())
                m.set_block((x_c + dx, y_c + 2, z_r), Block.dust(), net=nr1_net)

        # Rail B: ~w_row at z_r + 2, y_c + 2, dipping at x_c + 1 (y_c + 1) onto SOLID(x_c+1, y_c, z_r+2).
        for dx in range(8):
            if dx == 0:
                m.set_block((x_c + 0, y_c + 1, z_r + 2), Block.solid(), net=nw_row_net)
                m.set_block((x_c + 0, y_c + 2, z_r + 2), Block.dust(), net=nw_row_net)
            elif dx == 1:
                m.set_block((x_c + 1, y_c + 1, z_r + 2), Block.dust(), net=nw_row_net)
            elif dx == 5:
                m.set_block((x_c + 5, y_c + 1, z_r + 2), Block.glass())
                m.set_block(
                    (x_c + 5, y_c + 2, z_r + 2),
                    Block.repeater(Direction.EAST, delay=1),
                    net=nw_row_net,
                )
            elif dx == 7 and n == num_nibbles - 1:
                continue
            else:
                m.set_block((x_c + dx, y_c + 1, z_r + 2), Block.glass())
                m.set_block((x_c + dx, y_c + 2, z_r + 2), Block.dust(), net=nw_row_net)

        # Rail C: w_row at z_r + 4, y_c + 1 (hopping to y_c + 2 over w_bus x_c+0 and r1_bus x_c+6).
        for dx in range(8):
            if dx in (0, 6):
                if dx == 6 and n == num_nibbles - 1:
                    continue
                m.set_block((x_c + dx, y_c + 1, z_r + 4), Block.solid(), net=w_row_net)
                m.set_block((x_c + dx, y_c + 2, z_r + 4), Block.dust(), net=w_row_net)
            elif dx == 3:
                m.set_block((x_c + 3, y_c + 1, z_r + 4), Block.dust(), net=w_row_net)
            elif dx == 5:
                if n == num_nibbles - 1:
                    continue
                m.set_block((x_c + 5, y_c, z_r + 4), Block.glass())
                m.set_block(
                    (x_c + 5, y_c + 1, z_r + 4),
                    Block.repeater(Direction.EAST, delay=1),
                    net=w_row_net,
                )
            elif dx > 3 and n == num_nibbles - 1:
                continue
            else:
                m.set_block((x_c + dx, y_c, z_r + 4), Block.glass())
                m.set_block((x_c + dx, y_c + 1, z_r + 4), Block.dust(), net=w_row_net)

        # ------------------------------------------------------------------
        # 3. Optional Read Port 2 underneath cell at y_d .. y_d + 3 (Dual-Read RF)
        # ------------------------------------------------------------------
        if dual_read:
            assert nr2_net is not None
            r2bus = f"r2bus_d{deck}_n{n}"
            r2tap = f"r2tap_d{deck}_r{row_idx}_n{n}"
            cr2 = f"cr2_d{deck}_r{row_idx}_n{n}"
            fl0 = _floor_for(y_d)

            # Tap exact Q from SOLID_A(x_c + 4, y_d + 4, z_r) down to (x_c + 4, y_d + 1, z_r + 4):
            # y_d + 3: DUST(x+4, z+0) -> COMP(EAST)(x+5, z+0) -> SOLID(x+6, z+0)
            m.set_block((x_c + 4, y_d + 2, z_r), Block.glass())
            m.set_block((x_c + 4, y_d + 3, z_r), Block.dust(), net=r2tap)
            m.allow_net_coupling(cell, r2tap)
            m.set_block((x_c + 5, y_d + 2, z_r), Block.glass())
            m.set_block(
                (x_c + 5, y_d + 3, z_r),
                Block.comparator(Direction.EAST, ComparatorMode.COMPARE),
                net=r2tap,
            )
            m.set_block((x_c + 6, y_d + 3, z_r), Block.solid(), net=r2tap)

            # y_d + 2: DUST(x+6, z+0) -> COMP(SOUTH)(x+6, z+1) -> SOLID(x+6, z+2)
            # -> COMP(WEST)(x+5, z+2) -> SOLID(x+4, z+2) -> COMP(SOUTH)(x+4, z+3) -> SOLID(x+4, z+4)
            m.set_block((x_c + 6, y_d + 1, z_r), Block.glass())
            m.set_block((x_c + 6, y_d + 2, z_r), Block.dust(), net=r2tap)
            m.set_block((x_c + 6, y_d + 1, z_r + 1), Block.glass())
            m.set_block(
                (x_c + 6, y_d + 2, z_r + 1),
                Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
                net=r2tap,
            )
            m.set_block((x_c + 6, y_d + 2, z_r + 2), Block.solid(), net=r2tap)
            m.set_block((x_c + 5, y_d + 1, z_r + 2), Block.glass())
            m.set_block(
                (x_c + 5, y_d + 2, z_r + 2),
                Block.comparator(Direction.WEST, ComparatorMode.COMPARE),
                net=r2tap,
            )
            m.set_block((x_c + 4, y_d + 2, z_r + 2), Block.solid(), net=r2tap)
            m.set_block((x_c + 4, y_d + 1, z_r + 3), Block.glass())
            m.set_block(
                (x_c + 4, y_d + 2, z_r + 3),
                Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
                net=r2tap,
            )
            m.set_block((x_c + 4, y_d + 2, z_r + 4), Block.solid(), net=r2tap)

            # y_d + 1: DUST(x+4, z+4) -> COMP(EAST, SUB)(x+5, z+4) -> COMP(EAST)(x+6, z+4) -> SOLID(x+7, z+4)
            m.set_block((x_c + 4, y_d, z_r + 4), Block.glass())
            m.set_block((x_c + 4, y_d + 1, z_r + 4), Block.dust(), net=r2tap)
            m.set_block((x_c + 5, y_d, z_r + 4), Block.glass())
            m.set_block(
                (x_c + 5, y_d + 1, z_r + 4),
                Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
                net=cr2,
            )
            m.allow_net_coupling(r2tap, cr2)
            m.allow_net_coupling(nr2_net, cr2)
            m.set_block((x_c + 6, y_d, z_r + 4), Block.glass())
            m.set_block(
                (x_c + 6, y_d + 1, z_r + 4),
                Block.comparator(Direction.EAST, ComparatorMode.COMPARE),
                net=cr2,
            )
            m.set_block((x_c + 7, y_d + 1, z_r + 4), Block.solid(), net=cr2)
            m.allow_net_coupling(cr2, r2bus)

            # r2_bus along x_c + 7, y_d + 0: COMP(SOUTH) at z+0,1,2,3,5; OR-merge DUST at z+4 under SOLID(x+7,y_d+1,z+4).
            for dz in (0, 1, 2, 3, 5):
                m.set_block((x_c + 7, y_d - 1, z_r + dz), fl0, allow_shared_solid=True)
                m.set_block(
                    (x_c + 7, y_d, z_r + dz),
                    Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
                    net=r2bus,
                )
            m.set_block((x_c + 7, y_d - 1, z_r + 4), fl0, allow_shared_solid=True)
            m.set_block((x_c + 7, y_d, z_r + 4), Block.dust(), net=r2bus)

            # ~r2_sel rail along z_r + 5, y_d + 1: REPEATER(EAST) at x+4 isolates from DUST(x+4, z+4);
            # DUST at x+5 side-gates C_r2 at (x+5, y_d+1, z+4); REPEATER(EAST) at x+6 isolates from next row's
            # r2tap DUST at (x+6, y_d+2, z+6) and strongly powers SOLID(x+7, y_d+1, z+5) to hop over r2_bus!
            for dx in range(8):
                if dx in (4, 6):
                    if dx == 6 and n == num_nibbles - 1:
                        continue
                    m.set_block((x_c + dx, y_d, z_r + 5), Block.glass())
                    m.set_block(
                        (x_c + dx, y_d + 1, z_r + 5),
                        Block.repeater(Direction.EAST, delay=1),
                        net=nr2_net,
                    )
                elif dx == 7:
                    if n == num_nibbles - 1:
                        continue
                    m.set_block((x_c + 7, y_d + 1, z_r + 5), Block.solid(), net=nr2_net)
                    m.set_block((x_c + 7, y_d + 2, z_r + 5), Block.dust(), net=nr2_net)
                else:
                    m.set_block((x_c + dx, y_d, z_r + 5), Block.glass())
                    m.set_block((x_c + dx, y_d + 1, z_r + 5), Block.dust(), net=nr2_net)


def place_rising_edge_write_strobe(
    m: Module,
    *,
    x0: int,
    z0: int,
    clk_net: str = "clk_in",
    we_net: str = "we_in",
    out_strobe_net: str = "w_strobe",
) -> tuple[Vec3, Vec3, Vec3]:
    """Build a glitch-free rising-edge 20-gt active-high write strobe ``(clk_pulse & we)`` on ``y = 0``.

    Strictly ``0`` at power-on (``t = 0``) because both output stages are comparators whose
    rears start at ``0``.
    - ``clk`` enters at ``(x0, 0, z0)`` facing SOUTH.
    - ``we`` enters at ``(x0 + 4, 0, z0)`` facing SOUTH.
    - Outputs active-high ``w_strobe`` (``15`` for 20 gt on rising edge of ``clk`` when ``we == 1``,
      else ``0``) at ``(x0, 0, z0 + 6)`` facing SOUTH.
    Returns ``(clk_pos, we_pos, strobe_pos)``.
    """
    dclk = "st_dclk"
    cpulse = "st_cpulse"
    nwe = "st_nwe"

    # Fast clk path along x0: REPEATER(z0) -> DUST(z0+1) -> REPEATER(z0+2) -> DUST(z0+3) -> REPEATER(z0+4)
    m.set_block((x0, -1, z0), Block.solid(), allow_shared_solid=True)
    m.set_block((x0, 0, z0), Block.repeater(Direction.SOUTH, delay=1), net=clk_net)
    m.set_block((x0, -1, z0 + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((x0, 0, z0 + 1), Block.dust(), net=clk_net)
    m.set_block((x0, -1, z0 + 2), Block.solid(), allow_shared_solid=True)
    m.set_block((x0, 0, z0 + 2), Block.repeater(Direction.SOUTH, delay=1), net=clk_net)
    m.set_block((x0, -1, z0 + 3), Block.solid(), allow_shared_solid=True)
    m.set_block((x0, 0, z0 + 3), Block.dust(), net=clk_net)
    m.set_block((x0, -1, z0 + 4), Block.solid(), allow_shared_solid=True)
    m.set_block((x0, 0, z0 + 4), Block.repeater(Direction.SOUTH, delay=1), net=clk_net)

    # Delayed clk path along x0 + 2: 4 + 4 + 3 + 1 = 12 rt vs fast 2 rt -> exact 10 rt (20 gt) pulse.
    m.set_block((x0 + 1, -1, z0 + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((x0 + 1, 0, z0 + 1), Block.dust(), net=clk_net)
    m.set_block((x0 + 2, -1, z0 + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((x0 + 2, 0, z0 + 1), Block.dust(), net=clk_net)
    m.set_block((x0 + 2, -1, z0 + 2), Block.solid(), allow_shared_solid=True)
    m.set_block((x0 + 2, 0, z0 + 2), Block.repeater(Direction.SOUTH, delay=4), net=dclk)
    m.allow_net_coupling(clk_net, dclk)
    m.set_block((x0 + 2, -1, z0 + 3), Block.solid(), allow_shared_solid=True)
    m.set_block((x0 + 2, 0, z0 + 3), Block.repeater(Direction.SOUTH, delay=4), net=dclk)
    m.set_block((x0 + 2, -1, z0 + 4), Block.solid(), allow_shared_solid=True)
    m.set_block((x0 + 2, 0, z0 + 4), Block.repeater(Direction.SOUTH, delay=3), net=dclk)
    m.set_block((x0 + 2, -1, z0 + 5), Block.solid(), allow_shared_solid=True)
    m.set_block((x0 + 2, 0, z0 + 5), Block.dust(), net=dclk)
    m.set_block((x0 + 1, -1, z0 + 5), Block.solid(), allow_shared_solid=True)
    m.set_block((x0 + 1, 0, z0 + 5), Block.repeater(Direction.WEST, delay=1), net=dclk)

    # clk_pulse = max(0, clk_fast - clk_del) at (x0, 0, z0 + 5)
    m.set_block((x0, -1, z0 + 5), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (x0, 0, z0 + 5),
        Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
        net=cpulse,
    )
    m.allow_net_coupling(clk_net, cpulse)
    m.allow_net_coupling(dclk, cpulse)

    # ~we branch along x0 + 4 -> West into East side of (x0, 0, z0 + 6).
    m.set_block((x0 + 4, -1, z0), Block.solid(), allow_shared_solid=True)
    m.set_block((x0 + 4, 0, z0), Block.repeater(Direction.SOUTH, delay=1), net=we_net)
    m.set_block((x0 + 4, 0, z0 + 1), Block.solid(), net=we_net)
    m.set_block((x0 + 4, -1, z0 + 2), Block.solid(), allow_shared_solid=True)
    m.set_block((x0 + 4, 0, z0 + 2), Block.torch(Direction.NORTH), net=nwe)
    m.allow_net_coupling(we_net, nwe)
    for zz in range(z0 + 3, z0 + 7):
        m.set_block((x0 + 4, -1, zz), Block.solid(), allow_shared_solid=True)
        m.set_block((x0 + 4, 0, zz), Block.dust(), net=nwe)
    m.set_block((x0 + 3, -1, z0 + 6), Block.solid(), allow_shared_solid=True)
    m.set_block((x0 + 3, 0, z0 + 6), Block.repeater(Direction.WEST, delay=1), net=nwe)
    m.set_block((x0 + 2, -1, z0 + 6), Block.solid(), allow_shared_solid=True)
    m.set_block((x0 + 2, 0, z0 + 6), Block.repeater(Direction.WEST, delay=1), net=nwe)
    m.set_block((x0 + 1, -1, z0 + 6), Block.solid(), allow_shared_solid=True)
    m.set_block((x0 + 1, 0, z0 + 6), Block.repeater(Direction.WEST, delay=1), net=nwe)

    # w_strobe = max(0, clk_pulse - ~we) at (x0, 0, z0 + 6)
    m.set_block((x0, -1, z0 + 6), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (x0, 0, z0 + 6),
        Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
        net=out_strobe_net,
    )
    m.allow_net_coupling(cpulse, out_strobe_net)
    m.allow_net_coupling(nwe, out_strobe_net)
    return Vec3(x0, 0, z0), Vec3(x0 + 4, 0, z0), Vec3(x0, 0, z0 + 6)


__all__ = [
    "place_hex_cell_row",
    "place_rising_edge_write_strobe",
]
