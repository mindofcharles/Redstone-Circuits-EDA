"""I/O bus distribution, vertical risers, and row write-gating helpers for Hex RAM / RegisterFile."""

from __future__ import annotations

from circuits.lib.memory.hex_codec import (
    build_hex_adc4,
    build_hex_dac4,
    place_analog_down_step_4,
)
from rsceda.hdl.module import Module
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def floor_for(y: int) -> Block:
    return Block.solid() if y <= 0 else Block.glass()


def place_vertical_addr_risers(
    m: Module,
    *,
    addr_bits: int,
    num_decks: int,
    y_step: int,
    x_offset: int,
    y_base: int,
    dec_prefix: str,
    net_prefix: str,
) -> list[Vec3]:
    """Build 1x1 non-inverting vertical address risers at ``z = -2`` feeding every deck."""
    positions: list[Vec3] = []
    top_y = (num_decks - 1) * y_step + y_base
    for k in range(addr_bits):
        xk = 6 * k + x_offset
        anet = f"{net_prefix}_{k}"
        supp = floor_for(y_base)
        m.set_block((xk, y_base - 1, -3), supp, allow_shared_solid=True)
        m.set_block((xk, y_base, -3), Block.repeater(Direction.SOUTH, delay=1), net=anet)
        m.set_block((xk, y_base, -2), Block.solid(), net=anet)
        for yt in range(y_base + 1, top_y, 2):
            m.set_block((xk, yt, -2), Block.torch(Direction.DOWN), net=anet)
            m.set_block((xk, yt + 1, -2), Block.solid(), net=anet)
        for d in range(num_decks):
            yd = d * y_step + y_base
            m.set_block((xk, yd - 1, -1), Block.glass())
            m.set_block((xk, yd, -1), Block.repeater(Direction.SOUTH, delay=1), net=anet)
            m.allow_net_coupling(anet, f"{dec_prefix}_d{d}.addr_t_{k}")
        positions.append(Vec3(xk, y_base, -3))
    return positions


def place_glitchfree_glass_ladder(
    m: Module,
    *,
    x: int,
    z: int,
    y_top: int,
    net: str,
) -> None:
    """Build a zero-torch vertical ``GLASS`` ladder climbing ``y = 0 .. y_top`` at ``(x..x+1, z)``.

    Starts strictly at ``0`` at power-on on every level (no torch boot glitches).
    Inserts a ``REPEATER(EAST)`` / ``REPEATER(WEST)`` refresh jog at ``z + 1`` every 10 vertical steps.
    Every even ``y`` lands on ``(x, y, z)`` so deck taps always attach to ``(x, y_c, z + 1)``.
    """
    m.set_block((x, -1, z), Block.solid(), allow_shared_solid=True)
    m.set_block((x, 0, z), Block.dust(), net=net)
    dist = 0
    for y in range(1, y_top + 1):
        px = (x + 1) if (y % 2 == 1) else x
        if y % 2 == 0 and dist >= 10:
            # Refresh on (x + 1, y - 1, z) -> (x + 1, y - 1, z - 1) -> REPEATER(WEST) -> (x, y - 1, z - 1) -> climb to (x, y, z)!
            m.set_block((x + 1, y - 2, z - 1), Block.glass())
            m.set_block((x + 1, y - 1, z - 1), Block.dust(), net=net)
            m.set_block((x, y - 2, z - 1), Block.glass())
            m.set_block((x, y - 1, z - 1), Block.repeater(Direction.WEST, delay=1), net=net)
            m.set_block((x - 1, y - 2, z - 1), Block.glass())
            m.set_block((x - 1, y - 1, z - 1), Block.dust(), net=net)
            m.set_block((x - 1, y - 2, z), Block.glass())
            m.set_block((x - 1, y - 1, z), Block.dust(), net=net)
            m.set_block((x, y - 1, z), Block.glass())
            m.set_block((x, y, z), Block.dust(), net=net)
            dist = 3
        else:
            m.set_block((px, y - 1, z), Block.glass())
            m.set_block((px, y, z), Block.dust(), net=net)
            dist += 1


def drop_analog_multi(
    m: Module,
    *,
    x0: int,
    y_from: int,
    y_to: int,
    z0: int,
    net: str,
) -> None:
    """Drop an analog (0..15) signal by a multiple of 4 blocks (``y_from -> y_to``) inside ``x0..x0+2``."""
    assert y_from > y_to and (y_from - y_to) % 4 == 0
    y = y_from
    while y > y_to:
        place_analog_down_step_4(m, x0=x0, y_top=y, z0=z0, net=net)
        y -= 4
        if y > y_to:
            fl = floor_for(y)
            m.set_block((x0 + 2, y, z0 - 1), Block.solid(), net=net)
            m.set_block((x0 + 1, y - 1, z0 - 1), fl, allow_shared_solid=True)
            m.set_block(
                (x0 + 1, y, z0 - 1),
                Block.comparator(Direction.WEST, ComparatorMode.COMPARE),
                net=net,
            )
            m.set_block((x0, y, z0 - 1), Block.solid(), net=net)


def route_analog_west(
    m: Module, *, x_from: int, x_to: int, y: int, z: int, net: str
) -> None:
    """Route a lossless analog comparator line West from ``SOLID(x_from, y, z)`` to ``SOLID(x_to, y, z)``."""
    assert x_from > x_to
    fl = floor_for(y)
    for x in range(x_from - 1, x_to, -1):
        m.set_block((x, y - 1, z), fl, allow_shared_solid=True)
        m.set_block((x, y, z), Block.comparator(Direction.WEST, ComparatorMode.COMPARE), net=net)
    m.set_block((x_to, y, z), Block.solid(), net=net)


def route_analog_south(
    m: Module, *, x: int, y: int, z_from: int, z_to: int, net: str, end_solid: bool = True
) -> None:
    """Route a lossless analog comparator line South from ``z_from`` to ``z_to`` (exclusive of ``z_from``)."""
    assert z_to > z_from
    fl = floor_for(y)
    last_comp = z_to - 1 if end_solid else z_to
    for z in range(z_from + 1, last_comp + 1):
        m.set_block((x, y - 1, z), fl, allow_shared_solid=True)
        m.set_block((x, y, z), Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE), net=net)
    if end_solid:
        m.set_block((x, y, z_to), Block.solid(), net=net)


def place_row_write_gating(
    m: Module,
    *,
    deck: int,
    r_idx: int,
    wdec_out_x: int,
    col_x0: int,
    y_c: int,
    z_r: int,
    hardwired_zero: bool,
    wdec_out_net: str,
    strobe_net: str,
    w_row_net: str,
    nw_row_net: str,
) -> None:
    """Build a glitch-free comparator row write gate producing ``w_row`` and +6gt delayed ``~w_row``."""
    fl_c = floor_for(y_c)
    dx0 = wdec_out_x

    if hardwired_zero:
        m.set_block((col_x0 - 2, y_c + 2, z_r + 2), Block.redstone_block(), net=nw_row_net)
        m.set_block((col_x0 - 1, y_c + 1, z_r + 2), Block.glass())
        m.set_block(
            (col_x0 - 1, y_c + 2, z_r + 2),
            Block.repeater(Direction.EAST, delay=1),
            net=nw_row_net,
        )
        m.set_block((col_x0 - 1, y_c, z_r + 4), Block.glass())
        m.set_block(
            (col_x0 - 1, y_c + 1, z_r + 4),
            Block.repeater(Direction.EAST, delay=1),
            net=w_row_net,
        )
        return

    wsel_net = f"wsel_d{deck}_r{r_idx}"
    wdel_net = f"wdel_d{deck}_r{r_idx}"
    m.allow_net_coupling(wdec_out_net, wsel_net)

    # Route ~wdec_sel from (dx0 + 1, y_c, z_r) South to z_r + 1, East to dx0 + 4, then two REPEATER(SOUTH) at z_r + 2..3.
    # Keeps (dx0 + 3, y_c, z_r + 2) AIR so SOLID(dx0 + 3, y_c + 1, z_r + 2) of wdel has zero coupling below.
    for zz in (z_r, z_r + 1):
        m.set_block((dx0 + 1, y_c - 1, zz), fl_c, allow_shared_solid=True)
        m.set_block((dx0 + 1, y_c, zz), Block.dust(), net=wsel_net)
    for dx in (2, 3, 4):
        m.set_block((dx0 + dx, y_c - 1, z_r + 1), fl_c, allow_shared_solid=True)
        m.set_block((dx0 + dx, y_c, z_r + 1), Block.dust(), net=wsel_net)
    for zz in (z_r + 2, z_r + 3):
        m.set_block((dx0 + 4, y_c - 1, zz), fl_c, allow_shared_solid=True)
        m.set_block((dx0 + 4, y_c, zz), Block.repeater(Direction.SOUTH, delay=1), net=wsel_net)

    # Tap active-high w_strobe from spine dx0 + 6 via REPEATER(WEST) at dx0 + 5 into COMP(WEST, SUBTRACT) at dx0 + 4.
    # w_row = max(0, w_strobe - ~wdec_sel): strictly 0 at t=0 -> ZERO power-on glitch!
    m.set_block((dx0 + 5, y_c - 1, z_r + 4), fl_c, allow_shared_solid=True)
    m.set_block(
        (dx0 + 5, y_c, z_r + 4),
        Block.repeater(Direction.WEST, delay=1),
        net=strobe_net,
    )
    m.set_block((dx0 + 4, y_c - 1, z_r + 4), fl_c, allow_shared_solid=True)
    m.set_block(
        (dx0 + 4, y_c, z_r + 4),
        Block.comparator(Direction.WEST, ComparatorMode.SUBTRACT),
        net=w_row_net,
    )
    m.allow_net_coupling(strobe_net, w_row_net)
    m.allow_net_coupling(wsel_net, w_row_net)
    m.set_block((dx0 + 3, y_c, z_r + 4), Block.solid(), net=w_row_net)
    m.set_block((dx0 + 3, y_c + 1, z_r + 4), Block.dust(), net=w_row_net)

    # Branch 1 (w_row): climb to y_c + 2 over spine dx0 + 6, then drop to y_c + 1 to (col_x0 - 1, y_c + 1, z_r + 4).
    m.set_block((dx0 + 4, y_c + 1, z_r + 4), Block.glass())
    m.set_block((dx0 + 4, y_c + 2, z_r + 4), Block.dust(), net=w_row_net)
    m.set_block((dx0 + 5, y_c + 1, z_r + 4), Block.glass())
    m.set_block(
        (dx0 + 5, y_c + 2, z_r + 4),
        Block.repeater(Direction.EAST, delay=1),
        net=w_row_net,
    )
    m.set_block((dx0 + 6, y_c + 1, z_r + 4), Block.glass())
    m.set_block((dx0 + 6, y_c + 2, z_r + 4), Block.dust(), net=w_row_net)
    m.set_block((dx0 + 7, y_c + 1, z_r + 4), Block.solid(), net=w_row_net)
    m.set_block((dx0 + 7, y_c + 2, z_r + 4), Block.dust(), net=w_row_net)
    for x in range(dx0 + 8, col_x0 - 1):
        m.set_block((x, y_c, z_r + 4), Block.glass())
        m.set_block((x, y_c + 1, z_r + 4), Block.dust(), net=w_row_net)
    m.set_block((col_x0 - 1, y_c, z_r + 4), Block.glass())
    m.set_block(
        (col_x0 - 1, y_c + 1, z_r + 4),
        Block.repeater(Direction.EAST, delay=1),
        net=w_row_net,
    )

    # Branch 2 (~w_row): REPEATER(NORTH, delay=3) -> SOLID -> TORCH(DOWN) at y_c + 2 -> flat East to col_x0 - 1.
    m.set_block((dx0 + 3, y_c, z_r + 3), Block.glass())
    m.set_block(
        (dx0 + 3, y_c + 1, z_r + 3),
        Block.repeater(Direction.NORTH, delay=3),
        net=wdel_net,
    )
    m.allow_net_coupling(w_row_net, wdel_net)
    m.set_block((dx0 + 3, y_c + 1, z_r + 2), Block.solid(), net=wdel_net)
    m.set_block((dx0 + 3, y_c + 2, z_r + 2), Block.torch(Direction.DOWN), net=nw_row_net)
    m.allow_net_coupling(wdel_net, nw_row_net)
    for x in range(dx0 + 4, col_x0 - 1):
        m.set_block((x, y_c + 1, z_r + 2), Block.glass())
        m.set_block((x, y_c + 2, z_r + 2), Block.dust(), net=nw_row_net)
    m.set_block((col_x0 - 1, y_c + 1, z_r + 2), Block.glass())
    m.set_block(
        (col_x0 - 1, y_c + 2, z_r + 2),
        Block.repeater(Direction.EAST, delay=1),
        net=nw_row_net,
    )


def place_hex_write_dacs_and_dist(
    m: Module,
    *,
    col_x0: int,
    num_nibbles: int,
    width: int,
    eff_decks: int,
    y_step: int,
    cell_y_off: int,
) -> list[Vec3]:
    """Place North binary ``wdata`` risers, top-deck 4-bit DACs, and vertical analog write shafts."""
    dac_unit = build_hex_dac4()
    wdata_positions: list[Vec3] = []
    top_cell_y = (eff_decks - 1) * y_step + cell_y_off
    z_dac = -15 if eff_decks > 1 else -10

    for n in range(num_nibbles):
        x_c = col_x0 + n * 8
        wnet = f"wdist_n{n}"
        di = m.place(dac_unit, at=(x_c, top_cell_y, z_dac), name=f"dac_n{n}")
        m.allow_net_coupling(f"dac_n{n}.out", wnet)

        for b in range(4):
            bit_idx = 4 * n + b
            xb = x_c + 2 * b
            if bit_idx < width:
                if top_cell_y == 0:
                    wdata_positions.append(di.bus("d").positions[b])
                else:
                    bnet = f"wdata_in_{bit_idx}"
                    m.set_block((xb, -1, z_dac - 3), Block.solid(), allow_shared_solid=True)
                    m.set_block((xb, 0, z_dac - 3), Block.repeater(Direction.SOUTH, delay=1), net=bnet)
                    m.set_block((xb, 0, z_dac - 2), Block.solid(), net=bnet)
                    for yt in range(1, top_cell_y, 2):
                        m.set_block((xb, yt, z_dac - 2), Block.torch(Direction.DOWN), net=bnet)
                        m.set_block((xb, yt + 1, z_dac - 2), Block.solid(), net=bnet)
                    m.set_block((xb, top_cell_y - 1, z_dac - 1), Block.glass())
                    m.set_block(
                        (xb, top_cell_y, z_dac - 1),
                        Block.repeater(Direction.SOUTH, delay=1),
                        net=bnet,
                    )
                    m.allow_net_coupling(bnet, f"dac_n{n}.d_{b}")
                    wdata_positions.append(Vec3(xb, 0, z_dac - 3))

        z_dac_out = z_dac + 10
        if eff_decks == 1:
            m.set_block((x_c + 6, top_cell_y, z_dac_out + 1), Block.solid(), net=wnet)
            route_analog_west(m, x_from=x_c + 6, x_to=x_c, y=top_cell_y, z=z_dac_out + 1, net=wnet)
            route_analog_south(
                m, x=x_c, y=top_cell_y, z_from=z_dac_out + 1, z_to=5, net=wnet, end_solid=False
            )
            m.allow_net_coupling(wnet, f"wbus_d0_n{n}")
        else:
            m.set_block((x_c + 6, top_cell_y, -4), Block.solid(), net=wnet)
            route_analog_west(m, x_from=x_c + 6, x_to=x_c + 4, y=top_cell_y, z=-4, net=wnet)
            for d in range(eff_decks - 1, -1, -1):
                y_c = d * y_step + cell_y_off
                fl_c = floor_for(y_c)
                m.allow_net_coupling(wnet, f"wbus_d{d}_n{n}")
                if d == eff_decks - 1:
                    route_analog_west(m, x_from=x_c + 4, x_to=x_c + 2, y=y_c, z=-4, net=wnet)
                else:
                    m.set_block((x_c + 2, y_c, -4), Block.solid(), net=wnet)
                    m.set_block((x_c + 3, y_c - 1, -4), fl_c, allow_shared_solid=True)
                    m.set_block(
                        (x_c + 3, y_c, -4),
                        Block.comparator(Direction.EAST, ComparatorMode.COMPARE),
                        net=wnet,
                    )
                    m.set_block((x_c + 4, y_c, -4), Block.solid(), net=wnet)
                route_analog_south(m, x=x_c + 4, y=y_c, z_from=-4, z_to=2, net=wnet, end_solid=True)
                route_analog_west(m, x_from=x_c + 4, x_to=x_c, y=y_c, z=2, net=wnet)
                route_analog_south(m, x=x_c, y=y_c, z_from=2, z_to=5, net=wnet, end_solid=False)
                if d > 0:
                    route_analog_west(m, x_from=x_c + 2, x_to=x_c, y=y_c, z=-4, net=wnet)
                    drop_analog_multi(m, x0=x_c, y_from=y_c, y_to=y_c - y_step, z0=-3, net=wnet)

    return wdata_positions


def place_hex_read_merges_and_adcs(
    m: Module,
    *,
    col_x0: int,
    num_nibbles: int,
    width: int,
    eff_decks: int,
    y_step: int,
    cell_y_off: int,
    z_bus_end: int,
    dual_read: bool,
) -> tuple[list[Vec3], list[Vec3]]:
    """Place South lossless analog merge shafts and 4-bit SAR ADCs aligned to ``col_pitch = 2``.

    - Single-port RAM (``dual_read=False``): ``adc1`` sits at ``y = 0``.
    - Dual-read RF (``dual_read=True``): ``adc1`` sits at ``y = 4`` and ``adc2`` sits at ``y = 0``.
      ``r1`` shafts occupy ``x_c + 4..6, z_bus_end + 1..5`` and ``r2`` shafts occupy
      ``x_c + 0..2, z_bus_end + 6..10``, guaranteeing >= 2 blocks horizontal isolation at every Y.
    """
    adc1_unit = build_hex_adc4(glass_floor=(cell_y_off > 0))
    adc2_unit = build_hex_adc4(glass_floor=False) if dual_read else None
    rdata1_positions: list[Vec3] = []
    rdata2_positions: list[Vec3] = []
    y_adc1 = cell_y_off
    z_m = (z_bus_end + 12) if (dual_read and eff_decks > 1) else (z_bus_end + 8)
    z_adc = z_m + 1

    for n in range(num_nibbles):
        x_c = col_x0 + n * 8
        m1 = f"r1merge_n{n}"
        fl1 = floor_for(y_adc1)

        # Port 1: merge all decks down to y_adc1 inside x0 = x_c + 2 (x+2..x+4), z0 = z_bus_end + 2..5.
        # Leaves x_c + 5 and x_c + 6 completely clear beside r2_bus at x_c + 7!
        for d in range(eff_decks - 1, -1, -1):
            y_c = d * y_step + cell_y_off
            m.allow_net_coupling(f"r1bus_d{d}_n{n}", m1)
            m.set_block((x_c + 6, y_c, z_bus_end + 1), Block.solid(), net=m1)
            route_analog_west(m, x_from=x_c + 6, x_to=x_c + 4, y=y_c, z=z_bus_end + 1, net=m1)
            if d > 0:
                route_analog_west(m, x_from=x_c + 4, x_to=x_c + 2, y=y_c, z=z_bus_end + 1, net=m1)
                y_next = (d - 1) * y_step + cell_y_off
                drop_analog_multi(m, x0=x_c + 2, y_from=y_c, y_to=y_next, z0=z_bus_end + 2, net=m1)

        # At y_adc1, bypass z_bus_end + 2..5 along x_c + 2 (if eff_decks > 1), then run South along x_c + 5
        # (2 blocks clear of r2's x_c + 0..2 shaft AND 1 block clear of r2 deck 0 at x_c + 7!) to z_m -> x_c + 3.
        if eff_decks > 1:
            route_analog_west(m, x_from=x_c + 4, x_to=x_c + 2, y=y_adc1, z=z_bus_end + 1, net=m1)
            route_analog_south(
                m, x=x_c + 2, y=y_adc1, z_from=z_bus_end + 1, z_to=z_bus_end + 6, net=m1, end_solid=True
            )
            for xx in (x_c + 3, x_c + 4):
                m.set_block((xx, y_adc1 - 1, z_bus_end + 6), fl1, allow_shared_solid=True)
                m.set_block(
                    (xx, y_adc1, z_bus_end + 6),
                    Block.comparator(Direction.EAST, ComparatorMode.COMPARE),
                    net=m1,
                )
            m.set_block((x_c + 5, y_adc1, z_bus_end + 6), Block.solid(), net=m1)
            route_analog_south(
                m, x=x_c + 5, y=y_adc1, z_from=z_bus_end + 6, z_to=z_m, net=m1, end_solid=True
            )
            route_analog_west(m, x_from=x_c + 5, x_to=x_c + 3, y=y_adc1, z=z_m, net=m1)
        else:
            route_analog_south(
                m, x=x_c + 4, y=y_adc1, z_from=z_bus_end + 1, z_to=z_m - 2, net=m1, end_solid=True
            )
            m.set_block((x_c + 5, y_adc1 - 1, z_m - 2), fl1, allow_shared_solid=True)
            m.set_block(
                (x_c + 5, y_adc1, z_m - 2),
                Block.comparator(Direction.EAST, ComparatorMode.COMPARE),
                net=m1,
            )
            m.set_block((x_c + 6, y_adc1, z_m - 2), Block.solid(), net=m1)
            route_analog_south(
                m, x=x_c + 6, y=y_adc1, z_from=z_m - 2, z_to=z_m, net=m1, end_solid=True
            )
            route_analog_west(m, x_from=x_c + 6, x_to=x_c + 3, y=y_adc1, z=z_m, net=m1)
        a1 = m.place(adc1_unit, at=(x_c, y_adc1, z_adc), name=f"adc1_n{n}")
        m.allow_net_coupling(m1, f"adc1_n{n}.s3")
        for b in range(4):
            if 4 * n + b < width:
                rdata1_positions.append(a1.bus("q").positions[b])

        # Port 2 (Dual-Read RF): stays strictly >= y = 0, feeding ADC2 directly underneath ADC1 at y = 0!
        if dual_read:
            m2 = f"r2merge_n{n}"
            m.set_block((x_c + 3, 0, z_m), Block.solid(), net=m2)

            if eff_decks > 1:
                for d in range(eff_decks - 1, 0, -1):
                    y_d = d * y_step
                    m.allow_net_coupling(f"r2bus_d{d}_n{n}", m2)
                    route_analog_south(
                        m, x=x_c + 7, y=y_d, z_from=z_bus_end, z_to=z_bus_end + 7, net=m2, end_solid=True
                    )
                    route_analog_west(
                        m, x_from=x_c + 7, x_to=x_c + 2, y=y_d, z=z_bus_end + 7, net=m2
                    )
                    route_analog_west(
                        m, x_from=x_c + 2, x_to=x_c, y=y_d, z=z_bus_end + 7, net=m2
                    )
                    drop_analog_multi(
                        m, x0=x_c, y_from=y_d, y_to=(d - 1) * y_step, z0=z_bus_end + 8, net=m2
                    )
                m.set_block((x_c + 2, 0, z_bus_end + 7), Block.solid(), net=m2)
                route_analog_west(m, x_from=x_c + 2, x_to=x_c, y=0, z=z_bus_end + 7, net=m2)
                route_analog_south(
                    m, x=x_c, y=0, z_from=z_bus_end + 7, z_to=z_m, net=m2, end_solid=True
                )
                for xx in (x_c + 1, x_c + 2):
                    m.set_block((xx, -1, z_m), Block.solid(), allow_shared_solid=True)
                    m.set_block(
                        (xx, 0, z_m),
                        Block.comparator(Direction.EAST, ComparatorMode.COMPARE),
                        net=m2,
                    )

            # Deck 0 r2_bus runs straight South at (x_c + 7, 0, z_bus_end + 1 .. z_m), then West into SOLID(x_c + 3, 0, z_m)!
            m.allow_net_coupling(f"r2bus_d0_n{n}", m2)
            route_analog_south(
                m, x=x_c + 7, y=0, z_from=z_bus_end, z_to=z_m, net=m2, end_solid=True
            )
            for xx in (x_c + 6, x_c + 5, x_c + 4):
                m.set_block((xx, -1, z_m), Block.solid(), allow_shared_solid=True)
                m.set_block(
                    (xx, 0, z_m),
                    Block.comparator(Direction.WEST, ComparatorMode.COMPARE),
                    net=m2,
                )

            assert adc2_unit is not None
            a2 = m.place(adc2_unit, at=(x_c, 0, z_adc), name=f"adc2_n{n}")
            m.allow_net_coupling(m2, f"adc2_n{n}.s3")
            for b in range(4):
                if 4 * n + b < width:
                    rdata2_positions.append(a2.bus("q").positions[b])

    return rdata1_positions, rdata2_positions


__all__ = [
    "floor_for",
    "place_glitchfree_glass_ladder",
    "place_hex_read_merges_and_adcs",
    "place_hex_write_dacs_and_dist",
    "place_row_write_gating",
    "place_vertical_addr_risers",
]
