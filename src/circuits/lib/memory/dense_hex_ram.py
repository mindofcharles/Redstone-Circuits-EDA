"""Ultra-dense 3D multi-deck 2-comparator Hex (0..15) RAM with folded top DACs & bottom ADCs.

Architecture (100% pure deterministic Redstone subset: no pistons, no observers):
- Replaces the 8x4x6 4-comparator ring with a 7x4x5 (140-voxel/nibble = 35 vox/bit)
  2-comparator lossless analog ring with zero-skew upper control rails.
- Hierarchical 2-stage decoder: ``x_pitch = 1`` vertical torch-tower deck decoder tucked
  into the North shadow of the 6-wide comparator row write gate + 4-wide/bit shared-gap
  row decoder (eliminating per-deck inverters and 12-wide gating gaps).
- Zero L-shaped air corners: rotated-180 4-bit DACs sit flush on the roof feeding the
  North lossless analog down-shafts, while rotated-180 4-bit SAR ADCs and the rising-edge
  write strobe sit flush underneath Deck 0 (receiving directly from the South merge shafts).
"""

from __future__ import annotations

from circuits.lib.memory.dense_hex_ram_cell import (
    place_compact_hierarchical_decoder,
    place_dense_hex_cell_row,
    place_dense_row_write_gating,
    rotate_module_180_xz,
)
from circuits.lib.memory.hex_codec import (
    build_hex_adc4,
    build_hex_dac4,
    place_analog_down_step_4,
)
from circuits.lib.memory.hex_ram_cell import place_rising_edge_write_strobe
from circuits.lib.memory.hex_ram_io import (
    floor_for,
    route_analog_south,
    route_analog_west,
)
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _place_z_glass_ladder(m: Module, *, x: int, z: int, y_top: int, net: str) -> None:
    """Place a strictly 1-wide (constant ``x``) zero-torch vertical ``GLASS`` ladder climbing ``y = 0..y_top``.

    Alternates ``z`` (even ``y``) and ``z - 1`` (odd ``y``), inserting a strictly 1-wide
    North refresh loop on ``y % 4 == 2`` (never touching ``x - 1``, ``x + 1``, ``z + 1``,
    or any deck tap ``y % 4 == 0``).
    """
    m.set_block((x, -1, z), Block.solid(), allow_shared_solid=True)
    m.set_block((x, 0, z), Block.dust(), net=net)
    dist = 0
    y = 1
    while y <= y_top:
        if y % 4 == 2 and dist >= 8 and y + 2 <= y_top:
            # Strictly 1-wide refresh across y-1 .. y+1 on z-1 .. z-3 (all at constant x):
            # (x, y-1, z-1) DUST -> (x, y-1, z-2) REP(N) -> (x, y-1, z-3) SOLID [15]
            # -> (x, y, z-3) DUST [15] -> climbs South onto (x, y+1, z-2) DUST [14]
            # -> (x, y+1, z-1) DUST [13] -> next iter climbs onto (x, y+2, z) DUST [12]!
            m.set_block((x, y - 2, z - 2), Block.glass())
            m.set_block((x, y - 1, z - 2), Block.repeater(Direction.NORTH, delay=1), net=net)
            m.set_block((x, y - 1, z - 3), Block.solid(), net=net)
            m.set_block((x, y, z - 3), Block.dust(), net=net)
            m.set_block((x, y, z - 2), Block.glass())
            m.set_block((x, y + 1, z - 2), Block.dust(), net=net)
            m.set_block((x, y, z - 1), Block.glass())
            m.set_block((x, y + 1, z - 1), Block.dust(), net=net)
            dist = 2
            y += 2
            continue
        pz = (z - 1) if (y % 2 == 1) else z
        m.set_block((x, y - 1, pz), Block.glass())
        m.set_block((x, y, pz), Block.dust(), net=net)
        dist += 1
        y += 1


def _route_analog_east(
    m: Module, *, x_from: int, x_to: int, y: int, z: int, net: str
) -> None:
    """Route a lossless analog comparator line East from ``SOLID(x_from, y, z)`` to ``SOLID(x_to, y, z)``."""
    assert x_to > x_from
    fl = floor_for(y)
    for x in range(x_from + 1, x_to):
        m.set_block((x, y - 1, z), fl, allow_shared_solid=True)
        m.set_block((x, y, z), Block.comparator(Direction.EAST, ComparatorMode.COMPARE), net=net)
    m.set_block((x_to, y, z), Block.solid(), net=net)


def _route_analog_north(
    m: Module, *, x: int, y: int, z_from: int, z_to: int, net: str, end_solid: bool = True
) -> None:
    """Route a lossless analog comparator line North from ``z_from`` to ``z_to`` (exclusive of ``z_from``)."""
    assert z_to < z_from
    fl = floor_for(y)
    last_comp = z_to + 1 if end_solid else z_to
    for z in range(z_from - 1, last_comp - 1, -1):
        m.set_block((x, y - 1, z), fl, allow_shared_solid=True)
        m.set_block((x, y, z), Block.comparator(Direction.NORTH, ComparatorMode.COMPARE), net=net)
    if end_solid:
        m.set_block((x, y, z_to), Block.solid(), net=net)


def _link_analog_x(
    m: Module, *, x_from: int, x_to: int, y: int, z: int, net: str
) -> None:
    """Link lossless analog signal horizontally from ``SOLID(x_from, y, z)`` to ``(x_to, y, z)``."""
    if x_to == x_from:
        return
    if abs(x_to - x_from) == 1:
        # Length-1 DUST directly touching strongly powered SOLID(x_from) preserves exact 0..15 strength.
        m.set_block((x_to, y - 1, z), floor_for(y), allow_shared_solid=True)
        m.set_block((x_to, y, z), Block.dust(), net=net)
        return
    if x_to > x_from:
        _route_analog_east(m, x_from=x_from, x_to=x_to, y=y, z=z, net=net)
    else:
        route_analog_west(m, x_from=x_from, x_to=x_to, y=y, z=z, net=net)


def _default_decks(num_words: int) -> int:
    if num_words <= 4:
        return 1
    if num_words == 8:
        return 2
    if num_words == 16:
        return 4
    if num_words == 32:
        return 8
    return max(8, num_words // 8)


def build_dense_hex_ram(
    num_words: int,
    width: int,
    *,
    num_decks: int | None = None,
) -> Module:
    """Build an ultra-dense 3D multi-deck 2-comparator Hex RAM with folded DACs & ADCs.

    Ports:
    - ``clk``, ``we`` (INPUT, SOUTH, on bottom I/O deck ``y = 0``)
    - ``addr`` (INPUT bus, SOUTH, on ``y = 0, z = -6``)
    - ``wdata`` (INPUT bus, NORTH, on top DAC roof)
    - ``rdata`` (OUTPUT bus, NORTH, on bottom ADC deck ``y = 0``)
    """
    if num_words < 2 or (num_words & (num_words - 1)) != 0:
        raise ValueError("num_words must be a power of two >= 2")
    if width < 1:
        raise ValueError("width must be at least 1")

    eff_decks = _default_decks(num_words) if num_decks is None else num_decks
    if eff_decks < 1 or (eff_decks & (eff_decks - 1)) != 0 or eff_decks > num_words:
        raise ValueError(f"Invalid num_decks={eff_decks} for num_words={num_words}")

    rows_per_deck = num_words // eff_decks
    if rows_per_deck < 2:
        raise ValueError("rows_per_deck must be at least 2")
    deck_bits = eff_decks.bit_length() - 1
    if deck_bits > 4:
        raise ValueError("Up to 16 decks supported per dense_hex_ram module")

    num_nibbles = (width + 3) // 4
    col_pitch = 8
    col_x0 = 0
    dx0 = -8  # gating occupies -7 .. -1; x = -1 is y_c AIR buffer isolating w_strobe (x=-2) from W_bus (x=0)!
    x_st = -2  # w_strobe spine runs South along x = -2 on every deck
    z_bus_end = 5 * rows_per_deck - 1
    top_cell_y = 4 + 4 * (eff_decks - 1)
    y_dac = top_cell_y + 4

    return _build_dense_hex_ram_impl(
        num_words=num_words,
        width=width,
        eff_decks=eff_decks,
        rows_per_deck=rows_per_deck,
        col_pitch=col_pitch,
        num_nibbles=num_nibbles,
        col_x0=col_x0,
        dx0=dx0,
        x_st=x_st,
        z_bus_end=z_bus_end,
        top_cell_y=top_cell_y,
        y_dac=y_dac,
    )


def _build_dense_hex_ram_impl(
    *,
    num_words: int,
    width: int,
    eff_decks: int,
    rows_per_deck: int,
    col_pitch: int,
    num_nibbles: int,
    col_x0: int,
    dx0: int,
    x_st: int,
    z_bus_end: int,
    top_cell_y: int,
    y_dac: int,
) -> Module:
    m = Module(f"dense_hex_ram_{num_words}x{width}")

    # 1. Compact hierarchical decoder (vertical deck towers + 4-wide/bit row decoder).
    addr_positions = place_compact_hierarchical_decoder(
        m, eff_decks=eff_decks, rows_per_deck=rows_per_deck, dx0=dx0
    )

    # 2. Glitch-free rising-edge write strobe underneath West decoder at y = 0, x = -9..-5, z = 2..8,
    #    feeding the strictly 1-wide zero-torch vertical GLASS ladder on x = -3 (z = -2..-5),
    #    completely isolated from x = 0 (ADC/W_bus) and x = -5 (deck decoder).
    clk_pos, we_pos, _ = place_rising_edge_write_strobe(
        m, x0=-9, z0=2, clk_net="clk_in", we_net="we_in", out_strobe_net="w_strobe"
    )
    # Route w_strobe from (-9, 0, 8) COMP(S) -> (-9, 0, 9) SOLID -> East to (-3, 0, 9)
    # (REP(E) at x=-5 isolates from st_nwe DUST at (-5, 0, 8)!) -> North along x = -3 to (-3, 0, -2).
    m.set_block((-9, 0, 9), Block.solid(), net="w_strobe")
    for xx in range(-8, -2):
        m.set_block((xx, -1, 9), Block.solid(), allow_shared_solid=True)
        if xx == -5:
            m.set_block((xx, 0, 9), Block.repeater(Direction.EAST, delay=1), net="w_strobe")
        else:
            m.set_block((xx, 0, 9), Block.dust(), net="w_strobe")
    for zz in range(8, -2, -1):
        m.set_block((-3, -1, zz), Block.solid(), allow_shared_solid=True)
        if zz == 3:
            m.set_block((-3, 0, zz), Block.repeater(Direction.NORTH, delay=1), net="w_strobe")
        else:
            m.set_block((-3, 0, zz), Block.dust(), net="w_strobe")
    _place_z_glass_ladder(m, x=-3, z=-2, y_top=top_cell_y, net="w_strobe")

    # 3. Decks: w_strobe spine (x = -2), 7-wide row write gating (-7..-1), and 2-comp Hex cell rows.
    for d in range(eff_decks):
        y_c = 4 + 4 * d
        st_d = f"w_st_d{d}"
        m.allow_net_coupling("w_strobe", st_d)
        m.set_block((-3, y_c - 1, -1), Block.glass())
        m.set_block((-3, y_c, -1), Block.repeater(Direction.SOUTH, delay=1), net=st_d)
        m.set_block((-3, y_c, 0), Block.solid(), net=st_d)
        m.set_block((x_st, y_c - 1, 0), Block.glass())
        m.set_block((x_st, y_c, 0), Block.dust(), net=st_d)
        for zz in range(1, z_bus_end + 1):
            m.set_block((x_st, y_c - 1, zz), Block.glass())
            if zz % 5 == 1:
                m.set_block((x_st, y_c, zz), Block.repeater(Direction.SOUTH, delay=1), net=st_d)
            else:
                m.set_block((x_st, y_c, zz), Block.dust(), net=st_d)

        for r in range(rows_per_deck):
            z_r = 5 * r
            w_row = f"wrow_d{d}_r{r}"
            nw_row = f"nwrow_d{d}_r{r}"
            nr = f"nr_d{d}_r{r}"
            place_dense_row_write_gating(
                m,
                deck=d,
                r_idx=r,
                dx0=dx0,
                y_c=y_c,
                z_r=z_r,
                dec_out_net=f"dec_d{d}_r{r}",
                strobe_net=st_d,
                w_row_net=w_row,
                nw_row_net=nw_row,
                nr_net=nr,
            )
            place_dense_hex_cell_row(
                m,
                deck=d,
                row_idx=r,
                y_c=y_c,
                z_r=z_r,
                col_x0=col_x0,
                num_nibbles=num_nibbles,
                w_row_net=w_row,
                nw_row_net=nw_row,
                nr_net=nr,
            )

    # 4. Folded Top DACs (rotated 180 deg, facing NORTH) at y = y_dac, feeding North W_bus down-shafts.
    dac_r180 = rotate_module_180_xz(build_hex_dac4(), glass_floor=True)
    wdata_positions: list[Vec3] = []
    for n in range(num_nibbles):
        x_c = col_x0 + n * col_pitch
        wnet = f"wdist_n{n}"

        # Place rotated-180 DAC at (x_c, y_dac, 1): 1:1 aligned to nibble x_c..x_c+7!
        di = m.place(dac_r180, at=(x_c, y_dac, 1), name=f"dac_n{n}")
        m.allow_net_coupling(f"dac_n{n}.out", wnet)
        for b in range(4):
            if 4 * n + b < width:
                wdata_positions.append(di.bus("d").positions[b])

        # Link (x_out, y_dac, 0) -> (x_c + 4, y_dac, 0) -> North to z = -6 -> West to (x_c, y_dac, -6).
        x_out = di.port_pos("out").x
        m.set_block((x_out, y_dac, 0), Block.solid(), net=wnet)
        x_lane = x_c + 4
        _link_analog_x(m, x_from=x_out, x_to=x_lane, y=y_dac, z=0, net=wnet)
        _route_analog_north(m, x=x_lane, y=y_dac, z_from=0, z_to=-6, net=wnet, end_solid=True)
        route_analog_west(m, x_from=x_lane, x_to=x_c, y=y_dac, z=-6, net=wnet)

        # Drop from y_dac down to Deck 0 (y = 4) inside x_c..x_c+2, z = -5..-2; tap each deck via x_c+4 -> z=-1 -> x_c.
        place_analog_down_step_4(m, x0=x_c, y_top=y_dac, z0=-5, net=wnet)
        for d in range(eff_decks - 1, -1, -1):
            y_c = 4 + 4 * d
            m.allow_net_coupling(wnet, f"wbus_d{d}_n{n}")
            m.set_block((x_c + 2, y_c, -6), Block.solid(), net=wnet)
            _route_analog_east(m, x_from=x_c + 2, x_to=x_c + 4, y=y_c, z=-6, net=wnet)
            route_analog_south(m, x=x_c + 4, y=y_c, z_from=-6, z_to=-1, net=wnet, end_solid=True)
            route_analog_west(m, x_from=x_c + 4, x_to=x_c, y=y_c, z=-1, net=wnet)
            if d > 0:
                route_analog_west(m, x_from=x_c + 2, x_to=x_c, y=y_c, z=-6, net=wnet)
                place_analog_down_step_4(m, x0=x_c, y_top=y_c, z0=-5, net=wnet)

    # 5. South lossless analog merge down-shafts (z = z_bus_end + 1 .. z_bus_end + 5) ->
    #    Folded Bottom ADCs (rotated 180 deg, running NORTH underneath Deck 0 at y = 0..2).
    adc_r180 = rotate_module_180_xz(build_hex_adc4(glass_floor=False), glass_floor=False)
    rdata_positions: list[Vec3] = []
    z_m = z_bus_end + 1
    z_adc0 = z_bus_end - 24

    for n in range(num_nibbles):
        x_c = col_x0 + n * col_pitch
        rm = f"rmerge_n{n}"

        for d in range(eff_decks - 1, -1, -1):
            y_c = 4 + 4 * d
            m.allow_net_coupling(f"rbus_d{d}_n{n}", rm)
            m.set_block((x_c + 7, y_c, z_m), Block.solid(), net=rm)
            route_analog_west(m, x_from=x_c + 7, x_to=x_c + 4, y=y_c, z=z_m, net=rm)
            route_analog_west(m, x_from=x_c + 4, x_to=x_c + 2, y=y_c, z=z_m, net=rm)
            place_analog_down_step_4(m, x0=x_c + 2, y_top=y_c, z0=z_m + 1, net=rm)

        # Deck 0 down-step exits at (x_c + 4, 0, z_m + 1) COMP(N) -> drives SOLID(x_c + 4, 0, z_m)!
        ai = m.place(adc_r180, at=(x_c, 0, z_adc0), name=f"adc_n{n}")
        x_in = ai.port_pos("in").x
        m.set_block((x_c + 4, 0, z_m), Block.solid(), net=rm)
        _link_analog_x(m, x_from=x_c + 4, x_to=x_in, y=0, z=z_m, net=rm)
        m.set_block((x_in, -1, z_m - 1), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (x_in, 0, z_m - 1),
            Block.comparator(Direction.NORTH, ComparatorMode.COMPARE),
            net=rm,
        )
        m.allow_net_coupling(rm, f"adc_n{n}.s3")
        for b in range(4):
            if 4 * n + b < width:
                rdata_positions.append(ai.bus("q").positions[b])

    m.add_port("clk", clk_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("we", we_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("addr", addr_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("wdata", wdata_positions, PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_bus("rdata", rdata_positions, PortDirection.OUTPUT, signal_dir=Direction.NORTH)
    return m


__all__ = ["build_dense_hex_ram"]
