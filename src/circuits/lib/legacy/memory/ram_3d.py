"""Compact 3D vertically stacked RegisterFile and static RAM macro compiler."""

from __future__ import annotations

from circuits.lib.common.gates import build_and_gate
from circuits.lib.legacy.memory.decoder_slice import build_decoder_slice
from circuits.lib.legacy.memory.latches import build_compact_dff
from circuits.lib.legacy.memory.merge_shaft import build_horizontal_switchback_shaft
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _place_vertical_addr_risers(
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
    """Build 1x1 non-inverting vertical address risers at z = -2 feeding every deck."""
    positions: list[Vec3] = []
    top_y = (num_decks - 1) * y_step + y_base
    for k in range(addr_bits):
        xk = 6 * k + x_offset
        anet = f"{net_prefix}_{k}"
        supp = Block.solid() if y_base == 2 else Block.glass()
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


def build_memory_array_3d(
    *,
    name: str,
    num_words: int,
    width: int,
    dual_read: bool,
    zero_reg: bool,
    num_decks: int | None = None,
) -> Module:
    """Build a compact 3D vertically stacked RegisterFile or RAM (``col_pitch=11, row_pitch=8``)."""
    if num_words < 2 or (num_words & (num_words - 1)) != 0:
        raise ValueError("num_words must be a power of two >= 2")
    if width < 1:
        raise ValueError("width must be at least 1")

    if num_decks is None:
        if num_words >= 16:
            eff_decks = 4
        elif num_words >= 8:
            eff_decks = 2
        else:
            eff_decks = 1
    else:
        eff_decks = num_decks

    words_per_deck = num_words // eff_decks
    addr_bits = num_words.bit_length() - 1
    row_pitch = 8
    col_pitch = 11
    y_step = 12 if dual_read else 8
    dec_w = addr_bits * 6 + 2
    col_x0 = dec_w + 25
    last_col_x = col_x0 + (width - 1) * col_pitch

    m = Module(name)
    dff_unit = build_compact_dff()
    and_unit = build_and_gate()

    # 1. Staggered North vertical address risers (x = 6*k + 0, +2, +4) feeding all decks.
    waddr_pos = _place_vertical_addr_risers(
        m,
        addr_bits=addr_bits,
        num_decks=eff_decks,
        y_step=y_step,
        x_offset=0,
        y_base=2,
        dec_prefix="wdec",
        net_prefix="waddr_in",
    )
    raddr1_pos = _place_vertical_addr_risers(
        m,
        addr_bits=addr_bits,
        num_decks=eff_decks,
        y_step=y_step,
        x_offset=2,
        y_base=6,
        dec_prefix="rdec1",
        net_prefix="raddr1_in",
    )
    raddr2_pos: list[Vec3] = []
    if dual_read:
        raddr2_pos = _place_vertical_addr_risers(
            m,
            addr_bits=addr_bits,
            num_decks=eff_decks,
            y_step=y_step,
            x_offset=4,
            y_base=10,
            dec_prefix="rdec2",
            net_prefix="raddr2_in",
        )

    # 2. Shared clk & we AND gate + vertical 1x1 clk_we riser at x_cw = dec_w + 10.
    x_cw = dec_w + 10
    cw_and = m.place(and_unit, at=(dec_w + 4, 0, -7), name="clk_we_and")
    m.set_block((dec_w + 8, 0, -6), Block.solid(), allow_shared_solid=True)
    m.set_block((dec_w + 8, 1, -6), Block.dust(), net="clk_we")
    m.allow_net_coupling("clk_we_and.out", "clk_we")
    m.set_block((dec_w + 9, 1, -6), Block.glass())
    m.set_block((dec_w + 9, 2, -6), Block.dust(), net="clk_we")
    m.set_block((x_cw, 1, -6), Block.solid(), allow_shared_solid=True)
    m.set_block((x_cw, 2, -6), Block.solid(), net="clk_we")
    top_cw_y = (eff_decks - 1) * y_step + 2
    for yt in range(3, top_cw_y, 2):
        m.set_block((x_cw, yt, -6), Block.torch(Direction.DOWN), net="clk_we")
        m.set_block((x_cw, yt + 1, -6), Block.solid(), net="clk_we")

    # 3. Vertical 1x1 wdata[b] risers at (x_b, y, -1) feeding all decks at y = d * y_step + 2.
    wdata_positions: list[Vec3] = []
    top_wd_y = (eff_decks - 1) * y_step + 2
    for b in range(width):
        x_b = col_x0 + b * col_pitch
        wd_net = f"wdata_{b}"
        m.set_block((x_b, 1, -2), Block.solid(), allow_shared_solid=True)
        m.set_block((x_b, 2, -2), Block.repeater(Direction.SOUTH, delay=1), net=wd_net)
        m.set_block((x_b, 1, -1), Block.solid(), allow_shared_solid=True)
        m.set_block((x_b, 2, -1), Block.solid(), net=wd_net)
        for yt in range(3, top_wd_y, 2):
            m.set_block((x_b, yt, -1), Block.torch(Direction.DOWN), net=wd_net)
            m.set_block((x_b, yt + 1, -1), Block.solid(), net=wd_net)
        wdata_positions.append(Vec3(x_b, 2, -2))

    # 4. Build all vertical decks d = 0 .. eff_decks - 1.
    z_first_row = 6
    z_last_row = 6 + (words_per_deck - 1) * row_pitch
    z_bus_end = z_last_row + 5
    row_zs = {6 + r * row_pitch for r in range(words_per_deck)}

    for d in range(eff_decks):
        y0 = d * y_step
        row_vals = [d * words_per_deck + r for r in range(words_per_deck)]
        floor_blk = Block.solid() if y0 == 0 else Block.glass()

        m.place(
            build_decoder_slice(addr_bits, row_vals, row_pitch=row_pitch, use_glass_floor=(d > 0)),
            at=(0, y0, 0),
            name=f"wdec_d{d}",
        )
        m.place(
            build_decoder_slice(addr_bits, row_vals, row_pitch=row_pitch, use_glass_floor=True),
            at=(2, y0 + 4, 0),
            name=f"rdec1_d{d}",
        )
        if dual_read:
            m.place(
                build_decoder_slice(addr_bits, row_vals, row_pitch=row_pitch, use_glass_floor=True),
                at=(4, y0 + 8, 0),
                name=f"rdec2_d{d}",
            )

        active_local = [r for r, w in enumerate(row_vals) if not (zero_reg and w == 0)]

        # Deck clk_we spine South along (x_cw, y0 + 2, z) from z = -5 to z_last_row + 4.
        cw_tap_zs = {6 + r * row_pitch + 4 for r in active_local}
        m.set_block((x_cw, y0 + 1, -5), Block.glass())
        m.set_block((x_cw, y0 + 2, -5), Block.repeater(Direction.SOUTH, delay=1), net="clk_we")
        dist_cw = 0
        for z in range(-4, z_last_row + 5):
            if z in cw_tap_zs:
                m.set_block((x_cw, y0 + 1, z), Block.solid(), net="clk_we")
                m.set_block((x_cw, y0 + 2, z), Block.dust(), net="clk_we")
                dist_cw += 1
            elif dist_cw >= 8 and z < z_last_row + 4:
                m.set_block((x_cw, y0 + 1, z), Block.glass())
                m.set_block((x_cw, y0 + 2, z), Block.repeater(Direction.SOUTH, delay=1), net="clk_we")
                dist_cw = 0
            else:
                m.set_block((x_cw, y0 + 1, z), Block.glass())
                m.set_block((x_cw, y0 + 2, z), Block.dust(), net="clk_we")
                dist_cw += 1

        # Per-word wclk generation (wand at x = dec_w + 13, y0, z_row + 2) -> spine at y0 + 4, z_row + 4.
        wclk_drop_xs = {col_x0 + b * col_pitch + 3 for b in range(width)}
        for r in active_local:
            z_row = 6 + r * row_pitch
            w_sel_net = f"wsel_d{d}_{r}"
            wclk_net = f"wclk_d{d}_{r}"

            m.set_block((dec_w + 1, y0 - 1, z_row), floor_blk, allow_shared_solid=True)
            m.set_block((dec_w + 1, y0, z_row), Block.dust(), net=w_sel_net)
            m.allow_net_coupling(f"wdec_d{d}.out_{r}", w_sel_net)
            route_straight(m, (dec_w + 2, y0, z_row), Direction.EAST, 3, support=floor_blk, net=w_sel_net)
            route_straight(
                m, (dec_w + 5, y0, z_row + 1), Direction.SOUTH, 1, support=floor_blk, dust_since_refresh=5, net=w_sel_net
            )
            route_straight(
                m, (dec_w + 6, y0, z_row + 2), Direction.EAST, 5, support=floor_blk, dust_since_refresh=6, net=w_sel_net
            )
            m.set_block((dec_w + 12, y0, z_row + 2), Block.glass())
            m.set_block((dec_w + 12, y0 + 1, z_row + 2), Block.dust(), net=w_sel_net)
            m.set_block((dec_w + 13, y0, z_row + 2), Block.glass())
            m.set_block((dec_w + 13, y0 + 1, z_row + 2), Block.repeater(Direction.EAST, delay=1), net=w_sel_net)

            m.set_block((dec_w + 11, y0, z_row + 4), Block.glass())
            m.set_block((dec_w + 11, y0 + 1, z_row + 4), Block.dust(), net="clk_we")
            m.set_block((dec_w + 12, y0, z_row + 4), Block.glass())
            m.set_block((dec_w + 12, y0 + 1, z_row + 4), Block.dust(), net="clk_we")
            m.set_block((dec_w + 13, y0, z_row + 4), Block.glass())
            m.set_block((dec_w + 13, y0 + 1, z_row + 4), Block.repeater(Direction.EAST, delay=1), net="clk_we")

            m.place(and_unit, at=(dec_w + 14, y0, z_row + 2), name=f"wand_d{d}_{r}")
            m.allow_net_coupling(w_sel_net, f"wand_d{d}_{r}.in_a")
            m.allow_net_coupling("clk_we", f"wand_d{d}_{r}.in_b")

            m.set_block((dec_w + 18, y0, z_row + 3), Block.glass())
            m.set_block((dec_w + 18, y0 + 1, z_row + 3), Block.repeater(Direction.EAST, delay=1), net=wclk_net)
            m.allow_net_coupling(f"wand_d{d}_{r}.out", wclk_net)
            m.set_block((dec_w + 19, y0, z_row + 3), Block.glass())
            m.set_block((dec_w + 19, y0 + 1, z_row + 3), Block.dust(), net=wclk_net)
            for s in range(1, 4):
                m.set_block((dec_w + 19 + s, y0 + s, z_row + 3), Block.glass())
                m.set_block((dec_w + 19 + s, y0 + 1 + s, z_row + 3), Block.dust(), net=wclk_net)
            m.set_block((dec_w + 22, y0 + 3, z_row + 4), Block.glass())
            m.set_block((dec_w + 22, y0 + 4, z_row + 4), Block.dust(), net=wclk_net)
            m.set_block((dec_w + 23, y0 + 3, z_row + 4), Block.glass())
            m.set_block((dec_w + 23, y0 + 4, z_row + 4), Block.repeater(Direction.EAST, delay=1), net=wclk_net)

            dist_wc = 0
            for x in range(dec_w + 24, last_col_x + 4):
                if x in wclk_drop_xs:
                    m.set_block((x, y0 + 3, z_row + 4), Block.solid(), net=wclk_net)
                    m.set_block((x, y0 + 4, z_row + 4), Block.dust(), net=wclk_net)
                    dist_wc += 1
                elif dist_wc >= 7 and x < last_col_x + 3:
                    m.set_block((x, y0 + 3, z_row + 4), Block.glass())
                    m.set_block((x, y0 + 4, z_row + 4), Block.repeater(Direction.EAST, delay=1), net=wclk_net)
                    dist_wc = 0
                else:
                    m.set_block((x, y0 + 3, z_row + 4), Block.glass())
                    m.set_block((x, y0 + 4, z_row + 4), Block.dust(), net=wclk_net)
                    dist_wc += 1

        # Read-enable active-LOW spines: r1_nen at y0 + 4, r2_nen at y0 + 8 (both at z_row - 2).
        r_drop_xs = {col_x0 + b * col_pitch + 4 for b in range(width)}
        read_ports = [("r1", f"rdec1_d{d}", dec_w + 2, y0 + 4)]
        if dual_read:
            read_ports.append(("r2", f"rdec2_d{d}", dec_w + 4, y0 + 8))

        for rp_name, dec_name, x_dec_out, y_sp in read_ports:
            for r in range(words_per_deck):
                z_row = 6 + r * row_pitch
                z_sp = z_row - 2
                nen_net = f"{rp_name}_nen_d{d}_{r}"
                m.set_block((x_dec_out + 1, y_sp - 1, z_row), Block.glass())
                m.set_block((x_dec_out + 1, y_sp, z_row), Block.target(), net=f"{dec_name}.out_{r}")
                m.set_block((x_dec_out + 2, y_sp - 1, z_row), Block.glass())
                m.set_block((x_dec_out + 2, y_sp, z_row), Block.torch(Direction.WEST), net=nen_net)
                for zs in (z_row, z_row - 1, z_sp):
                    m.set_block((x_dec_out + 3, y_sp - 1, zs), Block.glass())
                    m.set_block((x_dec_out + 3, y_sp, zs), Block.dust(), net=nen_net)
                m.set_block((x_dec_out + 4, y_sp - 1, z_sp), Block.glass())
                m.set_block((x_dec_out + 4, y_sp, z_sp), Block.repeater(Direction.EAST, delay=1), net=nen_net)

                dist_r = 0
                for x in range(x_dec_out + 5, last_col_x + 5):
                    if x in r_drop_xs:
                        m.set_block((x, y_sp - 1, z_sp), Block.solid(), net=nen_net)
                        m.set_block((x, y_sp, z_sp), Block.dust(), net=nen_net)
                        dist_r += 1
                    elif dist_r >= 7 and x < last_col_x + 4:
                        m.set_block((x, y_sp - 1, z_sp), Block.glass())
                        m.set_block((x, y_sp, z_sp), Block.repeater(Direction.EAST, delay=1), net=nen_net)
                        dist_r = 0
                    else:
                        m.set_block((x, y_sp - 1, z_sp), Block.glass())
                        m.set_block((x, y_sp, z_sp), Block.dust(), net=nen_net)
                        dist_r += 1

        # Per-bit columns (wdata spine, bit cells, and per-deck read buses at x_bus = x_b + 9).
        for b in range(width):
            x_b = col_x0 + b * col_pitch
            x_bus = x_b + 9
            wd_net = f"wdata_{b}"
            r1_bus_net = f"r1_b{b}_d{d}"
            r2_bus_net = f"r2_b{b}_d{d}"

            m.set_block((x_b, y0 + 1, 0), Block.glass())
            m.set_block((x_b, y0 + 2, 0), Block.repeater(Direction.SOUTH, delay=1), net=wd_net)
            dist_wd = 0
            for z in range(1, z_last_row + 1):
                if z in row_zs:
                    m.set_block((x_b, y0 + 1, z), Block.solid(), net=wd_net)
                    m.set_block((x_b, y0 + 2, z), Block.dust(), net=wd_net)
                    dist_wd += 1
                elif dist_wd >= 8 and z < z_last_row:
                    m.set_block((x_b, y0 + 1, z), Block.glass())
                    m.set_block((x_b, y0 + 2, z), Block.repeater(Direction.SOUTH, delay=1), net=wd_net)
                    dist_wd = 0
                else:
                    m.set_block((x_b, y0 + 1, z), Block.glass())
                    m.set_block((x_b, y0 + 2, z), Block.dust(), net=wd_net)
                    dist_wd += 1

            # Read buses South along x_bus = x_b + 9 (r1 at y0 + 1, r2 at y0 + 6).
            bus_specs = [(y0 + 1, r1_bus_net)]
            if dual_read:
                bus_specs.append((y0 + 6, r2_bus_net))
            for y_bus, b_net in bus_specs:
                supp = Block.solid() if y_bus == 1 else Block.glass()
                dist_rb = 0
                for z in range(z_first_row, z_bus_end + 1):
                    m.set_block((x_bus, y_bus - 1, z), supp, allow_shared_solid=True)
                    if z not in row_zs and dist_rb >= 9 and z < z_bus_end:
                        m.set_block((x_bus, y_bus, z), Block.repeater(Direction.SOUTH, delay=1), net=b_net)
                        dist_rb = 0
                    else:
                        m.set_block((x_bus, y_bus, z), Block.dust(), net=b_net)
                        dist_rb += 1

            for r in active_local:
                z_row = 6 + r * row_pitch
                wclk_net = f"wclk_d{d}_{r}"
                m.place(dff_unit, at=(x_b + 1, y0, z_row), name=f"c_d{d}_{r}_{b}")
                m.allow_net_coupling(wd_net, f"c_d{d}_{r}_{b}.d_in")

                # Drop wclk North-down from spine (x_b+3, y0+4, z_row+4) -> (x_b+3, y0+3, z_row+3)
                # -> (x_b+2, y0+2, z_row+3) -> diagonal into DFF clk DUST at (x_b+2, y0+1, z_row+2).
                m.set_block((x_b + 3, y0 + 2, z_row + 3), Block.solid(), net=wclk_net)
                m.set_block((x_b + 3, y0 + 3, z_row + 3), Block.dust(), net=wclk_net)
                m.set_block((x_b + 2, y0 + 1, z_row + 3), Block.solid(), net=wclk_net)
                m.set_block((x_b + 2, y0 + 2, z_row + 3), Block.dust(), net=wclk_net)
                m.allow_net_coupling(wclk_net, f"c_d{d}_{r}_{b}.clk")

                q_net = f"q_d{d}_{r}_{b}"
                m.set_block((x_b + 6, y0 + 1, z_row), Block.solid(), net=q_net)
                m.allow_net_coupling(f"c_d{d}_{r}_{b}.q_out", q_net)
                if dual_read:
                    for yt in (y0 + 2, y0 + 4):
                        m.set_block((x_b + 6, yt, z_row), Block.torch(Direction.DOWN), net=q_net)
                        m.set_block((x_b + 6, yt + 1, z_row), Block.solid(), net=q_net)

                # Read port 1 gate (at y0 + 1, feeding r1_bus at y0 + 1 via dust at x_b + 8).
                # Read port 2 gate (at y0 + 5, climbing up onto GLASS at x_b + 9 to feed r2_bus at y0 + 6).
                rg_specs = [(y0 + 1, f"r1_nen_d{d}_{r}", f"r1g_d{d}_{r}_{b}", r1_bus_net)]
                if dual_read:
                    rg_specs.append((y0 + 5, f"r2_nen_d{d}_{r}", f"r2g_d{d}_{r}_{b}", r2_bus_net))
                for y_g, nen_n, g_net, bus_n in rg_specs:
                    # Drop nen from spine (x_b+4, y_g+3, z_row-2) South to z_row-1, East to x_b+5,
                    # then North under spine GLASS along z_row-2 to (x_b+7, y_g+1, z_row-2).
                    m.set_block((x_b + 4, y_g + 1, z_row - 1), Block.solid(), net=nen_n)
                    m.set_block((x_b + 4, y_g + 2, z_row - 1), Block.dust(), net=nen_n)
                    m.set_block((x_b + 5, y_g, z_row - 1), Block.glass())
                    m.set_block((x_b + 5, y_g + 1, z_row - 1), Block.dust(), net=nen_n)
                    m.set_block((x_b + 5, y_g, z_row - 2), Block.glass())
                    m.set_block((x_b + 5, y_g + 1, z_row - 2), Block.dust(), net=nen_n)
                    m.set_block((x_b + 6, y_g, z_row - 2), Block.glass())
                    m.set_block((x_b + 6, y_g + 1, z_row - 2), Block.dust(), net=nen_n)
                    m.set_block((x_b + 7, y_g, z_row - 2), Block.solid(), net=nen_n)
                    m.set_block((x_b + 7, y_g + 1, z_row - 2), Block.dust(), net=nen_n)
                    m.set_block((x_b + 7, y_g - 1, z_row - 1), Block.glass())
                    m.set_block((x_b + 7, y_g, z_row - 1), Block.repeater(Direction.SOUTH, delay=1), net=nen_n)
                    m.set_block((x_b + 7, y_g - 1, z_row), Block.glass())
                    m.set_block(
                        (x_b + 7, y_g, z_row),
                        Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
                        net=g_net,
                    )
                    m.set_block((x_b + 8, y_g - 1, z_row), Block.glass())
                    m.set_block((x_b + 8, y_g, z_row), Block.dust(), net=bus_n)
                    m.allow_net_coupling(q_net, g_net)
                    m.allow_net_coupling(nen_n, g_net)
                    m.allow_net_coupling(g_net, bus_n)

    # 5. Merge per-deck read buses via compact horizontal-X switchback down-shafts.
    rdata1_positions: list[Vec3] = []
    rdata2_positions: list[Vec3] = []
    z0_r1 = z_bus_end + 2
    z0_r2 = z0_r1 + 5
    z_final_out = (z0_r2 + 4) if dual_read else (z0_r1 + 4)

    for b in range(width):
        x_bus = col_x0 + b * col_pitch + 9
        if eff_decks == 1:
            rdata1_positions.append(Vec3(x_bus, 1, z_bus_end))
            if dual_read:
                rdata2_positions.append(Vec3(x_bus, 6, z_bus_end))
        else:
            p1 = build_horizontal_switchback_shaft(
                m,
                x_hi=x_bus,
                num_decks=eff_decks,
                y_step=y_step,
                y_port_off=1,
                z_bus_end=z_bus_end,
                z0=z0_r1,
                z_final_out=z_final_out,
                bus_prefix=f"r1_b{b}",
                out_net=f"r1_out_{b}",
            )
            rdata1_positions.append(p1)
            if dual_read:
                p2 = build_horizontal_switchback_shaft(
                    m,
                    x_hi=x_bus,
                    num_decks=eff_decks,
                    y_step=y_step,
                    y_port_off=6,
                    z_bus_end=z_bus_end,
                    z0=z0_r2,
                    z_final_out=z_final_out,
                    bus_prefix=f"r2_b{b}",
                    out_net=f"r2_out_{b}",
                )
                rdata2_positions.append(p2)

    m.add_bus("waddr", waddr_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("wdata", wdata_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("clk", cw_and.port_pos("a"), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("we", cw_and.port_pos("b"), PortDirection.INPUT, signal_dir=Direction.EAST)
    if dual_read:
        m.add_bus("raddr1", raddr1_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
        m.add_bus("raddr2", raddr2_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
        m.add_bus("rdata1", rdata1_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
        m.add_bus("rdata2", rdata2_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    else:
        m.add_bus("raddr", raddr1_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
        m.add_bus("rdata", rdata1_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m
