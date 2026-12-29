"""Compact 3D multi-deck 4-bit Hex (Signal Strength 0..15) RAM and Dual-Read RegisterFile."""

from __future__ import annotations

from circuits.lib.memory.decoder_slice import build_decoder_slice
from circuits.lib.memory.hex_ram_cell import (
    place_hex_cell_row,
    place_rising_edge_write_strobe,
)
from circuits.lib.memory.hex_ram_io import (
    floor_for,
    place_glitchfree_glass_ladder,
    place_hex_read_merges_and_adcs,
    place_hex_write_dacs_and_dist,
    place_row_write_gating,
    place_vertical_addr_risers,
)
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction


def build_hex_memory_array(
    *,
    name: str,
    num_words: int,
    width: int,
    dual_read: bool,
    zero_reg: bool,
    num_decks: int | None = None,
) -> Module:
    """Build a 3D multi-deck 4-bit Hex RAM (``dual_read=False``) or RegisterFile (``dual_read=True``)."""
    if num_words < 2 or (num_words & (num_words - 1)) != 0:
        raise ValueError("num_words must be a power of two >= 2")
    if width < 1:
        raise ValueError("width must be at least 1")

    if num_decks is None:
        if dual_read:
            eff_decks = 2 if num_words >= 16 else 1
        else:
            if num_words >= 32:
                eff_decks = 4
            elif num_words >= 16:
                eff_decks = 2
            else:
                eff_decks = 1
    else:
        eff_decks = num_decks

    if eff_decks < 1 or (eff_decks & (eff_decks - 1)) != 0 or eff_decks > num_words:
        raise ValueError(f"Invalid num_decks={eff_decks} for num_words={num_words}")

    words_per_deck = num_words // eff_decks
    addr_bits = num_words.bit_length() - 1
    num_nibbles = (width + 3) // 4
    row_pitch = 6
    y_step = 12 if dual_read else 4
    cell_y_off = 4 if dual_read else 0

    base_dec_x = addr_bits * 6
    wdec_out_x = (base_dec_x + 2) if dual_read else base_dec_x
    col_x0 = wdec_out_x + 12
    z_bus_end = 6 + (words_per_deck - 1) * row_pitch + 5

    m = Module(name)

    # 1. Vertical 1x1 address risers on North edge of decoders (z = -2).
    if dual_read:
        raddr2_pos = place_vertical_addr_risers(
            m,
            addr_bits=addr_bits,
            num_decks=eff_decks,
            y_step=y_step,
            x_offset=0,
            y_base=2,
            dec_prefix="rdec2",
            net_prefix="raddr2_in",
        )
        waddr_pos = place_vertical_addr_risers(
            m,
            addr_bits=addr_bits,
            num_decks=eff_decks,
            y_step=y_step,
            x_offset=2,
            y_base=6,
            dec_prefix="wdec",
            net_prefix="waddr_in",
        )
        raddr1_pos = place_vertical_addr_risers(
            m,
            addr_bits=addr_bits,
            num_decks=eff_decks,
            y_step=y_step,
            x_offset=4,
            y_base=10,
            dec_prefix="rdec1",
            net_prefix="raddr1_in",
        )
    else:
        addr_pos = place_vertical_addr_risers(
            m,
            addr_bits=addr_bits,
            num_decks=eff_decks,
            y_step=y_step,
            x_offset=0,
            y_base=2,
            dec_prefix="dec",
            net_prefix="addr_in",
        )

    # 2. Glitch-free active-high rising-edge 20-gt write strobe + zero-torch vertical GLASS ladder.
    x_st = wdec_out_x + 6
    clk_pos, we_pos, _ = place_rising_edge_write_strobe(
        m,
        x0=x_st,
        z0=-6,
        clk_net="clk_in",
        we_net="we_in",
        out_strobe_net="w_strobe",
    )
    top_cell_y = (eff_decks - 1) * y_step + cell_y_off
    place_glitchfree_glass_ladder(m, x=x_st, z=1, y_top=top_cell_y, net="w_strobe")

    # 3. Decoders, active-high w_strobe spine, row gating, and 4-bit Hex cell rows per deck.
    for d in range(eff_decks):
        y_d = d * y_step
        y_c = y_d + cell_y_off
        fl_c = floor_for(y_c)
        fl_d = floor_for(y_d)
        row_vals = list(range(d * words_per_deck, (d + 1) * words_per_deck))

        if dual_read:
            m.place(
                build_decoder_slice(
                    addr_bits, row_vals, row_pitch=row_pitch, use_glass_floor=(d > 0), active_low=True
                ),
                at=(0, y_d, 0),
                name=f"rdec2_d{d}",
            )
            m.place(
                build_decoder_slice(
                    addr_bits, row_vals, row_pitch=row_pitch, use_glass_floor=True, active_low=True
                ),
                at=(2, y_d + 4, 0),
                name=f"wdec_d{d}",
            )
            m.place(
                build_decoder_slice(
                    addr_bits, row_vals, row_pitch=row_pitch, use_glass_floor=True, active_low=True
                ),
                at=(4, y_d + 8, 0),
                name=f"rdec1_d{d}",
            )
            wdec_prefix = f"wdec_d{d}"
        else:
            m.place(
                build_decoder_slice(
                    addr_bits, row_vals, row_pitch=row_pitch, use_glass_floor=(d > 0), active_low=True
                ),
                at=(0, y_d, 0),
                name=f"dec_d{d}",
            )
            wdec_prefix = f"dec_d{d}"

        st_d = f"w_st_d{d}"
        m.allow_net_coupling("w_strobe", st_d)
        m.set_block((x_st, y_c - 1, 2), fl_c, allow_shared_solid=True)
        m.set_block((x_st, y_c, 2), Block.repeater(Direction.SOUTH, delay=1), net=st_d)
        for zz in range(3, z_bus_end + 1):
            m.set_block((x_st, y_c - 1, zz), fl_c, allow_shared_solid=True)
            if zz >= 6 and (zz - 6) % row_pitch == 1:
                m.set_block((x_st, y_c, zz), Block.repeater(Direction.SOUTH, delay=1), net=st_d)
            else:
                m.set_block((x_st, y_c, zz), Block.dust(), net=st_d)

        for r_idx, word_idx in enumerate(row_vals):
            z_r = 6 + r_idx * row_pitch
            w_row_net = f"wrow_d{d}_r{r_idx}"
            nw_row_net = f"nwrow_d{d}_r{r_idx}"
            nr1_net = f"nr1_d{d}_r{r_idx}"
            nr2_net = f"nr2_d{d}_r{r_idx}" if dual_read else None

            if dual_read:
                r1_x0 = base_dec_x + 4
                m.allow_net_coupling(f"rdec1_d{d}.row_{r_idx}", nr1_net)
                m.set_block((r1_x0 + 1, y_d + 7, z_r), Block.solid(), net=nr1_net)
                m.set_block((r1_x0 + 1, y_d + 8, z_r), Block.dust(), net=nr1_net)
                m.set_block((r1_x0 + 2, y_d + 6, z_r), Block.solid(), net=nr1_net)
                m.set_block((r1_x0 + 2, y_d + 7, z_r), Block.dust(), net=nr1_net)
                for x in range(r1_x0 + 3, col_x0 - 1):
                    m.set_block((x, y_c + 1, z_r), Block.glass())
                    m.set_block((x, y_c + 2, z_r), Block.dust(), net=nr1_net)
                m.set_block((col_x0 - 1, y_c + 1, z_r), Block.glass())
                m.set_block(
                    (col_x0 - 1, y_c + 2, z_r),
                    Block.repeater(Direction.EAST, delay=1),
                    net=nr1_net,
                )

                assert nr2_net is not None
                m.allow_net_coupling(f"rdec2_d{d}.row_{r_idx}", nr2_net)
                # Run South along base_dec_x + 1 ONLY to z_r + 4 (keeping z_r + 5 AIR before next row z_r + 6),
                # then step East to base_dec_x + 3 and jog South to z_r + 5 on y_d + 1.
                for zz in range(z_r, z_r + 5):
                    m.set_block((base_dec_x + 1, y_d - 1, zz), fl_d, allow_shared_solid=True)
                    m.set_block((base_dec_x + 1, y_d, zz), Block.dust(), net=nr2_net)
                m.set_block((base_dec_x + 2, y_d - 1, z_r + 4), fl_d, allow_shared_solid=True)
                m.set_block((base_dec_x + 2, y_d, z_r + 4), Block.dust(), net=nr2_net)
                m.set_block((base_dec_x + 3, y_d - 1, z_r + 4), fl_d, allow_shared_solid=True)
                m.set_block((base_dec_x + 3, y_d, z_r + 4), Block.dust(), net=nr2_net)
                m.set_block((base_dec_x + 3, y_d, z_r + 5), Block.glass())
                m.set_block((base_dec_x + 3, y_d + 1, z_r + 5), Block.dust(), net=nr2_net)
                for x in range(base_dec_x + 4, col_x0 - 1):
                    m.set_block((x, y_d, z_r + 5), Block.glass())
                    if x == base_dec_x + 5:
                        m.set_block(
                            (x, y_d + 1, z_r + 5),
                            Block.repeater(Direction.EAST, delay=1),
                            net=nr2_net,
                        )
                    else:
                        m.set_block((x, y_d + 1, z_r + 5), Block.dust(), net=nr2_net)
                m.set_block((col_x0 - 1, y_d, z_r + 5), Block.glass())
                m.set_block(
                    (col_x0 - 1, y_d + 1, z_r + 5),
                    Block.repeater(Direction.EAST, delay=1),
                    net=nr2_net,
                )
            else:
                m.allow_net_coupling(f"dec_d{d}.row_{r_idx}", nr1_net)
                m.allow_net_coupling(f"wsel_d{d}_r{r_idx}", nr1_net)
                m.set_block((wdec_out_x + 2, y_c, z_r), Block.glass())
                m.set_block((wdec_out_x + 2, y_c + 1, z_r), Block.dust(), net=nr1_net)
                m.set_block((wdec_out_x + 3, y_c + 1, z_r), Block.glass())
                m.set_block((wdec_out_x + 3, y_c + 2, z_r), Block.dust(), net=nr1_net)
                for x in range(wdec_out_x + 4, col_x0 - 1):
                    m.set_block((x, y_c + 1, z_r), Block.glass())
                    m.set_block((x, y_c + 2, z_r), Block.dust(), net=nr1_net)
                m.set_block((col_x0 - 1, y_c + 1, z_r), Block.glass())
                m.set_block(
                    (col_x0 - 1, y_c + 2, z_r),
                    Block.repeater(Direction.EAST, delay=1),
                    net=nr1_net,
                )

            place_row_write_gating(
                m,
                deck=d,
                r_idx=r_idx,
                wdec_out_x=wdec_out_x,
                col_x0=col_x0,
                y_c=y_c,
                z_r=z_r,
                hardwired_zero=(zero_reg and word_idx == 0),
                wdec_out_net=f"{wdec_prefix}.row_{r_idx}",
                strobe_net=st_d,
                w_row_net=w_row_net,
                nw_row_net=nw_row_net,
            )

            place_hex_cell_row(
                m,
                deck=d,
                row_idx=r_idx,
                y_d=y_d,
                z_r=z_r,
                col_x0=col_x0,
                num_nibbles=num_nibbles,
                dual_read=dual_read,
                w_row_net=w_row_net,
                nw_row_net=nw_row_net,
                nr1_net=nr1_net,
                nr2_net=nr2_net,
            )

    # 4. North binary wdata -> top-deck 4-bit DACs -> lossless vertical write distribution.
    wdata_positions = place_hex_write_dacs_and_dist(
        m,
        col_x0=col_x0,
        num_nibbles=num_nibbles,
        width=width,
        eff_decks=eff_decks,
        y_step=y_step,
        cell_y_off=cell_y_off,
    )

    # 5. South lossless vertical analog merge shafts -> 4-bit SAR ADCs aligned to col_pitch = 2.
    rdata1_positions, rdata2_positions = place_hex_read_merges_and_adcs(
        m,
        col_x0=col_x0,
        num_nibbles=num_nibbles,
        width=width,
        eff_decks=eff_decks,
        y_step=y_step,
        cell_y_off=cell_y_off,
        z_bus_end=z_bus_end,
        dual_read=dual_read,
    )

    # 6. Register module external binary ports.
    m.add_port("clk", clk_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("we", we_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("wdata", wdata_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    if dual_read:
        m.add_bus("waddr", waddr_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
        m.add_bus("raddr1", raddr1_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
        m.add_bus("raddr2", raddr2_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
        m.add_bus("rdata1", rdata1_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
        m.add_bus("rdata2", rdata2_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    else:
        m.add_bus("addr", addr_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
        m.add_bus("rdata", rdata1_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


def build_hex_ram(
    num_words: int,
    width: int,
    *,
    num_decks: int | None = None,
) -> Module:
    """Build a compact 3D multi-deck 4-bit Hex static RAM with binary ``col_pitch = 2`` ports."""
    return build_hex_memory_array(
        name=f"hex_ram_{num_words}x{width}",
        num_words=num_words,
        width=width,
        dual_read=False,
        zero_reg=False,
        num_decks=num_decks,
    )


def build_hex_regfile(
    num_regs: int,
    width: int,
    *,
    zero_reg: bool = True,
    num_decks: int | None = None,
) -> Module:
    """Build a compact 3D multi-deck 4-bit Hex Dual-Read RegisterFile with binary ``col_pitch = 2`` ports."""
    return build_hex_memory_array(
        name=f"hex_rf_{num_regs}x{width}",
        num_words=num_regs,
        width=width,
        dual_read=True,
        zero_reg=zero_reg,
        num_decks=num_decks,
    )


__all__ = [
    "build_hex_memory_array",
    "build_hex_ram",
    "build_hex_regfile",
]
