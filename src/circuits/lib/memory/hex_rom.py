"""Multi-deck 4-bit Hex (Signal Strength 0..15) barrel ROM with binary ADC outputs."""

from __future__ import annotations

from circuits.lib.memory.decoder_slice import build_decoder_slice
from circuits.lib.memory.hex_codec import build_hex_adc4, place_analog_down_step_4
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _floor_for(y: int) -> Block:
    return Block.solid() if y <= 0 else Block.glass()


def build_hex_rom(
    words: list[int] | tuple[int, ...],
    width: int,
    *,
    num_decks: int | None = None,
    align_pitch_2: bool = True,
) -> Module:
    """Build a multi-deck 4-bit Hex barrel ROM exposing standard binary ``addr`` and ``data``.

    Each 4-bit nibble is stored in a single ``SIGNAL_SOURCE`` (exported as ``minecraft:barrel``)
    gated by an active-low decoded row signal into a zero-attenuation comparator read bus.
    Decks stack vertically at ``y_step = 4`` and merge losslessly down to ``y = 0`` via
    ``place_analog_down_step_4``, then convert back to pure binary via shared 4-bit SAR ADCs.

    Parameters
    ----------
    words : list[int] | tuple[int, ...]
        Power-of-two (>= 2) list of unsigned word values.
    width : int
        Bit width of each word (>= 1).
    num_decks : int | None
        Vertical deck count (power of two). Auto-selected when ``None``.
    align_pitch_2 : bool
        When ``True`` (default), spaces nibble columns at ``x_pitch = 8`` so all binary
        ``data[0..width-1]`` outputs emerge flat on ``y = 0`` at uniform ``col_pitch = 2``.
        When ``False``, packs nibbles tightly at ``x_pitch = 4`` with two-tier staggered ADCs.
    """
    num_words = len(words)
    if num_words < 2 or (num_words & (num_words - 1)) != 0:
        raise ValueError("Hex ROM size must be a power of two >= 2")
    if width < 1:
        raise ValueError("Hex ROM width must be at least 1")

    if num_decks is None:
        if num_words >= 32:
            eff_decks = 4
        elif num_words >= 8:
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
    row_pitch = 3
    y_step = 4
    nibble_pitch = 8 if align_pitch_2 else 4

    m = Module(f"hex_rom_{num_words}x{width}")

    # 1. Vertical 1x1 non-inverting address risers at z = -2 feeding every deck's decoder.
    addr_positions: list[Vec3] = []
    top_addr_y = (eff_decks - 1) * y_step + 2
    for k in range(addr_bits):
        xk = 6 * k
        anet = f"addr_in_{k}"
        m.set_block((xk, 1, -3), Block.solid(), allow_shared_solid=True)
        m.set_block((xk, 2, -3), Block.repeater(Direction.SOUTH, delay=1), net=anet)
        m.set_block((xk, 2, -2), Block.solid(), net=anet)
        for yt in range(3, top_addr_y, 2):
            m.set_block((xk, yt, -2), Block.torch(Direction.DOWN), net=anet)
            m.set_block((xk, yt + 1, -2), Block.solid(), net=anet)
        for d in range(eff_decks):
            yd = d * y_step + 2
            m.set_block((xk, yd - 1, -1), Block.glass())
            m.set_block((xk, yd, -1), Block.repeater(Direction.SOUTH, delay=1), net=anet)
            m.allow_net_coupling(anet, f"dec_d{d}.addr_t_{k}")
        addr_positions.append(Vec3(xk, 2, -3))

    dec_out_x = addr_bits * 6
    col_x0 = dec_out_x + 4
    z_bus_end = 6 + (words_per_deck - 1) * row_pitch

    # 2. Place stacked active-low decoders and 3x4x3 Hex barrel ROM cells on each deck.
    for d in range(eff_decks):
        y_d = d * y_step
        row_vals = list(range(d * words_per_deck, (d + 1) * words_per_deck))
        dec_slice = build_decoder_slice(
            addr_bits,
            row_vals,
            row_pitch=row_pitch,
            use_glass_floor=(d > 0),
            active_low=True,
        )
        m.place(dec_slice, at=(0, y_d, 0), name=f"dec_d{d}")

        floor_d = _floor_for(y_d)

        # Build each row's ~row_sel rail along y_d + 1 (hopping over read buses at y_d + 2)
        # and each nibble's gated barrel + comparator read bus on y_d.
        for r_idx, word_idx in enumerate(row_vals):
            z_row = 6 + r_idx * row_pitch
            z_cell = z_row - 2
            rnet = f"nsel_d{d}_r{r_idx}"
            word_val = words[word_idx]

            # Step ~row_sel from decoder output (dec_out_x, y_d, z_row) up to y_d + 1.
            m.allow_net_coupling(f"dec_d{d}.row_{r_idx}", rnet)
            m.set_block((dec_out_x + 1, y_d - 1, z_row), floor_d, allow_shared_solid=True)
            m.set_block((dec_out_x + 1, y_d, z_row), Block.dust(), net=rnet)
            m.set_block((dec_out_x + 2, y_d, z_row), Block.glass())
            m.set_block((dec_out_x + 2, y_d + 1, z_row), Block.dust(), net=rnet)
            m.set_block((dec_out_x + 3, y_d, z_row), Block.glass())
            m.set_block(
                (dec_out_x + 3, y_d + 1, z_row),
                Block.repeater(Direction.EAST, delay=1),
                net=rnet,
            )

            dust_run = 0
            for n in range(num_nibbles):
                x_c = col_x0 + n * nibble_pitch
                nib_val = (word_val >> (4 * n)) & 0xF
                cnet = f"col_d{d}_n{n}"
                bref = f"bar_d{d}_r{r_idx}_n{n}"
                gnet = f"gate_d{d}_r{r_idx}_n{n}"

                # Nibble cell at z_cell .. z_cell + 2 (= z_row):
                # z_cell + 0: barrel(nib_val) -> COMP(EAST, SUBTRACT) -> SOLID(read bus OR-node)
                # Using SUBTRACT ensures unselected side=15 forces output=0 even when nib_val=15.
                m.set_block((x_c, y_d - 1, z_cell), floor_d, allow_shared_solid=True)
                m.set_block((x_c, y_d, z_cell), Block.signal_source(nib_val), net=bref)
                m.set_block((x_c + 1, y_d - 1, z_cell), floor_d, allow_shared_solid=True)
                m.set_block(
                    (x_c + 1, y_d, z_cell),
                    Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
                    net=gnet,
                )
                m.allow_net_coupling(bref, gnet)
                m.allow_net_coupling(rnet, gnet)
                m.set_block((x_c + 2, y_d, z_cell), Block.solid(), net=cnet)
                m.allow_net_coupling(gnet, cnet)

                # z_cell + 1: REPEATER(NORTH) gating comparator side; COMP(SOUTH) read bus
                m.set_block((x_c + 1, y_d - 1, z_cell + 1), floor_d, allow_shared_solid=True)
                m.set_block(
                    (x_c + 1, y_d, z_cell + 1),
                    Block.repeater(Direction.NORTH, delay=1),
                    net=rnet,
                )
                m.set_block((x_c + 2, y_d - 1, z_cell + 1), floor_d, allow_shared_solid=True)
                m.set_block(
                    (x_c + 2, y_d, z_cell + 1),
                    Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
                    net=cnet,
                )

                # z_cell + 2 (= z_row): ~row_sel line on y_d + 1 feeding SOLID(x_c+1, y_d, z_row),
                # hopping over read bus COMP(SOUTH) at (x_c+2, y_d, z_row) via SOLID(y_d+1) + DUST(y_d+2).
                m.set_block((x_c, y_d, z_row), Block.glass())
                if dust_run >= 8:
                    m.set_block(
                        (x_c, y_d + 1, z_row),
                        Block.repeater(Direction.EAST, delay=1),
                        net=rnet,
                    )
                    dust_run = 0
                else:
                    m.set_block((x_c, y_d + 1, z_row), Block.dust(), net=rnet)
                    dust_run += 1

                m.set_block((x_c + 1, y_d - 1, z_row), floor_d, allow_shared_solid=True)
                m.set_block((x_c + 1, y_d, z_row), Block.solid(), net=rnet)
                m.set_block((x_c + 1, y_d + 1, z_row), Block.dust(), net=rnet)
                dust_run += 1

                m.set_block((x_c + 2, y_d - 1, z_row), floor_d, allow_shared_solid=True)
                m.set_block(
                    (x_c + 2, y_d, z_row),
                    Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
                    net=cnet,
                )

                if n < num_nibbles - 1:
                    # Hop ~row_sel over read bus at x_c + 2 and continue across gap to next nibble.
                    m.set_block((x_c + 2, y_d + 1, z_row), Block.solid(), net=rnet)
                    m.set_block((x_c + 2, y_d + 2, z_row), Block.dust(), net=rnet)
                    dust_run += 2
                    for xg in range(x_c + 3, x_c + nibble_pitch):
                        m.set_block((xg, y_d, z_row), Block.glass())
                        if dust_run >= 9 and xg < x_c + nibble_pitch - 1:
                            m.set_block(
                                (xg, y_d + 1, z_row),
                                Block.repeater(Direction.EAST, delay=1),
                                net=rnet,
                            )
                            dust_run = 0
                        else:
                            m.set_block((xg, y_d + 1, z_row), Block.dust(), net=rnet)
                            dust_run += 1

    # 3. Lossless vertical analog merge shaft per nibble column at z_bus_end + 1 .. +5.
    adc_unit = build_hex_adc4()
    data_positions: list[Vec3] = []

    for n in range(num_nibbles):
        x_c = col_x0 + n * nibble_pitch
        mnet = f"merge_n{n}"

        for d in range(eff_decks - 1, -1, -1):
            y_d = d * y_step
            floor_d = _floor_for(y_d)
            m.allow_net_coupling(f"col_d{d}_n{n}", mnet)
            m.set_block((x_c + 2, y_d, z_bus_end + 1), Block.solid(), net=mnet)
            if d > 0:
                m.set_block((x_c + 1, y_d - 1, z_bus_end + 1), floor_d, allow_shared_solid=True)
                m.set_block(
                    (x_c + 1, y_d, z_bus_end + 1),
                    Block.comparator(Direction.WEST, ComparatorMode.COMPARE),
                    net=mnet,
                )
                m.set_block((x_c, y_d, z_bus_end + 1), Block.solid(), net=mnet)
                place_analog_down_step_4(m, x0=x_c, y_top=y_d, z0=z_bus_end + 2, net=mnet)

        # 4. Route merged 0..15 nibble into 4-bit SAR ADC.
        tier = 0 if align_pitch_2 else (n % 2)
        if tier == 0:
            if eff_decks > 1:
                m.set_block((x_c + 1, -1, z_bus_end + 1), Block.solid(), allow_shared_solid=True)
                m.set_block(
                    (x_c + 1, 0, z_bus_end + 1),
                    Block.comparator(Direction.WEST, ComparatorMode.COMPARE),
                    net=mnet,
                )
                m.set_block((x_c, 0, z_bus_end + 1), Block.solid(), net=mnet)
                for zz in range(z_bus_end + 2, z_bus_end + 6):
                    m.set_block((x_c, -1, zz), Block.solid(), allow_shared_solid=True)
                    m.set_block(
                        (x_c, 0, zz),
                        Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
                        net=mnet,
                    )
                ai = m.place(adc_unit, at=(x_c - 3, 0, z_bus_end + 6), name=f"adc_n{n}")
            else:
                ai = m.place(adc_unit, at=(x_c - 1, 0, z_bus_end + 2), name=f"adc_n{n}")
        else:
            # Drop odd nibble losslessly from y=0 -> y=-4 so 7-wide ADC fits under even ADCs at pitch 4.
            m.set_block((x_c + 1, -1, z_bus_end + 1), Block.solid(), allow_shared_solid=True)
            m.set_block(
                (x_c + 1, 0, z_bus_end + 1),
                Block.comparator(Direction.WEST, ComparatorMode.COMPARE),
                net=mnet,
            )
            m.set_block((x_c, 0, z_bus_end + 1), Block.solid(), net=mnet)
            place_analog_down_step_4(m, x0=x_c, y_top=0, z0=z_bus_end + 2, net=mnet)
            m.set_block((x_c + 2, -4, z_bus_end + 1), Block.solid(), net=mnet)
            m.set_block((x_c + 1, -5, z_bus_end + 1), Block.solid(), allow_shared_solid=True)
            m.set_block(
                (x_c + 1, -4, z_bus_end + 1),
                Block.comparator(Direction.WEST, ComparatorMode.COMPARE),
                net=mnet,
            )
            m.set_block((x_c, -4, z_bus_end + 1), Block.solid(), net=mnet)
            for zz in range(z_bus_end + 2, z_bus_end + 6):
                m.set_block((x_c, -5, zz), Block.solid(), allow_shared_solid=True)
                m.set_block(
                    (x_c, -4, zz),
                    Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
                    net=mnet,
                )
            ai = m.place(adc_unit, at=(x_c - 3, -4, z_bus_end + 6), name=f"adc_n{n}")

        m.allow_net_coupling(mnet, f"adc_n{n}.s3")
        q_bus = ai.bus("q").positions
        for b in range(4):
            if 4 * n + b < width:
                data_positions.append(q_bus[b])

    m.add_bus("addr", addr_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("data", data_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


__all__ = ["build_hex_rom"]
