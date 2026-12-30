"""Diode-matrix Read-Only Memory (ROM) builder with 3D multi-deck vertical stacking."""

from __future__ import annotations

from circuits.lib.legacy.layout import LayoutConfig, resolve_layout
from circuits.lib.legacy.memory.decoder_slice import build_decoder_slice
from circuits.lib.legacy.memory.merge_shaft import build_inline_staircase_merge
from circuits.lib.legacy.mux import build_decoder
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction, Vec3


def _build_flat_rom(
    padded: list[int],
    num_words: int,
    width: int,
    *,
    col_pitch: int,
) -> Module:
    """Single-deck flat diode-matrix ROM (used for small ROMs or spacious mode)."""
    addr_bits = num_words.bit_length() - 1
    row_pitch = 4
    m = Module(f"rom_{num_words}x{width}b")

    dec = build_decoder(addr_bits, row_pitch=row_pitch)
    dec_bounds = dec.bounds()
    assert dec_bounds is not None
    dec_w = dec_bounds[1].x

    dec_inst = m.place(dec, at=(0, 0, 0), name="dec")
    dec_outs = dec_inst.bus_positions("out")

    col_x0 = dec_w + 8
    last_col_x = col_x0 + (width - 1) * col_pitch
    bus_start_z = dec_outs[0].z
    bus_end_z = dec_outs[-1].z + 2

    bit_xs = {col_x0 + b * col_pitch for b in range(width)}
    for w in range(num_words):
        z_row = dec_outs[w].z
        nsel_net = f"nsel_{w}"

        m.fill((dec_w + 1, -1, z_row), (dec_w + 2, -1, z_row), Block.solid(), allow_shared_solid=True)
        m.set_block((dec_w + 1, 0, z_row), Block.target(), net=f"dec.out_{w}")
        m.set_block((dec_w + 2, 0, z_row), Block.torch(Direction.WEST), net=nsel_net)
        m.set_block((dec_w + 2, 1, z_row), Block.solid(), net=nsel_net)
        m.set_block((dec_w + 2, 2, z_row), Block.dust(), net=nsel_net)
        m.set_block((dec_w + 3, 1, z_row), Block.solid(), net=nsel_net)
        m.set_block((dec_w + 3, 2, z_row), Block.repeater(Direction.EAST, delay=1), net=nsel_net)

        dist = 0
        for x in range(dec_w + 4, last_col_x + 1):
            m.set_block((x, 1, z_row), Block.solid(), net=nsel_net)
            if x not in bit_xs and dist >= 9 and x < last_col_x:
                m.set_block((x, 2, z_row), Block.repeater(Direction.EAST, delay=1), net=nsel_net)
                dist = 0
            else:
                m.set_block((x, 2, z_row), Block.dust(), net=nsel_net)
                dist += 1

    torch_zs = {dec_outs[w].z + 1 for w in range(num_words)}
    data_positions: list[Vec3] = []

    for b in range(width):
        x_b = col_x0 + b * col_pitch
        bus_net = f"bit_{b}"

        dist = 0
        for z in range(bus_start_z, bus_end_z + 1):
            m.set_block((x_b, -1, z), Block.solid(), allow_shared_solid=True)
            if z not in torch_zs and dist >= 9 and z < bus_end_z:
                m.set_block((x_b, 0, z), Block.repeater(Direction.SOUTH, delay=1), net=bus_net)
                dist = 0
            else:
                m.set_block((x_b, 0, z), Block.dust(), net=bus_net)
                dist += 1
        data_positions.append(Vec3(x_b, 0, bus_end_z))

        for w in range(num_words):
            if (padded[w] >> b) & 1:
                z_row = dec_outs[w].z
                m.set_block((x_b, 1, z_row + 1), Block.torch(Direction.NORTH), net=bus_net)

    m.add_bus("addr", dec_inst.bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("data", data_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


def _build_stacked_3d_rom(
    padded: list[int],
    num_words: int,
    width: int,
    *,
    col_pitch: int,
    num_decks: int,
) -> Module:
    """Build a 3D multi-deck vertically stacked ROM (``y_step = 4`` per deck)."""
    addr_bits = num_words.bit_length() - 1
    words_per_deck = num_words // num_decks
    row_pitch = 4
    y_step = 4
    m = Module(f"rom3d_{num_words}x{width}b_d{num_decks}")

    dec_w = addr_bits * 6 + 2
    col_x0 = dec_w + 8
    last_col_x = col_x0 + (width - 1) * col_pitch
    bit_xs = {col_x0 + b * col_pitch for b in range(width)}

    # 1. North vertical 1x1 non-inverting address risers at z = -2 feeding all decks at y = 4*d + 2.
    addr_positions: list[Vec3] = []
    top_addr_y = (num_decks - 1) * y_step + 2
    for k in range(addr_bits):
        xk = 6 * k
        anet = f"addr_in_{k}"
        m.set_block((xk, 1, -3), Block.solid(), allow_shared_solid=True)
        m.set_block((xk, 2, -3), Block.repeater(Direction.SOUTH, delay=1), net=anet)
        m.set_block((xk, 1, -2), Block.solid(), allow_shared_solid=True)
        m.set_block((xk, 2, -2), Block.solid(), net=anet)
        for yt in range(3, top_addr_y, 2):
            m.set_block((xk, yt, -2), Block.torch(Direction.DOWN), net=anet)
            m.set_block((xk, yt + 1, -2), Block.solid(), net=anet)
        for d in range(num_decks):
            yd = d * y_step + 2
            m.set_block((xk, yd - 1, -1), Block.glass())
            m.set_block((xk, yd, -1), Block.repeater(Direction.SOUTH, delay=1), net=anet)
            m.allow_net_coupling(anet, f"dec_d{d}.addr_t_{k}")
        addr_positions.append(Vec3(xk, 2, -3))

    # 2. Place D vertically stacked ROM decks at y_d = 4 * d.
    z_first_row = 6
    z_last_row = 6 + (words_per_deck - 1) * row_pitch
    z_bit_end = z_last_row + 2
    torch_zs = {6 + r * row_pitch + 1 for r in range(words_per_deck)}

    for d in range(num_decks):
        yd = d * y_step
        row_vals = [d * words_per_deck + r for r in range(words_per_deck)]
        dec_sub = build_decoder_slice(
            addr_bits, row_vals, row_pitch=row_pitch, use_glass_floor=(d > 0)
        )
        m.place(dec_sub, at=(0, yd, 0), name=f"dec_d{d}")
        floor_blk = Block.solid() if d == 0 else Block.glass()

        for r, w in enumerate(row_vals):
            z_row = 6 + r * row_pitch
            nsel_net = f"nsel_{d}_{r}"
            m.set_block((dec_w + 1, yd - 1, z_row), floor_blk, allow_shared_solid=True)
            m.set_block((dec_w + 2, yd - 1, z_row), floor_blk, allow_shared_solid=True)
            m.set_block((dec_w + 1, yd, z_row), Block.target(), net=f"dec_d{d}.out_{r}")
            m.set_block((dec_w + 2, yd, z_row), Block.torch(Direction.WEST), net=nsel_net)
            m.set_block((dec_w + 2, yd + 1, z_row), Block.solid(), net=nsel_net)
            m.set_block((dec_w + 2, yd + 2, z_row), Block.dust(), net=nsel_net)
            m.set_block((dec_w + 3, yd + 1, z_row), Block.solid(), net=nsel_net)
            m.set_block(
                (dec_w + 3, yd + 2, z_row),
                Block.repeater(Direction.EAST, delay=1),
                net=nsel_net,
            )

            dist = 0
            for x in range(dec_w + 4, last_col_x + 1):
                m.set_block((x, yd + 1, z_row), Block.solid(), net=nsel_net)
                if x not in bit_xs and dist >= 9 and x < last_col_x:
                    m.set_block(
                        (x, yd + 2, z_row),
                        Block.repeater(Direction.EAST, delay=1),
                        net=nsel_net,
                    )
                    dist = 0
                else:
                    m.set_block((x, yd + 2, z_row), Block.dust(), net=nsel_net)
                    dist += 1

        for b in range(width):
            x_b = col_x0 + b * col_pitch
            d_net = f"dbit_{d}_{b}"
            dist = 0
            for z in range(z_first_row, z_bit_end + 1):
                m.set_block((x_b, yd - 1, z), floor_blk, allow_shared_solid=True)
                if z not in torch_zs and dist >= 9 and z < z_bit_end:
                    m.set_block((x_b, yd, z), Block.repeater(Direction.SOUTH, delay=1), net=d_net)
                    dist = 0
                else:
                    m.set_block((x_b, yd, z), Block.dust(), net=d_net)
                    dist += 1
            for r, w in enumerate(row_vals):
                if (padded[w] >> b) & 1:
                    z_row = 6 + r * row_pitch
                    m.set_block((x_b, yd + 1, z_row + 1), Block.torch(Direction.NORTH), net=d_net)

    # 3. South 1-wide vertical downward wired-OR staircase merging all D decks down to y = 0.
    data_positions: list[Vec3] = []
    for b in range(width):
        x_b = col_x0 + b * col_pitch
        data_positions.append(
            build_inline_staircase_merge(
                m,
                x_col=x_b,
                num_decks=num_decks,
                y_step=y_step,
                y_exit=0,
                z_bit_end=z_bit_end,
                deck_net_fn=lambda d, bit=b: f"dbit_{d}_{bit}",
                out_net=f"bit_{b}",
            )
        )

    m.add_bus("addr", addr_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("data", data_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


def build_rom(
    words: list[int] | tuple[int, ...],
    width: int,
    *,
    col_pitch: int = 3,
    num_decks: int | None = None,
    layout: LayoutConfig | str | None = None,
) -> Module:
    """Build a diode-matrix Read-Only Memory (ROM) storing ``words``.

    In compact mode, ROMs with at least 16 words stack vertically into multiple 4-tall
    decks (2 decks for 16 words, 4 decks for 32..64 words, 8 decks for >= 128 words).
    """
    if not words:
        raise ValueError("ROM must contain at least one word")
    if width < 1:
        raise ValueError("width must be at least 1")
    if col_pitch < 3:
        raise ValueError("col_pitch must be at least 3")

    num_words = 2
    while num_words < len(words):
        num_words <<= 1
    padded = list(words) + [0] * (num_words - len(words))
    mask = (1 << width) - 1
    for idx, val in enumerate(padded):
        if val < 0 or val > mask:
            raise ValueError(f"ROM word[{idx}]={val} out of range for width={width}")

    cfg = resolve_layout(layout)
    if num_decks is None:
        if cfg.alu_unified_core and num_words >= 128:
            eff_decks = 8
        elif cfg.alu_unified_core and num_words >= 32:
            eff_decks = 4
        elif cfg.alu_unified_core and num_words >= 16:
            eff_decks = 2
        else:
            eff_decks = 1
    else:
        eff_decks = num_decks

    if eff_decks <= 1 or num_words < eff_decks * 2 or (eff_decks & (eff_decks - 1)) != 0:
        return _build_flat_rom(padded, num_words, width, col_pitch=col_pitch)
    return _build_stacked_3d_rom(padded, num_words, width, col_pitch=col_pitch, num_decks=eff_decks)
