"""Ultra-dense 3D vertical-stack binary ROM (``col_pitch = 2``) with ``tile_blades_z`` banking.

Architecture (100% pure deterministic Redstone subset: no pistons, no observers):
- Words stack vertically at ``y_pitch = 2`` inside a razor-thin ``D = 6`` (``z = -1..4``)
  blade using an ``x_pitch = 1`` vertical torch-tower NOR decoder on ``x < 0``.
- Data bits pack at ``col_pitch = 2`` (``xb = 2 * bit``, directly pitch-matched to
  ``sliced_alu``, ``control_v2``, and ``immgen_v2``!) using a 1-wide Z-zigzag ``GLASS``
  diode ladder (``z = 3`` on ``y_w``, ``z = 4`` on ``y_w + 1``) with strictly 1-wide
  loop-free 4-layer refresh slices.
- Each stored ``1`` bit places a 2-block ``TARGET(z=1) + TORCH(NORTH)(z=2)`` cell (air
  when ``0``). Multi-bank ROMs (``banks >= 2``) tile heterogeneous per-bank blades along Z
  using the generic ``rsceda.hdl.tile_blades_z`` primitive.
"""

from __future__ import annotations

from typing import Sequence

from rsceda.hdl.blade_tiler import tile_blades_z
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction, Vec3


def _place_rom_refresh_slice(
    m: Module,
    *,
    width: int,
    y_ref: int,
    x_dec0: int,
    total_dec_bits: int,
) -> None:
    """Insert a strictly 1-wide 4-layer (``y_ref .. y_ref + 3``) loop-free refresh slice."""
    for k in range(total_dec_bits):
        xk = x_dec0 + k
        for zt, net in ((0, f"addr_t_{k}"), (4, f"addr_c_{k}")):
            m.set_block((xk, y_ref, zt), Block.solid(), net=net)
            m.set_block((xk, y_ref + 1, zt), Block.torch(Direction.DOWN), net=net)
            m.set_block((xk, y_ref + 2, zt), Block.solid(), net=net)
            m.set_block((xk, y_ref + 3, zt), Block.torch(Direction.DOWN), net=net)

    for bit in range(width):
        xb = 2 * bit
        rnet = f"rbus_{bit}"

        # Strictly 1-wide (constant x = xb) loop-free refresh inside z = 1..4 across y_ref..y_ref+3:
        # (xb, y_ref, 3) DUST [climbed from (xb, y_ref-1, 4)] -> (xb, y_ref, 2) REP(N)
        # -> (xb, y_ref, 1) SOLID [15] -> (xb, y_ref+1, 1) DUST [15]
        # -> climbs South over REP(N) onto (xb, y_ref+2, 2) DUST [14] -> (xb, y_ref+2, 3) DUST [13]
        # -> climbs South onto (xb, y_ref+3, 4) DUST [12] -> next word climbs to (xb, y_ref+4, 3) [11]!
        m.set_block((xb, y_ref - 1, 3), Block.glass(), allow_overwrite=True)
        m.set_block((xb, y_ref, 3), Block.dust(), net=rnet)
        m.set_block((xb, y_ref - 1, 2), Block.glass())
        m.set_block((xb, y_ref, 2), Block.repeater(Direction.NORTH, delay=1), net=rnet)
        m.set_block((xb, y_ref, 1), Block.solid(), net=rnet)
        m.set_block((xb, y_ref + 1, 1), Block.dust(), net=rnet)
        m.set_block((xb, y_ref + 1, 2), Block.glass())
        m.set_block((xb, y_ref + 2, 2), Block.dust(), net=rnet)
        m.set_block((xb, y_ref + 1, 3), Block.glass())
        m.set_block((xb, y_ref + 2, 3), Block.dust(), net=rnet)
        m.set_block((xb, y_ref + 2, 4), Block.glass())
        m.set_block((xb, y_ref + 3, 4), Block.dust(), net=rnet)


def _place_rom_word_layer(
    m: Module,
    *,
    w: int,
    match_code: int,
    word_val: int,
    y_w: int,
    polarity: int,
    width: int,
    x_dec0: int,
    total_dec_bits: int,
    is_top_word: bool,
) -> None:
    """Place one ``col_pitch = 2`` ROM word slice on ``y_w .. y_w + 1``."""
    sel_net = f"nsel_{w}"

    # 1. Flush x_pitch = 1 vertical torch-tower NOR decoder at x = x_dec0 .. -3, z = 0..4.
    for k in range(total_dec_bits):
        xk = x_dec0 + k
        t_net = f"addr_t_{k}"
        c_net = f"addr_c_{k}"
        m.set_block((xk, y_w, 0), Block.solid(), net=t_net)
        m.set_block((xk, y_w, 4), Block.solid(), net=c_net)
        if not is_top_word:
            m.set_block((xk, y_w + 1, 0), Block.torch(Direction.DOWN), net=t_net)
            m.set_block((xk, y_w + 1, 4), Block.torch(Direction.DOWN), net=c_net)

        bit_val = (match_code >> k) & 1
        if bit_val == polarity:
            m.set_block((xk, y_w - 1, 1), Block.glass())
            m.set_block((xk, y_w, 1), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
            m.allow_net_coupling(t_net, sel_net)
        else:
            m.set_block((xk, y_w - 1, 3), Block.glass())
            m.set_block((xk, y_w, 3), Block.repeater(Direction.NORTH, delay=1), net=c_net)
            m.allow_net_coupling(c_net, sel_net)

    for xx in range(x_dec0, -1):
        if xx == -1:
            continue
        m.set_block((xx, y_w - 1, 2), Block.glass())
        m.set_block((xx, y_w, 2), Block.dust(), net=sel_net)
    m.set_block((-2, y_w - 1, 1), Block.glass())
    m.set_block((-2, y_w, 1), Block.repeater(Direction.NORTH, delay=1), net=sel_net)
    m.set_block((-2, y_w, 0), Block.solid(), net=sel_net)
    m.set_block((-1, y_w - 1, 0), Block.glass())
    m.set_block((-1, y_w, 0), Block.repeater(Direction.EAST, delay=1), net=sel_net)

    # 2. ~sel_w horizontal rail along z = 0 (REP(E) on odd gap columns) + TARGET/TORCH cells + Z-zigzag R_bus.
    max_x = 2 * width - 2
    dist = 0
    for xx in range(0, max_x + 1):
        m.set_block((xx, y_w - 1, 0), Block.glass())
        if xx % 2 == 1 and dist >= 10 and xx < max_x:
            m.set_block((xx, y_w, 0), Block.repeater(Direction.EAST, delay=1), net=sel_net)
            dist = 0
        else:
            m.set_block((xx, y_w, 0), Block.dust(), net=sel_net)
            dist += 1

    for bit in range(width):
        xb = 2 * bit
        rnet = f"rbus_{bit}"

        if (word_val >> bit) & 1:
            m.set_block((xb, y_w, 1), Block.target(), net=sel_net)
            m.set_block((xb, y_w, 2), Block.torch(Direction.NORTH), net=rnet)
            m.allow_net_coupling(sel_net, rnet)

        m.set_block((xb, y_w - 1, 3), Block.glass())
        m.set_block((xb, y_w, 3), Block.dust(), net=rnet)
        if not is_top_word:
            m.set_block((xb, y_w, 4), Block.glass())
            m.set_block((xb, y_w + 1, 4), Block.dust(), net=rnet)


def _build_dense_binary_rom_blade(
    words: Sequence[int],
    width: int,
    *,
    has_enable: bool = False,
    name: str | None = None,
) -> Module:
    num_words = len(words)
    addr_bits = num_words.bit_length() - 1
    total_dec_bits = addr_bits + (1 if has_enable else 0)
    if total_dec_bits > 12:
        raise ValueError("Up to 4096 words supported per vertical ROM blade")
    x_dec0 = -2 - total_dec_bits

    m = Module(name or f"dense_bin_rom_{num_words}x{width}")

    # 1. Base address (and optional bank-enable) input stage on y = 0..1 (z = -1..4).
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
        m.set_block((xk, 1, 1), Block.torch(Direction.NORTH), net=c_net)
        for zz in (2, 3):
            m.set_block((xk, 0, zz), Block.solid(), allow_shared_solid=True)
            m.set_block((xk, 1, zz), Block.repeater(Direction.SOUTH, delay=1), net=c_net)
        m.set_block((xk, 1, 4), Block.solid(), net=c_net)
        m.set_block((xk, 2, 4), Block.torch(Direction.DOWN), net=c_net)
        dec_positions.append(Vec3(xk, 1, -1))

    en_pos = dec_positions[0] if has_enable else None
    addr_positions = dec_positions[1:] if has_enable else dec_positions

    # 2. Vertical word stack at y_pitch = 2 with 4-layer 1-wide R_bus refresh slices.
    #    Word 0 starts at strength 15 -> 7 words drop 15 -> 1; after refresh (strength 11 at next word)
    #    every 5 words drop 11 -> 1.
    y_cur = 3
    words_since_ref = 0
    ref_limit = 7
    y_top_word = 3
    for w, word_val in enumerate(words):
        if words_since_ref == ref_limit:
            _place_rom_refresh_slice(
                m,
                width=width,
                y_ref=y_cur,
                x_dec0=x_dec0,
                total_dec_bits=total_dec_bits,
            )
            y_cur += 4
            words_since_ref = 0
            ref_limit = 5

        pol = ((y_cur - 1) // 2) % 2
        match_code = ((w << 1) | 1) if has_enable else w
        _place_rom_word_layer(
            m,
            w=w,
            match_code=match_code,
            word_val=word_val,
            y_w=y_cur,
            polarity=pol,
            width=width,
            x_dec0=x_dec0,
            total_dec_bits=total_dec_bits,
            is_top_word=(w == num_words - 1),
        )
        y_top_word = y_cur
        y_cur += 2
        words_since_ref += 1

    # 3. Top R_bus output repeaters:
    #    Standalone (has_enable=False): exits at (xb, y_top_word + 1, 5) -> razor-thin D = 7!
    #    Bankable (has_enable=True): climbs 1 extra block to y_top_word + 2 (z = 6) so tile_blades_z
    #    wire-ORs straight across bank_{b+1}'s roof cleanly above y_top_word!
    y_out = y_top_word + 1
    data_positions: list[Vec3] = []
    for bit in range(width):
        xb = 2 * bit
        rnet = f"rbus_{bit}"
        m.set_block((xb, y_top_word, 4), Block.glass())
        m.set_block((xb, y_out, 4), Block.dust(), net=rnet)
        if has_enable:
            m.set_block((xb, y_out, 5), Block.glass())
            m.set_block((xb, y_out + 1, 5), Block.dust(), net=rnet)
            m.set_block((xb, y_out, 6), Block.glass())
            m.set_block((xb, y_out + 1, 6), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
            data_positions.append(Vec3(xb, y_out + 1, 6))
        else:
            m.set_block((xb, y_top_word, 5), Block.glass())
            m.set_block((xb, y_out, 5), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
            data_positions.append(Vec3(xb, y_out, 5))

    if en_pos is not None:
        m.add_port("en", en_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("addr", addr_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("data", data_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


def build_dense_binary_rom(
    words: Sequence[int],
    width: int,
    *,
    has_enable: bool = False,
    banks: int | None = None,
) -> Module:
    """Build an ultra-dense 3D vertical-stack ``col_pitch = 2`` binary ROM."""
    if width < 1:
        raise ValueError("width must be at least 1")
    if not words:
        raise ValueError("words cannot be empty")

    num_words = 2
    while num_words < len(words):
        num_words <<= 1
    mask = (1 << width) - 1
    padded = [int(words[i]) & mask if i < len(words) else 0 for i in range(num_words)]

    eff_banks = (1 if num_words <= 32 else max(2, num_words // 16)) if banks is None else banks
    if eff_banks < 1 or (eff_banks & (eff_banks - 1)) != 0 or eff_banks > num_words:
        raise ValueError(f"Invalid banks={eff_banks} for num_words={num_words}")

    if eff_banks == 1:
        return _build_dense_binary_rom_blade(padded, width, has_enable=has_enable)

    words_per_bank = num_words // eff_banks
    if words_per_bank < 2:
        raise ValueError("words_per_bank must be at least 2")

    return tile_blades_z(
        lambda b: _build_dense_binary_rom_blade(
            padded[b * words_per_bank : (b + 1) * words_per_bank],
            width,
            has_enable=True,
            name=f"dense_bin_rom_slice_{b}",
        ),
        num_banks=eff_banks,
        name=f"dense_bin_rom_{num_words}x{width}_{eff_banks}b",
        enable_port="en",
        addr_bus="addr",
        broadcast_ports=(),
        broadcast_buses=(),
        glitchfree_names=(),
        wire_or_outputs=("data",),
    )


__all__ = ["build_dense_binary_rom"]
