"""Diode-matrix Read-Only Memory (ROM) builder."""

from __future__ import annotations

from circuits.lib.mux import build_decoder
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction, Vec3


def build_rom(
    words: list[int] | tuple[int, ...],
    width: int,
    *,
    col_pitch: int = 3,
) -> Module:
    """Build a compact diode-matrix Read-Only Memory (ROM) storing ``words``."""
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
