"""Two offset tracks that join each paired writeback slice to the return face."""

from __future__ import annotations

from rsceda.eda.macro_router import MacroPin
from rsceda.hdl.module import Module, PlacedInstance
from rsceda.sim.types import Block, Direction

_STEP = (Block.dust(), Block.solid())
_FLAT = (Block.dust(), Block.glass())
_CONDUCTOR = (Block.solid(), None)
_NORTH = (Block.repeater(Direction.NORTH), Block.glass())
_EAST = (Block.repeater(Direction.EAST), Block.glass())
_SOUTH = (Block.repeater(Direction.SOUTH), Block.glass())
_SOUTH_2RT = (Block.repeater(Direction.SOUTH, delay=2), Block.glass())
_SOUTH_4RT = (Block.repeater(Direction.SOUTH, delay=4), Block.glass())

# Each track is relative to its latched output repeater. The two tracks make
# the same four-block lateral jog at different elevations and take eight
# redstone ticks before entering the identical lower descent.
_EVEN_TRACK = (
    ((0, 0, 1), _STEP),
    ((0, -1, 2), _SOUTH),
    ((0, -1, 3), _CONDUCTOR),
    ((1, -1, 3), _STEP),
    ((1, -2, 2), _NORTH),
    ((1, -2, 1), _CONDUCTOR),
    ((1, -3, 1), _STEP),
    ((2, -4, 1), _EAST),
    ((3, -4, 1), _CONDUCTOR),
    ((3, -5, 1), _STEP),
    ((4, -6, 1), _STEP),
    ((4, -7, 2), _STEP),
    ((4, -8, 3), _STEP),
    ((4, -9, 2), _NORTH),
    ((4, -9, 1), _STEP),
    ((4, -10, 0), _FLAT),
    ((4, -10, -1), _STEP),
    ((4, -11, -2), _STEP),
    ((4, -12, -3), _STEP),
    ((4, -13, -4), _STEP),
    ((4, -14, -3), _SOUTH),
    ((4, -14, -2), _CONDUCTOR),
    ((4, -15, -2), _STEP),
    ((4, -16, -3), _NORTH),
    ((4, -16, -4), _CONDUCTOR),
    ((4, -17, -4), _STEP),
    ((4, -18, -3), _SOUTH),
    ((4, -18, -2), _CONDUCTOR),
    ((4, -19, -2), _STEP),
    ((4, -20, -1), _STEP),
    ((4, -21, 0), _STEP),
    ((4, -22, 1), _STEP),
    ((4, -23, 0), _NORTH),
    ((4, -23, -1), _FLAT),
)

_ODD_TRACK = (
    ((0, 0, 1), _STEP),
    ((0, -1, 2), _SOUTH_4RT),
    ((0, -1, 3), _STEP),
    ((1, -2, 3), _STEP),
    ((1, -3, 2), _STEP),
    ((2, -4, 2), _STEP),
    ((2, -5, 1), _STEP),
    ((2, -6, 2), _SOUTH_2RT),
    ((2, -6, 3), _CONDUCTOR),
    ((2, -7, 3), _STEP),
    ((2, -8, 2), _STEP),
    ((2, -9, 1), _STEP),
    ((2, -10, 0), _STEP),
    ((3, -11, 0), _STEP),
    ((3, -12, 1), _STEP),
    ((3, -13, 2), _STEP),
    ((4, -14, 2), _STEP),
    ((4, -15, 3), _STEP),
    ((4, -16, 2), _NORTH),
    ((4, -16, 1), _CONDUCTOR),
    ((4, -17, 1), _STEP),
    ((4, -18, 2), _STEP),
    ((4, -19, 3), _STEP),
    ((4, -20, 2), _NORTH),
    ((4, -20, 1), _STEP),
    ((4, -21, 0), _STEP),
    ((4, -22, -1), _STEP),
)


def place_writeback_link(
    m: Module, sources: list[MacroPin], sinks: list[MacroPin]
) -> PlacedInstance | None:
    """Translate the paired tracks across the eight-bit writeback bus."""
    if len(sources) != 8 or len(sinks) != 8:
        return None
    origin = sources[0].pos
    if any(
        source.pos != origin.offset(Direction.EAST, 6 * (i // 2) + 4 * (i % 2))
        or source.pos.add((4, -23, -2)) != sink.pos
        or source.signal_dir is not Direction.SOUTH
        or sink.signal_dir is not Direction.NORTH
        for i, (source, sink) in enumerate(zip(sources, sinks))
    ):
        return None

    link = Module("paired_writeback_link")
    for i, (source, sink) in enumerate(zip(sources, sinks)):
        bit_origin = source.pos.sub(origin)
        net = f"data_{i}"
        track = _ODD_TRACK if i % 2 else _EVEN_TRACK
        for offset, (block, support) in track:
            pos = bit_origin.add(offset)
            if support is not None:
                link.set_block(pos.down(), support, net=net if support.is_conductor else None)
            link.set_block(pos, block, net=net)
        for pin in (source, sink):
            if pin.cell_net is not None:
                m.allow_net_coupling(f"writeback_link.{net}", pin.cell_net)
    return m.place(link, at=origin, name="writeback_link")
