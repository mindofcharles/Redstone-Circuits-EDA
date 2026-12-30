"""Physical placement helpers for RedCore-8 assembly."""

from __future__ import annotations

from rsceda.eda.macro_router import MacroPin
from rsceda.hdl.module import CollisionError, Module, PlacedInstance
from rsceda.sim.types import Block, Direction, Vec3


def place_normalized(
    parent: Module,
    sub: Module,
    lower: tuple[int, int, int],
    name: str,
    *,
    rot_cw: int = 0,
    mirror_z: bool = False,
) -> PlacedInstance:
    """Align the transformed lower bound of a macro to a target position."""
    probe = Module("placement_probe")
    probe.place(sub, at=(0, 0, 0), rot_cw=rot_cw, mirror_z=mirror_z, name="probe")
    bounds = probe.bounds()
    assert bounds is not None
    lo, _ = bounds
    return parent.place(
        sub,
        at=(lower[0] - lo.x, lower[1] - lo.y, lower[2] - lo.z),
        rot_cw=rot_cw,
        mirror_z=mirror_z,
        name=name,
    )


def place_stacked_above(
    parent: Module,
    sub: Module,
    x: int,
    top: int,
    z: int,
    name: str,
    *,
    min_gap: int = 0,
) -> PlacedInstance:
    """Stack a macro above the given top, interlocking if its blocks fit."""
    if min_gap > 0:
        return place_normalized(parent, sub, (x, top + min_gap, z), name)
    try:
        return place_normalized(parent, sub, (x, top, z), name)
    except CollisionError:
        return place_normalized(parent, sub, (x, top + 1, z), name)


def add_terminal_repeater(m: Module, pos: Vec3, direction: Direction, net: str) -> MacroPin:
    """Place a supported repeater as a routing terminal."""
    m.set_block(pos.down(), Block.solid() if pos.y <= 0 else Block.glass(), allow_shared_solid=True)
    m.set_block(pos, Block.repeater(direction, delay=1), net=net)
    return MacroPin(pos=pos, signal_dir=direction, cell_net=net)
