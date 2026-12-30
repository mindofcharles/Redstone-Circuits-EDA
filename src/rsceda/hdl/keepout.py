"""Physical keepout-zone helpers for external Redstone I/O peripherals."""

from __future__ import annotations

from typing import Iterable

from rsceda.sim.types import ALL_DIRECTIONS, Direction, Vec3


def horizontal_lever_keepout(pin: Vec3, signal_dir: Direction) -> set[Vec3]:
    """Reserve the lever and adjacent blocks it or its floor/wall mount can power."""
    lever = pin.offset(signal_dir.opposite)
    anchors = (lever, lever.down(), lever.offset(signal_dir.opposite))
    return set(anchors) | {
        pos.offset(direction) for pos in anchors for direction in ALL_DIRECTIONS
    }


def output_lamp_keepout(
    pin: Vec3,
    signal_dir: Direction,
    *,
    depth: int = 2,
) -> set[Vec3]:
    """Reserve voxels directly in front of an output pin for indicator lamps and support."""
    reserved: set[Vec3] = set()
    for dist in range(1, depth + 1):
        front = pin.offset(signal_dir, dist)
        reserved.add(front)
        reserved.add(front.down())
    return reserved


def io_keepout(
    *,
    input_pins: Iterable[tuple[Vec3, Direction]] = (),
    output_pins: Iterable[tuple[Vec3, Direction]] = (),
    lamp_depth: int = 2,
) -> set[Vec3]:
    """Combine lever and lamp keepout voxels for external horizontal I/O pins."""
    reserved: set[Vec3] = set()
    for pos, signal_dir in input_pins:
        reserved.update(horizontal_lever_keepout(pos, signal_dir))
    for pos, signal_dir in output_pins:
        reserved.update(output_lamp_keepout(pos, signal_dir, depth=lamp_depth))
    return reserved


__all__ = [
    "horizontal_lever_keepout",
    "io_keepout",
    "output_lamp_keepout",
]
