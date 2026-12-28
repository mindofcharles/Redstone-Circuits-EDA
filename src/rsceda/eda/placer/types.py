"""Data types and basic geometry predicates for the 3D compact placer."""

from __future__ import annotations

from dataclasses import dataclass, field

from rsceda.eda.stdcell import OrientedCell
from rsceda.sim.types import Direction, Vec3


@dataclass(frozen=True)
class PlacedCell:
    """Concrete 3D placement and orientation of one ``CellInstance``."""

    inst_name: str
    oriented: OrientedCell
    origin: Vec3

    def pin_pos(self, pin_name: str) -> Vec3:
        return self.oriented.pins[pin_name].pos.add(self.origin)

    def pin_access(self, pin_name: str) -> Vec3:
        return self.oriented.pins[pin_name].access_pos.add(self.origin)

    def pin_dir(self, pin_name: str) -> Direction:
        return self.oriented.pins[pin_name].signal_dir


@dataclass
class PlacementResult:
    """Complete 3D placement of all cells and primary I/O boundary pins."""

    width: int
    height: int
    depth: int
    cells: dict[str, PlacedCell]
    input_pins: dict[tuple[str, int], Vec3]
    output_pins: dict[tuple[str, int], Vec3]
    hpwl: float
    input_dirs: dict[tuple[str, int], Direction] = field(default_factory=dict)
    output_dirs: dict[tuple[str, int], Direction] = field(default_factory=dict)
    direct_nets: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        for k in self.input_pins:
            self.input_dirs.setdefault(k, Direction.EAST)
        for k in self.output_pins:
            self.output_dirs.setdefault(k, Direction.EAST)


def point_in_aabb(p: Vec3, origin: Vec3, size: Vec3) -> bool:
    """Return True if ``p`` lies inside the axis-aligned box ``[origin, origin + size)``."""
    return (
        origin.x <= p.x < origin.x + size.x
        and origin.y <= p.y < origin.y + size.y
        and origin.z <= p.z < origin.z + size.z
    )


def pins_too_close(a: Vec3, b: Vec3) -> bool:
    """Return True if two distinct boundary/exterior pin voxels could collide or cross-couple."""
    return abs(a.x - b.x) + abs(a.z - b.z) <= 1 and abs(a.y - b.y) <= 1


def is_flush_outer_pin(
    pp: Vec3,
    signal_dir: Direction,
    is_input: bool,
    W: int,
    H: int,
    D: int,
) -> bool:
    """Return True if a horizontal cell pin lies flush on an outer face with access_pos outside."""
    if not signal_dir.is_horizontal or not (1 <= pp.y < H):
        return False
    ext_dir = signal_dir.opposite if is_input else signal_dir
    if ext_dir is Direction.WEST:
        return pp.x == 0 and 0 <= pp.z < D
    if ext_dir is Direction.EAST:
        return pp.x == W - 1 and 0 <= pp.z < D
    if ext_dir is Direction.NORTH:
        return pp.z == 0 and 0 <= pp.x < W
    if ext_dir is Direction.SOUTH:
        return pp.z == D - 1 and 0 <= pp.x < W
    return False
