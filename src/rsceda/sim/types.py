"""Core coordinate, direction, and block state definitions for rsceda."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple


class Direction(Enum):
    """Cardinal three-dimensional directions in Minecraft coordinates.

    Positive X is East, positive Y is Up, and positive Z is South.
    """

    NORTH = (0, 0, -1)
    EAST = (1, 0, 0)
    SOUTH = (0, 0, 1)
    WEST = (-1, 0, 0)
    UP = (0, 1, 0)
    DOWN = (0, -1, 0)

    @property
    def dx(self) -> int:
        return self.value[0]

    @property
    def dy(self) -> int:
        return self.value[1]

    @property
    def dz(self) -> int:
        return self.value[2]

    @property
    def is_horizontal(self) -> bool:
        return self in HORIZONTAL_DIRECTIONS

    @property
    def opposite(self) -> Direction:
        return _OPPOSITE_MAP[self]

    @property
    def left(self) -> Direction:
        """Return the direction 90 degrees counter-clockwise when viewed from above."""
        return self.rotate_ccw(1)

    @property
    def right(self) -> Direction:
        """Return the direction 90 degrees clockwise when viewed from above."""
        return self.rotate_cw(1)

    def rotate_cw(self, steps: int = 1) -> Direction:
        """Rotate horizontally clockwise around +Y by steps * 90 degrees."""
        if not self.is_horizontal:
            return self
        idx = HORIZONTAL_DIRECTIONS.index(self)
        return HORIZONTAL_DIRECTIONS[(idx + steps) % 4]

    def rotate_ccw(self, steps: int = 1) -> Direction:
        """Rotate horizontally counter-clockwise around +Y by steps * 90 degrees."""
        return self.rotate_cw(-steps)

    def mirror_x(self) -> Direction:
        """Mirror across the YZ plane (flip East/West)."""
        if self is Direction.EAST:
            return Direction.WEST
        if self is Direction.WEST:
            return Direction.EAST
        return self

    def mirror_z(self) -> Direction:
        """Mirror across the XY plane (flip North/South)."""
        if self is Direction.NORTH:
            return Direction.SOUTH
        if self is Direction.SOUTH:
            return Direction.NORTH
        return self


HORIZONTAL_DIRECTIONS: tuple[Direction, ...] = (
    Direction.NORTH,
    Direction.EAST,
    Direction.SOUTH,
    Direction.WEST,
)

ALL_DIRECTIONS: tuple[Direction, ...] = (
    Direction.NORTH,
    Direction.EAST,
    Direction.SOUTH,
    Direction.WEST,
    Direction.UP,
    Direction.DOWN,
)

_OPPOSITE_MAP: dict[Direction, Direction] = {
    Direction.NORTH: Direction.SOUTH,
    Direction.SOUTH: Direction.NORTH,
    Direction.EAST: Direction.WEST,
    Direction.WEST: Direction.EAST,
    Direction.UP: Direction.DOWN,
    Direction.DOWN: Direction.UP,
}


class Vec3(NamedTuple):
    """Immutable integer three-dimensional block coordinate."""

    x: int
    y: int
    z: int

    def offset(self, direction: Direction, distance: int = 1) -> Vec3:
        dx, dy, dz = direction.value
        return Vec3(
            self.x + dx * distance,
            self.y + dy * distance,
            self.z + dz * distance,
        )

    def add(self, other: Vec3 | tuple[int, int, int]) -> Vec3:
        return Vec3(self.x + other[0], self.y + other[1], self.z + other[2])

    def sub(self, other: Vec3 | tuple[int, int, int]) -> Vec3:
        return Vec3(self.x - other[0], self.y - other[1], self.z - other[2])

    def up(self, distance: int = 1) -> Vec3:
        return Vec3(self.x, self.y + distance, self.z)

    def down(self, distance: int = 1) -> Vec3:
        return Vec3(self.x, self.y - distance, self.z)

    def transform(
        self,
        rot_cw: int = 0,
        mirror_x: bool = False,
        mirror_z: bool = False,
        origin: Vec3 | tuple[int, int, int] = (0, 0, 0),
    ) -> Vec3:
        """Apply optional mirroring, clockwise Y-rotation, and translation.

        Mirroring is applied first in local coordinates, followed by clockwise
        rotation around +Y, followed by translation to origin.
        """
        x, y, z = self.x, self.y, self.z
        if mirror_x:
            x = -x
        if mirror_z:
            z = -z
        steps = rot_cw % 4
        if steps == 1:
            x, z = -z, x
        elif steps == 2:
            x, z = -x, -z
        elif steps == 3:
            x, z = z, -x
        return Vec3(x + origin[0], y + origin[1], z + origin[2])


def as_vec3(pos: Vec3 | tuple[int, int, int]) -> Vec3:
    """Convert a 3-tuple or Vec3 into a Vec3 instance."""
    if isinstance(pos, Vec3):
        return pos
    return Vec3(int(pos[0]), int(pos[1]), int(pos[2]))


class BlockType(Enum):
    """Minimal, stable Minecraft Java Edition Redstone block subset."""

    AIR = "air"
    SOLID = "solid"
    TARGET = "target"
    GLASS = "glass"
    DUST = "dust"
    TORCH = "torch"
    REPEATER = "repeater"
    COMPARATOR = "comparator"
    LEVER = "lever"
    BUTTON = "button"
    REDSTONE_BLOCK = "redstone_block"
    SIGNAL_SOURCE = "signal_source"
    LAMP = "lamp"


class ComparatorMode(Enum):
    """Operating modes for a Redstone comparator."""

    COMPARE = "compare"
    SUBTRACT = "subtract"


class WireSide(Enum):
    """Connection state of one horizontal side of a Redstone dust block."""

    NONE = "none"
    SIDE = "side"
    UP = "up"


@dataclass(frozen=True)
class Block:
    """Immutable static definition of a placed Minecraft block.

    For directional diodes (REPEATER and COMPARATOR), ``facing`` represents
    the signal output direction (intuitive signal flow direction).
    For attached components (TORCH, LEVER, BUTTON), ``attached`` points from
    the component toward its supporting host block.
    """

    kind: BlockType
    facing: Direction | None = None
    attached: Direction | None = None
    delay: int = 1
    mode: ComparatorMode = ComparatorMode.COMPARE
    dot: bool = False
    level: int = 0
    powered: bool = False
    pulse_gt: int = 20
    color: str | None = None

    def __post_init__(self) -> None:
        if self.kind in (BlockType.REPEATER, BlockType.COMPARATOR):
            if self.facing is None or not self.facing.is_horizontal:
                raise ValueError(
                    f"{self.kind.value} requires a horizontal facing direction"
                )
        if self.kind is BlockType.REPEATER:
            if not (1 <= self.delay <= 4):
                raise ValueError(
                    f"repeater delay must be between 1 and 4 redstone ticks, got {self.delay}"
                )
        if self.kind is BlockType.TORCH:
            if self.attached is None or self.attached is Direction.UP:
                raise ValueError(
                    "redstone torch attached direction must be DOWN or horizontal"
                )
        if self.kind in (BlockType.LEVER, BlockType.BUTTON):
            if self.attached is None:
                raise ValueError(
                    f"{self.kind.value} requires an attached direction"
                )
        if self.kind is BlockType.BUTTON:
            if self.pulse_gt < 2:
                raise ValueError(
                    f"button pulse_gt must be at least 2 game ticks, got {self.pulse_gt}"
                )
        if self.kind is BlockType.SIGNAL_SOURCE:
            if not (0 <= self.level <= 15):
                raise ValueError(
                    f"signal_source level must be in 0..15, got {self.level}"
                )

    @property
    def is_conductor(self) -> bool:
        """Return True if this block conducts Redstone power as an opaque full block."""
        return self.kind in (BlockType.SOLID, BlockType.TARGET, BlockType.LAMP)

    @property
    def supports_top_dust(self) -> bool:
        """Return True if Redstone dust, diodes, or floor torches can rest on top."""
        return self.kind in (
            BlockType.SOLID,
            BlockType.TARGET,
            BlockType.LAMP,
            BlockType.GLASS,
            BlockType.REDSTONE_BLOCK,
            BlockType.SIGNAL_SOURCE,
        )

    @property
    def is_diode(self) -> bool:
        return self.kind in (BlockType.REPEATER, BlockType.COMPARATOR)

    @property
    def is_active_node(self) -> bool:
        """Return True if this block corresponds to a node in the compiled signal graph."""
        return self.kind in (
            BlockType.TORCH,
            BlockType.REPEATER,
            BlockType.COMPARATOR,
            BlockType.LAMP,
            BlockType.LEVER,
            BlockType.BUTTON,
            BlockType.REDSTONE_BLOCK,
            BlockType.SIGNAL_SOURCE,
        )

    def transformed(
        self,
        rot_cw: int = 0,
        mirror_x: bool = False,
        mirror_z: bool = False,
    ) -> Block:
        """Return a new Block with facing and attached directions transformed."""
        facing = self.facing
        attached = self.attached
        if facing is not None:
            if mirror_x:
                facing = facing.mirror_x()
            if mirror_z:
                facing = facing.mirror_z()
            facing = facing.rotate_cw(rot_cw)
        if attached is not None:
            if mirror_x:
                attached = attached.mirror_x()
            if mirror_z:
                attached = attached.mirror_z()
            attached = attached.rotate_cw(rot_cw)
        if facing == self.facing and attached == self.attached:
            return self
        return Block(
            kind=self.kind,
            facing=facing,
            attached=attached,
            delay=self.delay,
            mode=self.mode,
            dot=self.dot,
            level=self.level,
            powered=self.powered,
            pulse_gt=self.pulse_gt,
            color=self.color,
        )

    @classmethod
    def air(cls) -> Block:
        return AIR_BLOCK

    @classmethod
    def solid(cls, color: str | None = None) -> Block:
        if color is None:
            return SOLID_BLOCK
        return cls(kind=BlockType.SOLID, color=color)

    @classmethod
    def target(cls) -> Block:
        return TARGET_BLOCK

    @classmethod
    def glass(cls) -> Block:
        return GLASS_BLOCK

    @classmethod
    def dust(cls, dot: bool = False) -> Block:
        return DUST_DOT_BLOCK if dot else DUST_BLOCK

    @classmethod
    def torch(cls, attached: Direction = Direction.DOWN) -> Block:
        return cls(kind=BlockType.TORCH, attached=attached)

    @classmethod
    def repeater(cls, facing: Direction, delay: int = 1) -> Block:
        return cls(kind=BlockType.REPEATER, facing=facing, delay=delay)

    @classmethod
    def comparator(
        cls,
        facing: Direction,
        mode: ComparatorMode = ComparatorMode.COMPARE,
    ) -> Block:
        return cls(kind=BlockType.COMPARATOR, facing=facing, mode=mode)

    @classmethod
    def lever(
        cls,
        attached: Direction = Direction.DOWN,
        powered: bool = False,
    ) -> Block:
        return cls(kind=BlockType.LEVER, attached=attached, powered=powered)

    @classmethod
    def button(
        cls,
        attached: Direction = Direction.DOWN,
        pulse_gt: int = 20,
    ) -> Block:
        return cls(kind=BlockType.BUTTON, attached=attached, pulse_gt=pulse_gt)

    @classmethod
    def redstone_block(cls) -> Block:
        return REDSTONE_BLOCK_INST

    @classmethod
    def signal_source(cls, level: int) -> Block:
        return cls(kind=BlockType.SIGNAL_SOURCE, level=level)

    @classmethod
    def lamp(cls) -> Block:
        return LAMP_BLOCK


AIR_BLOCK = Block(kind=BlockType.AIR)
SOLID_BLOCK = Block(kind=BlockType.SOLID)
TARGET_BLOCK = Block(kind=BlockType.TARGET)
GLASS_BLOCK = Block(kind=BlockType.GLASS)
DUST_BLOCK = Block(kind=BlockType.DUST, dot=False)
DUST_DOT_BLOCK = Block(kind=BlockType.DUST, dot=True)
REDSTONE_BLOCK_INST = Block(kind=BlockType.REDSTONE_BLOCK)
LAMP_BLOCK = Block(kind=BlockType.LAMP)
