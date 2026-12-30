"""Shared data types and Redstone mode/block-type encodings for the 3D router."""

from __future__ import annotations

from dataclasses import dataclass, field

from rsceda.eda.native import (
    BT_DUST,
    BT_GLASS,
    BT_REP_N,
    BT_SOLID,
    BT_TORCH,
)
from rsceda.sim.types import Block, BlockType, Direction, Vec3

MODE_DUST = 0
MODE_SOLID = 5
MODE_WEAK_SOLID = 6
DIR_TO_MODE = {
    Direction.NORTH: 1,
    Direction.EAST: 2,
    Direction.SOUTH: 3,
    Direction.WEST: 4,
}
MODE_TO_DIR = {v: k for k, v in DIR_TO_MODE.items()}
HORIZ_DELTAS = (
    (Direction.NORTH, 0, -1),
    (Direction.EAST, 1, 0),
    (Direction.SOUTH, 0, 1),
    (Direction.WEST, -1, 0),
)
DIR_TO_IDX = {
    Direction.NORTH: 0,
    Direction.EAST: 1,
    Direction.SOUTH: 2,
    Direction.WEST: 3,
}
BTYPE_TO_BLOCK = (
    Block.glass(),
    Block.dust(),
    Block.repeater(Direction.NORTH, delay=1),
    Block.repeater(Direction.EAST, delay=1),
    Block.repeater(Direction.SOUTH, delay=1),
    Block.repeater(Direction.WEST, delay=1),
    Block.solid(),
    Block.torch(Direction.DOWN),
)


def block_to_btype(blk: Block) -> int:
    """Convert a ``Block`` into its native C17 ``BT_*`` encoding."""
    k = blk.kind
    if k is BlockType.GLASS:
        return BT_GLASS
    if k is BlockType.DUST:
        return BT_DUST
    if k is BlockType.REPEATER:
        assert blk.facing is not None
        return BT_REP_N + DIR_TO_IDX[blk.facing]
    if k is BlockType.SOLID:
        return BT_SOLID
    if k is BlockType.TORCH:
        return BT_TORCH
    return BT_GLASS


def support_block_for(y: int, force_solid: bool = False) -> tuple[Block, bool]:
    """Return ``(support_block, is_tagged)`` for an active component at height ``y``."""
    if force_solid:
        return Block.solid(), True
    return Block.glass(), False


@dataclass(frozen=True)
class TerminalPin:
    """Physical interface point of a net to be connected by the 3D router."""

    pin_pos: Vec3
    access_pos: Vec3
    signal_dir: Direction
    cell_net: str | None
    is_driver: bool
    start_power: int = 15
    min_power: int = 1
    is_primary_io: bool = False
    require_strong_solid: bool = False
    start_weak_solid: bool = False
    force_repeater_root: bool = False


@dataclass
class RouteNetSpec:
    """Single logical net specification for the 3D router."""

    name: str
    driver: TerminalPin
    sinks: list[TerminalPin]
    allow_torch_vias: bool = True


@dataclass
class RoutedNet:
    """Committed voxel blocks belonging to one routed net."""

    name: str
    blocks: dict[Vec3, Block] = field(default_factory=dict)
    tagged: set[Vec3] = field(default_factory=set)
    branch_points: dict[Vec3, tuple[int, int, int]] = field(default_factory=dict)
    solid_supports: set[Vec3] = field(default_factory=set)
    no_solid_above: set[Vec3] = field(default_factory=set)
    block_seg: dict[Vec3, int] = field(default_factory=dict)
    inverted: set[Vec3] = field(default_factory=set)


@dataclass
class RoutingResult:
    """Outcome of a 3D PathFinder routing run."""

    success: bool
    routed_nets: dict[str, RoutedNet]
    iterations: int
    total_wire_blocks: int
    failed_nets: list[str]
    crosstalk_issues: int
    hotspots: list[Vec3] = field(default_factory=list)
