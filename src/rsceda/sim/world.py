"""Sparse three-dimensional block world, placement validator, and wire connectivity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from rsceda.sim.types import (
    AIR_BLOCK,
    HORIZONTAL_DIRECTIONS,
    Block,
    BlockType,
    Direction,
    Vec3,
    WireSide,
    as_vec3,
)


class PlacementError(ValueError):
    """Raised when one or more blocks violate Minecraft physical support rules."""

    def __init__(self, issues: list[PlacementIssue]) -> None:
        self.issues = issues
        summary = "; ".join(f"{issue.pos}: {issue.message}" for issue in issues[:5])
        if len(issues) > 5:
            summary += f"; ... ({len(issues) - 5} more)"
        super().__init__(f"Invalid block placement: {summary}")


@dataclass(frozen=True)
class PlacementIssue:
    """Single physical support or placement validation error."""

    pos: Vec3
    block: Block
    message: str


class World:
    """Sparse three-dimensional grid of Redstone and structural blocks."""

    def __init__(self) -> None:
        self._blocks: dict[Vec3, Block] = {}
        self._owners: dict[Vec3, str] = {}
        self._nets: dict[Vec3, str] = {}

    def __len__(self) -> int:
        return len(self._blocks)

    def __contains__(self, pos: Vec3 | tuple[int, int, int]) -> bool:
        return as_vec3(pos) in self._blocks

    def set_block(
        self,
        pos: Vec3 | tuple[int, int, int],
        block: Block,
        *,
        owner: str | None = None,
        net: str | None = None,
    ) -> None:
        """Place or clear a block at the given three-dimensional coordinate."""
        v = as_vec3(pos)
        if block.kind is BlockType.AIR:
            self._blocks.pop(v, None)
            self._owners.pop(v, None)
            self._nets.pop(v, None)
            return
        self._blocks[v] = block
        if owner is not None:
            self._owners[v] = owner
        else:
            self._owners.pop(v, None)
        if net is not None:
            self._nets[v] = net
        else:
            self._nets.pop(v, None)

    def get_block(self, pos: Vec3 | tuple[int, int, int]) -> Block:
        """Return the block at pos, or AIR if unoccupied."""
        return self._blocks.get(as_vec3(pos), AIR_BLOCK)

    def remove_block(self, pos: Vec3 | tuple[int, int, int]) -> None:
        """Remove any block at pos, restoring it to AIR."""
        v = as_vec3(pos)
        self._blocks.pop(v, None)
        self._owners.pop(v, None)
        self._nets.pop(v, None)

    def get_owner(self, pos: Vec3 | tuple[int, int, int]) -> str | None:
        """Return the module instance owner recorded for pos, if any."""
        return self._owners.get(as_vec3(pos))

    def get_net(self, pos: Vec3 | tuple[int, int, int]) -> str | None:
        """Return the logical net label recorded for pos, if any."""
        return self._nets.get(as_vec3(pos))

    def iter_blocks(self) -> Iterator[tuple[Vec3, Block]]:
        """Iterate over all non-AIR blocks in deterministic coordinate order."""
        for pos in sorted(self._blocks):
            yield pos, self._blocks[pos]

    def bounds(self) -> tuple[Vec3, Vec3] | None:
        """Return (min_corner, max_corner) of occupied blocks, or None if empty."""
        if not self._blocks:
            return None
        xs = [p.x for p in self._blocks]
        ys = [p.y for p in self._blocks]
        zs = [p.z for p in self._blocks]
        return Vec3(min(xs), min(ys), min(zs)), Vec3(max(xs), max(ys), max(zs))

    def copy(self) -> World:
        """Return a shallow copy of this world."""
        cloned = World()
        cloned._blocks = dict(self._blocks)
        cloned._owners = dict(self._owners)
        cloned._nets = dict(self._nets)
        return cloned

    def check_placement(self) -> list[PlacementIssue]:
        """Validate physical Minecraft support rules for every placed block."""
        issues: list[PlacementIssue] = []
        blocks = self._blocks
        get = blocks.get
        for pos, block in blocks.items():
            kind = block.kind
            if kind is BlockType.SOLID or kind is BlockType.GLASS or kind is BlockType.TARGET or kind is BlockType.REDSTONE_BLOCK or kind is BlockType.LAMP or kind is BlockType.SIGNAL_SOURCE:
                continue
            if kind in (BlockType.DUST, BlockType.REPEATER, BlockType.COMPARATOR):
                below = get(Vec3(pos.x, pos.y - 1, pos.z), AIR_BLOCK)
                if not below.supports_top_dust:
                    issues.append(
                        PlacementIssue(
                            pos=pos,
                            block=block,
                            message=(
                                f"{kind.value} requires a top-supporting block below, "
                                f"found {below.kind.value}"
                            ),
                        )
                    )
            elif kind is BlockType.TORCH:
                attached = block.attached
                assert attached is not None
                host = get(Vec3(pos.x + attached.dx, pos.y + attached.dy, pos.z + attached.dz), AIR_BLOCK)
                if attached is Direction.DOWN:
                    if not host.supports_top_dust:
                        issues.append(
                            PlacementIssue(
                                pos=pos,
                                block=block,
                                message=(
                                    "floor redstone torch requires a top-supporting block below, "
                                    f"found {host.kind.value}"
                                ),
                            )
                        )
                else:
                    if not host.is_conductor:
                        issues.append(
                            PlacementIssue(
                                pos=pos,
                                block=block,
                                message=(
                                    "wall redstone torch requires a conductive solid host block, "
                                    f"found {host.kind.value}"
                                ),
                            )
                        )
            elif kind in (BlockType.LEVER, BlockType.BUTTON):
                attached = block.attached
                assert attached is not None
                host = get(Vec3(pos.x + attached.dx, pos.y + attached.dy, pos.z + attached.dz), AIR_BLOCK)
                if not host.is_conductor:
                    issues.append(
                        PlacementIssue(
                            pos=pos,
                            block=block,
                            message=(
                                f"{kind.value} requires a conductive solid host block, "
                                f"found {host.kind.value}"
                            ),
                        )
                    )
        if issues:
            issues.sort(key=lambda iss: iss.pos)
        return issues

    def validate(self) -> None:
        """Raise PlacementError if any block violates Minecraft support rules."""
        issues = self.check_placement()
        if issues:
            raise PlacementError(issues)

    def dust_connects_horizontally_to(
        self, neighbor: Block, toward_neighbor: Direction
    ) -> bool:
        """Return True if Redstone dust forms a horizontal connection to neighbor."""
        kind = neighbor.kind
        if kind in (
            BlockType.DUST,
            BlockType.TARGET,
            BlockType.TORCH,
            BlockType.LEVER,
            BlockType.BUTTON,
            BlockType.REDSTONE_BLOCK,
            BlockType.COMPARATOR,
        ):
            return True
        if kind is BlockType.REPEATER:
            # Dust connects to a repeater's rear (facing == toward_neighbor)
            # and front (facing == toward_neighbor.opposite), never its sides.
            return (
                neighbor.facing is toward_neighbor
                or neighbor.facing is toward_neighbor.opposite
            )
        return False

    def compute_dust_connections(self, pos: Vec3) -> dict[Direction, WireSide]:
        """Compute Java Edition 1.16+ horizontal wire connections for a DUST block."""
        block = self.get_block(pos)
        if block.kind is not BlockType.DUST:
            raise ValueError(f"Expected DUST at {pos}, found {block.kind.value}")

        above_blocks_step = self.get_block(pos.up()).is_conductor
        raw: dict[Direction, WireSide] = {}
        for direction in HORIZONTAL_DIRECTIONS:
            neighbor_pos = pos.offset(direction)
            neighbor = self.get_block(neighbor_pos)

            if (
                not above_blocks_step
                and neighbor.supports_top_dust
                and self.get_block(neighbor_pos.up()).kind is BlockType.DUST
            ):
                raw[direction] = WireSide.UP
            elif self.dust_connects_horizontally_to(neighbor, direction):
                raw[direction] = WireSide.SIDE
            elif (
                not neighbor.is_conductor
                and self.get_block(neighbor_pos.down()).kind is BlockType.DUST
            ):
                raw[direction] = WireSide.SIDE
            else:
                raw[direction] = WireSide.NONE

        connected = [d for d in HORIZONTAL_DIRECTIONS if raw[d] is not WireSide.NONE]
        if len(connected) == 0:
            if block.dot:
                return raw
            return {d: WireSide.SIDE for d in HORIZONTAL_DIRECTIONS}
        if len(connected) == 1:
            result = dict(raw)
            result[connected[0].opposite] = WireSide.SIDE
            return result
        return raw

    def compute_all_dust_connections(self) -> dict[Vec3, dict[Direction, WireSide]]:
        """Precompute wire connections for every DUST block in the world."""
        blocks = self._blocks
        get = blocks.get
        dust_kind = BlockType.DUST
        repeater_kind = BlockType.REPEATER
        h_dirs = HORIZONTAL_DIRECTIONS
        direct_kinds = {
            BlockType.DUST,
            BlockType.TARGET,
            BlockType.TORCH,
            BlockType.LEVER,
            BlockType.BUTTON,
            BlockType.REDSTONE_BLOCK,
            BlockType.COMPARATOR,
        }
        result: dict[Vec3, dict[Direction, WireSide]] = {}
        for pos, block in blocks.items():
            if block.kind is not dust_kind:
                continue
            px, py, pz = pos
            above_blocks_step = get(Vec3(px, py + 1, pz), AIR_BLOCK).is_conductor
            raw: dict[Direction, WireSide] = {}
            conn_count = 0
            last_dir: Direction | None = None
            for direction in h_dirs:
                nx = px + direction.dx
                nz = pz + direction.dz
                neighbor = get(Vec3(nx, py, nz), AIR_BLOCK)
                nkind = neighbor.kind
                if (
                    not above_blocks_step
                    and neighbor.supports_top_dust
                    and get(Vec3(nx, py + 1, nz), AIR_BLOCK).kind is dust_kind
                ):
                    raw[direction] = WireSide.UP
                    conn_count += 1
                    last_dir = direction
                elif (nkind in direct_kinds) or (
                    nkind is repeater_kind
                    and (neighbor.facing is direction or neighbor.facing is direction.opposite)
                ):
                    raw[direction] = WireSide.SIDE
                    conn_count += 1
                    last_dir = direction
                elif (
                    not neighbor.is_conductor
                    and get(Vec3(nx, py - 1, nz), AIR_BLOCK).kind is dust_kind
                ):
                    raw[direction] = WireSide.SIDE
                    conn_count += 1
                    last_dir = direction
                else:
                    raw[direction] = WireSide.NONE
            if conn_count == 0:
                if block.dot:
                    result[pos] = raw
                else:
                    result[pos] = {d: WireSide.SIDE for d in h_dirs}
            elif conn_count == 1:
                assert last_dir is not None
                raw[last_dir.opposite] = WireSide.SIDE
                result[pos] = raw
            else:
                result[pos] = raw
        return result

    def dust_signal_neighbors(self, pos: Vec3) -> list[Vec3]:
        """Return adjacent DUST positions that can send signal into the DUST at pos.

        Follows Java Edition RedStoneWireBlock.getIncomingWireSignal:
        - Horizontal dust propagates in both directions.
        - Lower diagonal dust propagates upward if the space next to pos is non-conductive.
        - Upper diagonal dust propagates downward only if the block above pos is
          non-conductive and the supporting block beneath the upper dust is conductive.
        """
        incoming: list[Vec3] = []
        above_is_conductor = self.get_block(pos.up()).is_conductor
        for direction in HORIZONTAL_DIRECTIONS:
            neighbor_pos = pos.offset(direction)
            neighbor = self.get_block(neighbor_pos)
            if neighbor.kind is BlockType.DUST:
                incoming.append(neighbor_pos)
            if neighbor.is_conductor and not above_is_conductor:
                up_pos = neighbor_pos.up()
                if self.get_block(up_pos).kind is BlockType.DUST:
                    incoming.append(up_pos)
            elif not neighbor.is_conductor:
                down_pos = neighbor_pos.down()
                if self.get_block(down_pos).kind is BlockType.DUST:
                    incoming.append(down_pos)
        return incoming

    def dust_signal_targets(self, pos: Vec3) -> list[Vec3]:
        """Return adjacent DUST positions that can receive signal from the DUST at pos."""
        blocks = self._blocks
        get = blocks.get
        dust_kind = BlockType.DUST
        px, py, pz = pos
        targets: list[Vec3] = []
        above_is_conductor = get(Vec3(px, py + 1, pz), AIR_BLOCK).is_conductor
        below_is_conductor = get(Vec3(px, py - 1, pz), AIR_BLOCK).is_conductor
        for direction in HORIZONTAL_DIRECTIONS:
            nx = px + direction.dx
            nz = pz + direction.dz
            neighbor_pos = Vec3(nx, py, nz)
            neighbor = get(neighbor_pos, AIR_BLOCK)
            if neighbor.kind is dust_kind:
                targets.append(neighbor_pos)
            if not above_is_conductor:
                up_pos = Vec3(nx, py + 1, nz)
                if get(up_pos, AIR_BLOCK).kind is dust_kind:
                    targets.append(up_pos)
            if below_is_conductor and not neighbor.is_conductor:
                down_pos = Vec3(nx, py - 1, nz)
                if get(down_pos, AIR_BLOCK).kind is dust_kind:
                    targets.append(down_pos)
        return targets
