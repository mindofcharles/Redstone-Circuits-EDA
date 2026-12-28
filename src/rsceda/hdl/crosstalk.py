"""Static Redstone electrical crosstalk analyzer."""

from __future__ import annotations

from dataclasses import dataclass

from rsceda.sim.types import (
    ALL_DIRECTIONS,
    HORIZONTAL_DIRECTIONS,
    BlockType,
    Vec3,
    WireSide,
)
from rsceda.sim.world import World


@dataclass(frozen=True)
class CrosstalkIssue:
    """Unintended electrical coupling detected between two distinct nets."""

    pos_a: Vec3
    net_a: str
    pos_b: Vec3
    net_b: str
    reason: str


class CrosstalkError(ValueError):
    """Raised when static crosstalk analysis detects unintended net coupling."""

    def __init__(self, issues: list[CrosstalkIssue]) -> None:
        self.issues = issues
        summary = "; ".join(
            f"{i.pos_a}({i.net_a}) <-> {i.pos_b}({i.net_b}): {i.reason}"
            for i in issues[:5]
        )
        if len(issues) > 5:
            summary += f"; ... ({len(issues) - 5} more)"
        super().__init__(f"Crosstalk detected: {summary}")


def check_crosstalk(
    world: World,
    *,
    allowed_pairs: set[frozenset[str]] | None = None,
) -> list[CrosstalkIssue]:
    """Detect unintended electrical coupling between distinct tagged nets.

    Two blocks with distinct non-None net labels produce a CrosstalkIssue when
    they are directly coupled by Redstone dust adjacency, dust-to-conductor
    weak powering, strong-powered conductor feeding dust, or direct component
    signal emission.
    """
    allowed = allowed_pairs or set()
    issues: list[CrosstalkIssue] = []
    seen: set[tuple[Vec3, Vec3, str]] = set()
    dust_conns = world.compute_all_dust_connections()

    def report(pos_a: Vec3, pos_b: Vec3, reason: str) -> None:
        net_a = world.get_net(pos_a)
        net_b = world.get_net(pos_b)
        if net_a is None or net_b is None or net_a == net_b:
            return
        if frozenset((net_a, net_b)) in allowed:
            return
        pair_key = (min(pos_a, pos_b), max(pos_a, pos_b), reason)
        if pair_key in seen:
            return
        seen.add(pair_key)
        issues.append(
            CrosstalkIssue(
                pos_a=pos_a,
                net_a=net_a,
                pos_b=pos_b,
                net_b=net_b,
                reason=reason,
            )
        )

    # 1. Dust-to-dust signal coupling and dust-to-conductor weak powering.
    for pos, conns in dust_conns.items():
        for target in world.dust_signal_targets(pos):
            report(pos, target, "adjacent dust signal coupling")

        below = pos.down()
        if world.get_block(below).is_conductor:
            report(pos, below, "dust weakly powers conductor below")
        for direction in HORIZONTAL_DIRECTIONS:
            if conns[direction] is not WireSide.NONE:
                side_pos = pos.offset(direction)
                if world.get_block(side_pos).is_conductor:
                    report(pos, side_pos, "dust weakly powers adjacent conductor")

    # 2. Active source -> conductor strong powering, conductor -> dust, and direct coupling.
    for pos, block in world.iter_blocks():
        kind = block.kind
        if kind in (BlockType.REPEATER, BlockType.COMPARATOR):
            assert block.facing is not None
            front = pos.offset(block.facing)
            front_block = world.get_block(front)
            if front_block.kind is not BlockType.AIR:
                report(pos, front, f"{kind.value} output drives neighbor")
            if front_block.is_conductor:
                for direction in ALL_DIRECTIONS:
                    adj = front.offset(direction)
                    if adj != pos and world.get_block(adj).kind is BlockType.DUST:
                        report(pos, adj, f"{kind.value} strongly powers conductor feeding dust")
        elif kind is BlockType.TORCH:
            above = pos.up()
            if world.get_block(above).is_conductor:
                report(pos, above, "torch strongly powers conductor above")
                for direction in ALL_DIRECTIONS:
                    adj = above.offset(direction)
                    if world.get_block(adj).kind is BlockType.DUST:
                        report(pos, adj, "torch strongly powers conductor feeding dust")
            for direction in ALL_DIRECTIONS:
                if direction is block.attached:
                    continue
                adj = pos.offset(direction)
                if world.get_block(adj).kind is BlockType.DUST:
                    report(pos, adj, "torch directly powers adjacent dust")
        elif kind in (BlockType.LEVER, BlockType.BUTTON, BlockType.REDSTONE_BLOCK):
            for direction in ALL_DIRECTIONS:
                adj = pos.offset(direction)
                if world.get_block(adj).kind is BlockType.DUST:
                    report(pos, adj, f"{kind.value} directly powers adjacent dust")

    return issues
