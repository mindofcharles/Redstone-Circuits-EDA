"""Spacious, crosstalk-safe three-dimensional Redstone routing utilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rsceda.hdl.module import Module
from rsceda.sim.types import Block, BlockType, Direction, Vec3, as_vec3


@dataclass(frozen=True)
class RouteResult:
    """Summary returned by a routing helper."""

    end: Vec3
    repeaters_placed: int
    added_delay_rt: int
    dust_since_refresh: int


def _place_supported(
    mod: Module,
    pos: Vec3,
    block: Block,
    *,
    support: Block,
    net: str | None,
    allow_shared_solid: bool,
) -> None:
    below = pos.down()
    if mod.get_block(below).kind is BlockType.AIR:
        mod.set_block(below, support, allow_shared_solid=allow_shared_solid)
    mod.set_block(pos, block, net=net, allow_shared_solid=allow_shared_solid)


def route_straight(
    mod: Module,
    start: Vec3 | tuple[int, int, int],
    direction: Direction,
    length: int,
    *,
    support: Block | None = None,
    repeater_interval: int = 13,
    dust_since_refresh: int = 0,
    include_start: bool = True,
    net: str | None = None,
    allow_shared_solid: bool = True,
) -> RouteResult:
    """Lay a horizontal Redstone line with automatic repeater refresh.

    ``length`` is the number of steps along ``direction`` from ``start``.
    A length of 0 places only ``start`` (if ``include_start`` is True).
    """
    if not direction.is_horizontal:
        raise ValueError("route_straight requires a horizontal direction")
    if length < 0:
        raise ValueError("length must be non-negative")
    if not (1 <= repeater_interval <= 14):
        raise ValueError("repeater_interval must be in 1..14")

    sup = support if support is not None else Block.solid()
    pos = as_vec3(start)
    dist = dust_since_refresh
    repeaters = 0

    step_start = 0 if include_start else 1
    for step in range(step_start, length + 1):
        cur = pos.offset(direction, step)
        if dist >= repeater_interval and step < length:
            _place_supported(
                mod,
                cur,
                Block.repeater(direction, delay=1),
                support=sup,
                net=net,
                allow_shared_solid=allow_shared_solid,
            )
            repeaters += 1
            dist = 0
        else:
            _place_supported(
                mod,
                cur,
                Block.dust(),
                support=sup,
                net=net,
                allow_shared_solid=allow_shared_solid,
            )
            dist += 1

    return RouteResult(
        end=pos.offset(direction, length),
        repeaters_placed=repeaters,
        added_delay_rt=repeaters,
        dust_since_refresh=dist,
    )


def place_staircase(
    mod: Module,
    start: Vec3 | tuple[int, int, int],
    direction: Direction,
    delta_y: int,
    *,
    use_glass_up: bool = False,
    repeater_interval: int = 13,
    dust_since_refresh: int = 0,
    net: str | None = None,
    allow_shared_solid: bool = True,
) -> RouteResult:
    """Build a 1-wide horizontal-stepping staircase rising or falling by delta_y.

    When going downward, conductive SOLID blocks are always used because GLASS
    blocks downward dust propagation in Minecraft Java Edition.
    When going upward, setting ``use_glass_up=True`` places GLASS steps so the
    staircase acts as a zero-delay upward-only diode.
    """
    if not direction.is_horizontal:
        raise ValueError("place_staircase requires a horizontal direction")
    if delta_y == 0:
        return RouteResult(
            end=as_vec3(start),
            repeaters_placed=0,
            added_delay_rt=0,
            dust_since_refresh=dust_since_refresh,
        )

    cur = as_vec3(start)
    dy_step = 1 if delta_y > 0 else -1
    steps = abs(delta_y)
    step_support = Block.glass() if (delta_y > 0 and use_glass_up) else Block.solid()
    dist = dust_since_refresh
    repeaters = 0

    for _ in range(steps):
        if dist >= repeater_interval:
            # Insert a flat repeater landing before stepping vertically.
            cur = cur.offset(direction)
            _place_supported(
                mod,
                cur,
                Block.repeater(direction, delay=1),
                support=Block.solid(),
                net=net,
                allow_shared_solid=allow_shared_solid,
            )
            repeaters += 1
            cur = cur.offset(direction)
            _place_supported(
                mod,
                cur,
                Block.dust(),
                support=Block.solid(),
                net=net,
                allow_shared_solid=allow_shared_solid,
            )
            dist = 1

        cur = Vec3(cur.x + direction.dx, cur.y + dy_step, cur.z + direction.dz)
        _place_supported(
            mod,
            cur,
            Block.dust(),
            support=step_support,
            net=net,
            allow_shared_solid=allow_shared_solid,
        )
        dist += 1

    return RouteResult(
        end=cur,
        repeaters_placed=repeaters,
        added_delay_rt=repeaters,
        dust_since_refresh=dist,
    )


def route_manhattan(
    mod: Module,
    start: Vec3 | tuple[int, int, int],
    end: Vec3 | tuple[int, int, int],
    *,
    order: str = "xz",
    repeater_interval: int = 13,
    dust_since_refresh: int = 0,
    include_start: bool = True,
    net: str | None = None,
    allow_shared_solid: bool = True,
) -> RouteResult:
    """Route a single Redstone signal along axis-aligned horizontal segments.

    Requires ``start.y == end.y``; combine with ``place_staircase`` or
    ``place_torch_tower`` for explicit vertical elevation changes.
    """
    s = as_vec3(start)
    e = as_vec3(end)
    if s.y != e.y:
        raise ValueError(
            f"route_manhattan requires equal y coordinates, got {s.y} and {e.y}"
        )
    if order not in ("xz", "zx"):
        raise ValueError("order must be 'xz' or 'zx'")

    cur = s
    dist = dust_since_refresh
    repeaters = 0
    first = include_start

    axes = ("x", "z") if order == "xz" else ("z", "x")
    for axis in axes:
        delta = (e.x - cur.x) if axis == "x" else (e.z - cur.z)
        if delta == 0:
            continue
        if axis == "x":
            direction = Direction.EAST if delta > 0 else Direction.WEST
        else:
            direction = Direction.SOUTH if delta > 0 else Direction.NORTH
        res = route_straight(
            mod,
            cur,
            direction,
            abs(delta),
            repeater_interval=repeater_interval,
            dust_since_refresh=dist,
            include_start=first,
            net=net,
            allow_shared_solid=allow_shared_solid,
        )
        cur = res.end
        dist = res.dust_since_refresh
        repeaters += res.repeaters_placed
        first = False

    if first:
        # start == end and include_start is True
        _place_supported(
            mod,
            cur,
            Block.dust(),
            support=Block.solid(),
            net=net,
            allow_shared_solid=allow_shared_solid,
        )
        dist += 1

    return RouteResult(
        end=cur,
        repeaters_placed=repeaters,
        added_delay_rt=repeaters,
        dust_since_refresh=dist,
    )


def route_bus(
    mod: Module,
    starts: list[Vec3 | tuple[int, int, int]] | tuple[Vec3 | tuple[int, int, int], ...],
    direction: Direction,
    length: int,
    *,
    repeater_interval: int = 13,
    net_prefix: str | None = None,
    allow_shared_solid: bool = True,
) -> list[RouteResult]:
    """Route a parallel multi-bit bus straight along ``direction``.

    Validates that adjacent lanes are separated by at least 2 blocks laterally
    so parallel Redstone dust lines cannot crosstalk.
    """
    if not direction.is_horizontal:
        raise ValueError("route_bus requires a horizontal direction")
    pts = [as_vec3(p) for p in starts]
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            a, b = pts[i], pts[j]
            if a.y == b.y:
                lateral = abs(a.z - b.z) if direction in (Direction.EAST, Direction.WEST) else abs(a.x - b.x)
                if lateral < 2:
                    raise ValueError(
                        f"Bus lanes {i} ({a}) and {j} ({b}) have lateral spacing {lateral} < 2; "
                        "minimum spacing of 2 is required to avoid dust crosstalk"
                    )

    results: list[RouteResult] = []
    for idx, p in enumerate(pts):
        lane_net = f"{net_prefix}[{idx}]" if net_prefix is not None else None
        results.append(
            route_straight(
                mod,
                p,
                direction,
                length,
                repeater_interval=repeater_interval,
                net=lane_net,
                allow_shared_solid=allow_shared_solid,
            )
        )
    return results


def place_torch_tower(
    mod: Module,
    base_solid: Vec3 | tuple[int, int, int],
    stages: int,
    *,
    net: str | None = None,
    allow_shared_solid: bool = True,
) -> Vec3:
    """Build a vertical Redstone torch tower starting from ``base_solid``.

    Each stage adds a floor torch at y + 1 and a conductive solid block at y + 2.
    An even number of stages preserves signal polarity; an odd number inverts it.
    Returns the coordinate of the topmost solid block.
    """
    if stages < 1:
        raise ValueError("stages must be at least 1")
    cur = as_vec3(base_solid)
    mod.set_block(cur, Block.solid(), net=net, allow_shared_solid=allow_shared_solid)
    for _ in range(stages):
        torch_pos = cur.up(1)
        top_solid = cur.up(2)
        mod.set_block(torch_pos, Block.torch(Direction.DOWN), net=net)
        mod.set_block(top_solid, Block.solid(), net=net, allow_shared_solid=allow_shared_solid)
        cur = top_solid
    return cur


def place_glass_ladder(
    mod: Module,
    base_dust: Vec3 | tuple[int, int, int],
    direction: Direction,
    steps: int,
    *,
    net: str | None = None,
    allow_shared_solid: bool = True,
) -> Vec3:
    """Build a compact 2-block-wide alternating upward GLASS+DUST diode tower.

    Signals travel straight up with zero tick delay and cannot travel downward.
    ``steps`` must be between 1 and 14 so the signal reaches the top without decaying to 0.
    Returns the coordinate of the topmost DUST block.
    """
    if not direction.is_horizontal:
        raise ValueError("place_glass_ladder requires a horizontal direction")
    if not (1 <= steps <= 14):
        raise ValueError("glass ladder steps must be between 1 and 14")

    cur = as_vec3(base_dust)
    _place_supported(
        mod,
        cur,
        Block.dust(),
        support=Block.solid(),
        net=net,
        allow_shared_solid=allow_shared_solid,
    )
    forward = direction
    for _ in range(steps):
        nxt = Vec3(cur.x + forward.dx, cur.y + 1, cur.z + forward.dz)
        mod.set_block(nxt.down(), Block.glass(), allow_shared_solid=allow_shared_solid)
        mod.set_block(nxt, Block.dust(), net=net)
        cur = nxt
        forward = forward.opposite
    return cur


def place_folded_descent(
    mod: Module,
    bottom: Vec3,
    forward: Direction,
    height: int,
    *,
    net: str,
) -> tuple[Vec3, Direction]:
    """Feed a bottom dust tap from above in a one-wide, four-block-deep lane.

    Each two-block drop refreshes the signal with a repeater and reverses the
    horizontal direction. The conductive support under ``bottom`` can feed
    a repeater facing ``forward`` one block lower. Return the input repeater
    position and direction so matching lanes can be connected as one bus.
    """
    if not forward.is_horizontal or height < 2 or height % 2:
        raise ValueError("A folded descent requires a horizontal direction and a positive even height")

    folds = height // 2
    direction = forward.opposite if folds % 2 else forward
    cur = bottom.up(height)
    if direction is forward.opposite:
        cur = cur.offset(forward, 3)
    entry_dir = direction
    entry = cur.offset(entry_dir.opposite)

    def repeater(pos: Vec3, facing: Direction) -> None:
        mod.set_block(pos.down(), Block.glass())
        mod.set_block(pos, Block.repeater(facing), net=net)

    def wire(pos: Vec3) -> None:
        mod.set_block(pos.down(), Block.solid(), net=net)
        mod.set_block(pos, Block.dust(), net=net)

    repeater(entry, entry_dir)
    wire(cur)
    for _ in range(folds):
        cur = cur.down().offset(direction)
        repeater(cur, direction)
        wire(cur.offset(direction))
        cur = cur.down().offset(direction, 2)
        wire(cur)
        direction = direction.opposite
    return entry, entry_dir


def place_rising_trace(mod: Module, path: Sequence[Vec3], *, net: str) -> None:
    """Wire horizontal and upward dust steps, refreshing at straight sections.

    The path starts next to a powered terminal. Use horizontal unit steps
    with optional one-block rises. Existing floors at the start can carry
    a signal from an adjacent repeater through the support block.
    """
    refresh: dict[int, Direction] = {}
    last_straight: tuple[int, Direction] | None = None
    distance = 0
    for i, pos in enumerate(path):
        distance += 1
        if 0 < i < len(path) - 1:
            delta = path[i + 1].sub(pos)
            if delta.y == 0 and delta == pos.sub(path[i - 1]):
                facing = next(d for d in Direction if pos.offset(d) == path[i + 1])
                last_straight = (i, facing)
        if distance >= 14:
            if last_straight is None:
                raise ValueError("A long dust trace needs a straight section for signal refresh")
            index, facing = last_straight
            refresh[index] = facing
            distance = i - index
            last_straight = None
    for i, pos in enumerate(path):
        block = Block.repeater(refresh[i]) if i in refresh else Block.dust()
        _place_supported(mod, pos, block, support=Block.glass(), net=net, allow_shared_solid=False)
