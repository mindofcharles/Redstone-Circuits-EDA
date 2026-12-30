"""Three-layer crosstalk-free Redstone crossbar interconnect router."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rsceda.hdl.module import Module
from rsceda.sim.types import Block, BlockType, Direction, Vec3


@dataclass(frozen=True)
class CrossbarResult:
    """Geometry summary produced by ``build_crossbar``."""

    exit_x: int
    dst_positions: dict[int, Vec3]


def _set_support(mod: Module, pos: Vec3, block: Block) -> None:
    if mod.get_block(pos).kind is BlockType.AIR:
        mod.set_block(pos, block, allow_shared_solid=True)


def _lift_3_glass(
    mod: Module,
    base: Vec3,
    *,
    net: str | None,
) -> Vec3:
    """Lift a signal +3 in Y from ``base`` (DUST) to ``(base.x + 1, base.y + 3, base.z)``.

    Uses a 2-block-wide (X) by 1-block-wide (Z) alternating GLASS ladder so the
    signal travels upward with zero tick delay and never leaks downward.
    """
    x, y, z = base.x, base.y, base.z
    # Step 1: (x+1, y+1, z) on GLASS(x+1, y, z)
    mod.set_block((x + 1, y, z), Block.glass())
    mod.set_block((x + 1, y + 1, z), Block.dust(), net=net)
    # Step 2: (x, y+2, z) on GLASS(x, y+1, z)
    mod.set_block((x, y + 1, z), Block.glass())
    mod.set_block((x, y + 2, z), Block.dust(), net=net)
    # Step 3: (x+1, y+3, z) on GLASS(x+1, y+2, z)
    mod.set_block((x + 1, y + 2, z), Block.glass())
    mod.set_block((x + 1, y + 3, z), Block.dust(), net=net)
    return Vec3(x + 1, y + 3, z)


def _resolve_crossbar_layout(layout: Any) -> tuple[int, bool]:
    if layout is None:
        return 5, True
    if isinstance(layout, str):
        key = layout.strip().lower()
        if key in ("compact", "dense"):
            return 5, True
        if key == "spacious":
            return 6, False
        raise ValueError(
            f"Unknown layout profile {layout!r}; expected 'dense', 'compact', or 'spacious'"
        )
    if hasattr(layout, "crossbar_col_pitch") and hasattr(layout, "crossbar_pack"):
        return int(layout.crossbar_col_pitch), bool(layout.crossbar_pack)
    raise TypeError(f"Expected LayoutConfig, str, or None; got {type(layout).__name__}")


def build_crossbar(
    mod: Module,
    *,
    x_in: int,
    y_base: int,
    routes: list[tuple[int, int, str]],
    col_pitch: int | None = None,
    pack_columns: bool | None = None,
    layout: Any = None,
) -> CrossbarResult:
    """Route arbitrary 1-to-1 or 1-to-many connections in 3D with zero crosstalk.

    Each entry in ``routes`` is ``(src_z, dst_z, net_name)``.
    - All distinct ``src_z`` values must be separated by at least 2 blocks.
    - All ``dst_z`` values must be unique and separated by at least 2 blocks.
    - Routes sharing the same ``src_z`` (fanout) must share the same ``net_name``.

    Topology (total height 7 blocks above ``y_base - 1``):
    - Layer 1 (``y = y_base``): Eastward entry tracks from ``x_in`` to each source's
      unique turn column ``x_turn``.
    - Layer 2 (``y = y_base + 3``): North/South tracks on ``GLASS`` along ``x_turn + 1``,
      spaced by 6 blocks in X so columns are fully air-isolated.
    - Layer 3 (``y = y_base + 6``): Eastward exit tracks on ``GLASS`` along ``dst_z``,
      followed by a parallel solid downward staircase back to ``y = y_base`` at ``exit_x``.
    """
    if not routes:
        return CrossbarResult(exit_x=x_in, dst_positions={})

    # Group destinations by source Z and validate spacing/uniqueness.
    src_to_dsts: dict[int, list[int]] = {}
    src_to_net: dict[int, str] = {}
    seen_dsts: set[int] = set()

    for src_z, dst_z, net_name in routes:
        if dst_z in seen_dsts:
            raise ValueError(f"Duplicate destination z={dst_z} in crossbar")
        seen_dsts.add(dst_z)
        if src_z in src_to_net and src_to_net[src_z] != net_name:
            raise ValueError(
                f"Conflicting net names for fanout source z={src_z}: "
                f"{src_to_net[src_z]!r} vs {net_name!r}"
            )
        src_to_net[src_z] = net_name
        src_to_dsts.setdefault(src_z, []).append(dst_z)

    unique_srcs = sorted(src_to_dsts)
    for i in range(len(unique_srcs) - 1):
        if unique_srcs[i + 1] - unique_srcs[i] < 2:
            raise ValueError(
                f"Source lanes z={unique_srcs[i]} and z={unique_srcs[i + 1]} "
                "must be separated by at least 2 blocks"
            )

    sorted_dsts = sorted(seen_dsts)
    for i in range(len(sorted_dsts) - 1):
        if sorted_dsts[i + 1] - sorted_dsts[i] < 2:
            raise ValueError(
                f"Destination lanes z={sorted_dsts[i]} and z={sorted_dsts[i + 1]} "
                "must be separated by at least 2 blocks"
            )

    default_col_pitch, default_pack = _resolve_crossbar_layout(layout)
    eff_col_pitch = default_col_pitch if col_pitch is None else col_pitch
    eff_pack = default_pack if pack_columns is None else pack_columns
    if eff_col_pitch < 5:
        raise ValueError("col_pitch must be at least 5")

    # Compute each source's vertical Z interval [min_z, max_z] and pack
    # non-overlapping intervals into shared X columns via Left-Edge packing!
    intervals: list[tuple[int, int, int]] = []  # (min_z, max_z, src_z)
    for src_z in unique_srcs:
        dsts = src_to_dsts[src_z]
        intervals.append((min(src_z, min(dsts)), max(src_z, max(dsts)), src_z))
    if eff_pack:
        intervals.sort(key=lambda item: (item[0], item[1]))

    z_gap = 3  # Minimum empty Z buffer between two independent nets sharing one X column.
    col_ends: list[int] = []  # max_z currently occupied in each packed column
    src_col_idx: dict[int, int] = {}
    for min_z, max_z, src_z in intervals:
        placed_col: int | None = None
        if eff_pack:
            for cidx, cur_end in enumerate(col_ends):
                if cur_end + z_gap <= min_z:
                    col_ends[cidx] = max_z
                    placed_col = cidx
                    break
        if placed_col is None:
            placed_col = len(col_ends)
            col_ends.append(max_z)
        src_col_idx[src_z] = placed_col

    col_pitch = eff_col_pitch
    num_cols = len(col_ends)
    x_first_turn = x_in + 4
    x_after_cols = x_first_turn + (num_cols - 1) * col_pitch + 5

    y_mid = y_base + 3
    y_top = y_base + 6

    dst_start_x: dict[int, tuple[int, str]] = {}

    for src_z in unique_srcs:
        net = src_to_net[src_z]
        dsts = sorted(src_to_dsts[src_z])
        x_turn = x_first_turn + src_col_idx[src_z] * col_pitch

        # 1. Layer 1: East track along y_base from x_in to x_turn.
        # Entry REPEATER(EAST) at x_in accepts any incoming power 1..15, and a
        # REPEATER(EAST) at x_turn - 1 ensures the glass lift base always starts at 15.
        dist = 0
        for x in range(x_in, x_turn + 1):
            _set_support(mod, Vec3(x, y_base - 1, src_z), Block.solid())
            if x == x_in or x == x_turn - 1:
                mod.set_block(
                    (x, y_base, src_z),
                    Block.repeater(Direction.EAST, delay=1),
                    net=net,
                )
                dist = 0
            elif x == x_turn:
                mod.set_block((x, y_base, src_z), Block.dust(), net=net)
                dist += 1
            elif dist >= 10 and x < x_turn - 2:
                mod.set_block(
                    (x, y_base, src_z),
                    Block.repeater(Direction.EAST, delay=1),
                    net=net,
                )
                dist = 0
            else:
                mod.set_block((x, y_base, src_z), Block.dust(), net=net)
                dist += 1

        # 2. Lift 1: y_base -> y_mid at (x_turn, y_base, src_z) -> (x_turn + 1, y_mid, src_z)
        mid_entry = _lift_3_glass(mod, Vec3(x_turn, y_base, src_z), net=net)
        x_spine = mid_entry.x  # == x_turn + 1
        tap_zs = set(dsts)

        # 3. Layer 2: North and South arms from src_z along x_spine at y_mid over GLASS.
        min_z = min(src_z, dsts[0])
        max_z = max(src_z, dsts[-1])

        # North arm (from src_z - 1 down to min_z)
        if min_z < src_z:
            dist = 4  # Entry power at mid_entry is 12 (3 ladder hops used)
            for z in range(src_z - 1, min_z - 1, -1):
                mod.set_block((x_spine, y_mid - 1, z), Block.glass())
                if z not in tap_zs and dist >= 10 and z > min_z:
                    mod.set_block(
                        (x_spine, y_mid, z),
                        Block.repeater(Direction.NORTH, delay=1),
                        net=net,
                    )
                    dist = 0
                else:
                    mod.set_block((x_spine, y_mid, z), Block.dust(), net=net)
                    dist += 1

        # South arm (from src_z + 1 up to max_z)
        if max_z > src_z:
            dist = 4
            for z in range(src_z + 1, max_z + 1):
                mod.set_block((x_spine, y_mid - 1, z), Block.glass())
                if z not in tap_zs and dist >= 10 and z < max_z:
                    mod.set_block(
                        (x_spine, y_mid, z),
                        Block.repeater(Direction.SOUTH, delay=1),
                        net=net,
                    )
                    dist = 0
                else:
                    mod.set_block((x_spine, y_mid, z), Block.dust(), net=net)
                    dist += 1

        # 4. Lift 2 at each dst_z: REPEATER(EAST) at (x_spine + 1, y_mid, dst_z) ->
        #    DUST(x_spine + 2, y_mid, dst_z) -> glass ladder to (x_spine + 3, y_top, dst_z).
        for dst_z in dsts:
            x_rep = x_spine + 1
            x_lift = x_spine + 2
            mod.set_block((x_rep, y_mid - 1, dst_z), Block.glass())
            mod.set_block(
                (x_rep, y_mid, dst_z),
                Block.repeater(Direction.EAST, delay=1),
                net=net,
            )
            mod.set_block((x_lift, y_mid - 1, dst_z), Block.glass())
            mod.set_block((x_lift, y_mid, dst_z), Block.dust(), net=net)
            top_pos = _lift_3_glass(mod, Vec3(x_lift, y_mid, dst_z), net=net)
            dst_start_x[dst_z] = (top_pos.x, net)

    # 5. Layer 3: East tracks at y_top over GLASS from each destination's top_pos.x to x_after_cols,
    #    followed by a uniform 6-step solid downward staircase back to y_base and output booster.
    exit_x = x_after_cols + 8
    dst_positions: dict[int, Vec3] = {}

    for dst_z in sorted_dsts:
        start_x, net = dst_start_x[dst_z]
        # start_x already has DUST at power 12 (dist = 4).
        dist = 4
        for x in range(start_x + 1, x_after_cols + 1):
            mod.set_block((x, y_top - 1, dst_z), Block.glass())
            if x == x_after_cols - 1:
                # Refresh right before descending so the 6-step solid staircase starts at 15.
                mod.set_block(
                    (x, y_top, dst_z),
                    Block.repeater(Direction.EAST, delay=1),
                    net=net,
                )
                dist = 0
            elif x == x_after_cols:
                # Top step of solid downward staircase MUST sit on SOLID so signal travels down.
                mod.set_block(
                    (x, y_top - 1, dst_z),
                    Block.solid(),
                    net=net,
                    allow_overwrite=True,
                )
                mod.set_block((x, y_top, dst_z), Block.dust(), net=net)
                dist += 1
            elif dist >= 10 and x < x_after_cols - 2:
                mod.set_block(
                    (x, y_top, dst_z),
                    Block.repeater(Direction.EAST, delay=1),
                    net=net,
                )
                dist = 0
            else:
                mod.set_block((x, y_top, dst_z), Block.dust(), net=net)
                dist += 1

        # Solid downward staircase: 6 steps from (x_after_cols, y_top) to (x_after_cols + 6, y_base)
        for step in range(1, 7):
            sx = x_after_cols + step
            sy = y_top - step
            mod.set_block((sx, sy - 1, dst_z), Block.solid(), net=net, allow_shared_solid=True)
            mod.set_block((sx, sy, dst_z), Block.dust(), net=net)

        # Output booster at x_after_cols + 7 -> clean output DUST at exit_x (strength 15)
        mod.set_block(
            (x_after_cols + 7, y_base - 1, dst_z),
            Block.solid(),
            allow_shared_solid=True,
        )
        mod.set_block(
            (x_after_cols + 7, y_base, dst_z),
            Block.repeater(Direction.EAST, delay=1),
            net=net,
        )
        mod.set_block(
            (exit_x, y_base - 1, dst_z),
            Block.solid(),
            allow_shared_solid=True,
        )
        mod.set_block((exit_x, y_base, dst_z), Block.dust(), net=net)
        dst_positions[dst_z] = Vec3(exit_x, y_base, dst_z)

    return CrossbarResult(exit_x=exit_x, dst_positions=dst_positions)
