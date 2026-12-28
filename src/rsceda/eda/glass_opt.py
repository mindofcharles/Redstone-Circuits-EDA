"""Post-routing support-material optimizer: prune orphan GLASS and downgrade safe GLASS to SOLID.

During 3D standard-cell placement and A* routing, using ``GLASS`` underneath active
components prevents diagonal dust cutting and weak-power crosstalk while exploring
tight ``Y = 2`` stacks. Once a complete module is materialized, this pass removes any
unused ``GLASS`` blocks and replaces every electrically redundant ``GLASS`` support
with a normal opaque ``SOLID`` block while guaranteeing:

- Zero lost dust connections (never cuts any diagonal climb or descent).
- Zero cross-net or cross-segment new dust edges (ordinary same-net, same-segment
  ``+1 Y`` climbs safely convert from one-way glass steps to normal ``SOLID`` ramps).
- Exact preservation of all horizontal dust ``WireSide`` states.
- Zero strong/weak power leakage or ``check_crosstalk`` violations on all six faces.
"""

from __future__ import annotations

from dataclasses import dataclass

from rsceda.hdl.module import Module
from rsceda.sim.types import (
    Block,
    BlockType,
    Direction,
    HORIZONTAL_DIRECTIONS,
    Vec3,
    WireSide,
)


@dataclass(frozen=True)
class GlassOptStats:
    """Summary of support-material reductions performed by ``optimize_glass_supports``."""

    initial_glass: int
    pruned_orphan_glass: int
    converted_to_solid: int
    remaining_glass: int


def _needs_floor_support(blk: Block) -> bool:
    return blk.kind in (
        BlockType.DUST,
        BlockType.REPEATER,
        BlockType.COMPARATOR,
    ) or (blk.kind is BlockType.TORCH and blk.attached is Direction.DOWN)


def optimize_glass_supports(
    module: Module,
    *,
    protected_glass: set[Vec3] | None = None,
    segment_map: dict[Vec3, tuple[str, int]] | None = None,
) -> GlassOptStats:
    """In-place remove redundant ``GLASS`` blocks and convert safe ``GLASS`` to ``SOLID``.

    Parameters
    ----------
    module:
        Verified ``Module`` to optimize in place.
    protected_glass:
        Optional set of coordinates that must stay ``GLASS`` (for example, voxels
        horizontally adjacent to a recessed bottom-face output pocket where an external
        ``DUST`` wire will attach later).
    segment_map:
        Optional mapping ``pos -> (net_name, segment_id)`` for routed active voxels.
        When provided, an ordinary ``+1 Y`` diagonal climb where the lower and upper
        ``DUST`` voxels belong to the exact same ``(net_name, segment_id)`` can safely
        convert its ``GLASS`` support to ``SOLID`` whenever no other neighbor conflicts.
    """
    protected = protected_glass or set()
    segs = segment_map or {}

    initial_glass = sum(
        1 for blk in module._blocks.values() if blk.kind is BlockType.GLASS
    )

    # Pass 1: Remove orphan GLASS blocks that do not support any component directly above.
    pruned = 0
    for pos in sorted(list(module._blocks)):
        blk = module._blocks.get(pos)
        if blk is None or blk.kind is not BlockType.GLASS:
            continue
        if pos in protected:
            continue
        if not _needs_floor_support(module.get_block(pos.up())):
            module.set_block(pos, Block.air())
            pruned += 1

    # Pass 2: Greedily replace electrically unnecessary GLASS supports with SOLID.
    world = module.to_world(validate=False, verify_crosstalk=False)
    converted = 0
    glass_positions = sorted(
        p for p, b in world._blocks.items() if b.kind is BlockType.GLASS
    )

    for pos in glass_positions:
        if pos in protected:
            continue
        up_pos = pos.up()
        above = world.get_block(up_pos)
        above_net = world.get_net(up_pos)
        above_seg = segs.get(up_pos)
        powered_from_above = above.kind is BlockType.DUST

        # Collect local 3x3x3 dusts up front so we can check both neighbor power & dust edges.
        local_dusts: list[Vec3] = []
        px, py, pz = pos.x, pos.y, pos.z
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    q = Vec3(px + dx, py + dy, pz + dz)
                    if world.get_block(q).kind is BlockType.DUST:
                        local_dusts.append(q)

        old_targets: dict[Vec3, set[Vec3]] = {}
        old_in: dict[Vec3, set[Vec3]] = {}
        old_conns: dict[Vec3, dict[Direction, WireSide]] = {}
        for q in local_dusts:
            old_targets[q] = set(world.dust_signal_targets(q))
            old_in[q] = set(world.dust_signal_neighbors(q))
            old_conns[q] = world.compute_dust_connections(q)

        # 1. Verify no unintended power injection or weak-power read on the other 5 faces.
        unsafe = False
        below = world.get_block(pos.down())
        # Track if a single safe external/same-segment source weakly/strongly powers pos
        # while nothing else reads it.
        extra_driver_net: str | None = None
        below_is_torch = below.kind is BlockType.TORCH
        if below_is_torch:
            # Below TORCH strongly powers SOLID(pos): ONLY safe if above is REPEATER/COMPARATOR
            # (never reads from below!) and NO horizontal face touches any reader/driver/DUST.
            if above.kind not in (BlockType.REPEATER, BlockType.COMPARATOR):
                unsafe = True
            else:
                extra_driver_net = world.get_net(pos.down())
        elif below.kind in (BlockType.LEVER, BlockType.BUTTON) and below.attached is Direction.UP:
            unsafe = True
        elif powered_from_above and below.kind is BlockType.LAMP:
            unsafe = True

        if not unsafe:
            for d in HORIZONTAL_DIRECTIONS:
                q = pos.offset(d)
                nb = world.get_block(q)
                nk = nb.kind
                if nk is BlockType.AIR or nk is BlockType.GLASS or nk is BlockType.SOLID:
                    continue
                if nk is BlockType.DUST:
                    if below_is_torch:
                        # Strongly powered SOLID above torch would directly power horizontal DUST!
                        unsafe = True
                        break
                    if old_conns[q][d.opposite] is not WireSide.NONE:
                        # Horizontal DUST pointing into pos weakly powers pos.
                        # Safe if (a) pos is an ordinary same-net, same-segment +1 Y climb
                        # (q already climbs up into above=DUST), OR (b) above is REPEATER/COMPARATOR
                        # and pos has no other readers/drivers on any face.
                        q_seg = segs.get(q)
                        if (
                            powered_from_above
                            and above_seg is not None
                            and q_seg == above_seg
                            and up_pos in old_targets[q]
                        ):
                            continue
                        if above.kind in (BlockType.REPEATER, BlockType.COMPARATOR):
                            q_net = world.get_net(q)
                            if extra_driver_net is None or extra_driver_net == q_net:
                                extra_driver_net = q_net
                                continue
                        unsafe = True
                        break
                elif nk is BlockType.REPEATER:
                    assert nb.facing is not None
                    if nb.facing is d.opposite:
                        unsafe = True
                        break
                    if (powered_from_above or below_is_torch or extra_driver_net is not None) and nb.facing is d:
                        unsafe = True
                        break
                elif nk is BlockType.COMPARATOR:
                    assert nb.facing is not None
                    if nb.facing is d.opposite or nb.facing is d:
                        unsafe = True
                        break
                elif nk is BlockType.TORCH:
                    if nb.attached is d.opposite:
                        unsafe = True
                        break
                elif nk in (BlockType.LEVER, BlockType.BUTTON):
                    if nb.attached is d.opposite:
                        unsafe = True
                        break
                elif nk is BlockType.LAMP:
                    if powered_from_above or below_is_torch or extra_driver_net is not None:
                        unsafe = True
                        break

        # If extra_driver_net was found on a horizontal face after seeing an earlier reader REPEATER/LAMP:
        if not unsafe and extra_driver_net is not None:
            for d in HORIZONTAL_DIRECTIONS:
                q = pos.offset(d)
                nb = world.get_block(q)
                if nb.kind is BlockType.REPEATER and nb.facing is d:
                    unsafe = True
                    break
                if nb.kind is BlockType.LAMP:
                    unsafe = True
                    break
            if below.kind is BlockType.LAMP:
                unsafe = True

        if unsafe:
            continue

        # 2. Verify exact dust-graph safety in the 3x3x3 neighborhood when pos flips GLASS -> SOLID.
        world._blocks[pos] = Block.solid()
        dust_bad = False
        for q in local_dusts:
            new_conn = world.compute_dust_connections(q)
            if new_conn != old_conns[q]:
                dust_bad = True
                break
            new_tgt = set(world.dust_signal_targets(q))
            new_in = set(world.dust_signal_neighbors(q))
            # Never lose ANY existing directed dust edge (never cut any climb or descent).
            if not old_targets[q].issubset(new_tgt) or not old_in[q].issubset(new_in):
                dust_bad = True
                break
            # Any newly added outgoing edge u -> v is allowed ONLY when u == pos.up() stepping down
            # to a same-net, same-segment neighbor v that already climbed up into u!
            added_out = new_tgt - old_targets[q]
            if added_out:
                if q != up_pos or above_seg is None:
                    dust_bad = True
                    break
                for v in added_out:
                    if segs.get(v) != above_seg or up_pos not in old_targets.get(v, ()):
                        dust_bad = True
                        break
                if dust_bad:
                    break
            added_in = new_in - old_in[q]
            if added_in:
                if above_seg is None or segs.get(q) != above_seg:
                    dust_bad = True
                    break
                for u in added_in:
                    if u != up_pos or up_pos not in old_targets[q]:
                        dust_bad = True
                        break
                if dust_bad:
                    break

        if dust_bad:
            world._blocks[pos] = Block.glass()
            continue

        # Safe conversion: assign the single powering net tag (or None if completely unpowered).
        if powered_from_above:
            new_net = above_net
        else:
            new_net = extra_driver_net
        if new_net is not None:
            world._nets[pos] = new_net
        else:
            world._nets.pop(pos, None)
        owner = module._owners.get(pos)
        module.set_block(
            pos,
            Block.solid(),
            net=new_net,
            owner=owner,
            allow_overwrite=True,
        )
        converted += 1

    remaining_glass = initial_glass - pruned - converted
    return GlassOptStats(
        initial_glass=initial_glass,
        pruned_orphan_glass=pruned,
        converted_to_solid=converted,
        remaining_glass=remaining_glass,
    )
