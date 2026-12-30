"""Fixed-cell conflict checking and soft PathFinder crosstalk-halo cost evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rsceda.eda.router.types import HORIZ_DELTAS
from rsceda.sim.types import Block, BlockType, Vec3

if TYPE_CHECKING:
    from rsceda.eda.router.index import VoxelIndex


def compute_fixed_conflict(
    idx: VoxelIndex,
    pos: Vec3,
    blk: Block,
    net_name: str,
    is_tagged: bool,
) -> bool:
    """Compute exact fixed-cell electrical and placement conflict at ``pos``."""
    del is_tagged
    if pos in idx.fixed_blocks or pos in idx.reserved_air:
        return True

    throat_owner = idx.pin_throats.get(pos)
    if throat_owner is not None and throat_owner != net_name:
        return True

    kind = blk.kind
    if kind is BlockType.TORCH and net_name in idx.no_torch_vias:
        return True
    x, y, z = pos.x, pos.y, pos.z
    below = Vec3(x, y - 1, z)
    above = Vec3(x, y + 1, z)
    b_below = idx.fixed_blocks.get(below)
    b_above = idx.fixed_blocks.get(above)

    if kind is BlockType.GLASS:
        return False

    if kind is BlockType.DUST:
        for dy in (-1, 1):
            towner = idx.pin_throats.get(Vec3(x, y + dy, z))
            if towner is not None and towner != net_name:
                return True
        for _, dx, dz in HORIZ_DELTAS:
            for dy in (-1, 0, 1):
                towner = idx.pin_throats.get(Vec3(x + dx, y + dy, z + dz))
                if towner is not None and towner != net_name:
                    return True
        if b_below is not None:
            if b_below.is_conductor and not idx.fixed_coupled_ok(net_name, below):
                return True
            if not b_below.supports_top_dust:
                return True
        if b_above is not None and not idx.fixed_coupled_ok(net_name, above):
            if b_above.kind in (BlockType.TORCH, BlockType.REDSTONE_BLOCK, BlockType.LEVER, BlockType.BUTTON):
                return True
            if b_above.is_conductor:
                if idx.fixed_blocks.get(Vec3(x, y + 2, z)) is not None:
                    return True
                for d, dx, dz in HORIZ_DELTAS:
                    nb = idx.fixed_blocks.get(Vec3(x + dx, y + 1, z + dz))
                    if nb is not None and nb.kind in (BlockType.REPEATER, BlockType.COMPARATOR):
                        if nb.facing is d.opposite:
                            return True
        for d, dx, dz in HORIZ_DELTAS:
            np = Vec3(x + dx, y, z + dz)
            nb = idx.fixed_blocks.get(np)
            if nb is not None:
                if nb.kind is BlockType.COMPARATOR:
                    if not (idx.fixed_coupled_ok(net_name, np) and nb.facing is d.opposite):
                        return True
                elif not idx.fixed_coupled_ok(net_name, np):
                    if nb.kind in (
                        BlockType.DUST,
                        BlockType.TORCH,
                        BlockType.REDSTONE_BLOCK,
                        BlockType.TARGET,
                        BlockType.SOLID,
                    ):
                        return True
                    if nb.kind is BlockType.REPEATER and (nb.facing is d or nb.facing is d.opposite):
                        return True
            for dy in (-1, 1):
                dp = Vec3(x + dx, y + dy, z + dz)
                db = idx.fixed_blocks.get(dp)
                if db is not None and db.kind is BlockType.DUST:
                    if not idx.fixed_coupled_ok(net_name, dp):
                        return True
        return False

    if kind is BlockType.REPEATER:
        assert blk.facing is not None
        f = blk.facing
        front = pos.offset(f)
        rear = pos.offset(f.opposite)
        for p_chk in (above, front, rear):
            to = idx.pin_throats.get(p_chk)
            if to is not None and to != net_name:
                return True
        fb = idx.fixed_blocks.get(front)
        if fb is not None:
            if fb.kind is BlockType.COMPARATOR or not idx.fixed_coupled_ok(net_name, front):
                return True
        rb = idx.fixed_blocks.get(rear)
        if rb is not None and rb.kind is not BlockType.GLASS and not idx.fixed_coupled_ok(net_name, rear):
            return True
        for side_d in (f.rotate_cw(), f.rotate_ccw()):
            sp = pos.offset(side_d)
            sb = idx.fixed_blocks.get(sp)
            if sb is not None and sb.kind in (BlockType.REPEATER, BlockType.COMPARATOR):
                if sb.facing is side_d.opposite and not idx.fixed_coupled_ok(net_name, sp):
                    return True
        return False

    if kind is BlockType.SOLID:
        for tp in (below, above, Vec3(x + 1, y, z), Vec3(x - 1, y, z), Vec3(x, y, z + 1), Vec3(x, y, z - 1)):
            towner = idx.pin_throats.get(tp)
            if towner is not None and towner != net_name:
                return True
        if b_below is not None and b_below.kind in (BlockType.DUST, BlockType.TORCH, BlockType.REDSTONE_BLOCK):
            if not idx.fixed_coupled_ok(net_name, below):
                return True
        if b_above is not None and b_above.kind in (
            BlockType.DUST,
            BlockType.TORCH,
            BlockType.REPEATER,
            BlockType.COMPARATOR,
        ):
            if not idx.fixed_coupled_ok(net_name, above):
                return True
        for d, dx, dz in HORIZ_DELTAS:
            np = Vec3(x + dx, y, z + dz)
            nb = idx.fixed_blocks.get(np)
            if nb is not None:
                if nb.kind is BlockType.COMPARATOR:
                    if not (idx.fixed_coupled_ok(net_name, np) and nb.facing is d.opposite):
                        return True
                elif not idx.fixed_coupled_ok(net_name, np):
                    if nb.kind in (BlockType.DUST, BlockType.TORCH, BlockType.REDSTONE_BLOCK):
                        return True
                    if nb.kind is BlockType.REPEATER and (nb.facing is d or nb.facing is d.opposite):
                        return True
        return False

    if kind is BlockType.TORCH:
        for tp in (above, Vec3(x + 1, y, z), Vec3(x - 1, y, z), Vec3(x, y, z + 1), Vec3(x, y, z - 1)):
            towner = idx.pin_throats.get(tp)
            if towner is not None and towner != net_name:
                return True
        if b_above is not None and not idx.fixed_coupled_ok(net_name, above):
            return True
        for _, dx, dz in HORIZ_DELTAS:
            np = Vec3(x + dx, y, z + dz)
            nb = idx.fixed_blocks.get(np)
            if nb is not None and nb.kind is not BlockType.GLASS:
                if not idx.fixed_coupled_ok(net_name, np):
                    return True
        return False

    return False


def eval_voxel_soft_penalty(
    idx: VoxelIndex,
    pos: Vec3,
    blk: Block,
    net_name: str,
    *,
    pres_weight: float,
    is_tagged: bool = True,
) -> float | None:
    """Return soft PathFinder penalty for placing ``blk`` at ``pos`` for ``net_name``."""
    x, y, z = pos.x, pos.y, pos.z
    if not idx.in_bounds(x, y, z):
        return None
    if idx.has_fixed_conflict(pos, blk, net_name, is_tagged):
        return None

    feedback = idx.feedback_penalty.get((pos, net_name), 0.0)
    hist = idx.history.get(pos, 0.0)
    if idx.use_history_cost:
        feedback += hist
    strict = pres_weight < 0.0
    pen = 0.0 if strict else feedback

    others = idx.routed_at.get(pos)
    if others:
        other_cnt = sum(1 for onet, _, _ in others if onet != net_name)
        if other_cnt > 0:
            pen += pres_weight * (1.5 + hist) * other_cnt

    kind = blk.kind
    if kind is BlockType.GLASS:
        return (None if pen < 0.0 else feedback) if strict else pen

    def _other_at(p: Vec3) -> list[tuple[str, Block, bool]]:
        lst = idx.routed_at.get(p)
        if not lst:
            return []
        return [item for item in lst if item[0] != net_name]

    if kind is BlockType.DUST:
        for _, ob, _ in _other_at(Vec3(x, y - 1, z)):
            if ob.is_conductor or not ob.supports_top_dust:
                pen += pres_weight * (1.2 + idx.history.get(Vec3(x, y - 1, z), 0.0))
        for _, ob, otag in _other_at(Vec3(x, y + 1, z)):
            if ob.kind in (BlockType.TORCH, BlockType.SOLID) and otag:
                pen += pres_weight * (1.2 + idx.history.get(Vec3(x, y + 1, z), 0.0))
        for d, dx, dz in HORIZ_DELTAS:
            np = Vec3(x + dx, y, z + dz)
            for _, ob, otag in _other_at(np):
                if ob.kind in (BlockType.DUST, BlockType.TORCH, BlockType.COMPARATOR):
                    pen += pres_weight * (1.2 + idx.history.get(np, 0.0))
                elif ob.kind is BlockType.SOLID and otag:
                    pen += pres_weight * (1.2 + idx.history.get(np, 0.0))
                elif ob.kind is BlockType.REPEATER and (ob.facing is d or ob.facing is d.opposite):
                    pen += pres_weight * (1.2 + idx.history.get(np, 0.0))
            for dy in (-1, 1):
                dp = Vec3(x + dx, y + dy, z + dz)
                for _, ob, _ in _other_at(dp):
                    if ob.kind is BlockType.DUST:
                        pen += pres_weight * (1.2 + idx.history.get(dp, 0.0))

    elif kind is BlockType.REPEATER:
        assert blk.facing is not None
        f = blk.facing
        front = pos.offset(f)
        rear = pos.offset(f.opposite)
        for _, ob, _ in _other_at(front):
            if ob.kind is not BlockType.GLASS:
                pen += pres_weight * (1.2 + idx.history.get(front, 0.0))
        for _, ob, _ in _other_at(rear):
            if ob.kind is not BlockType.GLASS:
                pen += pres_weight * (1.2 + idx.history.get(rear, 0.0))
        for side_d in (f.rotate_cw(), f.rotate_ccw()):
            sp = pos.offset(side_d)
            for _, ob, _ in _other_at(sp):
                if ob.kind in (BlockType.REPEATER, BlockType.COMPARATOR) and ob.facing is side_d.opposite:
                    pen += pres_weight * (1.2 + idx.history.get(sp, 0.0))

    elif kind is BlockType.SOLID and is_tagged:
        cut_owners = idx.no_solid_at.get(pos)
        if cut_owners:
            other_cuts = sum(1 for o in cut_owners if o != net_name)
            if other_cuts > 0:
                pen += pres_weight * (2.0 + hist) * other_cuts
        for p_adj in (Vec3(x, y - 1, z), Vec3(x, y + 1, z)):
            for _, ob, _ in _other_at(p_adj):
                if ob.kind in (BlockType.DUST, BlockType.TORCH, BlockType.REPEATER, BlockType.COMPARATOR):
                    pen += pres_weight * (1.2 + idx.history.get(p_adj, 0.0))
        for d, dx, dz in HORIZ_DELTAS:
            np = Vec3(x + dx, y, z + dz)
            for _, ob, _ in _other_at(np):
                if ob.kind in (BlockType.DUST, BlockType.TORCH, BlockType.COMPARATOR):
                    pen += pres_weight * (1.2 + idx.history.get(np, 0.0))
                elif ob.kind is BlockType.REPEATER and (ob.facing is d or ob.facing is d.opposite):
                    pen += pres_weight * (1.2 + idx.history.get(np, 0.0))

    elif kind is BlockType.TORCH:
        for p_adj in (
            Vec3(x, y + 1, z),
            Vec3(x + 1, y, z),
            Vec3(x - 1, y, z),
            Vec3(x, y, z + 1),
            Vec3(x, y, z - 1),
        ):
            for _, ob, _ in _other_at(p_adj):
                if ob.kind is not BlockType.GLASS:
                    pen += pres_weight * (1.2 + idx.history.get(p_adj, 0.0))

    return (None if pen < 0.0 else feedback) if strict else pen
