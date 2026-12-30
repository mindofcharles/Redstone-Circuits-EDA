"""3D spatial occupancy, congestion history, and native bitmask index for PathFinder."""

from __future__ import annotations

import array

from rsceda.eda.native import (
    BT_DUST,
    BT_GLASS,
    BT_TORCH,
    RC_DUST,
    RC_NO_SOLID_CUT,
    RC_OCC,
    RC_REP_N,
    RC_SOLID_TAG,
    RC_STRIDE,
    RC_TORCH,
)
from rsceda.eda.router.types import (
    BTYPE_TO_BLOCK,
    DIR_TO_IDX,
    RouteNetSpec,
    RoutedNet,
    block_to_btype,
)
from rsceda.eda.router.voxel_rules import compute_fixed_conflict, eval_voxel_soft_penalty
from rsceda.sim.types import Block, BlockType, Vec3


class VoxelIndex:
    """Fast 3D occupancy and crosstalk halo index for PathFinder rip-up and reroute."""

    def __init__(
        self,
        width: int,
        height: int,
        depth: int,
        fixed_blocks: dict[Vec3, Block],
        fixed_nets: dict[Vec3, str],
        fixed_couplings: set[frozenset[str]],
        net_allowed_fixed: dict[str, set[str]],
        net_allowed_driver_nets: dict[str, set[str]],
        net_allowed_pin_pos: dict[str, set[Vec3]],
    ) -> None:
        self.W = width
        self.H = height
        self.D = depth
        self.fixed_blocks = fixed_blocks
        self.fixed_nets = fixed_nets
        self.fixed_couplings = fixed_couplings
        self.net_allowed_fixed = net_allowed_fixed
        self.net_allowed_driver_nets = net_allowed_driver_nets
        self.net_allowed_pin_pos = net_allowed_pin_pos

        self.routed_at: dict[Vec3, list[tuple[str, Block, bool]]] = {}
        self.no_solid_at: dict[Vec3, set[str]] = {}
        self.history: dict[Vec3, float] = {}
        self.use_history_cost = False
        self.feedback_penalty: dict[tuple[Vec3, str], float] = {}
        self.pin_throats: dict[Vec3, str] = {}
        self.reserved_air: set[Vec3] = set()
        self.no_torch_vias: set[str] = set()
        self._fixed_cache: dict[tuple[Vec3, Block, str], bool] = {}

        self.N = width * height * depth
        self.r_cnt = array.array("B", [0]) * (self.N * RC_STRIDE)
        self.history_arr = array.array("f", [0.0]) * self.N
        self.fixed_solid_arr = array.array("B", [0]) * self.N
        self.fixed_non_glass_arr = array.array("B", [0]) * self.N
        for pos, fb in fixed_blocks.items():
            if 0 <= pos.x < width and 0 <= pos.y < height and 0 <= pos.z < depth:
                v = (pos.x * height + pos.y) * depth + pos.z
                if fb.kind is BlockType.SOLID:
                    self.fixed_solid_arr[v] = 1
                if fb.kind is not BlockType.GLASS:
                    self.fixed_non_glass_arr[v] = 1
        self._net_hard_ok: dict[str, array.array] = {}
        self._net_fb_map: dict[str, dict[int, float]] = {}
        self._net_driver_fixed_v: dict[str, list[tuple[int, int]]] = {}

    def vidx(self, x: int, y: int, z: int) -> int:
        return (x * self.H + y) * self.D + z

    def in_bounds(self, x: int, y: int, z: int) -> bool:
        return 0 <= x < self.W and 0 <= y < self.H and 0 <= z < self.D

    def prepare_native_masks(self, net_specs: list[RouteNetSpec]) -> None:
        """Precompute O(1) per-voxel 8-bit fixed-legality masks for every net."""
        W, H, D, N = self.W, self.H, self.D, self.N

        dirty: set[Vec3] = set()
        for p in self.fixed_blocks:
            x0, x1 = max(0, p.x - 1), min(W - 1, p.x + 1)
            y0, y1 = max(0, p.y - 1), min(H - 1, p.y + 1)
            z0, z1 = max(0, p.z - 1), min(D - 1, p.z + 1)
            for xx in range(x0, x1 + 1):
                for yy in range(y0, y1 + 1):
                    for zz in range(z0, z1 + 1):
                        dirty.add(Vec3(xx, yy, zz))
        for p in self.pin_throats:
            x0, x1 = max(0, p.x - 1), min(W - 1, p.x + 1)
            y0, y1 = max(0, p.y - 1), min(H - 1, p.y + 1)
            z0, z1 = max(0, p.z - 1), min(D - 1, p.z + 1)
            for xx in range(x0, x1 + 1):
                for yy in range(y0, y1 + 1):
                    for zz in range(z0, z1 + 1):
                        dirty.add(Vec3(xx, yy, zz))
        for p in self.reserved_air:
            if self.in_bounds(p.x, p.y, p.z):
                dirty.add(p)

        base_mask = bytearray([0xFF]) * N
        fixed_blocks = self.fixed_blocks
        reserved_air = self.reserved_air
        for p in dirty:
            v = (p.x * H + p.y) * D + p.z
            if p in fixed_blocks or p in reserved_air:
                base_mask[v] = 0
                continue
            m = 0
            for bt, blk in enumerate(BTYPE_TO_BLOCK):
                if not compute_fixed_conflict(self, p, blk, "__none__", bt != BT_GLASS):
                    m |= 1 << bt
            base_mask[v] = m

        fnet_positions: dict[str, list[Vec3]] = {}
        for p, fn in self.fixed_nets.items():
            fnet_positions.setdefault(fn, []).append(p)

        torch_mask = bytes(value & ~(1 << BT_TORCH) for value in range(256))
        torch_free_mask = base_mask.translate(torch_mask) if self.no_torch_vias else base_mask
        for spec in net_specs:
            net_mask = array.array("B", base_mask if spec.allow_torch_vias else torch_free_mask)
            local_dirty: set[Vec3] = set()
            seed_pts: list[Vec3] = [spec.driver.access_pos, spec.driver.pin_pos]
            for fn in sorted(self.net_allowed_driver_nets.get(spec.name, ())):
                seed_pts.extend(fnet_positions.get(fn, ()))
            for sk in spec.sinks:
                seed_pts.append(sk.access_pos)
                seed_pts.append(sk.pin_pos)
            for p in seed_pts:
                x0, x1 = max(0, p.x - 1), min(W - 1, p.x + 1)
                y0, y1 = max(0, p.y - 1), min(H - 1, p.y + 1)
                z0, z1 = max(0, p.z - 1), min(D - 1, p.z + 1)
                for xx in range(x0, x1 + 1):
                    for yy in range(y0, y1 + 1):
                        for zz in range(z0, z1 + 1):
                            local_dirty.add(Vec3(xx, yy, zz))
            for p in local_dirty:
                v = (p.x * H + p.y) * D + p.z
                if p in fixed_blocks or p in reserved_air:
                    net_mask[v] = 0
                    continue
                m = 0
                for bt, blk in enumerate(BTYPE_TO_BLOCK):
                    if not compute_fixed_conflict(self, p, blk, spec.name, bt != BT_GLASS):
                        m |= 1 << bt
                net_mask[v] = m
            self._net_hard_ok[spec.name] = net_mask
            drv_vs: list[tuple[int, int]] = []
            for fn in sorted(self.net_allowed_driver_nets.get(spec.name, ())):
                for fp in fnet_positions.get(fn, ()):
                    if self.in_bounds(fp.x, fp.y, fp.z):
                        fb = self.fixed_blocks[fp]
                        bt = block_to_btype(fb) if fb.kind is not BlockType.COMPARATOR else BT_DUST
                        drv_vs.append(((fp.x * H + fp.y) * D + fp.z, bt))
            self._net_driver_fixed_v[spec.name] = drv_vs

    def bump_history(self, pos: Vec3, delta: float) -> None:
        nv = self.history.get(pos, 0.0) + delta
        self.history[pos] = nv
        if self.in_bounds(pos.x, pos.y, pos.z):
            self.history_arr[self.vidx(pos.x, pos.y, pos.z)] = nv

    def bump_feedback(self, pos: Vec3, net_name: str, delta: float, cap: float = 36.0) -> None:
        nv = min(cap, self.feedback_penalty.get((pos, net_name), 0.0) + delta)
        self.feedback_penalty[(pos, net_name)] = nv
        if self.in_bounds(pos.x, pos.y, pos.z):
            self._net_fb_map.setdefault(net_name, {})[self.vidx(pos.x, pos.y, pos.z)] = nv

    def add_routed_net(self, rn: RoutedNet) -> None:
        H, D = self.H, self.D
        r_cnt = self.r_cnt
        for pos, blk in rn.blocks.items():
            is_tag = pos in rn.tagged
            self.routed_at.setdefault(pos, []).append((rn.name, blk, is_tag))
            base = ((pos.x * H + pos.y) * D + pos.z) * RC_STRIDE
            r_cnt[base + RC_OCC] += 1
            k = blk.kind
            if k is BlockType.DUST:
                r_cnt[base + RC_DUST] += 1
            elif k is BlockType.REPEATER:
                assert blk.facing is not None
                r_cnt[base + RC_REP_N + DIR_TO_IDX[blk.facing]] += 1
            elif k is BlockType.SOLID and is_tag:
                r_cnt[base + RC_SOLID_TAG] += 1
            elif k is BlockType.TORCH:
                r_cnt[base + RC_TORCH] += 1
        for low_p in rn.no_solid_above:
            up_p = low_p.up()
            self.no_solid_at.setdefault(up_p, set()).add(rn.name)
            if up_p.y < H:
                r_cnt[((up_p.x * H + up_p.y) * D + up_p.z) * RC_STRIDE + RC_NO_SOLID_CUT] += 1

    def remove_routed_net(self, rn: RoutedNet) -> None:
        H, D = self.H, self.D
        r_cnt = self.r_cnt
        for pos, blk in rn.blocks.items():
            is_tag = pos in rn.tagged
            lst = self.routed_at.get(pos)
            if lst:
                new_lst = [item for item in lst if item[0] != rn.name]
                if new_lst:
                    self.routed_at[pos] = new_lst
                else:
                    del self.routed_at[pos]
            base = ((pos.x * H + pos.y) * D + pos.z) * RC_STRIDE
            r_cnt[base + RC_OCC] -= 1
            k = blk.kind
            if k is BlockType.DUST:
                r_cnt[base + RC_DUST] -= 1
            elif k is BlockType.REPEATER:
                assert blk.facing is not None
                r_cnt[base + RC_REP_N + DIR_TO_IDX[blk.facing]] -= 1
            elif k is BlockType.SOLID and is_tag:
                r_cnt[base + RC_SOLID_TAG] -= 1
            elif k is BlockType.TORCH:
                r_cnt[base + RC_TORCH] -= 1
        for low_p in rn.no_solid_above:
            up_p = low_p.up()
            s = self.no_solid_at.get(up_p)
            if s is not None:
                s.discard(rn.name)
                if not s:
                    del self.no_solid_at[up_p]
            if up_p.y < H:
                r_cnt[((up_p.x * H + up_p.y) * D + up_p.z) * RC_STRIDE + RC_NO_SOLID_CUT] -= 1

    def has_solid_at(self, pos: Vec3, exclude_net: str | None = None) -> bool:
        fb = self.fixed_blocks.get(pos)
        if fb is not None and fb.kind is BlockType.SOLID:
            return True
        for onet, ob, _ in self.routed_at.get(pos, ()):
            if onet != exclude_net and ob.kind is BlockType.SOLID:
                return True
        return False

    def fixed_coupled_ok(self, net_name: str, fixed_pos: Vec3) -> bool:
        """Allow coupling to all driver-output voxels of our net, and ONLY exact pin_pos on sinks."""
        fnet = self.fixed_nets.get(fixed_pos)
        if fnet is None:
            return True
        drv_nets = self.net_allowed_driver_nets.get(net_name)
        if drv_nets is not None and fnet in drv_nets:
            return True
        allowed_pos = self.net_allowed_pin_pos.get(net_name)
        return allowed_pos is not None and fixed_pos in allowed_pos

    def has_fixed_conflict(self, pos: Vec3, blk: Block, net_name: str, is_tagged: bool) -> bool:
        """Cached fixed-cell electrical and placement legality check."""
        ckey = (pos, blk, net_name)
        cached = self._fixed_cache.get(ckey)
        if cached is not None:
            return cached
        res = compute_fixed_conflict(self, pos, blk, net_name, is_tagged)
        self._fixed_cache[ckey] = res
        return res

    def voxel_soft_penalty(
        self,
        pos: Vec3,
        blk: Block,
        net_name: str,
        *,
        pres_weight: float,
        is_tagged: bool = True,
    ) -> float | None:
        return eval_voxel_soft_penalty(
            self, pos, blk, net_name, pres_weight=pres_weight, is_tagged=is_tagged
        )
