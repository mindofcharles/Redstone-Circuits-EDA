"""Zero-copy ctypes session bridge to the native C17 3D A* router kernel."""

from __future__ import annotations

import array
import ctypes

from rsceda.eda.native import ATOM_DIAG, ATOM_TAGGED
from rsceda.eda.router.index import VoxelIndex
from rsceda.eda.router.types import (
    BTYPE_TO_BLOCK,
    DIR_TO_MODE,
    MODE_DUST,
    MODE_SOLID,
    MODE_WEAK_SOLID,
    RoutedNet,
    TerminalPin,
    block_to_btype,
)
from rsceda.sim.types import BlockType, Direction, Vec3


class NativeSinkRouter:
    """Reusable zero-copy C17 3D A* session for one ``route_3d_pathfinder`` call."""

    def __init__(self, lib: ctypes.CDLL, idx: VoxelIndex) -> None:
        self.lib = lib
        self.idx = idx
        self.handle = lib.eda_astar_create(idx.W, idx.H, idx.D)
        if not self.handle:
            raise RuntimeError("eda_astar_create returned NULL")
        N = idx.N
        self.own_block = array.array("B", [0xFF]) * N
        self.own_dust_seg = array.array("h", [-1]) * N
        self.own_no_solid = array.array("B", [0]) * N
        self.other_sink_rep = array.array("B", [0xFF]) * N
        self.fb_pen = array.array("f", [0.0]) * N
        self.max_out_nodes = 2048
        self.max_out_atoms = 8192
        self.out_nodes = array.array("i", [0]) * (self.max_out_nodes * 6)
        self.out_atom_counts = array.array("i", [0]) * self.max_out_nodes
        self.out_atoms = array.array("i", [0]) * (self.max_out_atoms * 3)

    def close(self) -> None:
        if self.handle:
            self.lib.eda_astar_destroy(self.handle)
            self.handle = None

    def route_sink(
        self,
        net_name: str,
        rn: RoutedNet,
        sink: TerminalPin,
        *,
        other_sinks: dict[Vec3, Direction] | None = None,
        pres_weight: float,
        max_expansions: int,
        h_weight: float = 1.55,
    ) -> bool:
        idx = self.idx
        H, D = idx.H, idx.D
        target = sink.access_pos
        req_dir = sink.signal_dir
        req_min_pw = sink.min_power
        strong_solid_only = sink.require_strong_solid or not req_dir.is_horizontal
        req_mode_rep = 0 if strong_solid_only else DIR_TO_MODE[req_dir]
        allow_solid_sink = 0 if strong_solid_only else (2 if sink.is_primary_io else 1)

        if target in rn.branch_points:
            pw, md, _ = rn.branch_points[target]
            if strong_solid_only:
                if md == MODE_SOLID and pw == 15:
                    return True
            elif (
                (md == MODE_DUST and pw >= req_min_pw)
                or md == req_mode_rep
                or (allow_solid_sink == 1 and md in (MODE_SOLID, MODE_WEAK_SOLID))
                or (allow_solid_sink == 2 and md == MODE_SOLID and pw == 15)
            ):
                return True

        hard_ok = idx._net_hard_ok[net_name]
        dirty_own_b: list[int] = []
        dirty_own_d: list[int] = []
        dirty_own_ns: list[int] = []
        dirty_osink: list[int] = []
        dirty_fb: list[int] = []

        try:
            for v, bt in idx._net_driver_fixed_v.get(net_name, ()):
                self.own_block[v] = bt
                self.own_dust_seg[v] = 0
                dirty_own_b.append(v)
                dirty_own_d.append(v)

            for p, blk in rn.blocks.items():
                v = (p.x * H + p.y) * D + p.z
                self.own_block[v] = block_to_btype(blk)
                dirty_own_b.append(v)

            for p, seg in rn.block_seg.items():
                v = (p.x * H + p.y) * D + p.z
                self.own_dust_seg[v] = seg
                dirty_own_d.append(v)

            roots_flat = array.array("i")
            for p, (pw, md, seg) in rn.branch_points.items():
                roots_flat.extend((p.x, p.y, p.z, pw, md, seg))
                v = (p.x * H + p.y) * D + p.z
                if self.own_dust_seg[v] < 0:
                    self.own_dust_seg[v] = seg
                    dirty_own_d.append(v)

            for low_p in rn.no_solid_above:
                if low_p.y + 1 < H:
                    v = (low_p.x * H + low_p.y + 1) * D + low_p.z
                    self.own_no_solid[v] = 1
                    dirty_own_ns.append(v)

            if other_sinks:
                for sp, sd in other_sinks.items():
                    if idx.in_bounds(sp.x, sp.y, sp.z):
                        v = (sp.x * H + sp.y) * D + sp.z
                        self.other_sink_rep[v] = DIR_TO_MODE[sd] if sd.is_horizontal else 0
                        dirty_osink.append(v)
                for sp, sd in other_sinks.items():
                    if sd.is_horizontal and sp.y >= 1 and idx.in_bounds(sp.x, sp.y - 1, sp.z):
                        vd = (sp.x * H + (sp.y - 1)) * D + sp.z
                        if self.other_sink_rep[vd] == 0xFF:
                            self.other_sink_rep[vd] = 0xFE
                            dirty_osink.append(vd)

            if idx.use_history_cost:
                for pos, cost in idx.history.items():
                    v = idx.vidx(*pos)
                    self.fb_pen[v] = cost
                    dirty_fb.append(v)
            fb_map = idx._net_fb_map.get(net_name)
            if fb_map:
                for v, val in fb_map.items():
                    self.fb_pen[v] += val
                    dirty_fb.append(v)

            plen = self.lib.eda_astar_route_sink(
                self.handle,
                hard_ok.buffer_info()[0],
                idx.fixed_solid_arr.buffer_info()[0],
                idx.fixed_non_glass_arr.buffer_info()[0],
                idx.r_cnt.buffer_info()[0],
                idx.history_arr.buffer_info()[0],
                self.fb_pen.buffer_info()[0],
                self.own_block.buffer_info()[0],
                self.own_dust_seg.buffer_info()[0],
                self.own_no_solid.buffer_info()[0],
                self.other_sink_rep.buffer_info()[0],
                len(rn.branch_points),
                roots_flat.buffer_info()[0],
                target.x,
                target.y,
                target.z,
                req_mode_rep,
                req_min_pw,
                allow_solid_sink,
                ctypes.c_float(pres_weight),
                ctypes.c_float(h_weight),
                max_expansions,
                self.max_out_nodes,
                self.out_nodes.buffer_info()[0],
                self.out_atom_counts.buffer_info()[0],
                self.max_out_atoms,
                self.out_atoms.buffer_info()[0],
            )
            if plen <= 0:
                return False

            root_pos = Vec3(self.out_nodes[0], self.out_nodes[1], self.out_nodes[2])
            cur_seg = rn.branch_points[root_pos][2]
            prev_pos = root_pos
            atom_cursor = self.out_atom_counts[0]

            for i in range(1, plen):
                base = i * 6
                nx = self.out_nodes[base + 0]
                ny = self.out_nodes[base + 1]
                nz = self.out_nodes[base + 2]
                nmd = self.out_nodes[base + 3]
                npw = self.out_nodes[base + 4]
                acnt = self.out_atom_counts[i]

                if nmd in (1, 2, 3, 4):
                    cur_seg += 1
                elif nmd == MODE_SOLID and ny > prev_pos.y:
                    cur_seg += 2
                    rn.inverted.update((Vec3(nx, ny - 3, nz), Vec3(nx, ny - 2, nz)))

                for _ in range(acnt):
                    ab = atom_cursor * 3
                    av = self.out_atoms[ab + 0]
                    abt = self.out_atoms[ab + 1]
                    aflags = self.out_atoms[ab + 2]
                    atom_cursor += 1
                    az = av % D
                    tmp = av // D
                    ay = tmp % H
                    ax = tmp // H
                    ap = Vec3(ax, ay, az)
                    ablk = BTYPE_TO_BLOCK[abt]
                    if ap in rn.blocks and rn.blocks[ap].kind is BlockType.SOLID and ablk.kind is BlockType.GLASS:
                        continue
                    rn.blocks[ap] = ablk
                    if aflags & ATOM_TAGGED:
                        rn.tagged.add(ap)
                        rn.block_seg[ap] = cur_seg
                    if ablk.kind is BlockType.SOLID and ay < ny:
                        rn.solid_supports.add(ap)
                    if aflags & ATOM_DIAG:
                        low_p = prev_pos if prev_pos.y < ny else Vec3(nx, ny, nz)
                        rn.no_solid_above.add(low_p)

                npos = Vec3(nx, ny, nz)
                if nmd == MODE_DUST or (nmd == MODE_SOLID and npw == 15):
                    old_bp = rn.branch_points.get(npos)
                    if old_bp is None or npw > old_bp[0]:
                        rn.branch_points[npos] = (npw, nmd, cur_seg)
                elif nmd in (1, 2, 3, 4):
                    rn.branch_points.setdefault(npos, (15, nmd, cur_seg))
                prev_pos = npos

            return True
        finally:
            for v in dirty_own_b:
                self.own_block[v] = 0xFF
            for v in dirty_own_d:
                self.own_dust_seg[v] = -1
            for v in dirty_own_ns:
                self.own_no_solid[v] = 0
            for v in dirty_osink:
                self.other_sink_rep[v] = 0xFF
            for v in dirty_fb:
                self.fb_pen[v] = 0.0
