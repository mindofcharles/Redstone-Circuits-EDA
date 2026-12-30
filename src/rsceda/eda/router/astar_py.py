"""Pure-Python 7-mode Pareto-pruned 3D Redstone A* fallback router."""

from __future__ import annotations

import heapq

from rsceda.eda.router.index import VoxelIndex
from rsceda.eda.router.types import (
    DIR_TO_MODE,
    HORIZ_DELTAS,
    MODE_DUST,
    MODE_SOLID,
    MODE_TO_DIR,
    MODE_WEAK_SOLID,
    RoutedNet,
    TerminalPin,
    support_block_for,
)
from rsceda.sim.types import Block, BlockType, Direction, Vec3


def route_single_sink_py(
    idx: VoxelIndex,
    net_name: str,
    rn: RoutedNet,
    sink: TerminalPin,
    *,
    other_sinks: dict[Vec3, Direction] | None = None,
    pres_weight: float,
    max_expansions: int,
) -> bool:
    """Route from existing ``rn.branch_points`` (Steiner tree) to ``sink.access_pos``."""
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

    tx, ty, tz = target.x, target.y, target.z
    heap: list[tuple[float, float, int, int, int, int, int, int, int]] = []
    parent: dict[
        tuple[int, int, int, int, int],
        tuple[tuple[int, int, int, int, int] | None, list[tuple[Vec3, Block, bool, bool]]],
    ] = {}
    pareto: dict[tuple[int, int, int, int], list[tuple[float, int]]] = {}
    tie = 0

    def heuristic(x: int, y: int, z: int) -> float:
        return 1.55 * (abs(x - tx) + 1.15 * abs(y - ty) + abs(z - tz))

    def dominated(state_key: tuple[int, int, int, int], g: float, pw: int) -> bool:
        lst = pareto.get(state_key)
        if not lst:
            return False
        return any(og <= g + 1e-6 and opw >= pw for og, opw in lst)

    def record_pareto(state_key: tuple[int, int, int, int], g: float, pw: int) -> None:
        lst = pareto.get(state_key)
        if not lst:
            pareto[state_key] = [(g, pw)]
            return
        new_lst = [(og, opw) for og, opw in lst if not (g <= og + 1e-6 and pw >= opw)]
        new_lst.append((g, pw))
        pareto[state_key] = new_lst

    own_blocks = rn.blocks
    own_no_solid_above = rn.no_solid_above
    own_dust_seg: dict[Vec3, int] = {
        p: seg for p, (_, md, seg) in rn.branch_points.items() if md == MODE_DUST
    }

    for bpos, (bpw, bmd, bseg) in rn.branch_points.items():
        skey = (bpos.x, bpos.y, bpos.z, bmd)
        if dominated(skey, 0.0, bpw):
            continue
        record_pareto(skey, 0.0, bpw)
        parent[(bpos.x, bpos.y, bpos.z, bmd, bpw)] = (None, [])
        tie += 1
        heapq.heappush(
            heap,
            (heuristic(bpos.x, bpos.y, bpos.z), 0.0, tie, bpos.x, bpos.y, bpos.z, bpw, bmd, bseg),
        )

    def _own_conflict(p: Vec3, blk: Block, cur_seg: int, prev_pos: Vec3) -> bool:
        ex = own_blocks.get(p)
        if ex is not None:
            if ex.kind is BlockType.GLASS and blk.kind is BlockType.SOLID:
                return False
            if ex == blk:
                return False
            return True
        if blk.kind is BlockType.DUST:
            for _, dx, dz in HORIZ_DELTAS:
                for dy in (-1, 0, 1):
                    np = Vec3(p.x + dx, p.y + dy, p.z + dz)
                    if np == prev_pos:
                        continue
                    oseg = own_dust_seg.get(np)
                    if oseg is not None and oseg != cur_seg:
                        return True
        if other_sinks:
            req_d = other_sinks.get(p)
            if req_d is not None:
                if not req_d.is_horizontal:
                    if blk.kind is not BlockType.SOLID:
                        return True
                else:
                    if blk.kind in (BlockType.GLASS, BlockType.TORCH):
                        return True
                    if blk.kind is BlockType.REPEATER and blk.facing is not req_d:
                        return True
            elif p.up() in other_sinks and blk.kind is not BlockType.GLASS:
                return True
        if blk.kind is BlockType.SOLID and Vec3(p.x, p.y - 1, p.z) in own_no_solid_above:
            return True
        return False

    def _eval_atoms(
        atoms: list[tuple[Vec3, Block, bool, bool]],
        cur_seg: int,
        prev_pos: Vec3,
    ) -> float | None:
        total_pen = 0.0
        for ap, ablk, atag, _ in atoms:
            if _own_conflict(ap, ablk, cur_seg, prev_pos):
                return None
            sp = idx.voxel_soft_penalty(ap, ablk, net_name, pres_weight=pres_weight, is_tagged=atag)
            if sp is None:
                return None
            total_pen += sp
        return total_pen

    goal_key: tuple[int, int, int, int, int] | None = None
    expansions = 0

    while heap and expansions < max_expansions:
        _, g, _, x, y, z, pw, md, seg = heapq.heappop(heap)
        skey = (x, y, z, md)
        if any(og < g - 1e-6 and opw >= pw for og, opw in pareto.get(skey, ())):
            continue

        cur_pos = Vec3(x, y, z)
        if cur_pos == target:
            if strong_solid_only:
                if md == MODE_SOLID and pw == 15:
                    goal_key = (x, y, z, md, pw)
                    break
            elif (
                (md == MODE_DUST and pw >= req_min_pw)
                or md == req_mode_rep
                or (allow_solid_sink == 1 and md in (MODE_SOLID, MODE_WEAK_SOLID))
                or (allow_solid_sink == 2 and md == MODE_SOLID and pw == 15)
            ):
                goal_key = (x, y, z, md, pw)
                break

        expansions += 1
        cur_pkey = (x, y, z, md, pw)

        def _path_self_conflict(
            atoms: list[tuple[Vec3, Block, bool, bool]],
            clear_ceiling: Vec3 | None = None,
        ) -> bool:
            new_map: dict[Vec3, Block] = {}
            for ap, ablk, _, _ in atoms:
                if ap in new_map and new_map[ap] != ablk:
                    return True
                new_map[ap] = ablk
            if clear_ceiling is not None:
                if idx.has_solid_at(clear_ceiling, exclude_net=net_name):
                    return True
                ob_c = own_blocks.get(clear_ceiling)
                if ob_c is not None and ob_c.kind is BlockType.SOLID:
                    return True
                nb_c = new_map.get(clear_ceiling)
                if nb_c is not None and nb_c.kind is BlockType.SOLID:
                    return True

            anc: tuple[int, int, int, int, int] | None = cur_pkey
            step_back = 0
            while anc is not None:
                prev_anc, anc_atoms = parent[anc]
                ax, ay, az, amd, _ = anc
                for old_p, old_b, _, _ in anc_atoms:
                    if clear_ceiling is not None and old_p == clear_ceiling and old_b.kind is BlockType.SOLID:
                        return True
                    nb = new_map.get(old_p)
                    if nb is not None:
                        if (
                            step_back == 0
                            and old_p == cur_pos.down()
                            and old_b.kind is BlockType.GLASS
                            and nb.kind is BlockType.SOLID
                        ):
                            continue
                        if old_b == nb:
                            continue
                        return True
                    above_b = new_map.get(Vec3(old_p.x, old_p.y + 1, old_p.z))
                    if above_b is not None and above_b.kind is BlockType.SOLID and old_b.kind is BlockType.DUST:
                        return True
                if step_back >= 2 and amd == MODE_DUST:
                    for ap, ablk, _, _ in atoms:
                        if ablk.kind is BlockType.DUST:
                            if abs(ap.x - ax) + abs(ap.z - az) == 1 and abs(ap.y - ay) <= 1:
                                return True
                anc = prev_anc
                step_back += 1
            return False

        def _try_push(
            nx: int,
            ny: int,
            nz: int,
            npw: int,
            nmd: int,
            nseg: int,
            step_cost: float,
            atoms: list[tuple[Vec3, Block, bool, bool]],
            clear_ceiling: Vec3 | None = None,
        ) -> None:
            nonlocal tie
            if not idx.in_bounds(nx, ny, nz) or ny < 1:
                return
            nskey = (nx, ny, nz, nmd)
            if dominated(nskey, g + step_cost, npw):
                return
            if _path_self_conflict(atoms, clear_ceiling=clear_ceiling):
                return
            pen = _eval_atoms(atoms, nseg, cur_pos)
            if pen is None:
                return
            ng = g + step_cost + pen
            if dominated(nskey, ng, npw):
                return
            record_pareto(nskey, ng, npw)
            parent[(nx, ny, nz, nmd, npw)] = (cur_pkey, atoms)
            tie += 1
            heapq.heappush(
                heap,
                (ng + heuristic(nx, ny, nz), ng, tie, nx, ny, nz, npw, nmd, nseg),
            )

        if md == MODE_DUST:
            cur_above = Vec3(x, y + 1, z)
            cur_above_blk = idx.fixed_blocks.get(cur_above) or own_blocks.get(cur_above)
            can_climb_from_cur = cur_above_blk is None or cur_above_blk.kind is BlockType.GLASS

            for d, dx, dz in HORIZ_DELTAS:
                nx, nz = x + dx, z + dz
                if pw >= 2:
                    sup_blk, sup_tag = support_block_for(y)
                    _try_push(
                        nx, y, nz, pw - 1, MODE_DUST, seg, 1.0,
                        [
                            (Vec3(nx, y - 1, nz), sup_blk, sup_tag, False),
                            (Vec3(nx, y, nz), Block.dust(), True, False),
                        ],
                    )
                if pw >= 1:
                    flr = idx.fixed_blocks.get(Vec3(nx, y - 1, nz))
                    if flr is not None and flr.kind is BlockType.SOLID:
                        atoms = [(Vec3(nx, y, nz), Block.repeater(d, delay=1), True, False)]
                    else:
                        sup_blk, sup_tag = support_block_for(y)
                        atoms = [
                            (Vec3(nx, y - 1, nz), sup_blk, sup_tag, False),
                            (Vec3(nx, y, nz), Block.repeater(d, delay=1), True, False),
                        ]
                    _try_push(nx, y, nz, 15, DIR_TO_MODE[d], seg + 1, 1.35, atoms)
                if pw >= 2 and can_climb_from_cur and y + 1 < idx.H:
                    _try_push(
                        nx, y + 1, nz, pw - 1, MODE_DUST, seg, 1.25,
                        [
                            (Vec3(nx, y, nz), Block.glass(), False, False),
                            (Vec3(nx, y + 1, nz), Block.dust(), True, True),
                        ],
                        clear_ceiling=cur_above,
                    )
                if pw >= 2 and y >= 2:
                    mid_pos = Vec3(nx, y, nz)
                    mid_blk = idx.fixed_blocks.get(mid_pos) or own_blocks.get(mid_pos)
                    if mid_blk is None or mid_blk.kind is BlockType.GLASS:
                        sup_dn, sup_dn_tag = support_block_for(y - 1)
                        _try_push(
                            nx, y - 1, nz, pw - 1, MODE_DUST, seg, 1.35,
                            [
                                (Vec3(x, y - 1, z), Block.solid(), True, False),
                                (Vec3(nx, y - 2, nz), sup_dn, sup_dn_tag, False),
                                (Vec3(nx, y - 1, nz), Block.dust(), True, True),
                            ],
                            clear_ceiling=mid_pos,
                        )
                if pw >= 1 and y >= 2:
                    flr = idx.fixed_blocks.get(Vec3(nx, y - 2, nz))
                    if flr is not None and flr.kind is BlockType.SOLID:
                        atoms = [
                            (Vec3(x, y - 1, z), Block.solid(), True, False),
                            (Vec3(nx, y - 1, nz), Block.repeater(d, delay=1), True, False),
                        ]
                    else:
                        sup_dn, sup_dn_tag = support_block_for(y - 1)
                        atoms = [
                            (Vec3(x, y - 1, z), Block.solid(), True, False),
                            (Vec3(nx, y - 2, nz), sup_dn, sup_dn_tag, False),
                            (Vec3(nx, y - 1, nz), Block.repeater(d, delay=1), True, False),
                        ]
                    _try_push(nx, y - 1, nz, 15, DIR_TO_MODE[d], seg + 1, 1.55, atoms)

            if allow_solid_sink == 1 and not strong_solid_only and pw >= 1 and x == tx and y == ty + 1 and z == tz:
                _try_push(tx, ty, tz, 1, MODE_WEAK_SOLID, seg, 0.5, [(Vec3(tx, ty, tz), Block.solid(), True, False)])

        elif md in (1, 2, 3, 4):
            d = MODE_TO_DIR[md]
            fx, fz = x + d.dx, z + d.dz
            sup_blk, sup_tag = support_block_for(y)
            _try_push(
                fx, y, fz, 15, MODE_DUST, seg, 1.0,
                [
                    (Vec3(fx, y - 1, fz), sup_blk, sup_tag, False),
                    (Vec3(fx, y, fz), Block.dust(), True, False),
                ],
            )
            flr = idx.fixed_blocks.get(Vec3(fx, y - 1, fz))
            atoms_r = (
                [(Vec3(fx, y, fz), Block.repeater(d, delay=1), True, False)]
                if (flr is not None and flr.kind is BlockType.SOLID)
                else [
                    (Vec3(fx, y - 1, fz), sup_blk, sup_tag, False),
                    (Vec3(fx, y, fz), Block.repeater(d, delay=1), True, False),
                ]
            )
            _try_push(fx, y, fz, 15, md, seg + 1, 1.35, atoms_r)
            _try_push(fx, y, fz, 15, MODE_SOLID, seg, 1.3, [(Vec3(fx, y, fz), Block.solid(), True, False)])
            if y + 4 < idx.H:
                _try_push(
                    fx, y + 4, fz, 15, MODE_SOLID, seg + 2, 5.2,
                    [
                        (Vec3(fx, y, fz), Block.solid(), True, False),
                        (Vec3(fx, y + 1, fz), Block.torch(Direction.DOWN), True, False),
                        (Vec3(fx, y + 2, fz), Block.solid(), True, False),
                        (Vec3(fx, y + 3, fz), Block.torch(Direction.DOWN), True, False),
                        (Vec3(fx, y + 4, fz), Block.solid(), True, False),
                    ],
                )

        elif md == MODE_SOLID:
            sup_blk, sup_tag = support_block_for(y)
            for d, dx, dz in HORIZ_DELTAS:
                nx, nz = x + dx, z + dz
                _try_push(
                    nx, y, nz, 15, MODE_DUST, seg, 1.0,
                    [
                        (Vec3(nx, y - 1, nz), sup_blk, sup_tag, False),
                        (Vec3(nx, y, nz), Block.dust(), True, False),
                    ],
                )
                flr = idx.fixed_blocks.get(Vec3(nx, y - 1, nz))
                rep_atoms = (
                    [(Vec3(nx, y, nz), Block.repeater(d, delay=1), True, False)]
                    if (flr is not None and flr.kind is BlockType.SOLID)
                    else [
                        (Vec3(nx, y - 1, nz), sup_blk, sup_tag, False),
                        (Vec3(nx, y, nz), Block.repeater(d, delay=1), True, False),
                    ]
                )
                _try_push(nx, y, nz, 15, DIR_TO_MODE[d], seg + 1, 1.35, rep_atoms)
            if y + 1 < idx.H:
                _try_push(x, y + 1, z, 15, MODE_DUST, seg, 1.05, [(Vec3(x, y + 1, z), Block.dust(), True, False)])
            if y >= 2:
                sup_dn, sup_dn_tag = support_block_for(y - 1)
                _try_push(
                    x, y - 1, z, 15, MODE_DUST, seg, 1.15,
                    [
                        (Vec3(x, y - 2, z), sup_dn, sup_dn_tag, False),
                        (Vec3(x, y - 1, z), Block.dust(), True, False),
                    ],
                )
            if y + 4 < idx.H:
                _try_push(
                    x, y + 4, z, 15, MODE_SOLID, seg + 2, 4.8,
                    [
                        (Vec3(x, y + 1, z), Block.torch(Direction.DOWN), True, False),
                        (Vec3(x, y + 2, z), Block.solid(), True, False),
                        (Vec3(x, y + 3, z), Block.torch(Direction.DOWN), True, False),
                        (Vec3(x, y + 4, z), Block.solid(), True, False),
                    ],
                )

        elif md == MODE_WEAK_SOLID:
            sup_blk, sup_tag = support_block_for(y)
            for d, dx, dz in HORIZ_DELTAS:
                nx, nz = x + dx, z + dz
                flr = idx.fixed_blocks.get(Vec3(nx, y - 1, nz))
                rep_atoms = (
                    [(Vec3(nx, y, nz), Block.repeater(d, delay=1), True, False)]
                    if (flr is not None and flr.kind is BlockType.SOLID)
                    else [
                        (Vec3(nx, y - 1, nz), sup_blk, sup_tag, False),
                        (Vec3(nx, y, nz), Block.repeater(d, delay=1), True, False),
                    ]
                )
                _try_push(nx, y, nz, 15, DIR_TO_MODE[d], seg + 1, 1.35, rep_atoms)

    if goal_key is None:
        return False

    path_nodes: list[tuple[tuple[int, int, int, int, int], list[tuple[Vec3, Block, bool, bool]]]] = []
    cur: tuple[int, int, int, int, int] | None = goal_key
    while cur is not None:
        prev_k, atoms = parent[cur]
        path_nodes.append((cur, atoms))
        cur = prev_k
    path_nodes.reverse()

    root_k = path_nodes[0][0]
    root_pos = Vec3(root_k[0], root_k[1], root_k[2])
    cur_seg = rn.branch_points[root_pos][2]

    prev_pos = root_pos
    for node_k, atoms in path_nodes[1:]:
        nx, ny, nz, nmd, npw = node_k
        if nmd in (1, 2, 3, 4):
            cur_seg += 1
        elif nmd == MODE_SOLID and ny > prev_pos.y:
            cur_seg += 2
            rn.inverted.update((Vec3(nx, ny - 3, nz), Vec3(nx, ny - 2, nz)))
        for ap, ablk, atag, is_diag in atoms:
            if ap in rn.blocks and rn.blocks[ap].kind is BlockType.SOLID and ablk.kind is BlockType.GLASS:
                continue
            rn.blocks[ap] = ablk
            if atag:
                rn.tagged.add(ap)
                rn.block_seg[ap] = cur_seg
            if ablk.kind is BlockType.SOLID and ap.y < ny:
                rn.solid_supports.add(ap)
            if is_diag:
                low_p = prev_pos if prev_pos.y < ny else Vec3(nx, ny, nz)
                rn.no_solid_above.add(low_p)
        npos = Vec3(nx, ny, nz)
        if nmd in (MODE_DUST, MODE_SOLID):
            old_bp = rn.branch_points.get(npos)
            if old_bp is None or npw > old_bp[0]:
                rn.branch_points[npos] = (npw, nmd, cur_seg)
        elif nmd in (1, 2, 3, 4):
            rn.branch_points.setdefault(npos, (15, nmd, cur_seg))
        prev_pos = npos

    return True
