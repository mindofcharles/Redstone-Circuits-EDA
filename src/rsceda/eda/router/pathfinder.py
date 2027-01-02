"""PathFinder negotiated-congestion rip-up and reroute loop for 3D Redstone wiring."""

from __future__ import annotations

from rsceda.eda.native import load_native_router
from rsceda.eda.router.astar_py import route_single_sink_py
from rsceda.eda.router.index import VoxelIndex
from rsceda.eda.router.native_bridge import NativeSinkRouter
from rsceda.eda.router.types import (
    DIR_TO_MODE,
    MODE_DUST,
    MODE_WEAK_SOLID,
    RouteNetSpec,
    RoutedNet,
    RoutingResult,
    support_block_for,
)
from rsceda.hdl.module import CrosstalkIssue, Module, check_crosstalk
from rsceda.sim.types import HORIZONTAL_DIRECTIONS, Block, BlockType, Direction, Vec3


def init_net_root(
    idx: VoxelIndex,
    spec: RouteNetSpec,
    *,
    pres_weight: float,
    force_repeater: bool = False,
) -> RoutedNet | None:
    """Initialize a ``RoutedNet`` with its driver voxel at ``spec.driver.access_pos``."""
    rn = RoutedNet(name=spec.name)
    drv = spec.driver
    ap = drv.access_pos
    if not idx.in_bounds(ap.x, ap.y, ap.z) or ap.y < 1:
        return None

    if drv.start_weak_solid:
        if idx.voxel_soft_penalty(ap, Block.solid(), spec.name, pres_weight=pres_weight, is_tagged=True) is None:
            return None
        rn.blocks[ap] = Block.solid()
        rn.tagged.add(ap)
        rn.block_seg[ap] = 0
        rn.branch_points[ap] = (1, MODE_WEAK_SOLID, 0)
        return rn

    if drv.is_primary_io and drv.signal_dir is Direction.UP and drv.cell_net is None:
        if idx.voxel_soft_penalty(ap.down(), Block.solid(), spec.name, pres_weight=pres_weight, is_tagged=True) is None:
            return None
        if idx.voxel_soft_penalty(ap, Block.dust(), spec.name, pres_weight=pres_weight, is_tagged=True) is None:
            return None
        rn.blocks[ap.down()] = Block.solid()
        rn.tagged.add(ap.down())
        rn.block_seg[ap.down()] = 0
        rn.solid_supports.add(ap.down())
        rn.blocks[ap] = Block.dust()
        rn.tagged.add(ap)
        rn.block_seg[ap] = 0
        rn.branch_points[ap] = (15, MODE_DUST, 0)
        return rn

    use_rep = (force_repeater or drv.force_repeater_root) and drv.signal_dir.is_horizontal
    sup_blk, sup_tag = support_block_for(ap.y)
    need_sup = True
    if use_rep:
        rep = Block.repeater(drv.signal_dir, delay=1)
        if idx.voxel_soft_penalty(ap, rep, spec.name, pres_weight=pres_weight, is_tagged=True) is None:
            return None
        blk = rep
        md = DIR_TO_MODE[drv.signal_dir]
        pw = 15
        flr = idx.fixed_blocks.get(ap.down())
        if flr is not None and flr.kind is BlockType.SOLID:
            need_sup = False
    elif drv.is_primary_io:
        blk = Block.dust()
        md = MODE_DUST
        pw = 15
        flr = idx.fixed_blocks.get(ap.down())
        if flr is not None and flr.kind is BlockType.SOLID and drv.signal_dir is Direction.UP:
            need_sup = False
    else:
        dust_ok = (
            idx.voxel_soft_penalty(ap, Block.dust(), spec.name, pres_weight=pres_weight, is_tagged=True)
            is not None
        )
        if dust_ok and drv.start_power >= 12:
            blk = Block.dust()
            md = MODE_DUST
            pw = drv.start_power
        else:
            if not drv.signal_dir.is_horizontal:
                return None
            rep = Block.repeater(drv.signal_dir, delay=1)
            if idx.voxel_soft_penalty(ap, rep, spec.name, pres_weight=pres_weight, is_tagged=True) is None:
                return None
            blk = rep
            md = DIR_TO_MODE[drv.signal_dir]
            pw = 15
            flr = idx.fixed_blocks.get(ap.down())
            if flr is not None and flr.kind is BlockType.SOLID:
                need_sup = False

    if need_sup:
        if idx.voxel_soft_penalty(ap.down(), sup_blk, spec.name, pres_weight=pres_weight, is_tagged=sup_tag) is None:
            return None
        rn.blocks[ap.down()] = sup_blk
        if sup_tag:
            rn.tagged.add(ap.down())
    rn.blocks[ap] = blk
    rn.tagged.add(ap)
    rn.block_seg[ap] = 0
    rn.branch_points[ap] = (pw, md, 0)
    return rn


def route_3d_pathfinder(
    *,
    width: int,
    height: int,
    depth: int,
    fixed_blocks: dict[Vec3, Block],
    fixed_nets: dict[Vec3, str],
    fixed_couplings: set[frozenset[str]],
    net_specs: list[RouteNetSpec],
    max_iters: int = 35,
    max_expansions: int = 45_000,
    extra_reserved_air: set[Vec3] | None = None,
    driver_pin_only: bool = False,
    repair_congestion: bool = False,
) -> RoutingResult:
    """Route all nets in ``net_specs`` inside ``width x height x depth`` using 3D PathFinder."""
    net_allowed_fixed: dict[str, set[str]] = {}
    net_allowed_driver_nets: dict[str, set[str]] = {}
    net_allowed_pin_pos: dict[str, set[Vec3]] = {}
    pin_throats: dict[Vec3, str] = {}
    reserved_air: set[Vec3] = set(extra_reserved_air) if extra_reserved_air else set()
    for spec in net_specs:
        allowed: set[str] = set()
        drv_nets: set[str] = set()
        allowed_pos: set[Vec3] = set()
        if spec.driver.cell_net is not None:
            allowed.add(spec.driver.cell_net)
            if not driver_pin_only:
                drv_nets.add(spec.driver.cell_net)
            allowed_pos.add(spec.driver.pin_pos)
        pin_throats[spec.driver.access_pos] = spec.name
        if spec.driver.is_primary_io and spec.driver.signal_dir is Direction.UP:
            pin_throats[spec.driver.pin_pos] = spec.name
        for sk in spec.sinks:
            if sk.cell_net is not None:
                allowed.add(sk.cell_net)
                allowed_pos.add(sk.pin_pos)
            pin_throats[sk.access_pos] = spec.name
            if sk.is_primary_io and sk.signal_dir is Direction.DOWN and sk.pin_pos.y == 1:
                pocket = sk.pin_pos.down()
                reserved_air.add(pocket)
                pin_throats[pocket] = spec.name
        net_allowed_fixed[spec.name] = allowed
        net_allowed_driver_nets[spec.name] = drv_nets
        net_allowed_pin_pos[spec.name] = allowed_pos

    idx = VoxelIndex(
        width=width,
        height=height,
        depth=depth,
        fixed_blocks=fixed_blocks,
        fixed_nets=fixed_nets,
        fixed_couplings=fixed_couplings,
        net_allowed_fixed=net_allowed_fixed,
        net_allowed_driver_nets=net_allowed_driver_nets,
        net_allowed_pin_pos=net_allowed_pin_pos,
    )
    idx.pin_throats = pin_throats
    idx.reserved_air = reserved_air
    idx.no_torch_vias = {spec.name for spec in net_specs if not spec.allow_torch_vias}
    # Keep congestion history costly while the previous routes are ripped up.
    idx.use_history_cost = repair_congestion

    native_lib = (
        load_native_router()
        if (width <= 32767 and height <= 32767 and depth <= 32767)
        else None
    )
    native_runner: NativeSinkRouter | None = None
    if native_lib is not None:
        idx.prepare_native_masks(net_specs)
        native_runner = NativeSinkRouter(native_lib, idx)

    try:
        return _run_pathfinder_loop(
            idx=idx,
            width=width,
            height=height,
            depth=depth,
            fixed_blocks=fixed_blocks,
            fixed_nets=fixed_nets,
            fixed_couplings=fixed_couplings,
            net_allowed_fixed=net_allowed_fixed,
            net_specs=net_specs,
            max_iters=max_iters,
            max_expansions=max_expansions,
            native_runner=native_runner,
            repair_congestion=repair_congestion,
        )
    finally:
        if native_runner is not None:
            native_runner.close()


def _run_pathfinder_loop(
    *,
    idx: VoxelIndex,
    width: int,
    height: int,
    depth: int,
    fixed_blocks: dict[Vec3, Block],
    fixed_nets: dict[Vec3, str],
    fixed_couplings: set[frozenset[str]],
    net_allowed_fixed: dict[str, set[str]],
    net_specs: list[RouteNetSpec],
    max_iters: int,
    max_expansions: int,
    native_runner: NativeSinkRouter | None,
    repair_congestion: bool,
) -> RoutingResult:
    def _net_span(spec: RouteNetSpec) -> tuple[int, int, str]:
        xs = [spec.driver.access_pos.x] + [s.access_pos.x for s in spec.sinks]
        ys = [spec.driver.access_pos.y] + [s.access_pos.y for s in spec.sinks]
        zs = [spec.driver.access_pos.z] + [s.access_pos.z for s in spec.sinks]
        hpwl = (max(xs) - min(xs)) + (max(ys) - min(ys)) + (max(zs) - min(zs))
        return (-len(spec.sinks), -hpwl, spec.name)

    ordered_specs = sorted(net_specs, key=_net_span)
    spec_by_name = {s.name: s for s in ordered_specs}
    routed: dict[str, RoutedNet] = {}
    eff_exp = min(max_expansions, max(6_000, width * height * depth * 6))

    def _route_one_net(spec: RouteNetSpec, pres_weight: float) -> bool:
        drv_p = spec.driver.access_pos
        sinks_far = sorted(
            spec.sinks,
            key=lambda s: -(
                abs(s.access_pos.x - drv_p.x)
                + abs(s.access_pos.y - drv_p.y)
                + abs(s.access_pos.z - drv_p.z)
            ),
        )
        sink_orders = [sinks_far] if len(sinks_far) <= 1 else [sinks_far, list(reversed(sinks_far))]
        for force_rep in (False, True):
            for sinks_sorted in sink_orders:
                rn = init_net_root(idx, spec, pres_weight=pres_weight, force_repeater=force_rep)
                if rn is None:
                    continue
                ok_all = True
                for si, sk in enumerate(sinks_sorted):
                    rem_sinks = {osk.access_pos: osk.signal_dir for osk in sinks_sorted[si + 1 :]}
                    if native_runner is not None:
                        ok = native_runner.route_sink(
                            spec.name, rn, sk, other_sinks=rem_sinks, pres_weight=pres_weight, max_expansions=eff_exp
                        )
                    else:
                        ok = route_single_sink_py(
                            idx, spec.name, rn, sk, other_sinks=rem_sinks, pres_weight=pres_weight, max_expansions=eff_exp
                        )
                    if not ok:
                        ok_all = False
                        break
                if ok_all:
                    routed[spec.name] = rn
                    idx.add_routed_net(rn)
                    return True
        return False

    def _find_overlap_conflicts() -> tuple[set[str], list[Vec3]]:
        bad_nets: set[str] = set()
        bad_pos: list[Vec3] = []
        for pos, lst in idx.routed_at.items():
            names = {item[0] for item in lst}
            if len(names) > 1:
                bad_nets.update(names)
                bad_pos.append(pos)
        return bad_nets, bad_pos

    def _exact_verify_and_conflicts() -> tuple[set[str], set[str], list[tuple[Vec3, str]], int]:
        m = Module("eda_verify_tmp")
        for pos, blk in fixed_blocks.items():
            m.set_block(pos, blk, net=fixed_nets.get(pos))
        for pair in fixed_couplings:
            a, b = tuple(pair)
            m.allow_net_coupling(a, b)
        for spec in ordered_specs:
            rnet = f"r_{spec.name}"
            for fnet in net_allowed_fixed.get(spec.name, ()):
                m.allow_net_coupling(rnet, fnet)
        for name, rn in routed.items():
            rnet = f"r_{name}"
            for pos, blk in rn.blocks.items():
                if pos in m._blocks:
                    continue
                label = rnet if pos in rn.tagged else None
                if repair_congestion and pos in rn.inverted:
                    label = f"inv:{name}"
                m.set_block(pos, blk, net=label)

        world = m.to_world(validate=False, verify_crosstalk=False)
        place_issues = world.check_placement()
        xtalk_issues = check_crosstalk(world, allowed_pairs=m._allowed_net_pairs)
        if repair_congestion:
            for name, rn in routed.items():
                inverse = f"inv:{name}"
                for pos in sorted(rn.inverted):
                    for direction in HORIZONTAL_DIRECTIONS:
                        receiver = pos.offset(direction)
                        diode = world.get_block(receiver)
                        if diode.is_diode and diode.facing is direction:
                            label = world.get_net(receiver)
                            if label and label != inverse:
                                xtalk_issues.append(CrosstalkIssue(
                                    pos, inverse, receiver, label, "diode reads the inverted part of a torch tower"
                                ))

        bad_nets: set[str] = set()
        all_xt_nets: set[str] = set()
        fb_pairs: list[tuple[Vec3, str]] = []

        for pi in place_issues:
            for p_chk in (pi.pos, pi.pos.down()):
                for onet, _, _ in idx.routed_at.get(p_chk, ()):
                    bad_nets.add(onet)
                    all_xt_nets.add(onet)
                    fb_pairs.append((p_chk, onet))

        for xi in xtalk_issues:
            affected = []
            for p_chk, net_lbl in ((xi.pos_a, xi.net_a), (xi.pos_b, xi.net_b)):
                if net_lbl.startswith(("r_", "inv:")):
                    rn_name = net_lbl.split(":", 1)[1] if net_lbl.startswith("inv:") else net_lbl[2:]
                    if rn_name in routed:
                        affected.append(rn_name)
                        fb_pairs.append((p_chk, rn_name))
            all_xt_nets.update(affected)
            if repair_congestion and affected:
                # Keep the wider tree in place unless crosstalk stalls on the same nets.
                bad_nets.add(max(affected, key=lambda name: _net_span(spec_by_name[name])))
            else:
                bad_nets.update(affected)

        cut_issues = 0
        for name, rn in routed.items():
            for low_p in sorted(rn.no_solid_above):
                ceil_p = low_p.up()
                if m.get_block(ceil_p).kind is BlockType.SOLID:
                    cut_issues += 1
                    bad_nets.add(name)
                    all_xt_nets.add(name)
                    fb_pairs.append((low_p, name))
                    for onet, ob, _ in idx.routed_at.get(ceil_p, ()):
                        if ob.kind is BlockType.SOLID:
                            bad_nets.add(onet)
                            all_xt_nets.add(onet)
                            fb_pairs.append((ceil_p, onet))

        return bad_nets, all_xt_nets, fb_pairs, len(place_issues) + len(xtalk_issues) + cut_issues

    failed_nets: list[str] = []
    last_xtalk = 0
    iters_run = 0
    retry_anchor: str | None = None
    prev_xt_sig: tuple[str, ...] | None = None
    xtalk_stall = 0

    def _remove_route(name: str) -> None:
        old_rn = routed.pop(name, None)
        if old_rn is not None:
            idx.remove_routed_net(old_rn)

    for it in range(1, max_iters + 1):
        iters_run = it
        if repair_congestion:
            pres_weight = 2.0 * (1.10 ** min(it - 1, 11))
        else:
            pres_weight = 6.0 * (1.26 ** min(it - 1, 11))

        if it == 1:
            failed_nets = [spec.name for spec in ordered_specs if not _route_one_net(spec, pres_weight)]
            if len(failed_nets) > max(8, len(ordered_specs) // 3):
                break
        else:
            repairing_crosstalk = False
            overlap_nets, overlap_pos = _find_overlap_conflicts()
            for p in overlap_pos:
                idx.bump_history(p, 1.5)

            rip_set = set(overlap_nets) | set(failed_nets)
            if retry_anchor is not None and rip_set - {retry_anchor}:
                rip_set.discard(retry_anchor)
            retry_anchor = None
            if not rip_set:
                xt_nets, all_xt_nets, fb_pairs, total_issues = _exact_verify_and_conflicts()
                last_xtalk = total_issues
                if total_issues == 0:
                    return RoutingResult(
                        success=True,
                        routed_nets=routed,
                        iterations=it - 1,
                        total_wire_blocks=sum(len(rn.blocks) for rn in routed.values()),
                        failed_nets=[],
                        crosstalk_issues=0,
                    )
                for fp, fn in fb_pairs:
                    idx.bump_history(fp, 2.5)
                    idx.bump_feedback(fp, fn, 10.0, cap=36.0)
                xt_sig = tuple(sorted(all_xt_nets))
                if xt_sig == prev_xt_sig:
                    xtalk_stall += 1
                else:
                    prev_xt_sig = xt_sig
                    xtalk_stall = 0
                rip_set = set(all_xt_nets if xtalk_stall >= 2 else xt_nets)
                if xtalk_stall >= 4 and xtalk_stall % 2 == 0 and len(rip_set) <= 6:
                    for fp, _ in fb_pairs:
                        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                            for onet, _, _ in idx.routed_at.get(Vec3(fp.x + dx, fp.y + dy, fp.z + dz), ()):
                                rip_set.add(onet)
                if repair_congestion:
                    repairing_crosstalk = True
                    pres_weight = max(pres_weight, 8.0)
            else:
                prev_xt_sig = None
                xtalk_stall = 0

            if it >= 6 and it % 5 == 0 and len(rip_set) <= 4 and overlap_pos:
                extra_nbrs: set[str] = set()
                for hp in overlap_pos:
                    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                        for onet, _, _ in idx.routed_at.get(Vec3(hp.x + dx, hp.y + dy, hp.z + dz), ()):
                            extra_nbrs.add(onet)
                rip_set |= extra_nbrs

            previously_failed = set(failed_nets)
            stalled = repair_congestion and not overlap_pos and 0 < len(previously_failed) <= 3 and it % 4 == 0
            failed_nets = []
            rip_ordered = sorted(rip_set, key=lambda n: _net_span(spec_by_name[n]))
            if it % 2 == 0:
                rip_ordered.reverse()

            if repair_congestion:
                # Clear the entire conflicting group before routing it again.
                # Try hard-to-reach nets first so neighbors can detour around them.
                for name in rip_ordered:
                    _remove_route(name)
                rip_ordered.sort(key=lambda name: name not in previously_failed)
            for name in rip_ordered:
                if not repair_congestion:
                    _remove_route(name)
                weight = pres_weight
                if repair_congestion and name in previously_failed and it % 3 == 0:
                    weight *= 0.5
                if repairing_crosstalk and _route_one_net(spec_by_name[name], -1.0):
                    continue
                if _route_one_net(spec_by_name[name], weight):
                    continue
                if stalled and retry_anchor is None and name in previously_failed:
                    # A last blocked net may need a fresh path through historical
                    # congestion. Keep that path for one pass so neighbors can move.
                    idx.use_history_cost = False
                    try:
                        if _route_one_net(spec_by_name[name], 0.0):
                            retry_anchor = name
                            continue
                    finally:
                        idx.use_history_cost = True
                failed_nets.append(name)

        if it == 1 and not failed_nets:
            overlap_nets, _ = _find_overlap_conflicts()
            if not overlap_nets:
                _, _, fb_pairs, total_issues = _exact_verify_and_conflicts()
                last_xtalk = total_issues
                if total_issues == 0:
                    return RoutingResult(
                        success=True,
                        routed_nets=routed,
                        iterations=1,
                        total_wire_blocks=sum(len(rn.blocks) for rn in routed.values()),
                        failed_nets=[],
                        crosstalk_issues=0,
                    )
                for fp, fn in fb_pairs:
                    idx.bump_history(fp, 2.5)
                    idx.bump_feedback(fp, fn, 10.0, cap=36.0)

    if not failed_nets:
        overlap_nets, _ = _find_overlap_conflicts()
        if not overlap_nets:
            _, _, _, total_issues = _exact_verify_and_conflicts()
            last_xtalk = total_issues
            if total_issues == 0:
                return RoutingResult(
                    success=True,
                    routed_nets=routed,
                    iterations=max_iters,
                    total_wire_blocks=sum(len(rn.blocks) for rn in routed.values()),
                    failed_nets=[],
                    crosstalk_issues=0,
                )

    hotspot_scores: dict[Vec3, float] = dict(idx.history)
    for fn in failed_nets:
        sp = spec_by_name.get(fn)
        if sp is not None:
            hotspot_scores[sp.driver.access_pos] = hotspot_scores.get(sp.driver.access_pos, 0.0) + 10.0
            for sk in sp.sinks:
                hotspot_scores[sk.access_pos] = hotspot_scores.get(sk.access_pos, 0.0) + 10.0
    top_hotspots = [
        p for p, _ in sorted(hotspot_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
    ]
    return RoutingResult(
        success=False,
        routed_nets=routed,
        iterations=iters_run,
        total_wire_blocks=sum(len(rn.blocks) for rn in routed.values()),
        failed_nets=sorted(set(failed_nets)),
        crosstalk_issues=last_xtalk,
        hotspots=top_hotspots,
    )
