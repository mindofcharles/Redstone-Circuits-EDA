"""End-to-end 3D Redstone synthesis compiler: Netlist -> Compact 3D Module."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

from rsceda.eda.config import CellFlowConfig, PlaceConfig, RouteConfig
from rsceda.eda.materialize import (
    build_route_specs,
    count_dead_end_wires,
    materialize_module,
)
from rsceda.eda.netlist import Netlist
from rsceda.eda.passes import PostOptPass
from rsceda.eda.placer import PlacementResult, estimate_compact_box, place_3d_compact
from rsceda.eda.router import RoutingResult, route_3d_pathfinder
from rsceda.eda.stdcell import StdCellLibrary
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.module import Module
from rsceda.sim.types import Block, BlockType, Vec3


@dataclass
class CompileStats:
    """Summary metrics for a synthesized 3D Redstone module."""

    size: Vec3
    volume: int
    total_blocks: int
    cell_blocks: int
    wire_blocks: int
    occupancy: float
    routing_iterations: int
    attempts: int
    dead_end_wires: int = 0
    glass_blocks: int = 0
    direct_io_nets: int = 0


@dataclass
class CompileResult:
    """Output of ``compile_netlist_3d``."""

    module: Module
    placement: PlacementResult
    routing: RoutingResult
    stats: CompileStats
    metrics: dict[str, object] = field(default_factory=dict)


def _try_compile_box(
    netlist: Netlist,
    lib: StdCellLibrary,
    *,
    box: tuple[int, int, int],
    place_cfg: PlaceConfig,
    route_cfg: RouteConfig,
    attempt_num: int,
    post_passes: Sequence[PostOptPass],
    congestion_hotspots: list[Vec3] | None = None,
    hotspot_nets: set[str] | None = None,
) -> tuple[CompileResult | None, str, list[Vec3], list[str]]:
    """Attempt one placement + routing pass inside ``box`` without outer verification."""
    cur_w, cur_h, cur_d = box
    placement = place_3d_compact(
        netlist,
        lib,
        box=(cur_w, cur_h, cur_d),
        io_layout=place_cfg.io_layout,
        sa_steps=place_cfg.sa_steps,
        seed=place_cfg.seed,
        spread_weight=place_cfg.spread_weight,
        min_cell_gap_x=place_cfg.min_cell_gap_x,
        min_cell_gap_z=place_cfg.min_cell_gap_z,
        congestion_hotspots=congestion_hotspots,
        hotspot_nets=hotspot_nets,
    )
    if placement is None:
        return None, f"Placement failed inside {cur_w}x{cur_h}x{cur_d}", [], []

    fixed_blocks: dict[Vec3, Block] = {}
    fixed_nets: dict[Vec3, str] = {}
    fixed_couplings: set[frozenset[str]] = set()
    cell_block_cnt = 0
    for iname, pc in placement.cells.items():
        for lp, blk in pc.oriented.blocks.items():
            wp = lp.add(pc.origin)
            fixed_blocks[wp] = blk
            cell_block_cnt += 1
            nl = pc.oriented.nets.get(lp)
            if nl is not None:
                fixed_nets[wp] = f"{iname}.{nl}"
        for pair in pc.oriented.allowed_couplings:
            a, b = tuple(pair)
            fixed_couplings.add(frozenset((f"{iname}.{a}", f"{iname}.{b}")))

    specs = build_route_specs(netlist, placement)
    routing = route_3d_pathfinder(
        width=cur_w,
        height=cur_h,
        depth=cur_d,
        fixed_blocks=fixed_blocks,
        fixed_nets=fixed_nets,
        fixed_couplings=fixed_couplings,
        net_specs=specs,
        max_iters=route_cfg.max_iters,
        max_expansions=route_cfg.max_expansions,
        driver_pin_only=route_cfg.driver_pin_only,
        repair_congestion=route_cfg.repair_congestion,
    )
    if not routing.success:
        return (
            None,
            (
                f"Routing failed inside {cur_w}x{cur_h}x{cur_d} "
                f"(failed={routing.failed_nets}, xtalk={routing.crosstalk_issues})"
            ),
            routing.hotspots,
            routing.failed_nets,
        )

    post_metrics: dict[str, object] = {}
    mod = materialize_module(
        netlist,
        placement,
        routing,
        optimize_glass=False,
        post_passes=post_passes,
        post_metrics=post_metrics,
    )
    mod.to_world(validate=True, verify_crosstalk=True)
    bounds = mod.bounds()
    assert bounds is not None
    lo, hi = bounds
    sz = Vec3(hi.x - lo.x + 1, hi.y - lo.y + 1, hi.z - lo.z + 1)
    vol = sz.x * sz.y * sz.z
    tot_b = len(mod._blocks)
    glass_b = sum(1 for b in mod._blocks.values() if b.kind is BlockType.GLASS)
    dead_ends = count_dead_end_wires(netlist, placement, routing)
    stats = CompileStats(
        size=sz,
        volume=vol,
        total_blocks=tot_b,
        cell_blocks=cell_block_cnt,
        wire_blocks=max(0, tot_b - cell_block_cnt),
        occupancy=tot_b / vol,
        routing_iterations=routing.iterations,
        attempts=attempt_num,
        dead_end_wires=dead_ends,
        glass_blocks=glass_b,
        direct_io_nets=len(placement.direct_nets),
    )
    return (
        CompileResult(
            module=mod,
            placement=placement,
            routing=routing,
            stats=stats,
            metrics=post_metrics,
        ),
        "",
        [],
        [],
    )


def compile_netlist_3d(
    netlist: Netlist,
    lib: StdCellLibrary,
    *,
    config: CellFlowConfig | None = None,
    box: tuple[int, int, int] | None = None,
    io_layout: str = "free_6face",
    sa_steps: int = 750,
    max_route_iters: int = 55,
    max_expansions: int = 55_000,
    max_attempts: int = 12,
    seed: int = 42,
    tighten: bool = False,
    tighten_rounds: int = 3,
    optimize_glass: bool = True,
    post_passes: Sequence[PostOptPass] | None = None,
    verify_vectors: list[dict[str, int]] | None = None,
) -> CompileResult:
    """Automatically place, route, optimize, and verify a ``Netlist`` into a 3D ``Module``."""
    if config is not None:
        cfg = (
            replace(config, post_passes=tuple(post_passes))
            if post_passes is not None
            else config
        )
    else:
        cfg = CellFlowConfig(
            box=box,
            place=PlaceConfig(io_layout=io_layout, sa_steps=sa_steps, seed=seed),
            route=RouteConfig(
                max_iters=max_route_iters,
                max_expansions=max_expansions,
                driver_pin_only=False,
                repair_congestion=False,
            ),
            max_attempts=max_attempts,
            tighten=tighten,
            tighten_rounds=tighten_rounds,
            optimize_glass=optimize_glass,
            post_passes=tuple(post_passes) if post_passes is not None else (),
        )

    if cfg.route.strategy != "pathfinder_3d":
        raise ValueError(
            f"Unsupported cell routing strategy {cfg.route.strategy!r} "
            "(expected 'pathfinder_3d')"
        )

    netlist.validate(lib)
    base_place = cfg.place
    base_route = cfg.route
    eff_passes = cfg.effective_post_passes()
    cur_w, cur_h, cur_d = (
        cfg.box
        if cfg.box is not None
        else estimate_compact_box(netlist, lib, io_layout=base_place.io_layout)
    )

    best: CompileResult | None = None
    last_err = ""
    for attempt in range(1, cfg.max_attempts + 1):
        spread_w = (
            base_place.spread_weight
            if attempt <= 2
            else (max(base_place.spread_weight, 8.0) if attempt <= 5 else max(base_place.spread_weight, 15.0))
        )
        gap_x = max(base_place.min_cell_gap_x, 0 if attempt <= 3 else (1 if attempt <= 6 else 2))
        gap_z = max(base_place.min_cell_gap_z, 0 if attempt <= 4 else 1)
        trial_place = replace(
            base_place,
            seed=base_place.seed + attempt - 1,
            spread_weight=spread_w,
            min_cell_gap_x=gap_x,
            min_cell_gap_z=gap_z,
        )
        res, err, hotspots, f_nets = _try_compile_box(
            netlist,
            lib,
            box=(cur_w, cur_h, cur_d),
            place_cfg=trial_place,
            route_cfg=base_route,
            attempt_num=attempt,
            post_passes=eff_passes,
        )
        if res is not None:
            best = res
            break
        if hotspots and len(f_nets) <= 2:
            retry_place = replace(
                trial_place,
                seed=base_place.seed + attempt * 17 + 3,
                spread_weight=spread_w + 3.0,
            )
            res2, err2, _, _ = _try_compile_box(
                netlist,
                lib,
                box=(cur_w, cur_h, cur_d),
                place_cfg=retry_place,
                route_cfg=base_route,
                attempt_num=attempt,
                post_passes=eff_passes,
                congestion_hotspots=hotspots,
                hotspot_nets=set(f_nets),
            )
            if res2 is not None:
                best = res2
                break
            err = err2
        last_err = err

        if attempt % 3 == 1:
            cur_w += 1 if cur_w <= 12 else 2
        elif attempt % 3 == 2:
            cur_d += 1 if cur_d <= 12 else 2
        else:
            cur_h += 1 if cur_h <= 10 else 2

    if best is None:
        raise RuntimeError(
            f"compile_netlist_3d failed after {cfg.max_attempts} attempts: {last_err}"
        )

    if cfg.tighten and cfg.tighten_rounds > 0:
        shrink_route = replace(base_route, max_iters=min(base_route.max_iters, 28))
        shrink_sa = min(base_place.sa_steps, 450)
        failed_boxes: set[tuple[int, int, int]] = set()
        for rnd in range(cfg.tighten_rounds):
            bw, bh, bd = best.stats.size.x, best.stats.size.y, best.stats.size.z
            candidates: list[tuple[int, int, int]] = []
            axes = sorted(((0, bw), (2, bd), (1, int(bh * 1.35))), key=lambda a: -a[1])
            for axis, _ in axes:
                nw, nh, nd = bw, bh, bd
                if axis == 0:
                    nw -= 2 if bw > 10 else 1
                elif axis == 1:
                    nh -= 2 if bh > 8 else 1
                else:
                    nd -= 2 if bd > 10 else 1
                cand = (nw, nh, nd)
                if (
                    nw >= 6
                    and nh >= 3
                    and nd >= 4
                    and nw * nh * nd < best.stats.volume
                    and cand not in failed_boxes
                    and cand not in candidates
                ):
                    candidates.append(cand)
            wide_h = 0 if bw >= bd else 2
            nw, nh, nd = (bw - 1, bh, bd) if wide_h == 0 else (bw, bh, bd - 1)
            cand1 = (nw, nh, nd)
            if (
                nw >= 6
                and nd >= 4
                and nw * nh * nd < best.stats.volume
                and cand1 not in failed_boxes
                and cand1 not in candidates
            ):
                candidates.append(cand1)
            improved = False
            for cand in candidates:
                shrink_place = replace(
                    base_place,
                    sa_steps=shrink_sa,
                    seed=base_place.seed + 100 + rnd * 7,
                    spread_weight=3.5,
                    min_cell_gap_x=0,
                    min_cell_gap_z=0,
                )
                c_res, _, c_hot, c_fn = _try_compile_box(
                    netlist,
                    lib,
                    box=cand,
                    place_cfg=shrink_place,
                    route_cfg=shrink_route,
                    attempt_num=best.stats.attempts,
                    post_passes=eff_passes,
                )
                if c_res is None and c_hot and len(c_fn) <= 2:
                    c_res, _, _, _ = _try_compile_box(
                        netlist,
                        lib,
                        box=cand,
                        place_cfg=replace(
                            shrink_place,
                            seed=base_place.seed + 200 + rnd * 13,
                            spread_weight=5.5,
                        ),
                        route_cfg=shrink_route,
                        attempt_num=best.stats.attempts,
                        post_passes=eff_passes,
                        congestion_hotspots=c_hot,
                        hotspot_nets=set(c_fn),
                    )
                if c_res is not None and c_res.stats.volume < best.stats.volume:
                    best = c_res
                    improved = True
                    break
                failed_boxes.add(cand)
            if not improved:
                break

    if verify_vectors:
        tb = CircuitHarness.for_module(best.module, verify_crosstalk=True)
        vecs = [(inp, netlist.evaluate(inp, lib)) for inp in verify_vectors]
        tb.verify_vectors(vecs, max_gt=800)

    return best


__all__ = [
    "CompileResult",
    "CompileStats",
    "compile_netlist_3d",
    "count_dead_end_wires",
]
