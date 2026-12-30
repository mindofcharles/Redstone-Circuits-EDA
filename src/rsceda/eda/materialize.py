"""Netlist-to-route-spec translation, 3D Module materialization, and dead-end wire auditing."""

from __future__ import annotations

from typing import Sequence

from rsceda.eda.glass_opt import optimize_glass_supports
from rsceda.eda.netlist import Netlist
from rsceda.eda.passes import PostOptContext, PostOptPass
from rsceda.eda.placer import PlacementResult
from rsceda.eda.router import RouteNetSpec, RoutingResult, TerminalPin
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, BlockType, Direction, HORIZONTAL_DIRECTIONS, Vec3


def build_route_specs(
    netlist: Netlist,
    placement: PlacementResult,
) -> list[RouteNetSpec]:
    """Translate placed standard cells and primary I/Os into 3D router specifications."""
    specs: list[RouteNetSpec] = []
    for net_name, net in netlist.nets.items():
        if net.driver is None or not net.sinks:
            continue
        if net_name in placement.direct_nets:
            continue

        drv_ref = net.driver
        if drv_ref.kind == "PI":
            key = (drv_ref.owner, drv_ref.pin)
            p = placement.input_pins[key]
            sdir = placement.input_dirs.get(key, Direction.EAST)
            acc = p.up() if sdir is Direction.UP else p
            driver_pin = TerminalPin(
                pin_pos=p,
                access_pos=acc,
                signal_dir=sdir,
                cell_net=None,
                is_driver=True,
                start_power=1 if sdir is Direction.DOWN else 15,
                is_primary_io=True,
                start_weak_solid=(sdir is Direction.DOWN),
            )
        else:
            pc = placement.cells[drv_ref.owner]
            cp = pc.oriented.pins[drv_ref.pin]
            ppos = cp.pos.add(pc.origin)
            pblk = pc.oriented.blocks[cp.pos]
            start_pw = 15 if pblk.kind in (BlockType.REPEATER, BlockType.COMPARATOR, BlockType.TORCH) else 12
            driver_pin = TerminalPin(
                pin_pos=ppos,
                access_pos=cp.access_pos.add(pc.origin),
                signal_dir=cp.signal_dir,
                cell_net=f"{drv_ref.owner}.{cp.net_name}",
                is_driver=True,
                start_power=start_pw,
                is_primary_io=False,
            )

        sinks: list[TerminalPin] = []
        for sk_ref in net.sinks:
            if sk_ref.kind == "PO":
                key = (sk_ref.owner, sk_ref.pin)
                p = placement.output_pins[key]
                sdir = placement.output_dirs.get(key, Direction.EAST)
                sinks.append(
                    TerminalPin(
                        pin_pos=p,
                        access_pos=p,
                        signal_dir=sdir,
                        cell_net=None,
                        is_driver=False,
                        min_power=1,
                        is_primary_io=True,
                        require_strong_solid=not sdir.is_horizontal,
                    )
                )
            else:
                pc = placement.cells[sk_ref.owner]
                cp = pc.oriented.pins[sk_ref.pin]
                ppos = cp.pos.add(pc.origin)
                sinks.append(
                    TerminalPin(
                        pin_pos=ppos,
                        access_pos=cp.access_pos.add(pc.origin),
                        signal_dir=cp.signal_dir,
                        cell_net=f"{sk_ref.owner}.{cp.net_name}",
                        is_driver=False,
                        min_power=cp.min_power,
                        is_primary_io=False,
                    )
                )

        specs.append(RouteNetSpec(name=net_name, driver=driver_pin, sinks=sinks))
    return specs


def materialize_module(
    netlist: Netlist,
    placement: PlacementResult,
    routing: RoutingResult,
    *,
    optimize_glass: bool = True,
    post_passes: Sequence[PostOptPass] | None = None,
    post_metrics: dict[str, object] | None = None,
) -> Module:
    """Combine placed standard cells and routed 3D wires into a normalized ``Module``."""
    m = Module(f"eda_{netlist.name}")

    for iname, pc in placement.cells.items():
        for lp, blk in pc.oriented.blocks.items():
            net_l = pc.oriented.nets.get(lp)
            m.set_block(lp.add(pc.origin), blk, net=f"{iname}.{net_l}" if net_l else None)
        for pair in pc.oriented.allowed_couplings:
            a, b = tuple(pair)
            m.allow_net_coupling(f"{iname}.{a}", f"{iname}.{b}")

    seg_map: dict[Vec3, tuple[str, int]] = {}
    for net_name, rn in routing.routed_nets.items():
        rnet = f"r_{net_name}"
        for pos, blk in rn.blocks.items():
            if pos in m._blocks:
                continue
            m.set_block(pos, blk, net=rnet if pos in rn.tagged else None)
        for pos, seg_id in rn.block_seg.items():
            seg_map[pos] = (rnet, seg_id)

        net = netlist.nets[net_name]
        if net.driver is not None and net.driver.kind == "CELL":
            pc = placement.cells[net.driver.owner]
            cp = pc.oriented.pins[net.driver.pin]
            m.allow_net_coupling(rnet, f"{net.driver.owner}.{cp.net_name}")
        for sk in net.sinks:
            if sk.kind == "CELL":
                pc = placement.cells[sk.owner]
                cp = pc.oriented.pins[sk.pin]
                m.allow_net_coupling(rnet, f"{sk.owner}.{cp.net_name}")

    protected_glass: set[Vec3] = set()
    for pname, bw in netlist.inputs.items():
        positions = [placement.input_pins[(pname, b)] for b in range(bw)]
        dirs = [placement.input_dirs.get((pname, b), Direction.EAST) for b in range(bw)]
        for b, (p, d) in enumerate(zip(positions, dirs)):
            if p not in m._blocks:
                if d is Direction.UP:
                    m.set_block(p, Block.solid(), net=f"r_{netlist.input_nets[(pname, b)]}")
                    if p.up() not in m._blocks:
                        m.set_block(p.up(), Block.dust(), net=f"r_{netlist.input_nets[(pname, b)]}")
                elif d is Direction.DOWN:
                    m.set_block(p, Block.solid(), net=f"r_{netlist.input_nets[(pname, b)]}")
                else:
                    m.set_block(p.down(), Block.glass())
                    m.set_block(p, Block.dust(), net=f"r_{netlist.input_nets[(pname, b)]}")
        if bw == 1:
            m.add_port(pname, positions[0], PortDirection.INPUT, signal_dir=dirs[0])
        else:
            m.add_bus(
                pname,
                positions,
                PortDirection.INPUT,
                signal_dir=dirs[0] if len(set(dirs)) == 1 else None,
                signal_dirs=dirs,
            )

    for pname, bw in netlist.outputs.items():
        positions = [placement.output_pins[(pname, b)] for b in range(bw)]
        dirs = [placement.output_dirs.get((pname, b), Direction.EAST) for b in range(bw)]
        for p, d in zip(positions, dirs):
            if d is Direction.DOWN and p.y == 1:
                pocket = p.down()
                for hd in HORIZONTAL_DIRECTIONS:
                    protected_glass.add(pocket.offset(hd))
        if bw == 1:
            m.add_port(pname, positions[0], PortDirection.OUTPUT, signal_dir=dirs[0])
        else:
            m.add_bus(
                pname,
                positions,
                PortDirection.OUTPUT,
                signal_dir=dirs[0] if len(set(dirs)) == 1 else None,
                signal_dirs=dirs,
            )

    if post_passes is not None:
        ctx = PostOptContext(protected_glass=protected_glass, segment_map=seg_map)
        for opt_pass in post_passes:
            opt_pass(m, ctx)
        if post_metrics is not None:
            post_metrics.update(ctx.metrics)
    elif optimize_glass:
        optimize_glass_supports(m, protected_glass=protected_glass, segment_map=seg_map)

    bounds = m.bounds()
    if bounds is not None and bounds[0] != Vec3(0, 0, 0):
        lo = bounds[0]
        shift = Vec3(-lo.x, -lo.y, -lo.z)
        shifted = Module(m.name)
        for pos, blk in m._blocks.items():
            shifted.set_block(
                pos.add(shift),
                blk,
                net=m._nets.get(pos),
                owner=m._owners.get(pos),
            )
        shifted._allowed_net_pairs = set(m._allowed_net_pairs)
        for pname, port in m.ports.items():
            shifted.add_port(
                pname,
                port.pos.add(shift),
                port.direction,
                signal_dir=port.signal_dir,
            )
        for bname, bus in m.buses.items():
            shifted.add_bus(
                bname,
                [p.add(shift) for p in bus.positions],
                bus.direction,
                signal_dir=bus.signal_dir,
                signal_dirs=bus.signal_dirs,
            )
        m = shifted

    return m


def count_dead_end_wires(
    netlist: Netlist,
    placement: PlacementResult,
    routing: RoutingResult,
) -> int:
    """Count any dangling routed wire voxels that do not lie on a driver-to-sink path."""
    specs = {s.name: s for s in build_route_specs(netlist, placement)}
    dead = 0
    for net_name, rn in routing.routed_nets.items():
        spec = specs.get(net_name)
        if spec is None:
            continue
        terminals = {spec.driver.access_pos, spec.driver.pin_pos} | {
            sk.access_pos for sk in spec.sinks
        }
        active = {
            p: b
            for p, b in rn.blocks.items()
            if b.kind in (BlockType.DUST, BlockType.REPEATER, BlockType.SOLID, BlockType.TORCH)
            and p in rn.tagged
        }
        adj: dict[Vec3, set[Vec3]] = {p: set() for p in active}
        for p, b in active.items():
            x, y, z = p.x, p.y, p.z
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                q = Vec3(x + dx, y + dy, z + dz)
                if q in active:
                    adj[p].add(q)
                    adj[q].add(p)
            if b.kind is BlockType.DUST:
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    for dy in (-1, 1):
                        q = Vec3(x + dx, y + dy, z + dz)
                        if q in active and active[q].kind is BlockType.DUST:
                            adj[p].add(q)
                            adj[q].add(p)
        deg = {p: len(ns) for p, ns in adj.items()}
        pruned: set[Vec3] = set()
        queue = [
            p
            for p, d in deg.items()
            if d <= 1 and p not in terminals and p not in rn.solid_supports
        ]
        while queue:
            u = queue.pop()
            if u in pruned:
                continue
            pruned.add(u)
            for v in adj[u]:
                if v not in pruned:
                    deg[v] -= 1
                    if deg[v] <= 1 and v not in terminals and v not in rn.solid_supports:
                        queue.append(v)
        dead += len(pruned)
    return dead
