"""Constructive 3D standard-cell packing and Simulated Annealing placement engine."""

from __future__ import annotations

import math
import random

from rsceda.eda.netlist import Netlist
from rsceda.eda.placer.constraints import (
    PlacedCell,
    PlacementResult,
    is_cell_placement_legal,
    is_flush_outer_pin,
)
from rsceda.eda.placer.io_assign import assign_boundary_io_pins, assign_free_boundary_pins
from rsceda.eda.stdcell import OrientedCell, StdCellLibrary
from rsceda.hdl.module import Module, check_crosstalk
from rsceda.sim.types import Direction, Vec3


def place_3d_compact(
    netlist: Netlist,
    lib: StdCellLibrary,
    *,
    box: tuple[int, int, int],
    io_layout: str = "free_6face",
    sa_steps: int = 800,
    seed: int = 42,
    spread_weight: float = 3.5,
    min_cell_gap_x: int = 0,
    min_cell_gap_z: int = 0,
    congestion_hotspots: list[Vec3] | None = None,
    hotspot_nets: set[str] | None = None,
) -> PlacementResult | None:
    """Pack all instances of ``netlist`` densely inside ``box = (W, H, D)`` via 3D SA."""
    W, H, D = box
    rng = random.Random(seed)
    levels = netlist.topological_levels(lib)
    max_lv = max(levels.values(), default=0)
    is_free_io = io_layout in ("free_6face", "free_4face")
    allow_vertical_io = io_layout == "free_6face"

    in_pins: dict[tuple[str, int], Vec3] = {}
    out_pins: dict[tuple[str, int], Vec3] = {}
    io_reserved: set[Vec3] = set()
    io_pin_net: dict[Vec3, str] = {}

    if not is_free_io:
        in_pins, out_pins = assign_boundary_io_pins(netlist, W, H, D, io_layout=io_layout)
        for p in list(in_pins.values()) + list(out_pins.values()):
            if not (0 <= p.x < W and 1 <= p.y < H and 0 <= p.z < D):
                return None
        io_reserved = set(in_pins.values()) | set(out_pins.values())
        for (pn, bit), pos in in_pins.items():
            io_pin_net[pos] = netlist.input_nets[(pn, bit)]
        for (pn, bit), pos in out_pins.items():
            io_pin_net[pos] = netlist.output_nets[(pn, bit)]

    inst_names = sorted(
        netlist.instances.keys(),
        key=lambda n: (levels[n], netlist.instances[n].slice_idx or 0, n),
    )
    inst_to_nets: dict[str, list[str]] = {n: [] for n in inst_names}
    for net_name, net in netlist.nets.items():
        touched: set[str] = set()
        if net.driver is not None and net.driver.kind == "CELL":
            touched.add(net.driver.owner)
        for sk in net.sinks:
            if sk.kind == "CELL":
                touched.add(sk.owner)
        for iname in touched:
            inst_to_nets[iname].append(net_name)

    net_fanout: dict[str, int] = {nn: len(net.sinks) for nn, net in netlist.nets.items()}

    direct_eligible_pins: set[tuple[str, str]] = set()
    if is_free_io:
        for net in netlist.nets.values():
            if (
                net.driver is not None
                and net.driver.kind == "PI"
                and len(net.sinks) == 1
                and net.sinks[0].kind == "CELL"
            ):
                direct_eligible_pins.add((net.sinks[0].owner, net.sinks[0].pin))
            elif (
                net.driver is not None
                and net.driver.kind == "CELL"
                and len(net.sinks) == 1
                and net.sinks[0].kind == "PO"
            ):
                direct_eligible_pins.add((net.driver.owner, net.driver.pin))

    if is_free_io:
        margin_w = 0
        margin_e = 0
    else:
        num_in = len(in_pins)
        num_out = len(out_pins)
        max_in_fo = max(
            (net_fanout.get(netlist.input_nets[(pn, b)], 1) for pn, bw in netlist.inputs.items() for b in range(bw)),
            default=1,
        )
        margin_w = 2 if (num_in <= 3 and max_in_fo <= 1) else (3 if num_in <= 3 else (4 if num_in <= 9 else 5))
        margin_e = 2 if num_out <= 3 else (4 if num_out <= 5 else 5)

    placed: dict[str, PlacedCell] = {}

    def _is_legal(inst_name: str, origin: Vec3, oc: OrientedCell, ignore: str | None = None) -> bool:
        return is_cell_placement_legal(
            netlist,
            placed,
            inst_name,
            origin,
            oc,
            W=W,
            H=H,
            D=D,
            margin_w=margin_w,
            margin_e=margin_e,
            is_free_io=is_free_io,
            direct_eligible_pins=direct_eligible_pins,
            io_reserved=io_reserved,
            io_pin_net=io_pin_net,
            net_fanout=net_fanout,
            min_cell_gap_x=min_cell_gap_x,
            min_cell_gap_z=min_cell_gap_z,
            ignore=ignore,
        )

    def _dist_to_outer_face(p: Vec3) -> float:
        hd = min(p.x, W - 1 - p.x, p.z, D - 1 - p.z)
        if allow_vertical_io:
            vd = min(H - 1 - p.y, p.y) + 0.6
            return float(min(hd, vd))
        return float(hd)

    def _net_hpwl(net_name: str) -> float:
        net = netlist.nets[net_name]
        xs: list[int] = []
        ys: list[int] = []
        zs: list[int] = []
        has_pi = False
        has_po = False

        if net.driver is not None:
            if net.driver.kind == "PI":
                has_pi = True
                if not is_free_io:
                    p = in_pins[(net.driver.owner, net.driver.pin)]
                    xs.append(p.x); ys.append(p.y); zs.append(p.z)
            elif net.driver.kind == "CELL":
                pc = placed.get(net.driver.owner)
                if pc is not None:
                    pin = pc.oriented.pins[net.driver.pin]
                    ap = pin.access_pos.add(pc.origin)
                    if (
                        is_free_io
                        and len(net.sinks) == 1
                        and net.sinks[0].kind == "PO"
                        and is_flush_outer_pin(pin.pos.add(pc.origin), pin.signal_dir, False, W, H, D)
                    ):
                        return -5.0
                    xs.append(ap.x); ys.append(ap.y); zs.append(ap.z)

        for sk in net.sinks:
            if sk.kind == "PO":
                has_po = True
                if not is_free_io:
                    p = out_pins[(sk.owner, sk.pin)]
                    xs.append(p.x); ys.append(p.y); zs.append(p.z)
            elif sk.kind == "CELL":
                pc = placed.get(sk.owner)
                if pc is not None:
                    pin = pc.oriented.pins[sk.pin]
                    ap = pin.access_pos.add(pc.origin)
                    if (
                        is_free_io
                        and has_pi
                        and len(net.sinks) == 1
                        and is_flush_outer_pin(pin.pos.add(pc.origin), pin.signal_dir, True, W, H, D)
                    ):
                        return -5.0
                    xs.append(ap.x); ys.append(ap.y); zs.append(ap.z)

        if not xs:
            return 0.0
        span = 0.0
        if len(xs) >= 2:
            span = (max(xs) - min(xs)) + 1.15 * (max(ys) - min(ys)) + (max(zs) - min(zs))
        if is_free_io and (has_pi or has_po):
            best_fd = min(_dist_to_outer_face(Vec3(x, y, z)) for x, y, z in zip(xs, ys, zs))
            span += best_fd
        return span

    slice_indices = sorted({inst.slice_idx for inst in netlist.instances.values() if inst.slice_idx is not None})
    slice_targets: dict[int, tuple[int, int]] = {}
    if len(slice_indices) >= 2:
        n_sl = len(slice_indices)
        y_tiers = max(1, min(n_sl, max(1, (H - 2) // 4)))
        z_cols = max(1, math.ceil(n_sl / y_tiers))
        z_step = max(3, (D - 3) // max(1, z_cols))
        y_step = max(2, ((H - 2) // max(1, y_tiers)) // 2 * 2)
        for idx_s, s_val in enumerate(slice_indices):
            ti = idx_s % y_tiers
            ci = idx_s // y_tiers
            slice_targets[s_val] = (min(max(0, H - 4), ti * y_step), min(max(0, D - 3), ci * z_step))

    hotspots = congestion_hotspots or []
    h_nets = hotspot_nets or set()

    def _inst_cost(inst_name: str) -> float:
        hpwl_sum = sum((1.65 if nn in h_nets else 1.0) * _net_hpwl(nn) for nn in inst_to_nets[inst_name])
        pc = placed.get(inst_name)
        if pc is None:
            return hpwl_sum
        inst = netlist.instances[inst_name]
        slice_pen = 0.0
        if inst.slice_idx is not None and inst.slice_idx in slice_targets:
            ty, tz = slice_targets[inst.slice_idx]
            w_sl = 0.35 if is_free_io else 0.65
            slice_pen = w_sl * (abs(pc.origin.y - ty) + abs(pc.origin.z - tz))
        hot_pen = 0.0
        if hotspots:
            cx = pc.origin.x + pc.oriented.size.x * 0.5
            cy = pc.origin.y + pc.oriented.size.y * 0.5
            cz = pc.origin.z + pc.oriented.size.z * 0.5
            for hp in hotspots:
                d_hp = abs(cx - hp.x) + abs(cy - hp.y) + abs(cz - hp.z)
                if d_hp < 4.0:
                    hot_pen += 2.2 * (4.0 - d_hp)
        if len(inst_names) <= 4:
            return hpwl_sum + slice_pen + hot_pen
        my_bins: dict[tuple[int, int, int], set[str]] = {}
        for pname, pin in pc.oriented.pins.items():
            ap = pin.access_pos.add(pc.origin)
            if not (0 <= ap.x < W and 1 <= ap.y < H and 0 <= ap.z < D):
                continue
            my_bins.setdefault((ap.x // 3, ap.y // 2, ap.z // 3), set()).add(inst.pin_nets[pname])
        crowd_pen = 0.0
        for other_name, opc in placed.items():
            if other_name == inst_name:
                continue
            if (
                abs(opc.origin.x - pc.origin.x) > 9
                or abs(opc.origin.y - pc.origin.y) > 6
                or abs(opc.origin.z - pc.origin.z) > 9
            ):
                continue
            oinst = netlist.instances[other_name]
            for opname, opin in opc.oriented.pins.items():
                oap = opin.access_pos.add(opc.origin)
                s = my_bins.get((oap.x // 3, oap.y // 2, oap.z // 3))
                if s is not None:
                    s.add(oinst.pin_nets[opname])
        for nets_in_bin in my_bins.values():
            excess = len(nets_in_bin) - 2
            if excess > 0:
                crowd_pen += spread_weight * excess * excess
        return hpwl_sum + slice_pen + hot_pen + crowd_pen

    # 1. Constructive initial placement
    for iname in inst_names:
        inst = netlist.instances[iname]
        cell = lib.get(inst.cell_type)
        lv = levels[iname]
        x_lo = margin_w
        x_hi = W - margin_e - min(cell.size.x, cell.size.z if is_free_io else cell.size.x)
        if x_hi < x_lo:
            return None
        x_target = x_lo + int(((x_hi - x_lo) * (lv + 0.5)) / max(1, max_lv + 1))

        if is_free_io and len(inst_names) > 6:
            fast_orients = [(0, False), (1, False), (2, False), (3, False)]
            all_orients = [(0, False), (0, True)] + [
                o for o in cell.orientations() if o not in ((0, False), (0, True))
            ]
            scan_passes = [
                (fast_orients, 2 if W >= 12 else 1, 2 if D >= 10 else 1),
                (all_orients, 1, 1),
            ]
        elif is_free_io or len(inst_names) <= 6:
            all_orients = [(0, False), (0, True)] + [
                o for o in cell.orientations() if o not in ((0, False), (0, True))
            ]
            scan_passes = [(all_orients, 1, 1)]
        else:
            scan_passes = [([(0, False), (0, True)], 1, 1)]

        best_choice: tuple[float, Vec3, OrientedCell] | None = None
        y_step_c = cell.size.y if cell.size.y in (2, 3) else 2
        y_cands = list(range(0, H - cell.size.y + 1, y_step_c)) or list(range(0, H - cell.size.y + 1))

        for pass_orients, sx, sz in scan_passes:
            for rot, mz in pass_orients:
                oc = cell.oriented(rot, mz)
                if oc.size.x > W - margin_w - margin_e or oc.size.y > H or oc.size.z > D:
                    continue
                x_all = list(range(margin_w, W - margin_e - oc.size.x + 1, sx))
                if (W - margin_e - oc.size.x) not in x_all:
                    x_all.append(W - margin_e - oc.size.x)
                x_range = sorted(x_all, key=lambda xv: abs(xv - x_target))
                z_all = list(range(0, D - oc.size.z + 1, sz))
                if (D - oc.size.z) not in z_all:
                    z_all.append(D - oc.size.z)
                for xv in x_range:
                    for yv in y_cands:
                        if yv + oc.size.y > H:
                            continue
                        for zv in z_all:
                            orig = Vec3(xv, yv, zv)
                            if not _is_legal(iname, orig, oc):
                                continue
                            placed[iname] = PlacedCell(iname, oc, orig)
                            c_val = _inst_cost(iname) + (0.06 if is_free_io else 0.15) * abs(xv - x_target)
                            del placed[iname]
                            if best_choice is None or c_val < best_choice[0]:
                                best_choice = (c_val, orig, oc)
                if not is_free_io and best_choice is not None and rot == 0 and len(inst_names) > 12:
                    break
            if best_choice is not None:
                break

        if best_choice is None:
            return None
        placed[iname] = PlacedCell(iname, best_choice[2], best_choice[1])

    # 2. 3D Simulated Annealing refinement
    total_hpwl = sum(_net_hpwl(nn) for nn in netlist.nets)
    best_hpwl = total_hpwl
    best_placed = dict(placed)

    if len(inst_names) >= 2 and sa_steps > 0:
        t_start = max(4.0, abs(total_hpwl) * 0.12 + 2.0)
        t_end = 0.05
        for step in range(sa_steps):
            frac = step / max(1, sa_steps - 1)
            temp = t_start * ((t_end / t_start) ** frac)

            iname = rng.choice(inst_names)
            old_pc = placed[iname]
            cell = lib.get(netlist.instances[iname].cell_type)
            old_local = _inst_cost(iname)
            allowed_orients = cell.orientations() if (is_free_io or len(inst_names) <= 6) else [(0, False), (0, True)]

            move_kind = rng.random()
            if move_kind < 0.60:
                span = max(2, int((1.0 - frac * 0.7) * max(W, H, D) * 0.5))
                dx = rng.randint(-span, span)
                if rng.random() < 0.75:
                    sy = cell.size.y
                    dy = rng.choice((-sy, -2, 0, 2, sy))
                else:
                    dy = rng.randint(-3, 3)
                dz = rng.randint(-span, span)
                new_orig = Vec3(old_pc.origin.x + dx, old_pc.origin.y + dy, old_pc.origin.z + dz)
                new_oc = old_pc.oriented
            elif move_kind < 0.85:
                rot, mz = rng.choice(allowed_orients)
                new_oc = cell.oriented(rot, mz)
                new_orig = Vec3(
                    old_pc.origin.x + rng.randint(-1, 1),
                    old_pc.origin.y,
                    old_pc.origin.z + rng.randint(-1, 1),
                )
            else:
                rot, mz = rng.choice(allowed_orients)
                new_oc = cell.oriented(rot, mz)
                if new_oc.size.x > W - margin_w - margin_e or new_oc.size.y > H or new_oc.size.z > D:
                    continue
                max_y = max(0, H - new_oc.size.y)
                new_orig = Vec3(
                    rng.randint(margin_w, W - margin_e - new_oc.size.x),
                    rng.randint(0, max_y) if is_free_io else rng.randrange(0, max_y + 1, 2),
                    rng.randint(0, D - new_oc.size.z),
                )

            if not _is_legal(iname, new_orig, new_oc):
                continue

            placed[iname] = PlacedCell(iname, new_oc, new_orig)
            new_local = _inst_cost(iname)
            delta = new_local - old_local
            if delta <= 0 or rng.random() < math.exp(-delta / max(temp, 1e-6)):
                total_hpwl += delta
                if total_hpwl < best_hpwl - 1e-6:
                    best_hpwl = total_hpwl
                    best_placed = dict(placed)
            else:
                placed[iname] = old_pc

    chk = Module("place_chk")
    for iname, pc in best_placed.items():
        for lp, blk in pc.oriented.blocks.items():
            net_l = pc.oriented.nets.get(lp)
            chk.set_block(lp.add(pc.origin), blk, net=f"{iname}.{net_l}" if net_l else None)
        for pair in pc.oriented.allowed_couplings:
            a, b = tuple(pair)
            chk.allow_net_coupling(f"{iname}.{a}", f"{iname}.{b}")
    w_chk = chk.to_world(validate=False, verify_crosstalk=False)
    if check_crosstalk(w_chk, allowed_pairs=chk._allowed_net_pairs):
        return None

    in_dirs: dict[tuple[str, int], Direction] = {}
    out_dirs: dict[tuple[str, int], Direction] = {}
    direct_nets: set[str] = set()

    if is_free_io:
        assigned = assign_free_boundary_pins(
            netlist, best_placed, W, H, D, allow_vertical=allow_vertical_io
        )
        if assigned is None:
            return None
        in_pins, out_pins, in_dirs, out_dirs, direct_nets = assigned
    else:
        for k in in_pins:
            in_dirs[k] = Direction.EAST
        for k in out_pins:
            out_dirs[k] = Direction.EAST

    return PlacementResult(
        width=W,
        height=H,
        depth=D,
        cells=best_placed,
        input_pins=in_pins,
        output_pins=out_pins,
        hpwl=best_hpwl,
        input_dirs=in_dirs,
        output_dirs=out_dirs,
        direct_nets=direct_nets,
    )
