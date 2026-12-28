"""Primary I/O boundary pin assignment (6-face free, 4-face free, 3D grid, and planar)."""

from __future__ import annotations

from rsceda.eda.netlist import Netlist
from rsceda.eda.placer.constraints import (
    PlacedCell,
    block_conflicts_with_cell,
    is_flush_outer_pin,
    pins_too_close,
    point_in_aabb,
)
from rsceda.sim.types import Block, BlockType, Direction, HORIZONTAL_DIRECTIONS, Vec3


def assign_boundary_io_pins(
    netlist: Netlist,
    width: int,
    height: int,
    depth: int,
    *,
    io_layout: str = "3d_grid",
) -> tuple[dict[tuple[str, int], Vec3], dict[tuple[str, int], Vec3]]:
    """Place primary input pins on West face (x=0) and output pins on East face (x=W-1)."""
    in_pins: dict[tuple[str, int], Vec3] = {}
    out_pins: dict[tuple[str, int], Vec3] = {}

    if io_layout == "planar":
        z_cur = 0
        for pname, bw in netlist.inputs.items():
            for bit in range(bw):
                in_pins[(pname, bit)] = Vec3(0, 1, z_cur)
                z_cur += 2
        z_cur = 0
        for pname, bw in netlist.outputs.items():
            for bit in range(bw):
                out_pins[(pname, bit)] = Vec3(width - 1, 1, z_cur)
                z_cur += 2
        return in_pins, out_pins

    def _pack_face(ports: dict[str, int], x_face: int) -> dict[tuple[str, int], Vec3]:
        res: dict[tuple[str, int], Vec3] = {}
        max_z_slots = max(1, (depth + 1) // 2)
        y_row = 1
        z_slot = 0
        for pname, bw in ports.items():
            if bw > 1 and z_slot > 0 and z_slot + bw > max_z_slots:
                y_row += 2
                z_slot = 0
            for bit in range(bw):
                if z_slot >= max_z_slots:
                    y_row += 2
                    z_slot = 0
                res[(pname, bit)] = Vec3(x_face, y_row, z_slot * 2)
                z_slot += 1
            if bw > 1 and z_slot > 0 and y_row + 2 < height:
                y_row += 2
                z_slot = 0
        return res

    in_pins = _pack_face(netlist.inputs, 0)
    out_pins = _pack_face(netlist.outputs, width - 1)
    return in_pins, out_pins


def _face_candidates(
    W: int,
    H: int,
    D: int,
    *,
    is_input: bool,
    allow_vertical: bool,
) -> list[tuple[Vec3, Vec3, Vec3, Direction, bool, float]]:
    cands: list[tuple[Vec3, Vec3, Vec3, Direction, bool, float]] = []
    for y in range(1, H):
        for z in range(D):
            d_w = Direction.EAST if is_input else Direction.WEST
            p_w = Vec3(0, y, z)
            cands.append((p_w, p_w, Vec3(-1, y, z), d_w, False, 0.0))
            if W > 1:
                d_e = Direction.WEST if is_input else Direction.EAST
                p_e = Vec3(W - 1, y, z)
                cands.append((p_e, p_e, Vec3(W, y, z), d_e, False, 0.0))
    for x in range(W):
        for y in range(1, H):
            d_n = Direction.SOUTH if is_input else Direction.NORTH
            p_n = Vec3(x, y, 0)
            cands.append((p_n, p_n, Vec3(x, y, -1), d_n, False, 0.0))
            if D > 1:
                d_s = Direction.NORTH if is_input else Direction.SOUTH
                p_s = Vec3(x, y, D - 1)
                cands.append((p_s, p_s, Vec3(x, y, D), d_s, False, 0.0))
    if allow_vertical and H >= 3:
        for x in range(W):
            for z in range(D):
                p_t = Vec3(x, H - 1, z)
                d_t = Direction.DOWN if is_input else Direction.UP
                cands.append((p_t, p_t, Vec3(x, H, z), d_t, True, 2.0 if is_input else 0.7))
        for x in range(W):
            for z in range(D):
                if is_input:
                    cands.append((Vec3(x, 0, z), Vec3(x, 1, z), Vec3(x, -1, z), Direction.UP, True, 0.9))
                else:
                    cands.append((Vec3(x, 1, z), Vec3(x, 1, z), Vec3(x, -1, z), Direction.DOWN, True, 1.1))
    return cands


def assign_free_boundary_pins(
    netlist: Netlist,
    placed: dict[str, PlacedCell],
    W: int,
    H: int,
    D: int,
    *,
    allow_vertical: bool = True,
) -> tuple[
    dict[tuple[str, int], Vec3],
    dict[tuple[str, int], Vec3],
    dict[tuple[str, int], Direction],
    dict[tuple[str, int], Direction],
    set[str],
] | None:
    """Assign primary I/O pins onto any of the 6 (or 4) outer faces to minimize wirelength."""
    in_pins: dict[tuple[str, int], Vec3] = {}
    out_pins: dict[tuple[str, int], Vec3] = {}
    in_dirs: dict[tuple[str, int], Direction] = {}
    out_dirs: dict[tuple[str, int], Direction] = {}
    direct_nets: set[str] = set()

    cell_blocks: dict[Vec3, Block] = {}
    cell_throats: dict[Vec3, str] = {}
    for iname, pc in placed.items():
        inst = netlist.instances[iname]
        for lp, blk in pc.oriented.blocks.items():
            cell_blocks[lp.add(pc.origin)] = blk
        for pname, pin in pc.oriented.pins.items():
            ap = pin.access_pos.add(pc.origin)
            if 0 <= ap.x < W and 0 <= ap.y < H and 0 <= ap.z < D:
                cell_throats[ap] = inst.pin_nets[pname]

    used_pins: list[Vec3] = []
    used_acc: list[Vec3] = []
    used_ext: list[Vec3] = []
    used_pockets: set[Vec3] = set()

    def _register_used(pin_p: Vec3, acc_p: Vec3, ext_p: Vec3, pocket_p: Vec3 | None = None) -> None:
        used_pins.append(pin_p)
        used_acc.append(acc_p)
        used_ext.append(ext_p)
        if pocket_p is not None:
            used_pockets.add(pocket_p)
            used_pins.append(pocket_p)

    pending_io: list[tuple[bool, str, int, str]] = []
    for pname, bw in netlist.inputs.items():
        for bit in range(bw):
            nn = netlist.input_nets[(pname, bit)]
            net = netlist.nets[nn]
            claimed = False
            if len(net.sinks) == 1 and net.sinks[0].kind == "CELL":
                sk = net.sinks[0]
                pc = placed[sk.owner]
                pin = pc.oriented.pins[sk.pin]
                pp = pin.pos.add(pc.origin)
                if is_flush_outer_pin(pp, pin.signal_dir, True, W, H, D):
                    ext_p = pp.offset(pin.signal_dir.opposite)
                    if not any(pins_too_close(ext_p, oe) for oe in used_ext) and not any(
                        pins_too_close(pp, op) for op in used_pins
                    ):
                        in_pins[(pname, bit)] = pp
                        in_dirs[(pname, bit)] = pin.signal_dir
                        direct_nets.add(nn)
                        _register_used(pp, pp, ext_p)
                        claimed = True
            if not claimed:
                pending_io.append((True, pname, bit, nn))

    for pname, bw in netlist.outputs.items():
        for bit in range(bw):
            nn = netlist.output_nets[(pname, bit)]
            net = netlist.nets[nn]
            claimed = False
            if (
                net.driver is not None
                and net.driver.kind == "CELL"
                and len(net.sinks) == 1
                and net.sinks[0].kind == "PO"
            ):
                drv = net.driver
                pc = placed[drv.owner]
                pin = pc.oriented.pins[drv.pin]
                pp = pin.pos.add(pc.origin)
                if is_flush_outer_pin(pp, pin.signal_dir, False, W, H, D):
                    ext_p = pp.offset(pin.signal_dir)
                    if not any(pins_too_close(ext_p, oe) for oe in used_ext) and not any(
                        pins_too_close(pp, op) for op in used_pins
                    ):
                        out_pins[(pname, bit)] = pp
                        out_dirs[(pname, bit)] = pin.signal_dir
                        direct_nets.add(nn)
                        _register_used(pp, pp, ext_p)
                        claimed = True
            if not claimed:
                pending_io.append((False, pname, bit, nn))

    if not pending_io:
        return in_pins, out_pins, in_dirs, out_dirs, direct_nets

    pending_io.sort(key=lambda item: (0 if item[0] else 1, -len(netlist.nets[item[3]].sinks), item[1], item[2]))

    in_cands = _face_candidates(W, H, D, is_input=True, allow_vertical=allow_vertical)
    out_cands = _face_candidates(W, H, D, is_input=False, allow_vertical=allow_vertical)

    def _conflicts_any_cell(wp: Vec3, blk: Block, net_nm: str) -> bool:
        for other_name, other_pc in placed.items():
            other_inst = netlist.instances[other_name]
            allowed_b = {
                f"{other_name}.{other_pc.oriented.pins[opn].net_name}"
                for opn in other_pc.oriented.pins
                if other_inst.pin_nets[opn] == net_nm
            }
            if block_conflicts_with_cell(wp, blk, allowed_b, other_pc.origin, other_pc.oriented, other_name):
                return True
        return False

    def _near_foreign_throat(p: Vec3, net_nm: str, strict_gap2: bool = True) -> bool:
        if p.up() in cell_throats or p.down() in cell_throats:
            return True
        for dx, dz in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            for dy in (-1, 0, 1):
                q = Vec3(p.x + dx, p.y + dy, p.z + dz)
                to = cell_throats.get(q)
                if to is not None and to != net_nm:
                    return True
        if strict_gap2:
            for dx, dz in (
                (2, 0), (-2, 0), (0, 2), (0, -2),
                (1, 1), (1, -1), (-1, 1), (-1, -1),
            ):
                q = Vec3(p.x + dx, p.y, p.z + dz)
                to = cell_throats.get(q)
                if to is not None and to != net_nm:
                    return True
        return False

    for is_input, pname, bit, nn in pending_io:
        net = netlist.nets[nn]
        anchors: list[Vec3] = []
        if net.driver is not None and net.driver.kind == "CELL":
            anchors.append(placed[net.driver.owner].pin_access(net.driver.pin))
        for sk in net.sinks:
            if sk.kind == "CELL":
                anchors.append(placed[sk.owner].pin_access(sk.pin))
        if not anchors:
            anchors.append(Vec3(W // 2, H // 2, D // 2))

        cands = in_cands if is_input else out_cands
        scored: list[tuple[float, Vec3, Vec3, Vec3, Direction, bool]] = []
        for pin_p, acc_p, ext_p, sdir, is_vert, bias in cands:
            dist = sum(
                abs(acc_p.x - a.x) + 1.15 * abs(acc_p.y - a.y) + abs(acc_p.z - a.z)
                for a in anchors
            )
            scored.append((dist + bias, pin_p, acc_p, ext_p, sdir, is_vert))
        scored.sort(key=lambda t: t[0])

        chosen: tuple[Vec3, Vec3, Vec3, Direction, Vec3 | None] | None = None
        for strict_gap2 in (True, False):
            for _, pin_p, acc_p, ext_p, sdir, is_vert in scored:
                if pin_p in cell_blocks or acc_p in cell_blocks:
                    continue
                if any(
                    point_in_aabb(pin_p, pc.origin, pc.oriented.size)
                    or point_in_aabb(acc_p, pc.origin, pc.oriented.size)
                    for pc in placed.values()
                ):
                    continue
                if pin_p in used_pockets or acc_p in used_pockets:
                    continue
                if any(pins_too_close(ext_p, oe) for oe in used_ext):
                    continue
                if any(pins_too_close(pin_p, op) for op in used_pins):
                    continue
                if any(pins_too_close(acc_p, oa) for oa in used_acc):
                    continue
                if _near_foreign_throat(acc_p, nn, strict_gap2) or (
                    pin_p != acc_p and _near_foreign_throat(pin_p, nn, strict_gap2)
                ):
                    continue
                if is_vert:
                    if pin_p in cell_throats or acc_p in cell_throats:
                        continue
                    if any(
                        abs(pin_p.x - a.x) + abs(pin_p.y - a.y) + abs(pin_p.z - a.z) <= 1
                        for a in anchors
                    ):
                        continue
                if len(net.sinks) >= 2 and acc_p in cell_throats:
                    continue

                pocket: Vec3 | None = None
                if not is_vert:
                    if pin_p.down() in cell_blocks and cell_blocks[pin_p.down()].kind is not BlockType.GLASS:
                        continue
                    if _conflicts_any_cell(pin_p, Block.dust(), nn):
                        continue
                    esc = sum(
                        1
                        for d in HORIZONTAL_DIRECTIONS
                        if 0 <= pin_p.offset(d).x < W
                        and 0 <= pin_p.offset(d).z < D
                        and pin_p.offset(d) not in cell_blocks
                    )
                    if esc == 0:
                        continue
                elif is_input and sdir is Direction.DOWN:
                    if _conflicts_any_cell(pin_p, Block.solid(), nn):
                        continue
                    if not any(
                        0 <= pin_p.offset(d).x < W
                        and 0 <= pin_p.offset(d).z < D
                        and pin_p.offset(d) not in cell_blocks
                        and (
                            pin_p.offset(d).down() not in cell_blocks
                            or cell_blocks[pin_p.offset(d).down()].kind in (BlockType.GLASS, BlockType.SOLID)
                        )
                        and not _conflicts_any_cell(pin_p.offset(d), Block.repeater(d, delay=1), nn)
                        for d in HORIZONTAL_DIRECTIONS
                    ):
                        continue
                elif is_input and sdir is Direction.UP:
                    if _conflicts_any_cell(pin_p, Block.solid(), nn) or _conflicts_any_cell(acc_p, Block.dust(), nn):
                        continue
                    esc = sum(
                        1
                        for d in HORIZONTAL_DIRECTIONS
                        if 0 <= acc_p.offset(d).x < W
                        and 0 <= acc_p.offset(d).z < D
                        and acc_p.offset(d) not in cell_blocks
                    )
                    if esc == 0:
                        continue
                elif not is_input and sdir is Direction.UP:
                    if _conflicts_any_cell(pin_p, Block.solid(), "__none__"):
                        continue
                    if not any(
                        0 <= pin_p.offset(d).x < W
                        and 0 <= pin_p.offset(d).z < D
                        and pin_p.offset(d) not in cell_blocks
                        and (
                            pin_p.offset(d).down() not in cell_blocks
                            or cell_blocks[pin_p.offset(d).down()].kind in (BlockType.GLASS, BlockType.SOLID)
                        )
                        and not _conflicts_any_cell(pin_p.offset(d), Block.repeater(d.opposite, delay=1), nn)
                        for d in HORIZONTAL_DIRECTIONS
                    ):
                        continue
                else:
                    pocket = pin_p.down()
                    if pocket in cell_blocks or pocket in cell_throats or pocket in used_pockets:
                        continue
                    if any(pins_too_close(pocket, op) for op in used_pins):
                        continue
                    if any(
                        cell_blocks.get(pocket.offset(d)) is not None
                        and cell_blocks[pocket.offset(d)].kind is not BlockType.GLASS
                        for d in HORIZONTAL_DIRECTIONS
                    ):
                        continue
                    if _conflicts_any_cell(pin_p, Block.solid(), "__none__"):
                        continue
                    if not any(
                        0 <= pin_p.offset(d).x < W
                        and 0 <= pin_p.offset(d).z < D
                        and pin_p.offset(d) not in cell_blocks
                        and (
                            pin_p.offset(d).down() not in cell_blocks
                            or cell_blocks[pin_p.offset(d).down()].kind in (BlockType.GLASS, BlockType.SOLID)
                        )
                        and not _conflicts_any_cell(pin_p.offset(d), Block.repeater(d.opposite, delay=1), nn)
                        for d in HORIZONTAL_DIRECTIONS
                    ):
                        continue

                chosen = (pin_p, acc_p, ext_p, sdir, pocket)
                break
            if chosen is not None:
                break

        if chosen is None:
            return None
        pin_p, acc_p, ext_p, sdir, pocket = chosen
        if is_input:
            in_pins[(pname, bit)] = pin_p
            in_dirs[(pname, bit)] = sdir
        else:
            out_pins[(pname, bit)] = pin_p
            out_dirs[(pname, bit)] = sdir
        _register_used(pin_p, acc_p, ext_p, pocket)

    return in_pins, out_pins, in_dirs, out_dirs, direct_nets
