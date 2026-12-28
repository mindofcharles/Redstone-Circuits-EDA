"""Placement data structures and pairwise Redstone electrical/geometric legality checks."""

from __future__ import annotations

from rsceda.eda.netlist import Netlist
from rsceda.eda.placer.types import (
    PlacedCell,
    PlacementResult,
    is_flush_outer_pin,
    pins_too_close,
    point_in_aabb,
)
from rsceda.eda.stdcell import OrientedCell
from rsceda.sim.types import Block, BlockType, Direction, Vec3


def block_conflicts_with_cell(
    wp: Vec3,
    blk: Block,
    allowed_cell_nets: set[str],
    origin_b: Vec3,
    oc_b: OrientedCell,
    inst_b_name: str,
) -> bool:
    """Check whether placing ``blk`` at ``wp`` (with support ``wp.down()``) conflicts with cell B."""
    if (
        wp.x < origin_b.x - 1
        or wp.x > origin_b.x + oc_b.size.x
        or wp.y < origin_b.y - 1
        or wp.y > origin_b.y + oc_b.size.y
        or wp.z < origin_b.z - 1
        or wp.z > origin_b.z + oc_b.size.z
    ):
        return False

    lp = wp.sub(origin_b)
    if lp in oc_b.blocks:
        return True

    def _allowed(local_p: Vec3) -> bool:
        nl = oc_b.nets.get(local_p)
        if nl is None:
            return True
        return f"{inst_b_name}.{nl}" in allowed_cell_nets

    kind = blk.kind
    x, y, z = wp.x, wp.y, wp.z

    if kind in (BlockType.DUST, BlockType.REPEATER):
        lp_dn = wp.down().sub(origin_b)
        b_dn = oc_b.blocks.get(lp_dn)
        if b_dn is not None:
            if kind is BlockType.DUST:
                if b_dn.kind is not BlockType.GLASS:
                    return True
            else:
                if b_dn.kind not in (BlockType.GLASS, BlockType.SOLID):
                    return True

    if kind is BlockType.DUST:
        lp_up = Vec3(x, y + 1, z).sub(origin_b)
        b_up = oc_b.blocks.get(lp_up)
        if b_up is not None and not _allowed(lp_up):
            if b_up.kind in (BlockType.TORCH, BlockType.REDSTONE_BLOCK, BlockType.SOLID, BlockType.TARGET):
                return True
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            lp_h = Vec3(x + dx, y, z + dz).sub(origin_b)
            nb = oc_b.blocks.get(lp_h)
            if nb is not None and nb.kind is not BlockType.GLASS and not _allowed(lp_h):
                if nb.kind in (
                    BlockType.DUST,
                    BlockType.SOLID,
                    BlockType.TARGET,
                    BlockType.TORCH,
                    BlockType.COMPARATOR,
                    BlockType.REDSTONE_BLOCK,
                ):
                    return True
                if nb.kind is BlockType.REPEATER:
                    d_to_b = Direction((dx, 0, dz))
                    if nb.facing is d_to_b or nb.facing is d_to_b.opposite:
                        return True
            for dy in (-1, 1):
                lp_d = Vec3(x + dx, y + dy, z + dz).sub(origin_b)
                db = oc_b.blocks.get(lp_d)
                if db is not None and db.kind is BlockType.DUST and not _allowed(lp_d):
                    return True
        return False

    if kind is BlockType.REPEATER:
        assert blk.facing is not None
        f = blk.facing
        for chk in (wp.offset(f), wp.offset(f.opposite)):
            lpc = chk.sub(origin_b)
            nb = oc_b.blocks.get(lpc)
            if nb is not None and nb.kind is not BlockType.GLASS and not _allowed(lpc):
                return True
        for sd in (f.rotate_cw(), f.rotate_ccw()):
            lps = wp.offset(sd).sub(origin_b)
            sb = oc_b.blocks.get(lps)
            if sb is not None and sb.kind in (BlockType.REPEATER, BlockType.COMPARATOR):
                if sb.facing is sd.opposite and not _allowed(lps):
                    return True
        return False

    if kind is BlockType.SOLID:
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            lpn = Vec3(x + dx, y + dy, z + dz).sub(origin_b)
            nb = oc_b.blocks.get(lpn)
            if nb is None or nb.kind is BlockType.GLASS or _allowed(lpn):
                continue
            if nb.kind in (BlockType.DUST, BlockType.TORCH, BlockType.COMPARATOR, BlockType.REDSTONE_BLOCK):
                return True
            if nb.kind is BlockType.REPEATER and dy == 0:
                d_to_b = Direction((dx, 0, dz))
                if nb.facing is d_to_b or nb.facing is d_to_b.opposite:
                    return True
        return False

    return False


def cells_electrically_compatible(
    origin_a: Vec3,
    oc_a: OrientedCell,
    origin_b: Vec3,
    oc_b: OrientedCell,
) -> bool:
    """Check in O(|blocks_a|) whether two placed cells have zero overlap and zero crosstalk."""
    if (
        origin_a.x + oc_a.size.x + 1 <= origin_b.x
        or origin_b.x + oc_b.size.x + 1 <= origin_a.x
        or origin_a.y + oc_a.size.y + 1 <= origin_b.y
        or origin_b.y + oc_b.size.y + 1 <= origin_a.y
        or origin_a.z + oc_a.size.z + 1 <= origin_b.z
        or origin_b.z + oc_b.size.z + 1 <= origin_a.z
    ):
        return True

    b_map: dict[Vec3, Block] = {}
    for lp, blk in oc_b.blocks.items():
        b_map[lp.add(origin_b)] = blk

    for lp, blk_a in oc_a.blocks.items():
        wp = lp.add(origin_a)
        if wp in b_map:
            return False
        ka = blk_a.kind
        if ka is BlockType.GLASS:
            continue

        x, y, z = wp.x, wp.y, wp.z
        if ka is BlockType.DUST:
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                for dy in (-1, 0, 1):
                    nb = b_map.get(Vec3(x + dx, y + dy, z + dz))
                    if nb is None or nb.kind is BlockType.GLASS:
                        continue
                    if dy == 0:
                        if nb.kind in (
                            BlockType.DUST,
                            BlockType.SOLID,
                            BlockType.TARGET,
                            BlockType.TORCH,
                            BlockType.COMPARATOR,
                            BlockType.REDSTONE_BLOCK,
                        ):
                            return False
                        if nb.kind is BlockType.REPEATER:
                            d_to_b = Direction((dx, 0, dz))
                            if nb.facing is d_to_b or nb.facing is d_to_b.opposite:
                                return False
                    else:
                        if nb.kind is BlockType.DUST:
                            return False
            for dy in (-1, 1):
                nb = b_map.get(Vec3(x, y + dy, z))
                if nb is not None and nb.kind is not BlockType.GLASS:
                    if dy == -1 and nb.is_conductor:
                        return False
                    if dy == 1 and nb.kind in (BlockType.SOLID, BlockType.TARGET, BlockType.TORCH):
                        return False

        elif ka in (BlockType.SOLID, BlockType.TARGET):
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nb = b_map.get(Vec3(x + dx, y + dy, z + dz))
                if nb is None or nb.kind is BlockType.GLASS:
                    continue
                if nb.kind in (BlockType.DUST, BlockType.TORCH, BlockType.COMPARATOR):
                    return False
                if nb.kind is BlockType.REPEATER and dy == 0:
                    d_to_b = Direction((dx, 0, dz))
                    if nb.facing is d_to_b or nb.facing is d_to_b.opposite:
                        return False

        elif ka is BlockType.TORCH:
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nb = b_map.get(Vec3(x + dx, y + dy, z + dz))
                if nb is not None and nb.kind is not BlockType.GLASS:
                    return False

        elif ka in (BlockType.REPEATER, BlockType.COMPARATOR):
            assert blk_a.facing is not None
            f = blk_a.facing
            for p_chk in (wp.offset(f), wp.offset(f.opposite)):
                nb = b_map.get(p_chk)
                if nb is not None and nb.kind is not BlockType.GLASS:
                    return False
            for sd in (f.rotate_cw(), f.rotate_ccw()):
                nb = b_map.get(wp.offset(sd))
                if nb is not None and nb.kind is not BlockType.GLASS:
                    if ka is BlockType.COMPARATOR:
                        return False
                    if nb.kind in (BlockType.REPEATER, BlockType.COMPARATOR) and nb.facing is sd.opposite:
                        return False

    return True


def _pin_throat_compatible(
    *,
    pin,
    ap: Vec3,
    net_nm: str,
    owner_name: str,
    owner_origin: Vec3,
    owner_oc: OrientedCell,
    owner_inst,
    other_name: str,
    other_pc: PlacedCell,
    other_inst,
    W: int,
    H: int,
    D: int,
    net_fanout: dict[str, int],
) -> bool:
    """Validate that one pin access throat stays unobstructed and escapes any 1-wide canyon."""
    if point_in_aabb(ap, other_pc.origin, other_pc.oriented.size):
        return False
    allowed_other = {
        f"{other_name}.{other_pc.oriented.pins[opn].net_name}"
        for opn in other_pc.oriented.pins
        if other_inst.pin_nets[opn] == net_nm
    }
    dust_bad = block_conflicts_with_cell(
        ap, Block.dust(), allowed_other, other_pc.origin, other_pc.oriented, other_name
    )
    rep_bad = block_conflicts_with_cell(
        ap, Block.repeater(pin.signal_dir), allowed_other, other_pc.origin, other_pc.oriented, other_name
    )
    if dust_bad and rep_bad:
        return False

    tail = ap.offset(pin.signal_dir.opposite if pin.is_input else pin.signal_dir)
    if dust_bad:
        if not (0 <= tail.x < W and 1 <= tail.y < H and 0 <= tail.z < D):
            return False
        if tail.sub(other_pc.origin) in other_pc.oriented.blocks:
            return False
    elif tail.sub(other_pc.origin) in other_pc.oriented.blocks:
        allowed_own = {
            f"{owner_name}.{owner_oc.pins[pn].net_name}"
            for pn in owner_oc.pins
            if owner_inst.pin_nets[pn] == net_nm
        }
        side_ok = False
        for sd in (pin.signal_dir.rotate_cw(), pin.signal_dir.rotate_ccw()):
            sp = ap.offset(sd)
            if not (0 <= sp.x < W and 1 <= sp.y < H and 0 <= sp.z < D):
                continue
            if not block_conflicts_with_cell(
                sp, Block.dust(), allowed_other, other_pc.origin, other_pc.oriented, other_name
            ) and not block_conflicts_with_cell(
                sp, Block.dust(), allowed_own, owner_origin, owner_oc, owner_name
            ):
                side_ok = True
                break
        if not side_ok:
            return False

    if not pin.is_input and net_fanout.get(net_nm, 1) >= 2:
        brk = ap.offset(pin.signal_dir)
        if brk.sub(other_pc.origin) in other_pc.oriented.blocks:
            return False
        for opin2 in other_pc.oriented.pins.values():
            if opin2.access_pos.add(other_pc.origin) == brk:
                return False
    return True


def is_cell_placement_legal(
    netlist: Netlist,
    placed: dict[str, PlacedCell],
    inst_name: str,
    origin: Vec3,
    oc: OrientedCell,
    *,
    W: int,
    H: int,
    D: int,
    margin_w: int,
    margin_e: int,
    is_free_io: bool,
    direct_eligible_pins: set[tuple[str, str]],
    io_reserved: set[Vec3],
    io_pin_net: dict[Vec3, str],
    net_fanout: dict[str, int],
    min_cell_gap_x: int,
    min_cell_gap_z: int,
    ignore: str | None = None,
) -> bool:
    """Return True if placing ``oc`` at ``origin`` satisfies all geometry, pin, and crosstalk rules."""
    if origin.x < margin_w or origin.x + oc.size.x > W - margin_e:
        return False
    if origin.y < 0 or origin.y + oc.size.y > H:
        return False
    if origin.z < 0 or origin.z + oc.size.z > D:
        return False

    inst = netlist.instances[inst_name]
    my_access: dict[Vec3, str] = {}
    my_ext_pins: list[tuple[Vec3, Vec3]] = []

    for pname, pin in oc.pins.items():
        pp = pin.pos.add(origin)
        ap = pin.access_pos.add(origin)
        net_nm = inst.pin_nets[pname]

        if is_free_io:
            in_box = 0 <= ap.x < W and 1 <= ap.y < H and 0 <= ap.z < D
            if not in_box:
                if (inst_name, pname) not in direct_eligible_pins:
                    return False
                if not is_flush_outer_pin(pp, pin.signal_dir, pin.is_input, W, H, D):
                    return False
                my_ext_pins.append((pp, ap))
                continue
        else:
            if not (1 <= ap.x <= W - 2 and 1 <= ap.y < H and 0 <= ap.z < D):
                return False
            if ap.x == 1:
                west_net = io_pin_net.get(Vec3(0, ap.y, ap.z))
                if west_net is not None and west_net == net_nm and net_fanout.get(net_nm, 1) >= 2:
                    return False
                if west_net is not None and west_net != net_nm:
                    return False
            io_n = io_pin_net.get(ap)
            if io_n is not None and io_n != net_nm:
                return False
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                for dy in (-1, 0, 1):
                    io_adj = io_pin_net.get(Vec3(ap.x + dx, ap.y + dy, ap.z + dz))
                    if io_adj is not None and io_adj != net_nm:
                        return False

        prev_n = my_access.get(ap)
        if prev_n is not None and prev_n != net_nm:
            return False
        my_access[ap] = net_nm

    if not is_free_io:
        for lp in oc.blocks:
            if lp.add(origin) in io_reserved:
                return False

    my_pc = PlacedCell(inst_name, oc, origin)
    for other_name, other_pc in placed.items():
        if other_name == inst_name or other_name == ignore:
            continue
        if (
            origin.x + oc.size.x + 4 <= other_pc.origin.x
            or other_pc.origin.x + other_pc.oriented.size.x + 4 <= origin.x
            or origin.y + oc.size.y + 3 <= other_pc.origin.y
            or other_pc.origin.y + other_pc.oriented.size.y + 3 <= origin.y
            or origin.z + oc.size.z + 3 <= other_pc.origin.z
            or other_pc.origin.z + other_pc.oriented.size.z + 3 <= origin.z
        ):
            continue

        if min_cell_gap_x > 0 or min_cell_gap_z > 0:
            y_ov = not (
                origin.y + oc.size.y <= other_pc.origin.y
                or other_pc.origin.y + other_pc.oriented.size.y <= origin.y
            )
            if y_ov:
                z_ov = not (
                    origin.z + oc.size.z <= other_pc.origin.z
                    or other_pc.origin.z + other_pc.oriented.size.z <= origin.z
                )
                x_ov = not (
                    origin.x + oc.size.x <= other_pc.origin.x
                    or other_pc.origin.x + other_pc.oriented.size.x <= origin.x
                )
                if min_cell_gap_x > 0 and z_ov:
                    if not (
                        origin.x + oc.size.x + min_cell_gap_x <= other_pc.origin.x
                        or other_pc.origin.x + other_pc.oriented.size.x + min_cell_gap_x <= origin.x
                    ):
                        return False
                if min_cell_gap_z > 0 and x_ov:
                    if not (
                        origin.z + oc.size.z + min_cell_gap_z <= other_pc.origin.z
                        or other_pc.origin.z + other_pc.oriented.size.z + min_cell_gap_z <= origin.z
                    ):
                        return False

        if not cells_electrically_compatible(origin, oc, other_pc.origin, other_pc.oriented):
            return False
        other_inst = netlist.instances[other_name]

        for pname, pin in oc.pins.items():
            ap = pin.access_pos.add(origin)
            if not (0 <= ap.x < W and 1 <= ap.y < H and 0 <= ap.z < D):
                continue
            if not _pin_throat_compatible(
                pin=pin,
                ap=ap,
                net_nm=inst.pin_nets[pname],
                owner_name=inst_name,
                owner_origin=origin,
                owner_oc=oc,
                owner_inst=inst,
                other_name=other_name,
                other_pc=other_pc,
                other_inst=other_inst,
                W=W,
                H=H,
                D=D,
                net_fanout=net_fanout,
            ):
                return False

        for opname, opin in other_pc.oriented.pins.items():
            opp = opin.pos.add(other_pc.origin)
            oap = opin.access_pos.add(other_pc.origin)
            onet_nm = other_inst.pin_nets[opname]
            if not (0 <= oap.x < W and 1 <= oap.y < H and 0 <= oap.z < D):
                for my_pp, my_ext in my_ext_pins:
                    if pins_too_close(my_ext, oap) or pins_too_close(my_pp, opp):
                        return False
                continue

            if not _pin_throat_compatible(
                pin=opin,
                ap=oap,
                net_nm=onet_nm,
                owner_name=other_name,
                owner_origin=other_pc.origin,
                owner_oc=other_pc.oriented,
                owner_inst=other_inst,
                other_name=inst_name,
                other_pc=my_pc,
                other_inst=inst,
                W=W,
                H=H,
                D=D,
                net_fanout=net_fanout,
            ):
                return False

            if not opin.is_input and net_fanout.get(onet_nm, 1) >= 2:
                obrk = oap.offset(opin.signal_dir)
                if obrk in my_access:
                    return False

            for ap, net_nm in my_access.items():
                if oap == ap:
                    if onet_nm != net_nm or net_fanout.get(net_nm, 1) >= 2:
                        return False
                elif onet_nm != net_nm:
                    if abs(oap.x - ap.x) + abs(oap.z - ap.z) == 1 and abs(oap.y - ap.y) <= 1:
                        return False
                    if abs(oap.x - ap.x) == 2 and oap.y == ap.y and oap.z == ap.z:
                        return False
                    if abs(oap.z - ap.z) == 2 and oap.y == ap.y and oap.x == ap.x:
                        return False

    return True
