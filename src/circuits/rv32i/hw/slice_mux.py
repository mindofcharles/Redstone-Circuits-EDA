"""Reusable 3D multi-floor vertical bit-slice router, comparator gater, and staircase merger.

Used by compact RV32I datapath blocks (``StoreAlign``, ``LoadAlign``, ``ImmGen``) to keep
all 32 bit slices packed at ``slice_pitch = 4`` along Z while shifting subsets of bits
across up to four stacked Y floors (``y = 1, 5, 9, 13``) and merging each bit vertically
onto a single East-facing output pin.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from circuits.lib.memory.dense_binary_rom import build_dense_binary_rom
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


@dataclass(frozen=True)
class SliceShift:
    """Route input bit ``src_slice`` on ``floor`` (>= 1) to one or more ``dst_slices``."""

    floor: int
    src_slice: int
    dst_slices: tuple[int, ...]
    net_name: str


@dataclass(frozen=True)
class SliceGate:
    """Gate ``(floor, slice_idx)`` with active-LOW disable column ``dis_col`` (or None=pass)."""

    floor: int
    slice_idx: int
    src_net: str
    dis_col: int | None


def floor_y(floor: int) -> int:
    """Return active component Y coordinate for vertical bit-slice floor ``floor``."""
    return 1 + 4 * floor


def _pack_intervals(
    items: list[tuple[int, int, SliceShift]],
) -> list[list[SliceShift]]:
    """Left-Edge pack Z intervals ``(z_lo, z_hi, shift)`` into shared X columns."""
    ordered = sorted(items, key=lambda it: (it[0], it[1]))
    cols: list[tuple[int, list[SliceShift]]] = []
    for z_lo, z_hi, sh in ordered:
        placed = False
        for idx, (end_z, bucket) in enumerate(cols):
            if z_lo >= end_z + 4:
                bucket.append(sh)
                cols[idx] = (z_hi, bucket)
                placed = True
                break
        if not placed:
            cols.append((z_hi, [sh]))
    return [bucket for _, bucket in cols]


def build_vertical_input_stage(
    m: Module,
    *,
    input_slices: list[int],
    floor0_slices: set[int],
    shifts: list[SliceShift],
    prefix: str,
    pitch: int = 4,
) -> tuple[list[Vec3], dict[tuple[int, int], str], int]:
    """Place West input pins, 1x1 torch risers, and multi-floor Z-shift columns.

    Returns ``(in_positions, floor_slice_nets, x_shift_end)``, where
    ``floor_slice_nets[(floor, dst_slice)]`` is the net arriving at ``(x_shift_end, y_f, dst_slice * pitch)``.
    """
    needed_floors: dict[int, set[int]] = {}
    for sh in shifts:
        if sh.floor < 1:
            raise ValueError("SliceShift floor must be >= 1")
        needed_floors.setdefault(sh.src_slice, set()).add(sh.floor)

    in_positions: list[Vec3] = []
    floor_slice_nets: dict[tuple[int, int], str] = {}

    # 1. Input pins at x = 0, y = 1, z = slice_idx * pitch + optional 1x1 torch risers at x = 1, z + 2.
    for sl in input_slices:
        z_in = sl * pitch
        in_net = f"{prefix}_in_{sl}"
        m.set_block((0, 0, z_in), Block.solid(), allow_shared_solid=True)
        m.set_block((0, 1, z_in), Block.repeater(Direction.EAST, delay=1), net=in_net)
        m.set_block((1, 0, z_in), Block.solid(), allow_shared_solid=True)
        m.set_block((1, 1, z_in), Block.dust(), net=in_net)
        in_positions.append(Vec3(0, 1, z_in))

        if sl in floor0_slices:
            floor_slice_nets[(0, sl)] = in_net

        up_floors = sorted(needed_floors.get(sl, ()))
        if up_floors:
            max_y = floor_y(up_floors[-1])
            m.set_block((1, 0, z_in + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((1, 1, z_in + 1), Block.repeater(Direction.SOUTH, delay=1), net=in_net)
            m.set_block((1, 0, z_in + 2), Block.solid(), allow_shared_solid=True)
            m.set_block((1, 1, z_in + 2), Block.solid(), net=in_net)
            for yt in range(2, max_y, 2):
                m.set_block((1, yt, z_in + 2), Block.torch(Direction.DOWN), net=in_net)
                m.set_block((1, yt + 1, z_in + 2), Block.solid(), net=in_net)
            for f in up_floors:
                yf = floor_y(f)
                m.set_block((2, yf - 1, z_in + 2), Block.glass())
                m.set_block((2, yf, z_in + 2), Block.repeater(Direction.EAST, delay=1), net=in_net)

    # 2. Pack Z-shifts per upper floor independently into shared X columns (4-block X pitch).
    by_floor: dict[int, list[SliceShift]] = {}
    for sh in shifts:
        by_floor.setdefault(sh.floor, []).append(sh)

    packed_by_floor: dict[int, list[list[SliceShift]]] = {}
    max_cols = 0
    for f, flist in by_floor.items():
        intervals = []
        for sh in flist:
            zs = [sh.src_slice * pitch + 2] + [d * pitch for d in sh.dst_slices]
            intervals.append((min(zs), max(zs), sh))
        cols = _pack_intervals(intervals)
        packed_by_floor[f] = cols
        if len(cols) > max_cols:
            max_cols = len(cols)

    x_shift_end = 5 + 4 * max_cols + 1

    # Extend floor-0 passthrough lines straight East to x_shift_end.
    for sl in sorted(floor0_slices):
        z_in = sl * pitch
        in_net = f"{prefix}_in_{sl}"
        route_straight(
            m,
            (2, 1, z_in),
            Direction.EAST,
            x_shift_end - 2,
            repeater_interval=10,
            dust_since_refresh=1,
            net=in_net,
        )

    # Build upper-floor Z-shift columns.
    for f, cols in sorted(packed_by_floor.items()):
        yf = floor_y(f)
        for col_idx, bucket in enumerate(cols):
            x_col = 5 + 4 * col_idx
            x_rail = x_col + 1
            for sh in bucket:
                z_src = sh.src_slice * pitch + 2
                dst_zs = sorted(d * pitch for d in sh.dst_slices)
                net = sh.net_name
                m.allow_net_coupling(f"{prefix}_in_{sh.src_slice}", net)

                # Entry stub East along z_src on y = yf from x = 3 to x_col - 1.
                if x_col - 3 >= 3:
                    route_straight(
                        m,
                        (3, yf, z_src),
                        Direction.EAST,
                        (x_col - 3) - 3,
                        support=Block.glass(),
                        repeater_interval=10,
                        net=net,
                    )
                m.set_block((x_col - 2, yf - 1, z_src), Block.glass())
                m.set_block(
                    (x_col - 2, yf, z_src),
                    Block.repeater(Direction.EAST, delay=1),
                    net=net,
                )
                m.set_block((x_col - 1, yf - 1, z_src), Block.glass())
                m.set_block((x_col - 1, yf, z_src), Block.dust(), net=net)
                # +2 Y diagonal climb on GLASS: (x_col, yf+1, z_src) -> (x_rail, yf+2, z_src)
                m.set_block((x_col, yf, z_src), Block.glass())
                m.set_block((x_col, yf + 1, z_src), Block.dust(), net=net)
                m.set_block((x_rail, yf + 1, z_src), Block.glass())
                m.set_block((x_rail, yf + 2, z_src), Block.dust(), net=net)

                dst_z_set = set(dst_zs)
                min_dz = dst_zs[0]
                max_dz = dst_zs[-1]

                # Route North branch from z_src - 1 down to min_dz if needed.
                if min_dz < z_src:
                    dist_n = 3
                    for z in range(z_src - 1, min_dz - 1, -1):
                        if z in dst_z_set:
                            m.set_block((x_rail, yf + 1, z), Block.solid(), net=net)
                            m.set_block((x_rail, yf + 2, z), Block.dust(), net=net)
                            dist_n += 1
                        elif (z & 1) == 1 and dist_n >= 6 and z > min_dz:
                            m.set_block((x_rail, yf + 1, z), Block.glass())
                            m.set_block(
                                (x_rail, yf + 2, z),
                                Block.repeater(Direction.NORTH, delay=1),
                                net=net,
                            )
                            dist_n = 0
                        else:
                            m.set_block((x_rail, yf + 1, z), Block.glass())
                            m.set_block((x_rail, yf + 2, z), Block.dust(), net=net)
                            dist_n += 1

                # Route South branch from z_src + 1 up to max_dz if needed.
                if max_dz > z_src:
                    dist_s = 3
                    for z in range(z_src + 1, max_dz + 1):
                        if z in dst_z_set:
                            m.set_block((x_rail, yf + 1, z), Block.solid(), net=net)
                            m.set_block((x_rail, yf + 2, z), Block.dust(), net=net)
                            dist_s += 1
                        elif (z & 1) == 1 and dist_s >= 6 and z < max_dz:
                            m.set_block((x_rail, yf + 1, z), Block.glass())
                            m.set_block(
                                (x_rail, yf + 2, z),
                                Block.repeater(Direction.SOUTH, delay=1),
                                net=net,
                            )
                            dist_s = 0
                        else:
                            m.set_block((x_rail, yf + 1, z), Block.glass())
                            m.set_block((x_rail, yf + 2, z), Block.dust(), net=net)
                            dist_s += 1

                # Drop East from (x_rail, yf+2, dz) -> (x_rail+1, yf+1, dz) -> (x_rail+2, yf, dz) -> x_shift_end.
                for dst_sl in sh.dst_slices:
                    dz = dst_sl * pitch
                    m.set_block((x_rail + 1, yf, dz), Block.solid(), net=net)
                    m.set_block((x_rail + 1, yf + 1, dz), Block.dust(), net=net)
                    m.set_block((x_rail + 2, yf - 1, dz), Block.glass())
                    m.set_block((x_rail + 2, yf, dz), Block.dust(), net=net)
                    if x_shift_end >= x_rail + 3:
                        m.set_block((x_rail + 3, yf - 1, dz), Block.glass())
                        m.set_block(
                            (x_rail + 3, yf, dz),
                            Block.repeater(Direction.EAST, delay=1),
                            net=net,
                        )
                        if x_shift_end >= x_rail + 4:
                            route_straight(
                                m,
                                (x_rail + 4, yf, dz),
                                Direction.EAST,
                                x_shift_end - (x_rail + 4),
                                support=Block.glass(),
                                repeater_interval=10,
                                net=net,
                            )
                    floor_slice_nets[(f, dst_sl)] = net

    return in_positions, floor_slice_nets, x_shift_end


def build_vertical_gate_and_merge(
    m: Module,
    *,
    x_in: int,
    num_slices: int,
    gates: list[SliceGate],
    num_dis_cols: int,
    prefix: str,
    pitch: int = 4,
) -> tuple[list[int], list[Vec3], int]:
    """Build multi-floor comparator gating spines and 1-wide vertical staircase merger.

    Active-HIGH enable inputs enter at ``(en_col_xs[r], 1, -4)`` (``SOLID`` base of a 1x1
    torch tower driven from North at ``(en_col_xs[r], 1, -5)`` via ``REPEATER(SOUTH)``).
    Every floor's spine sits at ``y = 3, 7, 11, 15`` (odd torch count from ``y = 1``), so
    all floors receive the inverted active-LOW disable signal automatically.
    Returns ``(en_col_xs, out_positions, x_out)``.
    """
    x_gate0 = x_in + 3
    en_col_xs = [x_gate0 + 4 * r for r in range(num_dis_cols)]
    x_after_gates = x_gate0 + 4 * num_dis_cols + 2

    # Index drop locations per (en_col, floor).
    drops_by_rf: dict[tuple[int, int], set[int]] = {}
    max_floor_by_r: dict[int, int] = {}
    for g in gates:
        if g.dis_col is not None:
            r = g.dis_col
            drops_by_rf.setdefault((r, g.floor), set()).add(g.slice_idx * pitch - 2)
            if r not in max_floor_by_r or g.floor > max_floor_by_r[r]:
                max_floor_by_r[r] = g.floor

    # Build 1x1 torch risers at (xr, y, -4) and Southbound active-LOW disable spines at y = 3, 7, 11, 15.
    for r, max_f in sorted(max_floor_by_r.items()):
        xr = en_col_xs[r]
        enet = f"{prefix}_en_{r}"
        rnet = f"{prefix}_dis_{r}"
        top_y = floor_y(max_f) + 2
        m.set_block((xr, 0, -4), Block.solid(), allow_shared_solid=True)
        m.set_block((xr, 1, -4), Block.solid(), net=enet)
        m.allow_net_coupling(enet, rnet)
        for yt in range(2, top_y, 2):
            m.set_block((xr, yt, -4), Block.torch(Direction.DOWN), net=rnet)
            m.set_block((xr, yt + 1, -4), Block.solid(), net=rnet)

        for f in range(max_f + 1):
            drop_zs = drops_by_rf.get((r, f))
            if not drop_zs:
                continue
            ysp = floor_y(f) + 2
            max_z = max(drop_zs)
            m.set_block((xr, ysp - 1, -3), Block.glass())
            m.set_block((xr, ysp, -3), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
            dist = 0
            for z in range(-2, max_z + 1):
                if z in drop_zs:
                    m.set_block((xr, ysp - 1, z), Block.solid(), net=rnet)
                    m.set_block((xr, ysp, z), Block.dust(), net=rnet)
                    dist += 1
                elif dist >= 8 and z < max_z:
                    m.set_block((xr, ysp - 1, z), Block.glass())
                    m.set_block((xr, ysp, z), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
                    dist = 0
                else:
                    m.set_block((xr, ysp - 1, z), Block.glass())
                    m.set_block((xr, ysp, z), Block.dust(), net=rnet)
                    dist += 1

    # Route each gated or passthrough (floor, slice) East to x_after_gates.
    gates_by_slice: dict[int, list[tuple[int, str]]] = {k: [] for k in range(num_slices)}
    for g in gates:
        yf = floor_y(g.floor)
        zk = g.slice_idx * pitch
        supp = Block.solid() if yf == 1 else Block.glass()
        post_net = f"{prefix}_post_{g.floor}_{g.slice_idx}"
        gates_by_slice[g.slice_idx].append((g.floor, post_net))

        if g.dis_col is None:
            m.allow_net_coupling(g.src_net, post_net)
            m.set_block((x_in + 1, yf - 1, zk), supp, allow_shared_solid=True)
            m.set_block((x_in + 1, yf, zk), Block.repeater(Direction.EAST, delay=1), net=post_net)
            route_straight(
                m,
                (x_in + 2, yf, zk),
                Direction.EAST,
                (x_after_gates - 1) - (x_in + 2),
                support=supp,
                repeater_interval=10,
                net=post_net,
            )
            continue

        xr = en_col_xs[g.dis_col]
        xc = xr + 1
        pre_net = f"{prefix}_pre_{g.floor}_{g.slice_idx}"
        rnet = f"{prefix}_dis_{g.dis_col}"
        m.allow_net_coupling(g.src_net, pre_net)

        if xc - 2 >= x_in + 1:
            route_straight(
                m,
                (x_in + 1, yf, zk),
                Direction.EAST,
                (xc - 2) - (x_in + 1),
                support=supp,
                repeater_interval=10,
                dust_since_refresh=10,
                net=pre_net,
            )
        m.set_block((xc - 1, yf - 1, zk), supp, allow_shared_solid=True)
        m.set_block((xc - 1, yf, zk), Block.repeater(Direction.EAST, delay=1), net=pre_net)

        # Drop disable signal East from (xr, yf+2, zk-2) -> (xc, yf+1, zk-2) on SOLID(xc, yf, zk-2) -> REPEATER(SOUTH) at (xc, yf, zk-1).
        m.set_block((xc, yf, zk - 2), Block.solid(), net=rnet)
        m.set_block((xc, yf + 1, zk - 2), Block.dust(), net=rnet)
        m.set_block((xc, yf - 1, zk - 1), supp, allow_shared_solid=True)
        m.set_block((xc, yf, zk - 1), Block.repeater(Direction.SOUTH, delay=1), net=rnet)

        m.set_block((xc, yf - 1, zk), supp, allow_shared_solid=True)
        m.set_block((xc, yf, zk), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net=post_net)
        m.allow_net_coupling(pre_net, post_net)
        m.allow_net_coupling(rnet, post_net)

        m.set_block((xc + 1, yf - 1, zk), supp, allow_shared_solid=True)
        m.set_block((xc + 1, yf, zk), Block.repeater(Direction.EAST, delay=1), net=post_net)
        if x_after_gates - 1 >= xc + 2:
            route_straight(
                m,
                (xc + 2, yf, zk),
                Direction.EAST,
                (x_after_gates - 1) - (xc + 2),
                support=supp,
                repeater_interval=10,
                net=post_net,
            )

    # 1-wide vertical downward staircase merger on z = zk for every slice k = 0..num_slices-1.
    max_all_floor = max((g.floor for g in gates), default=0)
    y_top_all = floor_y(max_all_floor)
    x_merge = x_after_gates + 2
    x_bot = x_merge + (y_top_all - 1)
    x_out = x_bot + 2

    out_positions: list[Vec3] = []
    for k in range(num_slices):
        zk = k * pitch
        out_net = f"{prefix}_out_{k}"
        active = sorted(gates_by_slice[k], key=lambda item: item[0])
        if not active:
            raise ValueError(f"Slice {k} has no active floor drivers")
        y_hi = floor_y(active[-1][0])
        s_start = y_top_all - y_hi

        # Build downward solid staircase from s_start to y_top_all - 1 (y = y_hi down to y = 1).
        for s in range(s_start, y_top_all):
            sy = y_top_all - s
            sx = x_merge + s
            m.set_block((sx, sy - 1, zk), Block.solid(), net=out_net, allow_shared_solid=True)
            m.set_block((sx, sy, zk), Block.dust(), net=out_net)

        for f, post_net in active:
            yf = floor_y(f)
            supp = Block.solid() if yf == 1 else Block.glass()
            s = y_top_all - yf
            m.allow_net_coupling(post_net, out_net)
            if yf == y_hi:
                x_rep = x_merge + s - 1
            else:
                x_rep = x_merge + s - 2
            if x_rep - 1 >= x_after_gates:
                route_straight(
                    m,
                    (x_after_gates, yf, zk),
                    Direction.EAST,
                    (x_rep - 1) - x_after_gates,
                    support=supp,
                    repeater_interval=10,
                    dust_since_refresh=10,
                    net=post_net,
                )
            m.set_block((x_rep, yf - 1, zk), supp, allow_shared_solid=True)
            m.set_block((x_rep, yf, zk), Block.repeater(Direction.EAST, delay=1), net=post_net)

        m.set_block((x_bot + 1, 0, zk), Block.solid(), allow_shared_solid=True)
        m.set_block((x_bot + 1, 1, zk), Block.repeater(Direction.EAST, delay=1), net=out_net)
        m.set_block((x_out, 0, zk), Block.solid(), allow_shared_solid=True)
        m.set_block((x_out, 1, zk), Block.dust(), net=out_net)
        out_positions.append(Vec3(x_out, 1, zk))

    return en_col_xs, out_positions, x_out


def attach_dense_enable_rom(
    m: Module, *, words: Sequence[int], en_col_xs: list[int], prefix: str, rom_name: str, z_rom_south: int = -12,
) -> tuple[Vec3, ...]:
    """Attach a ``build_dense_binary_rom`` North of ``z = -5`` driving ``en_col_xs``."""
    width = len(en_col_xs)
    rom_unit = build_dense_binary_rom(words, width, banks=1)
    rb = rom_unit.bounds()
    assert rb is not None
    rom_w = rb[1].x - rb[0].x + 1
    x_min, x_max = min(en_col_xs), max(en_col_xs)
    x0 = min(x_min - 2, ((x_min + x_max - rom_w) // 2) - 2)

    sub = Module(f"{prefix}_en_rom_adapter")
    rom_x = max(2, ((x_min + x_max - rom_w) // 2) - x0) - rb[0].x
    rom = sub.place(rom_unit, at=(rom_x, 0, z_rom_south - rb[1].z), name="rom")
    rom_lo, rom_hi = rom.bounds()
    data_pins = MacroPin.from_bus(rom, "data", sub)
    raw_addr = MacroPin.from_bus(rom, "addr", sub)

    sinks: list[MacroPin] = []
    nets: list[MacroNet] = []
    addr_pins: list[MacroPin] = []
    z_panel = rom_lo.z - 5
    for i, asink in enumerate(raw_addr):
        px, anet = rom_lo.x + 2 * i, f"addr_in_{i}"
        sub.set_block((px, 0, z_panel), Block.glass())
        sub.set_block((px, 1, z_panel), Block.repeater(Direction.SOUTH, delay=1), net=anet)
        ap = MacroPin(Vec3(px, 1, z_panel), Direction.SOUTH, anet)
        addr_pins.append(ap)
        nets.append(MacroNet(anet, ap, [asink]))
    for r, xr in enumerate(en_col_xs):
        lx, out_net = xr - x0, f"out_{r}"
        sub.set_block((lx, 0, -5), Block.solid(), allow_shared_solid=True)
        sub.set_block((lx, 1, -5), Block.repeater(Direction.SOUTH, delay=1), net=out_net)
        sink = MacroPin(Vec3(lx, 1, -5), Direction.SOUTH, out_net)
        sinks.append(sink)
        nets.append(MacroNet(f"en_{r}", data_pins[r], [sink]))

    sub_lo, sub_hi = sub.bounds()
    keepout = io_keepout(
        input_pins=[(p.pos, p.signal_dir) for p in addr_pins],
        output_pins=[(p.pos, p.signal_dir) for p in sinks],
    )
    pin_voxels = {p.pos for p in sinks} | {p.pos.down() for p in sinks}
    # Keep z = -5 clear above the output repeaters so routed dust never touches the z = -4 torch towers.
    keepout.update(
        Vec3(x, y, z)
        for x in range(sub_lo.x - 4, sub_hi.x + 5)
        for y in range(-2, max(sub_hi.y, rom_hi.y) + 5)
        for z in (-5, -4, -3, -2)
        if Vec3(x, y, z) not in pin_voxels
    )
    flow = run_macro_flow(
        sub, nets, keepout=keepout,
        config=MacroFlowConfig.fast(margin_schedule=((2, 2, 2, 1), (3, 3, 3, 2)), max_iters=45, max_expansions=80_000),
    )
    if not flow.success:
        raise RuntimeError(f"attach_dense_enable_rom({rom_name}) failed: {flow}")

    routed = flow.module
    routed.add_bus("addr", [p.pos for p in addr_pins], PortDirection.INPUT, signal_dir=Direction.SOUTH)
    inst = m.place(routed, at=(x0, 0, 0), name=rom_name)
    for r in range(width):
        m.allow_net_coupling(f"{rom_name}.out_{r}", f"{prefix}_en_{r}")
    return inst.bus_positions("addr")
