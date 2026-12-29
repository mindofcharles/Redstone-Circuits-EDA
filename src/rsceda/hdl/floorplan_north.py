"""North-side 3D floorplan placement and overpass-jog drop primitives."""

from __future__ import annotations

from rsceda.hdl.backplane import BackplaneRouter
from rsceda.hdl.floorplan_drops import allow_pin, descent_plan
from rsceda.hdl.floorplan_returns import route_stacked_north_return
from rsceda.hdl.module import Module, PlacedInstance
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def _support_for(y: int) -> Block:
    return Block.solid() if y <= 0 else Block.glass()


class OverpassJogAllocator:
    """Left-Edge interval packer allocating ``y_bp + 2`` bridge Z rows for North overpass jogs."""

    def __init__(self, z_first: int, *, z_pitch: int = 5, x_gap: int = 3) -> None:
        self.z_first = z_first
        self.z_pitch = z_pitch
        self.x_gap = x_gap
        self._rows: list[list[tuple[int, int]]] = []

    def alloc(self, x_a: int, x_b: int) -> int:
        """Return a conflict-free ``z_bend`` row for a horizontal overpass from ``x_a`` to ``x_b``."""
        lo, hi = (x_a, x_b) if x_a <= x_b else (x_b, x_a)
        gap = self.x_gap
        for idx, spans in enumerate(self._rows):
            if all((hi + gap <= s_lo) or (s_hi + gap <= lo) for s_lo, s_hi in spans):
                spans.append((lo, hi))
                return self.z_first - idx * self.z_pitch
        idx = len(self._rows)
        self._rows.append([(lo, hi)])
        return self.z_first - idx * self.z_pitch

    @property
    def num_rows(self) -> int:
        return len(self._rows)

    @property
    def min_z(self) -> int:
        if not self._rows:
            return self.z_first
        return self.z_first - (len(self._rows) - 1) * self.z_pitch


def alloc_north_module_pins(
    bp: BackplaneRouter,
    jog_alloc: OverpassJogAllocator,
    pin_xs: list[int] | tuple[int, ...],
) -> tuple[list[tuple[int, int | None]], int]:
    """Two-pass pin allocator for North modules: reserve free exact pins first, then jog collisions.

    Because Pass 1 reserves every available pin X and every remaining pin X is already blocked
    in ``bp``, Pass 2 can never allocate an ``x_dst`` that collides with any pin's own ``p.x``.
    Returns ``([(x_dst, z_bend), ...], max_x_dst)``.
    """
    n = len(pin_xs)
    result: list[tuple[int, int | None]] = [(0, None)] * n
    pending: list[int] = []
    max_xd = max(pin_xs) if pin_xs else 0
    for idx, px in enumerate(pin_xs):
        if bp.is_x_available(px):
            xd = bp.reserve_x(px)
            result[idx] = (xd, None)
            if xd > max_xd:
                max_xd = xd
        else:
            pending.append(idx)
    for idx in pending:
        px = pin_xs[idx]
        xd = bp.alloc_x_near(px)
        zb = jog_alloc.alloc(xd, px)
        result[idx] = (xd, zb)
        if xd > max_xd:
            max_xd = xd
    return result, max_xd


def find_low_congestion_x(
    bp: BackplaneRouter,
    min_x: int,
    span_w: int,
    *,
    max_conflicts: int = 4,
    step: int = 2,
) -> int:
    """Find the smallest ``x >= min_x`` where a ``span_w``-wide pin band has <= ``max_conflicts`` collisions."""
    x = min_x
    while True:
        conflicts = 0
        for px in range(x, x + span_w, 2):
            if not bp.is_x_available(px):
                conflicts += 1
                if conflicts > max_conflicts:
                    break
        if conflicts <= max_conflicts:
            return x
        x += step


def place_in_north_slot(
    m: Module,
    sub: Module,
    *,
    slot_x: int,
    target_max_z: int,
    rot_cw: int = 0,
    name: str,
) -> tuple[PlacedInstance, Vec3, Vec3]:
    """Place ``sub`` on the North side of a backplane so world ``min_x == slot_x`` and ``max_z == target_max_z``."""
    tmp = Module("_tmp")
    tmp.place(sub, at=(0, 0, 0), rot_cw=rot_cw, name="u")
    bounds = tmp.bounds()
    assert bounds is not None
    lo, hi = bounds
    ox = slot_x - lo.x
    oz = target_max_z - hi.z
    inst = m.place(sub, at=(ox, 0, oz), rot_cw=rot_cw, name=name)
    w_lo = Vec3(lo.x + ox, lo.y, lo.z + oz)
    w_hi = Vec3(hi.x + ox, hi.y, hi.z + oz)
    return inst, w_lo, w_hi


def place_descent_north_along_z(
    m: Module,
    *,
    x: int,
    y_top: int,
    target_y: int,
    z_land: int,
    net: str,
    max_run: int = 10,
) -> int:
    """Build a North-descending solid staircase ending on ``SOLID(x, target_y, z_land)``.

    Returns ``z_start`` (the Southmost Z of the descent, with ``z_start >= z_land``).
    """
    plan = descent_plan(y_top, target_y, max_run=max_run)
    total_len = sum(3 if is_land else 1 for _, is_land in plan)
    z_start = z_land + (total_len - 1)
    cz = z_start
    for y, is_land in plan:
        if is_land:
            m.set_block((x, y - 1, cz), Block.solid(), net=net, allow_shared_solid=True)
            m.set_block((x, y, cz), Block.dust(), net=net)
            m.set_block((x, y - 1, cz - 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x, y, cz - 1), Block.repeater(Direction.NORTH, delay=1), net=net)
            m.set_block((x, y - 1, cz - 2), Block.solid(), net=net, allow_shared_solid=True)
            m.set_block((x, y, cz - 2), Block.dust(), net=net)
            cz -= 3
        else:
            m.set_block((x, y - 1, cz), Block.solid(), net=net, allow_shared_solid=True)
            m.set_block((x, y, cz), Block.dust(), net=net)
            cz -= 1
    assert cz == z_land - 1
    return z_start


def _route_north_overpass_jog(
    m: Module,
    *,
    x_dst: int,
    px: int,
    z_bp: int,
    y_bp: int,
    z_bend: int,
    z_start: int,
    net: str,
) -> None:
    """Bridge from ``(x_dst, y_bp, z_bp - 1)`` to ``(px, y_bp, z_start + 2)`` over ``y_bp + 2``."""
    if z_bend + 3 >= z_bp:
        raise ValueError(f"z_bend={z_bend} too close to z_bp={z_bp} for North overpass jog")
    if z_bend - 5 <= z_start + 1:
        raise ValueError(
            f"Insufficient North Z clearance between z_bend={z_bend} and z_start={z_start} for {net}"
        )

    # 1. Flat North at y_bp from z_bp - 1 down to z_bend + 4 (underneath any Southward bridges).
    if z_bp - 1 >= z_bend + 4:
        route_straight(
            m,
            (x_dst, y_bp, z_bp - 1),
            Direction.NORTH,
            (z_bp - 1) - (z_bend + 4),
            support=Block.glass(),
            repeater_interval=10,
            net=net,
        )
    # 2. Boost at z_bend + 3 and climb +2 onto y_bp + 2 at z_bend.
    m.set_block((x_dst, y_bp - 1, z_bend + 3), Block.glass())
    m.set_block((x_dst, y_bp, z_bend + 3), Block.repeater(Direction.NORTH, delay=1), net=net)
    m.set_block((x_dst, y_bp - 1, z_bend + 2), Block.glass())
    m.set_block((x_dst, y_bp, z_bend + 2), Block.dust(), net=net)
    m.set_block((x_dst, y_bp, z_bend + 1), Block.glass())
    m.set_block((x_dst, y_bp + 1, z_bend + 1), Block.dust(), net=net)
    m.set_block((x_dst, y_bp + 1, z_bend), Block.glass())
    m.set_block((x_dst, y_bp + 2, z_bend), Block.dust(), net=net)

    # 3. Horizontal overpass bridge at y_bp + 2 along z_bend from x_dst to px.
    step_x = 1 if px > x_dst else -1
    dx_dir = Direction.EAST if px > x_dst else Direction.WEST
    span = abs(px - x_dst)
    if span == 1:
        m.set_block((px, y_bp + 1, z_bend), Block.glass())
        m.set_block((px, y_bp + 2, z_bend), Block.dust(), net=net)
    else:
        m.set_block((x_dst + step_x, y_bp + 1, z_bend), Block.glass())
        m.set_block((x_dst + step_x, y_bp + 2, z_bend), Block.repeater(dx_dir, delay=1), net=net)
        route_straight(
            m,
            (x_dst + 2 * step_x, y_bp + 2, z_bend),
            dx_dir,
            span - 2,
            support=Block.glass(),
            repeater_interval=10,
            net=net,
        )

    # 4. Drop -2 back to y_bp along px over z_bend - 1 .. z_bend - 5, then flat North to z_start + 2.
    m.set_block((px, y_bp + 1, z_bend - 1), Block.glass())
    m.set_block((px, y_bp + 2, z_bend - 1), Block.repeater(Direction.NORTH, delay=1), net=net)
    m.set_block((px, y_bp + 1, z_bend - 2), Block.solid(), net=net, allow_shared_solid=True)
    m.set_block((px, y_bp + 2, z_bend - 2), Block.dust(), net=net)
    m.set_block((px, y_bp, z_bend - 3), Block.solid(), net=net, allow_shared_solid=True)
    m.set_block((px, y_bp + 1, z_bend - 3), Block.dust(), net=net)
    m.set_block((px, y_bp - 1, z_bend - 4), Block.glass())
    m.set_block((px, y_bp, z_bend - 4), Block.dust(), net=net)
    m.set_block((px, y_bp - 1, z_bend - 5), Block.glass())
    m.set_block((px, y_bp, z_bend - 5), Block.repeater(Direction.NORTH, delay=1), net=net)

    if z_bend - 6 >= z_start + 2:
        route_straight(
            m,
            (px, y_bp, z_bend - 6),
            Direction.NORTH,
            (z_bend - 6) - (z_start + 2),
            support=Block.glass(),
            repeater_interval=10,
            net=net,
        )


def drop_north_input(
    m: Module,
    *,
    x_dst: int,
    target: Vec3,
    net: str,
    target_net: str,
    z_bp: int,
    y_bp: int = 8,
    z_bend: int | None = None,
    early_z_offset: int = 0,
) -> None:
    """Connect North Backplane exit ``(x_dst, y_bp, z_bp)`` to a NORTH-facing input ``target``."""
    px, py, pz = target.x, target.y, target.z
    if not (0 <= py < y_bp):
        raise ValueError(f"drop_north_input expects 0 <= target.y < y_bp ({y_bp}), got {py}")
    allow_pin(m, net, target, target_net)

    z_land = pz + 2 + early_z_offset
    z_start = place_descent_north_along_z(
        m, x=px, y_top=y_bp, target_y=py, z_land=z_land, net=net
    )
    if z_start + 1 >= z_bp:
        raise ValueError(
            f"Insufficient North Z clearance for {net} -> {target}: "
            f"z_start={z_start}, z_bp={z_bp}, y_bp={y_bp}"
        )

    if x_dst == px:
        if z_bp - 1 >= z_start + 2:
            route_straight(
                m,
                (px, y_bp, z_bp - 1),
                Direction.NORTH,
                (z_bp - 1) - (z_start + 2),
                support=Block.glass(),
                repeater_interval=10,
                net=net,
            )
    else:
        zb = z_bend if z_bend is not None else (z_bp - 4)
        _route_north_overpass_jog(
            m,
            x_dst=x_dst,
            px=px,
            z_bp=z_bp,
            y_bp=y_bp,
            z_bend=zb,
            z_start=z_start,
            net=net,
        )

    m.set_block((px, y_bp - 1, z_start + 1), Block.glass())
    m.set_block((px, y_bp, z_start + 1), Block.repeater(Direction.NORTH, delay=1), net=net)

    if early_z_offset == 0:
        m.set_block((px, py - 1, pz + 1), _support_for(py), allow_shared_solid=True)
        m.set_block((px, py, pz + 1), Block.repeater(Direction.NORTH, delay=1), net=net)
    else:
        m.set_block((px, py - 1, z_land - 1), _support_for(py), allow_shared_solid=True)
        m.set_block((px, py, z_land - 1), Block.repeater(Direction.NORTH, delay=1), net=net)
        if z_land - 2 >= pz + 2:
            route_straight(
                m,
                (px, py, z_land - 2),
                Direction.NORTH,
                (z_land - 2) - (pz + 2),
                support=_support_for(py),
                repeater_interval=10,
                net=net,
            )
        m.set_block((px, py - 1, pz + 1), _support_for(py), allow_shared_solid=True)
        m.set_block((px, py, pz + 1), Block.repeater(Direction.NORTH, delay=1), net=net)


def drop_north_side_input_along_z(
    m: Module,
    *,
    x_dst: int,
    target: Vec3,
    sdir: Direction,
    net: str,
    target_net: str,
    z_bp: int,
    y_bp: int = 8,
) -> None:
    """Connect North Backplane exit ``(x_dst, y_bp, z_bp)`` to an EAST/WEST input via North descent."""
    px, py, pz = target.x, target.y, target.z
    assert sdir in (Direction.EAST, Direction.WEST)
    allow_pin(m, net, target, target_net)

    z_land = pz + 2
    z_start = place_descent_north_along_z(
        m, x=x_dst, y_top=y_bp, target_y=py, z_land=z_land, net=net
    )
    if z_start + 1 >= z_bp:
        raise ValueError(
            f"Insufficient North Z clearance for side input {net} -> {target}: "
            f"z_start={z_start}, z_bp={z_bp}, y_bp={y_bp}"
        )
    if z_bp - 1 >= z_start + 2:
        route_straight(
            m,
            (x_dst, y_bp, z_bp - 1),
            Direction.NORTH,
            (z_bp - 1) - (z_start + 2),
            support=Block.glass(),
            repeater_interval=10,
            net=net,
        )
    m.set_block((x_dst, y_bp - 1, z_start + 1), Block.glass())
    m.set_block((x_dst, y_bp, z_start + 1), Block.repeater(Direction.NORTH, delay=1), net=net)

    m.set_block((x_dst, py - 1, pz + 1), _support_for(py), allow_shared_solid=True)
    m.set_block((x_dst, py, pz + 1), Block.repeater(Direction.NORTH, delay=1), net=net)
    m.set_block((x_dst, py - 1, pz), _support_for(py), allow_shared_solid=True)
    m.set_block((x_dst, py, pz), Block.dust(), net=net)

    step = 1 if sdir is Direction.EAST else -1
    dist_h = abs(px - x_dst) - 2
    if dist_h >= 1:
        route_straight(
            m,
            (x_dst + step, py, pz),
            sdir,
            dist_h - 1,
            support=_support_for(py),
            repeater_interval=10,
            dust_since_refresh=1,
            net=net,
        )
    m.set_block((px - step, py - 1, pz), _support_for(py), allow_shared_solid=True)
    m.set_block((px - step, py, pz), Block.repeater(sdir, delay=1), net=net)


__all__ = [
    "OverpassJogAllocator",
    "alloc_north_module_pins",
    "drop_north_input",
    "drop_north_side_input_along_z",
    "find_low_congestion_x",
    "place_descent_north_along_z",
    "place_in_north_slot",
    "route_stacked_north_return",
]
