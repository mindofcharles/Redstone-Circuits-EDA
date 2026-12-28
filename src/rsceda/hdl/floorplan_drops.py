"""Backplane-to-module drop-in and turn-in input routing helpers for 3D floorplans."""

from __future__ import annotations

from rsceda.hdl.module import Module
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def _support_for(y: int) -> Block:
    return Block.solid() if y <= 0 else Block.glass()


def allow_pin(m: Module, wire_net: str, pin_pos: Vec3, fallback_net: str | None = None) -> None:
    """Permit coupling between ``wire_net`` and the actual net at ``pin_pos``."""
    actual = m._nets.get(pin_pos)
    if actual is not None:
        m.allow_net_coupling(wire_net, actual)
    elif fallback_net is not None:
        m.allow_net_coupling(wire_net, fallback_net)


def descent_plan(y_top: int, target_y: int, max_run: int = 10) -> list[tuple[int, bool]]:
    """Return ordered ``(y, is_landing)`` steps descending from ``y_top`` to ``target_y + 1``."""
    if y_top <= target_y:
        return []
    plan: list[tuple[int, bool]] = []
    run = 0
    for y in range(y_top, target_y, -1):
        if run >= max_run and y > target_y + 1:
            plan.append((y, True))
            run = 1
        else:
            plan.append((y, False))
            run += 1
    return plan


def place_descent_along_z(
    m: Module,
    *,
    x: int,
    y_top: int,
    target_y: int,
    z_land: int,
    net: str,
    max_run: int = 10,
) -> int:
    """Build a South-descending solid staircase ending on ``SOLID(x, target_y, z_land)``."""
    plan = descent_plan(y_top, target_y, max_run=max_run)
    total_len = sum(3 if is_land else 1 for _, is_land in plan)
    z_start = z_land - (total_len - 1)
    cz = z_start
    for y, is_land in plan:
        if is_land:
            m.set_block((x, y - 1, cz), Block.solid(), net=net, allow_shared_solid=True)
            m.set_block((x, y, cz), Block.dust(), net=net)
            m.set_block((x, y - 1, cz + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x, y, cz + 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
            m.set_block((x, y - 1, cz + 2), Block.solid(), net=net, allow_shared_solid=True)
            m.set_block((x, y, cz + 2), Block.dust(), net=net)
            cz += 3
        else:
            m.set_block((x, y - 1, cz), Block.solid(), net=net, allow_shared_solid=True)
            m.set_block((x, y, cz), Block.dust(), net=net)
            cz += 1
    assert cz == z_land + 1
    return z_start


def drop_south_input(
    m: Module,
    *,
    x_dst: int,
    target: Vec3,
    net: str,
    target_net: str,
    z_bp: int = 0,
    y_bp: int = 8,
    z_bend: int | None = None,
    early_z_offset: int = 0,
) -> None:
    """Connect Backplane exit ``(x_dst, y_bp, z_bp)`` to a SOUTH-facing input ``target`` (y < y_bp)."""
    px, py, pz = target.x, target.y, target.z
    if not (0 <= py < y_bp):
        raise ValueError(f"drop_south_input expects 0 <= target.y < y_bp ({y_bp}), got {py}")
    allow_pin(m, net, target, target_net)

    z_land = pz - 2 - early_z_offset
    z_start = place_descent_along_z(
        m, x=px, y_top=y_bp, target_y=py, z_land=z_land, net=net
    )
    if z_start - 1 <= z_bp:
        raise ValueError(
            f"Insufficient Z_MOD clearance for {net} -> {target}: "
            f"z_start={z_start}, z_bp={z_bp}, y_bp={y_bp}"
        )

    if x_dst == px:
        if z_start - 2 >= z_bp + 1:
            route_straight(
                m,
                (px, y_bp, z_bp + 1),
                Direction.SOUTH,
                (z_start - 2) - (z_bp + 1),
                support=Block.glass(),
                repeater_interval=10,
                net=net,
            )
    else:
        zb = z_bend if z_bend is not None else (z_start - 3)
        if zb >= z_bp + 1:
            res_s = route_straight(
                m,
                (x_dst, y_bp, z_bp + 1),
                Direction.SOUTH,
                zb - (z_bp + 1),
                support=Block.glass(),
                repeater_interval=10,
                net=net,
            )
            dist = res_s.dust_since_refresh
        else:
            dist = 0
        dx_dir = Direction.EAST if px > x_dst else Direction.WEST
        step_x = 1 if px > x_dst else -1
        res_h = route_straight(
            m,
            (x_dst + step_x, y_bp, zb),
            dx_dir,
            abs(px - x_dst) - 1,
            support=Block.glass(),
            repeater_interval=9,
            dust_since_refresh=dist,
            net=net,
        )
        if z_start - 2 >= zb + 1:
            route_straight(
                m,
                (px, y_bp, zb + 1),
                Direction.SOUTH,
                (z_start - 2) - (zb + 1),
                support=Block.glass(),
                repeater_interval=10,
                dust_since_refresh=res_h.dust_since_refresh,
                net=net,
            )

    m.set_block((px, y_bp - 1, z_start - 1), Block.glass())
    m.set_block((px, y_bp, z_start - 1), Block.repeater(Direction.SOUTH, delay=1), net=net)

    if early_z_offset == 0:
        m.set_block((px, py - 1, pz - 1), _support_for(py), allow_shared_solid=True)
        m.set_block((px, py, pz - 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
    else:
        m.set_block((px, py - 1, z_land + 1), _support_for(py), allow_shared_solid=True)
        m.set_block((px, py, z_land + 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
        if pz - 2 >= z_land + 2:
            route_straight(
                m,
                (px, py, z_land + 2),
                Direction.SOUTH,
                (pz - 2) - (z_land + 2),
                support=_support_for(py),
                repeater_interval=10,
                net=net,
            )
        m.set_block((px, py - 1, pz - 1), _support_for(py), allow_shared_solid=True)
        m.set_block((px, py, pz - 1), Block.repeater(Direction.SOUTH, delay=1), net=net)


def drop_and_turn_south_input(
    m: Module,
    *,
    x_dst: int,
    target: Vec3,
    net: str,
    target_net: str,
    z_turn: int,
    z_bp: int = 0,
    y_bp: int = 8,
) -> None:
    """Connect ``(x_dst, y_bp, z_bp)`` to a SOUTH-facing input by reaching ``target.y`` first, then turning at ``z_turn``."""
    px, py, pz = target.x, target.y, target.z
    allow_pin(m, net, target, target_net)

    if y_bp > py:
        z_land = z_turn - 2
        z_start = place_descent_along_z(
            m, x=x_dst, y_top=y_bp, target_y=py, z_land=z_land, net=net
        )
        if z_start - 1 <= z_bp:
            raise ValueError(
                f"Insufficient Z_MOD clearance for {net} -> {target}: "
                f"z_start={z_start}, z_bp={z_bp}, y_bp={y_bp}"
            )
        if z_start - 2 >= z_bp + 1:
            route_straight(
                m,
                (x_dst, y_bp, z_bp + 1),
                Direction.SOUTH,
                (z_start - 2) - (z_bp + 1),
                support=Block.glass(),
                repeater_interval=10,
                net=net,
            )
        m.set_block((x_dst, y_bp - 1, z_start - 1), Block.glass())
        m.set_block((x_dst, y_bp, z_start - 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
        m.set_block((x_dst, py - 1, z_turn - 1), _support_for(py), allow_shared_solid=True)
        m.set_block((x_dst, py, z_turn - 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
        m.set_block((x_dst, py - 1, z_turn), _support_for(py), allow_shared_solid=True)
        m.set_block((x_dst, py, z_turn), Block.dust(), net=net)
    elif y_bp < py:
        dy = py - y_bp
        z_climb_start = z_turn - dy
        if z_climb_start - 3 >= z_bp + 1:
            route_straight(
                m,
                (x_dst, y_bp, z_bp + 1),
                Direction.SOUTH,
                (z_climb_start - 3) - (z_bp + 1),
                support=Block.glass(),
                repeater_interval=10,
                net=net,
            )
        m.set_block((x_dst, y_bp - 1, z_climb_start - 2), Block.glass(), allow_overwrite=True)
        m.set_block(
            (x_dst, y_bp, z_climb_start - 2),
            Block.repeater(Direction.SOUTH, delay=1),
            net=net,
            allow_overwrite=True,
        )
        m.set_block((x_dst, y_bp - 1, z_climb_start - 1), Block.glass(), allow_overwrite=True)
        m.set_block((x_dst, y_bp, z_climb_start - 1), Block.dust(), net=net, allow_overwrite=True)
        for s in range(1, dy + 1):
            sy = y_bp + s
            sz = z_climb_start - 1 + s
            m.set_block((x_dst, sy - 1, sz), Block.glass())
            m.set_block((x_dst, sy, sz), Block.dust(), net=net)
        m.set_block((x_dst, py - 1, z_turn), Block.glass())
        m.set_block((x_dst, py, z_turn), Block.dust(), net=net)
    else:
        if z_turn >= z_bp + 1:
            route_straight(
                m,
                (x_dst, py, z_bp + 1),
                Direction.SOUTH,
                z_turn - (z_bp + 1),
                support=_support_for(py),
                repeater_interval=10,
                net=net,
            )

    step_x = 1 if px > x_dst else -1
    dx_dir = Direction.EAST if px > x_dst else Direction.WEST
    m.set_block((x_dst + step_x, py - 1, z_turn), _support_for(py), allow_shared_solid=True)
    m.set_block((x_dst + step_x, py, z_turn), Block.repeater(dx_dir, delay=1), net=net)
    h_dist = 0
    if abs(px - x_dst) >= 2:
        res_h = route_straight(
            m,
            (x_dst + 2 * step_x, py, z_turn),
            dx_dir,
            abs(px - x_dst) - 2,
            support=_support_for(py),
            repeater_interval=10,
            net=net,
        )
        h_dist = res_h.dust_since_refresh
    if pz - 2 >= z_turn + 1:
        route_straight(
            m,
            (px, py, z_turn + 1),
            Direction.SOUTH,
            (pz - 2) - (z_turn + 1),
            support=_support_for(py),
            repeater_interval=10,
            dust_since_refresh=h_dist,
            net=net,
        )
    m.set_block((px, py - 1, pz - 1), _support_for(py), allow_shared_solid=True)
    m.set_block((px, py, pz - 1), Block.repeater(Direction.SOUTH, delay=1), net=net)


def climb_south_high_input(
    m: Module,
    *,
    x_dst: int,
    target: Vec3,
    net: str,
    target_net: str,
    z_turn: int,
    z_bp: int = 0,
    y_bp: int = 8,
) -> None:
    """Connect ``(x_dst, y_bp, z_bp)`` to a high SOUTH-facing input."""
    drop_and_turn_south_input(
        m,
        x_dst=x_dst,
        target=target,
        net=net,
        target_net=target_net,
        z_turn=z_turn,
        z_bp=z_bp,
        y_bp=y_bp,
    )


def drop_side_input_along_x(
    m: Module,
    *,
    x_dst: int,
    target: Vec3,
    sdir: Direction,
    net: str,
    target_net: str,
    z_bp: int = 0,
    y_bp: int = 8,
) -> None:
    """Connect Backplane exit ``(x_dst, y_bp, z_bp)`` to an EAST/WEST input via y=8 overhang drop along X."""
    px, py, pz = target.x, target.y, target.z
    assert sdir in (Direction.EAST, Direction.WEST)
    allow_pin(m, net, target, target_net)

    if y_bp > 8:
        z_land8 = pz - 2
        z_start8 = place_descent_along_z(
            m, x=x_dst, y_top=y_bp, target_y=8, z_land=z_land8, net=net
        )
        if z_start8 - 1 <= z_bp:
            raise ValueError(
                f"Insufficient Z clearance for side input {net} -> {target}: "
                f"z_start8={z_start8}, z_bp={z_bp}, y_bp={y_bp}"
            )
        if z_start8 - 2 >= z_bp + 1:
            route_straight(
                m,
                (x_dst, y_bp, z_bp + 1),
                Direction.SOUTH,
                (z_start8 - 2) - (z_bp + 1),
                support=Block.glass(),
                repeater_interval=10,
                net=net,
            )
        m.set_block((x_dst, y_bp - 1, z_start8 - 1), Block.glass())
        m.set_block((x_dst, y_bp, z_start8 - 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
        m.set_block((x_dst, 7, pz - 1), Block.glass())
        m.set_block((x_dst, 8, pz - 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
        m.set_block((x_dst, 7, pz), Block.glass())
        m.set_block((x_dst, 8, pz), Block.dust(), net=net)
    else:
        route_straight(
            m,
            (x_dst, 8, z_bp + 1),
            Direction.SOUTH,
            pz - (z_bp + 1),
            support=Block.glass(),
            repeater_interval=10,
            net=net,
        )
    step = 1 if sdir is Direction.EAST else -1
    steps_down = 7 - py
    x_land = px - 2 * step
    x_start = x_land - steps_down * step
    x_boost = x_start - step

    dist_pre = abs(x_boost - x_dst) - 1
    if dist_pre < 0:
        raise ValueError(
            f"x_dst={x_dst} is too close to side target {target} (sdir={sdir.name}); "
            f"need at least {steps_down + 3} blocks clearance"
        )
    if dist_pre >= 1:
        m.set_block((x_dst + step, 7, pz), Block.glass())
        m.set_block((x_dst + step, 8, pz), Block.repeater(sdir, delay=1), net=net)
        if dist_pre >= 2:
            route_straight(
                m,
                (x_dst + 2 * step, 8, pz),
                sdir,
                dist_pre - 2,
                support=Block.glass(),
                repeater_interval=10,
                net=net,
            )
    m.set_block((x_boost, 7, pz), Block.glass())
    m.set_block((x_boost, 8, pz), Block.repeater(sdir, delay=1), net=net)

    for s in range(steps_down + 1):
        sy = 8 - s
        sx = x_start + s * step
        m.set_block((sx, sy - 1, pz), Block.solid(), net=net, allow_shared_solid=True)
        m.set_block((sx, sy, pz), Block.dust(), net=net)

    m.set_block((px - step, py - 1, pz), _support_for(py), allow_shared_solid=True)
    m.set_block((px - step, py, pz), Block.repeater(sdir, delay=1), net=net)


def drop_side_input_along_z(
    m: Module,
    *,
    x_dst: int,
    target: Vec3,
    sdir: Direction,
    net: str,
    target_net: str,
    z_bp: int = 0,
    y_bp: int = 8,
) -> None:
    """Connect ``(x_dst, y_bp, z_bp)`` to an EAST/WEST input by descending along Z then turning into target."""
    px, py, pz = target.x, target.y, target.z
    assert sdir in (Direction.EAST, Direction.WEST)
    allow_pin(m, net, target, target_net)

    z_land = pz - 2
    z_start = place_descent_along_z(
        m, x=x_dst, y_top=y_bp, target_y=py, z_land=z_land, net=net
    )
    if z_start - 1 <= z_bp:
        raise ValueError(
            f"Insufficient Z_MOD clearance for side input {net} -> {target}: "
            f"z_start={z_start}, z_bp={z_bp}, y_bp={y_bp}"
        )
    if z_start - 2 >= z_bp + 1:
        route_straight(
            m,
            (x_dst, y_bp, z_bp + 1),
            Direction.SOUTH,
            (z_start - 2) - (z_bp + 1),
            support=Block.glass(),
            repeater_interval=10,
            net=net,
        )
    m.set_block((x_dst, y_bp - 1, z_start - 1), Block.glass())
    m.set_block((x_dst, y_bp, z_start - 1), Block.repeater(Direction.SOUTH, delay=1), net=net)

    m.set_block((x_dst, py - 1, pz - 1), _support_for(py), allow_shared_solid=True)
    m.set_block((x_dst, py, pz - 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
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
