"""Local scalar and bus-tap connectors interfacing 3D modules with WestSpineRouter."""

from __future__ import annotations

from circuits.lib.sliced.spine_router import WestSpineRouter
from rsceda.hdl.floorplan import allow_pin
from rsceda.hdl.module import Module
from rsceda.sim.types import Block, Direction, Vec3


def _floor_for(y: int) -> Block:
    return Block.solid() if y <= 0 else Block.glass()


def route_scalar_x(m: Module, *, y: int, z: int, x0: int, x1: int, net: str) -> None:
    """Route a single scalar wire along X at ``(y, z)`` from ``x0`` to ``x1`` inclusive."""
    fl = _floor_for(y)
    step = 1 if x1 >= x0 else -1
    hdir = Direction.EAST if step > 0 else Direction.WEST
    dist = 0
    x = x0
    while True:
        m.set_block((x, y - 1, z), fl, allow_shared_solid=True)
        if x != x0 and x != x1 and dist >= 9:
            m.set_block((x, y, z), Block.repeater(hdir, delay=1), net=net)
            dist = 0
        else:
            m.set_block((x, y, z), Block.dust(), net=net)
            dist += 1
        if x == x1:
            break
        x += step


def route_scalar_z(m: Module, *, x: int, y: int, z0: int, z1: int, net: str) -> None:
    """Route a single scalar wire along Z at ``(x, y)`` from ``z0`` to ``z1`` inclusive."""
    fl = _floor_for(y)
    step = 1 if z1 >= z0 else -1
    zdir = Direction.SOUTH if step > 0 else Direction.NORTH
    dist = 0
    z = z0
    while True:
        m.set_block((x, y - 1, z), fl, allow_shared_solid=True)
        if z != z0 and z != z1 and dist >= 9:
            m.set_block((x, y, z), Block.repeater(zdir, delay=1), net=net)
            dist = 0
        else:
            m.set_block((x, y, z), Block.dust(), net=net)
            dist += 1
        if z == z1:
            break
        z += step


def connect_spine_to_east_pin(
    m: Module,
    router: WestSpineRouter,
    *,
    net: str,
    pin: Vec3,
    x_jog: int,
    target_net: str = "",
    z_min: int | None = None,
    z_max: int | None = None,
) -> None:
    """Connect ``WestSpineRouter`` output ``(x_iface, pin.y, z_slot)`` to ``pin`` (``signal_dir=EAST``)."""
    p_sp = router.add_dest(net, pos=pin, mod_net=target_net, z_min=z_min, z_max=z_max)
    rnet = f"sp_{net}"
    allow_pin(m, rnet, pin, target_net)
    if p_sp.z == pin.z:
        if pin.x - 1 >= p_sp.x + 1:
            route_scalar_x(m, y=pin.y, z=pin.z, x0=p_sp.x + 1, x1=pin.x - 1, net=rnet)
        return
    route_scalar_x(m, y=pin.y, z=p_sp.z, x0=p_sp.x + 1, x1=x_jog, net=rnet)
    z_step = 1 if pin.z > p_sp.z else -1
    m.set_block((x_jog, pin.y - 1, p_sp.z + z_step), _floor_for(pin.y), allow_shared_solid=True)
    if p_sp.z + z_step == pin.z:
        # 1-block Z jog: corner must be DUST so it feeds REPEATER(EAST) at (x_jog + 1, pin.y, pin.z)!
        m.set_block((x_jog, pin.y, pin.z), Block.dust(), net=rnet)
    else:
        m.set_block(
            (x_jog, pin.y, p_sp.z + z_step),
            Block.repeater(Direction.SOUTH if z_step > 0 else Direction.NORTH, delay=1),
            net=rnet,
        )
        route_scalar_z(m, x=x_jog, y=pin.y, z0=p_sp.z + 2 * z_step, z1=pin.z, net=rnet)
    if pin.x - 1 >= x_jog + 1:
        m.set_block((x_jog + 1, pin.y - 1, pin.z), _floor_for(pin.y), allow_shared_solid=True)
        m.set_block((x_jog + 1, pin.y, pin.z), Block.repeater(Direction.EAST, delay=1), net=rnet)
        if pin.x - 1 >= x_jog + 2:
            route_scalar_x(m, y=pin.y, z=pin.z, x0=x_jog + 2, x1=pin.x - 1, net=rnet)


def connect_spine_bus_to_south_pins(
    m: Module,
    router: WestSpineRouter,
    *,
    pins: list[tuple[Vec3, str, str]],
    z_max: int,
    z_min: int | None = None,
) -> int:
    """Connect ``WestSpineRouter`` outputs to North-facing (``signal_dir=SOUTH``) pins on one Y plane.

    Assigns West-most pins (smallest ``x``) the largest ``z_turn`` so East-bound runs never cross
    South-bound drops. Returns the smallest ``z_turn`` allocated.
    """
    ordered = sorted(pins, key=lambda item: item[0].x)
    cur_z_max = z_max
    min_z = z_max
    for pos, sp_net, mod_net in ordered:
        p_sp = router.add_dest(
            sp_net,
            pos=Vec3(pos.x, pos.y, cur_z_max),
            mod_net=mod_net,
            z_min=z_min,
            z_max=cur_z_max,
        )
        zt = p_sp.z
        cur_z_max = zt - 3
        min_z = min(min_z, zt)
        rnet = f"sp_{sp_net}"
        allow_pin(m, rnet, pos, mod_net)
        route_scalar_x(m, y=pos.y, z=zt, x0=p_sp.x + 1, x1=pos.x, net=rnet)
        if pos.z - 1 >= zt + 1:
            m.set_block((pos.x, pos.y - 1, zt + 1), _floor_for(pos.y), allow_shared_solid=True)
            m.set_block((pos.x, pos.y, zt + 1), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
            if pos.z - 1 >= zt + 2:
                route_scalar_z(m, x=pos.x, y=pos.y, z0=zt + 2, z1=pos.z - 1, net=rnet)
    return min_z


def connect_south_pins_to_spine(
    m: Module,
    router: WestSpineRouter,
    *,
    pins: list[tuple[Vec3, str, str]],
    z_turn_base: int,
) -> int:
    """Turn South-exiting pins ``(pos, spine_net, mod_net)`` West into ``WestSpineRouter``.

    West-most pins turn first (smallest ``z_turn``) so East-er pins pass South past them cleanly.
    Returns the largest Z occupied.
    """
    ordered = sorted(pins, key=lambda item: item[0].x)
    cur_z_min = z_turn_base
    z_max = z_turn_base
    for pos, sp_net, mod_net in ordered:
        p_sp = router.add_source(
            sp_net,
            pos=Vec3(pos.x, pos.y, cur_z_min),
            mod_net=mod_net,
            z_min=cur_z_min,
        )
        zt = p_sp.z
        cur_z_min = zt + 3
        z_max = max(z_max, zt + 1)
        rnet = f"sp_{sp_net}"
        allow_pin(m, rnet, pos, mod_net)
        m.set_block((pos.x, pos.y - 1, pos.z + 1), _floor_for(pos.y), allow_shared_solid=True)
        m.set_block((pos.x, pos.y, pos.z + 1), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
        if zt >= pos.z + 2:
            route_scalar_z(m, x=pos.x, y=pos.y, z0=pos.z + 2, z1=zt, net=rnet)
        m.set_block((pos.x - 1, pos.y - 1, zt), _floor_for(pos.y), allow_shared_solid=True)
        m.set_block((pos.x - 1, pos.y, zt), Block.repeater(Direction.WEST, delay=1), net=rnet)
        if pos.x - 2 >= p_sp.x + 1:
            route_scalar_x(m, y=pos.y, z=zt, x0=pos.x - 2, x1=p_sp.x + 1, net=rnet)
    return z_max


def connect_north_pins_to_spine(
    m: Module,
    router: WestSpineRouter,
    *,
    pins: list[tuple[Vec3, str, str]],
    z_turn_max: int,
    z_turn_min: int | None = None,
) -> int:
    """Turn North-exiting pins ``(pos, spine_net, mod_net)`` West into ``WestSpineRouter``.

    West-most pins turn first (largest ``z_turn``) so East-er pins pass North past them cleanly.
    Returns the smallest Z occupied.
    """
    ordered = sorted(pins, key=lambda item: item[0].x)
    cur_z_max = z_turn_max
    z_min = z_turn_max
    for pos, sp_net, mod_net in ordered:
        p_sp = router.add_source(
            sp_net,
            pos=Vec3(pos.x, pos.y, cur_z_max),
            mod_net=mod_net,
            z_min=z_turn_min,
            z_max=cur_z_max,
        )
        zt = p_sp.z
        cur_z_max = zt - 3
        z_min = min(z_min, zt)
        rnet = f"sp_{sp_net}"
        allow_pin(m, rnet, pos, mod_net)
        m.set_block((pos.x, pos.y - 1, pos.z - 1), _floor_for(pos.y), allow_shared_solid=True)
        m.set_block((pos.x, pos.y, pos.z - 1), Block.repeater(Direction.NORTH, delay=1), net=rnet)
        if zt <= pos.z - 2:
            route_scalar_z(m, x=pos.x, y=pos.y, z0=pos.z - 2, z1=zt, net=rnet)
        m.set_block((pos.x - 1, pos.y - 1, zt), _floor_for(pos.y), allow_shared_solid=True)
        m.set_block((pos.x - 1, pos.y, zt), Block.repeater(Direction.WEST, delay=1), net=rnet)
        if pos.x - 2 >= p_sp.x + 1:
            route_scalar_x(m, y=pos.y, z=zt, x0=pos.x - 2, x1=p_sp.x + 1, net=rnet)
    return z_min


def tap_south_bus_bits_west(
    m: Module,
    router: WestSpineRouter,
    *,
    width: int,
    tap_bits: list[int],
    x0: int = 0,
    y_bus: int,
    z_start: int,
    z_end: int,
    bus_nets: list[str],
    spine_prefix: str,
    pitch: int = 2,
) -> None:
    """Run a Southbound bus on ``y_bus`` from ``z_start..z_end`` while tapping ``tap_bits`` West on ``y_bus + 2``.

    Each tapped bit drives ``SOLID(x, y_bus, zt)`` (via ``REPEATER(SOUTH)`` at ``zt - 1``) with
    ``REPEATER(SOUTH)`` continuing South at ``zt + 1``, while ``DUST(x, y_bus + 1, zt)`` climbs West
    onto ``y_bus + 2`` cleanly above lower-index bus lines on ``y_bus``.
    """
    tap_z: dict[int, tuple[int, int]] = {}
    cur_z = z_start + 2
    for b in tap_bits:
        p_sp = router.add_source(
            f"{spine_prefix}_{b}",
            pos=Vec3(x0 + pitch * b, y_bus + 2, cur_z),
            mod_net=bus_nets[b],
            z_min=cur_z,
            z_max=z_end - 2,
        )
        tap_z[b] = (p_sp.z, p_sp.x)
        cur_z = p_sp.z + 3

    fl = _floor_for(y_bus)
    for i in range(width):
        x = x0 + pitch * i
        net = bus_nets[i]
        tz = tap_z[i][0] if i in tap_z else None
        dist = 0
        for z in range(z_start, z_end + 1):
            if tz is not None and z == tz:
                m.set_block((x, y_bus, z), Block.solid(), net=net)
                dist = 0
            elif tz is not None and z in (tz - 1, tz + 1):
                m.set_block((x, y_bus - 1, z), fl, allow_shared_solid=True)
                m.set_block((x, y_bus, z), Block.repeater(Direction.SOUTH, delay=1), net=net)
                dist = 0
            elif z == z_end or (z != z_start and dist >= 8):
                m.set_block((x, y_bus - 1, z), fl, allow_shared_solid=True)
                m.set_block((x, y_bus, z), Block.repeater(Direction.SOUTH, delay=1), net=net)
                dist = 0
            else:
                m.set_block((x, y_bus - 1, z), fl, allow_shared_solid=True)
                m.set_block((x, y_bus, z), Block.dust(), net=net)
                dist += 1

        if i in tap_z:
            zt, x_iface = tap_z[i]
            rnet = f"sp_{spine_prefix}_{i}"
            m.allow_net_coupling(net, rnet)
            m.set_block((x, y_bus + 1, zt), Block.dust(), net=rnet)
            m.set_block((x - 1, y_bus + 1, zt), Block.glass())
            m.set_block((x - 1, y_bus + 2, zt), Block.dust(), net=rnet)
            m.set_block((x - 2, y_bus + 1, zt), Block.glass())
            m.set_block((x - 2, y_bus + 2, zt), Block.repeater(Direction.WEST, delay=1), net=rnet)
            if x - 3 >= x_iface + 1:
                route_scalar_x(m, y=y_bus + 2, z=zt, x0=x - 3, x1=x_iface + 1, net=rnet)


__all__ = [
    "connect_north_pins_to_spine",
    "connect_south_pins_to_spine",
    "connect_spine_bus_to_south_pins",
    "connect_spine_to_east_pin",
    "route_scalar_x",
    "route_scalar_z",
    "tap_south_bus_bits_west",
]
