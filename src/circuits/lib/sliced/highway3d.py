"""3D bit-sliced multi-lane vertical highway and bus T-split primitives for v2 CPUs."""

from __future__ import annotations

from circuits.lib.sliced.bus3d import (
    place_bus_down_shaft,
    place_bus_run_z,
    place_bus_shift_x,
    place_bus_up_shaft,
)
from rsceda.hdl.module import Module
from rsceda.sim.types import Block, Direction


def _floor_for(y: int) -> Block:
    return Block.solid() if y <= 0 else Block.glass()


def place_bus_t_up(
    m: Module,
    *,
    width: int,
    x0: int = 0,
    z: int,
    y_bot: int,
    y_top: int,
    nets: list[str],
    pitch: int = 2,
    exit_dir: Direction = Direction.SOUTH,
) -> None:
    """Split a Southbound bus at ``(x0 + pitch*i, y_bot, z)`` straight South AND up to ``y_top``.

    Places ``REPEATER(SOUTH)`` at ``z - 1``, the ``1x1`` up-shaft at ``z``, and a straight-through
    ``REPEATER(SOUTH)`` at ``(x, y_bot, z + 1)`` continuing South on ``y_bot``.
    """
    place_bus_up_shaft(
        m,
        width=width,
        x0=x0,
        z=z,
        y_bot=y_bot,
        y_top=y_top,
        nets=nets,
        pitch=pitch,
        entry_dir=Direction.SOUTH,
        exit_dir=exit_dir,
    )
    fl = _floor_for(y_bot)
    for i in range(width):
        x = x0 + pitch * i
        m.set_block((x, y_bot - 1, z + 1), fl, allow_shared_solid=True)
        m.set_block((x, y_bot, z + 1), Block.repeater(Direction.SOUTH, delay=1), net=nets[i])


def place_bus_t_down(
    m: Module,
    *,
    width: int,
    x0: int = 0,
    z: int,
    y: int,
    y_bot: int,
    nets: list[str],
    pitch: int = 2,
    exit_dir: Direction = Direction.SOUTH,
) -> int:
    """Split a Southbound bus at ``(x0 + pitch*i, y, z)`` down to ``y_bot`` AND straight South on ``y``.

    Uses ``z - 1`` (entry repeater), ``z .. z + 1`` (down-shaft), and a ``+2 Y`` glass over-bridge
    returning to ``(x, y, z + 6)`` (with ``REPEATER(SOUTH)`` at ``z + 6``).
    Returns ``z + 6``.
    """
    place_bus_down_shaft(
        m,
        width=width,
        x0=x0,
        z=z,
        y_top=y,
        y_bot=y_bot,
        nets=nets,
        pitch=pitch,
        entry_dir=Direction.SOUTH,
        exit_dir=exit_dir,
    )
    fl = _floor_for(y)
    for i in range(width):
        x = x0 + pitch * i
        net = nets[i]
        m.set_block((x, y + 1, z), Block.dust(), net=net)
        m.set_block((x, y + 1, z + 1), Block.glass())
        m.set_block((x, y + 2, z + 1), Block.dust(), net=net)
        m.set_block((x, y + 1, z + 2), Block.glass())
        m.set_block((x, y + 2, z + 2), Block.repeater(Direction.SOUTH, delay=1), net=net)
        m.set_block((x, y + 1, z + 3), Block.solid(), net=net)
        m.set_block((x, y + 2, z + 3), Block.dust(), net=net)
        m.set_block((x, y, z + 4), Block.solid(), net=net)
        m.set_block((x, y + 1, z + 4), Block.dust(), net=net)
        m.set_block((x, y - 1, z + 5), fl, allow_shared_solid=True)
        m.set_block((x, y, z + 5), Block.dust(), net=net)
        m.set_block((x, y - 1, z + 6), fl, allow_shared_solid=True)
        m.set_block((x, y, z + 6), Block.repeater(Direction.SOUTH, delay=1), net=net)
    return z + 6


def tap_up_shaft_z(
    m: Module,
    *,
    width: int,
    x0: int = 0,
    z: int,
    y: int,
    nets: list[str],
    pitch: int = 2,
    exit_dir: Direction = Direction.SOUTH,
) -> None:
    """Tap an existing ``1x1`` up-shaft at intermediate height ``y`` (same polarity as ``y_bot``)."""
    dz = 1 if exit_dir is Direction.SOUTH else -1
    fl = _floor_for(y)
    for i in range(width):
        x = x0 + pitch * i
        m.set_block((x, y - 1, z + dz), fl, allow_shared_solid=True)
        m.set_block((x, y, z + dz), Block.repeater(exit_dir, delay=1), net=nets[i])


def place_bus_down_from_northbound(
    m: Module,
    *,
    width: int,
    x0: int,
    z_dn: int,
    y_top: int,
    y_bot: int,
    nets: list[str],
    pitch: int = 2,
) -> None:
    """Drop a Northbound bus arriving at ``(x, y_top, z_dn + 2)`` down to ``y_bot`` exiting SOUTH.

    Mirrored ``1x2`` downward torch ladder occupying ``z_dn .. z_dn + 1`` vertically, with
    entry ``REPEATER(NORTH)`` at ``(x, y_top, z_dn + 2)`` and exit ``REPEATER(SOUTH)`` at
    ``(x, y_bot, z_dn + 2)``.
    """
    if y_top < y_bot or (y_top - y_bot) % 4 != 0:
        raise ValueError(f"y_top={y_top} must be y_bot={y_bot} + 4*k")
    fl_top = _floor_for(y_top)
    fl_bot = _floor_for(y_bot)

    for i in range(width):
        x = x0 + pitch * i
        net = nets[i]
        inv_net = f"{net}_ndn_inv"
        m.allow_net_coupling(net, inv_net)

        m.set_block((x, y_top - 1, z_dn + 2), fl_top, allow_shared_solid=True)
        m.set_block((x, y_top, z_dn + 2), Block.repeater(Direction.NORTH, delay=1), net=net)
        m.set_block((x, y_top, z_dn + 1), Block.solid(), net=net)

        for ys in range(y_top, y_bot, -4):
            m.set_block((x, ys, z_dn), Block.torch(Direction.SOUTH), net=inv_net)
            m.set_block((x, ys - 1, z_dn), Block.dust(), net=inv_net)
            m.set_block((x, ys - 2, z_dn), Block.solid(), net=inv_net)
            m.set_block((x, ys - 2, z_dn + 1), Block.torch(Direction.NORTH), net=net)
            m.set_block((x, ys - 3, z_dn + 1), Block.dust(), net=net)
            m.set_block((x, ys - 4, z_dn + 1), Block.solid(), net=net)

        m.set_block((x, y_bot - 1, z_dn + 2), fl_bot, allow_shared_solid=True)
        m.set_block((x, y_bot, z_dn + 2), Block.repeater(Direction.SOUTH, delay=1), net=net)


def place_bus_u_turn_west(
    m: Module,
    *,
    width: int,
    x_src: int,
    x_dst: int,
    y: int,
    z_north: int,
    z_south: int,
    nets: list[str],
    pitch: int = 2,
) -> None:
    """Bit-order-preserving 180-degree U-turn: Northbound ``x_src`` -> West on ``y + 2`` -> Southbound ``x_dst``.

    Requires ``z_south >= z_north + 2 * (width - 1) + 3`` and ``x_src > x_dst``.
    """
    fl = _floor_for(y)
    for i in range(width):
        xs = x_src + pitch * i
        xd = x_dst + pitch * i
        zt = z_north + 2 * i
        net = nets[i]

        if z_south >= zt + 2:
            dist = 0
            for z in range(z_south, zt + 1, -1):
                m.set_block((xs, y - 1, z), fl, allow_shared_solid=True)
                if z == z_south or (z != zt + 2 and dist >= 9):
                    m.set_block((xs, y, z), Block.repeater(Direction.NORTH, delay=1), net=net)
                    dist = 0
                else:
                    m.set_block((xs, y, z), Block.dust(), net=net)
                    dist += 1
        m.set_block((xs, y, zt + 1), Block.glass())
        m.set_block((xs, y + 1, zt + 1), Block.dust(), net=net)
        m.set_block((xs, y + 1, zt), Block.glass())
        m.set_block((xs, y + 2, zt), Block.dust(), net=net)

        for x in range(xs - 1, xd - 1, -1):
            is_end = x == xd
            m.set_block(
                (x, y + 1, zt),
                Block.solid() if is_end else Block.glass(),
                net=net if is_end else None,
                allow_shared_solid=True,
            )
            if not is_end and (x - xd) % 2 == 0:
                m.set_block((x, y + 2, zt), Block.repeater(Direction.WEST, delay=1), net=net)
            else:
                m.set_block((x, y + 2, zt), Block.dust(), net=net)

        m.set_block((xd, y, zt + 1), Block.solid(), net=net)
        m.set_block((xd, y + 1, zt + 1), Block.dust(), net=net)
        m.set_block((xd, y - 1, zt + 2), fl, allow_shared_solid=True)
        m.set_block((xd, y, zt + 2), Block.dust(), net=net)
        if z_south >= zt + 3:
            dist = 0
            for z in range(zt + 3, z_south + 1):
                m.set_block((xd, y - 1, z), fl, allow_shared_solid=True)
                if z == zt + 3 or z == z_south or dist >= 8:
                    m.set_block((xd, y, z), Block.repeater(Direction.SOUTH, delay=1), net=net)
                    dist = 0
                else:
                    m.set_block((xd, y, z), Block.dust(), net=net)
                    dist += 1


def wire_highway_lane(
    m: Module,
    *,
    width: int,
    lane_x: int,
    center_x: int = 0,
    specs: list[tuple[list[str], int, int, int, bool, int, bool, int]],
    z_up_base: int,
    z_dn_base: int,
    z_shift_south: int,
    z_shift_north: int,
) -> None:
    """Wire one monotone vertical highway lane (South bank -> Top plenum -> North bank -> target).

    Each entry in ``specs`` is:
    ``(nets, y_src, y_pl, y_dst, shift_south, z_src_done, shift_north, z_target)``.
    """
    for idx, (nets, y_src, y_pl, y_dst, shift_south, z_src_done, shift_north, z_target) in enumerate(specs):
        z_up = z_up_base + 3 * idx
        z_dn = z_dn_base - 4 * idx

        if shift_south and lane_x != center_x:
            if z_shift_south - 1 >= z_src_done + 1:
                place_bus_run_z(
                    m, width=width, x0=center_x, y=y_src, z0=z_src_done + 1, z1=z_shift_south - 1, nets=nets
                )
            z_after = place_bus_shift_x(
                m,
                width=width,
                x0=center_x,
                x1=lane_x,
                y=y_src,
                z_start=z_shift_south,
                nets=nets,
                z_dir=Direction.SOUTH,
            )
            if z_up - 2 >= z_after + 1:
                place_bus_run_z(m, width=width, x0=lane_x, y=y_src, z0=z_after + 1, z1=z_up - 2, nets=nets)
        else:
            if z_up - 2 >= z_src_done + 1:
                place_bus_run_z(m, width=width, x0=lane_x, y=y_src, z0=z_src_done + 1, z1=z_up - 2, nets=nets)

        place_bus_up_shaft(
            m,
            width=width,
            x0=lane_x,
            z=z_up,
            y_bot=y_src,
            y_top=y_pl,
            nets=nets,
            entry_dir=Direction.SOUTH,
            exit_dir=Direction.NORTH,
        )

        place_bus_run_z(m, width=width, x0=lane_x, y=y_pl, z0=z_up - 2, z1=z_dn + 3, nets=nets)
        place_bus_down_from_northbound(
            m, width=width, x0=lane_x, z_dn=z_dn, y_top=y_pl, y_bot=y_dst, nets=nets
        )

        if shift_north and lane_x != center_x:
            if z_shift_north - 1 >= z_dn + 3:
                place_bus_run_z(
                    m, width=width, x0=lane_x, y=y_dst, z0=z_dn + 3, z1=z_shift_north - 1, nets=nets
                )
            z_after_n = place_bus_shift_x(
                m,
                width=width,
                x0=lane_x,
                x1=center_x,
                y=y_dst,
                z_start=z_shift_north,
                nets=nets,
                z_dir=Direction.SOUTH,
            )
            if z_target - 1 >= z_after_n + 1:
                place_bus_run_z(m, width=width, x0=center_x, y=y_dst, z0=z_after_n + 1, z1=z_target - 1, nets=nets)
        else:
            if z_target - 1 >= z_dn + 3:
                place_bus_run_z(m, width=width, x0=lane_x, y=y_dst, z0=z_dn + 3, z1=z_target - 1, nets=nets)


__all__ = [
    "place_bus_down_from_northbound",
    "place_bus_t_down",
    "place_bus_t_up",
    "place_bus_u_turn_west",
    "tap_up_shaft_z",
    "wire_highway_lane",
]
