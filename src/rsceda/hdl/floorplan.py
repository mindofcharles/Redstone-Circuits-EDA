"""Macro-level 3D floorplan placement and planar return-lane routing primitives."""

from __future__ import annotations

from rsceda.hdl.backplane import BackplaneRouter
from rsceda.hdl.floorplan_drops import (
    allow_pin,
    climb_south_high_input,
    descent_plan,
    drop_and_turn_south_input,
    drop_side_input_along_x,
    drop_side_input_along_z,
    drop_south_input,
    place_descent_along_z,
)
from rsceda.hdl.floorplan_north import (
    OverpassJogAllocator,
    alloc_north_module_pins,
    drop_north_input,
    drop_north_side_input_along_z,
    find_low_congestion_x,
    place_descent_north_along_z,
    place_in_north_slot,
)
from rsceda.hdl.floorplan_returns import (
    route_stacked_north_return,
    route_stacked_return,
)
from rsceda.hdl.module import Module, PlacedInstance
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def place_in_slot(
    m: Module,
    sub: Module,
    *,
    slot_x: int,
    target_min_z: int,
    rot_cw: int = 0,
    name: str,
) -> tuple[PlacedInstance, Vec3, Vec3]:
    """Place ``sub`` (optionally rotated) so its world min_x == slot_x and min_z == target_min_z."""
    tmp = Module("_tmp")
    tmp.place(sub, at=(0, 0, 0), rot_cw=rot_cw, name="u")
    bounds = tmp.bounds()
    assert bounds is not None
    lo, hi = bounds
    ox = slot_x - lo.x
    oz = target_min_z - lo.z
    inst = m.place(sub, at=(ox, 0, oz), rot_cw=rot_cw, name=name)
    w_lo = Vec3(lo.x + ox, lo.y, lo.z + oz)
    w_hi = Vec3(hi.x + ox, hi.y, hi.z + oz)
    return inst, w_lo, w_hi


def route_planar_l_return(
    m: Module,
    *,
    pins: list[tuple[Vec3, str, str]],
    z_turn_base: int,
    x_ret_start: int,
    bp: BackplaneRouter,
    y_drop_start_z: int | None = None,
    pitch: int = 2,
) -> dict[str, int]:
    """Route South-facing module outputs down to y=0, East in planar L-bends, and North to z=0."""
    ordered = sorted(pins, key=lambda item: item[0].x, reverse=True)
    result: dict[str, int] = {}

    for idx, (pos, bp_name, src_net) in enumerate(ordered):
        x_ret = bp.reserve_x(x_ret_start + pitch * idx)
        z_turn = z_turn_base + pitch * idx
        net = f"bp_{bp_name}"
        allow_pin(m, net, pos, src_net)

        ox, oy, oz = pos.x, pos.y, pos.z
        if oy == 0:
            m.set_block((ox, -1, oz + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((ox, 0, oz + 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
            cur_z = oz + 2
            cur_dist = 0
        elif oy == 1:
            m.set_block((ox, 0, oz + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((ox, 1, oz + 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
            m.set_block((ox, 0, oz + 2), Block.solid(), net=net, allow_shared_solid=True)
            m.set_block((ox, 1, oz + 2), Block.dust(), net=net)
            m.set_block((ox, -1, oz + 3), Block.solid(), allow_shared_solid=True)
            m.set_block((ox, 0, oz + 3), Block.dust(), net=net)
            cur_z = oz + 4
            cur_dist = 2
        else:
            z_drop = y_drop_start_z if y_drop_start_z is not None else (oz + 2)
            m.set_block((ox, oy - 1, oz + 1), Block.glass())
            m.set_block((ox, oy, oz + 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
            if z_drop - 2 >= oz + 2:
                route_straight(
                    m,
                    (ox, oy, oz + 2),
                    Direction.SOUTH,
                    (z_drop - 2) - (oz + 2),
                    support=Block.glass(),
                    repeater_interval=10,
                    net=net,
                )
            m.set_block((ox, oy - 1, z_drop - 1), Block.glass())
            m.set_block((ox, oy, z_drop - 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
            for s in range(oy):
                sy = oy - s
                sz = z_drop + s
                m.set_block((ox, sy - 1, sz), Block.solid(), net=net, allow_shared_solid=True)
                m.set_block((ox, sy, sz), Block.dust(), net=net)
            z_zero = z_drop + oy
            m.set_block((ox, -1, z_zero), Block.solid(), allow_shared_solid=True)
            m.set_block((ox, 0, z_zero), Block.dust(), net=net)
            m.set_block((ox, -1, z_zero + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((ox, 0, z_zero + 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
            cur_z = z_zero + 2
            cur_dist = 0

        if z_turn >= cur_z:
            res_s = route_straight(
                m,
                (ox, 0, cur_z),
                Direction.SOUTH,
                z_turn - cur_z,
                repeater_interval=10,
                dust_since_refresh=cur_dist,
                net=net,
            )
            cur_dist = res_s.dust_since_refresh

        if x_ret > ox:
            m.set_block((ox + 1, -1, z_turn), Block.solid(), allow_shared_solid=True)
            m.set_block((ox + 1, 0, z_turn), Block.repeater(Direction.EAST, delay=1), net=net)
            if x_ret >= ox + 2:
                res_e = route_straight(
                    m,
                    (ox + 2, 0, z_turn),
                    Direction.EAST,
                    x_ret - (ox + 2),
                    repeater_interval=10,
                    net=net,
                )
                cur_dist = res_e.dust_since_refresh
        else:
            raise ValueError(f"Return lane x_ret={x_ret} must be strictly East of pin ox={ox}")

        m.set_block((x_ret, -1, z_turn - 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x_ret, 0, z_turn - 1), Block.repeater(Direction.NORTH, delay=1), net=net)
        if z_turn - 2 >= 1:
            route_straight(
                m,
                (x_ret, 0, z_turn - 2),
                Direction.NORTH,
                (z_turn - 2) - 1,
                repeater_interval=10,
                net=net,
            )

        result[bp_name] = x_ret

    return result


__all__ = [
    "OverpassJogAllocator",
    "alloc_north_module_pins",
    "allow_pin",
    "climb_south_high_input",
    "descent_plan",
    "drop_and_turn_south_input",
    "drop_north_input",
    "drop_north_side_input_along_z",
    "drop_side_input_along_x",
    "drop_side_input_along_z",
    "drop_south_input",
    "find_low_congestion_x",
    "place_descent_along_z",
    "place_descent_north_along_z",
    "place_in_north_slot",
    "place_in_slot",
    "route_planar_l_return",
    "route_stacked_north_return",
    "route_stacked_return",
]
