"""Stacked multi-deck GLASS return-lane routers for South and North floorplan sides."""

from __future__ import annotations

from rsceda.hdl.backplane import BackplaneRouter
from rsceda.hdl.floorplan_drops import allow_pin
from rsceda.hdl.module import Module
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def _support_for(y: int) -> Block:
    return Block.solid() if y <= 0 else Block.glass()


def route_stacked_return(
    m: Module,
    *,
    pins: list[tuple[Vec3, str, str]],
    z_turn_base: int,
    x_ret_start: int,
    bp: BackplaneRouter,
    y_drop_start_z: int | None = None,
    pitch: int = 2,
    num_decks: int = 4,
    z_bp: int = 0,
    use_free_x: bool = False,
) -> dict[str, int]:
    """Route South-facing module outputs across ``num_decks`` vertical GLASS decks back North to ``z_bp``."""
    ordered = sorted(pins, key=lambda item: item[0].x, reverse=True)
    eff_decks = 1 if len(ordered) <= 2 else max(1, num_decks)

    eff_z_base = z_turn_base
    for idx, (pos, _, _) in enumerate(ordered):
        y_deck = 2 * (idx % eff_decks)
        if pos.y < y_deck:
            need = pos.z + 4 + (y_deck - pos.y) + 1
            eff_z_base = max(eff_z_base, need)
        elif pos.y > y_deck:
            z_d = y_drop_start_z if y_drop_start_z is not None else (pos.z + 2)
            need = z_d + (pos.y - y_deck) + 2
            eff_z_base = max(eff_z_base, need)

    result: dict[str, int] = {}
    next_x = x_ret_start
    for idx, (pos, bp_name, src_net) in enumerate(ordered):
        band = idx // eff_decks
        deck = idx % eff_decks
        y_deck = 2 * deck
        z_turn = eff_z_base + pitch * band
        x_ret = bp.alloc_x_east(next_x) if use_free_x else bp.reserve_x(next_x)
        next_x = x_ret + pitch

        net = f"bp_{bp_name}"
        allow_pin(m, net, pos, src_net)
        ox, oy, oz = pos.x, pos.y, pos.z
        d_supp = _support_for(y_deck)

        if oy == y_deck:
            m.set_block((ox, oy - 1, oz + 1), d_supp, allow_shared_solid=True)
            m.set_block((ox, oy, oz + 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
            cur_z = oz + 2
            cur_dist = 0
        elif oy < y_deck:
            dy = y_deck - oy
            o_supp = _support_for(oy)
            m.set_block((ox, oy - 1, oz + 1), o_supp, allow_shared_solid=True)
            m.set_block((ox, oy, oz + 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
            for dz_flat in (2, 3, 4):
                m.set_block((ox, oy - 1, oz + dz_flat), o_supp, allow_shared_solid=True)
                m.set_block((ox, oy, oz + dz_flat), Block.dust(), net=net)
            for s in range(1, dy + 1):
                m.set_block((ox, oy + s - 1, oz + 4 + s), Block.glass())
                m.set_block((ox, oy + s, oz + 4 + s), Block.dust(), net=net)
            cur_z = oz + 5 + dy
            cur_dist = dy + 3
        else:
            dy = oy - y_deck
            z_drop = y_drop_start_z if y_drop_start_z is not None else (oz + 2)
            o_supp = _support_for(oy)
            m.set_block((ox, oy - 1, oz + 1), o_supp, allow_shared_solid=True)
            m.set_block((ox, oy, oz + 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
            if z_drop - 2 >= oz + 2:
                route_straight(
                    m,
                    (ox, oy, oz + 2),
                    Direction.SOUTH,
                    (z_drop - 2) - (oz + 2),
                    support=o_supp,
                    repeater_interval=10,
                    net=net,
                )
            if z_drop - 1 >= oz + 2:
                m.set_block((ox, oy - 1, z_drop - 1), o_supp, allow_shared_solid=True)
                m.set_block((ox, oy, z_drop - 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
            for s in range(dy):
                sy = oy - s
                sz = z_drop + s
                m.set_block((ox, sy - 1, sz), Block.solid(), net=net, allow_shared_solid=True)
                m.set_block((ox, sy, sz), Block.dust(), net=net)
            z_arr = z_drop + dy
            m.set_block((ox, y_deck - 1, z_arr), d_supp, allow_shared_solid=True)
            m.set_block((ox, y_deck, z_arr), Block.dust(), net=net)
            m.set_block((ox, y_deck - 1, z_arr + 1), d_supp, allow_shared_solid=True)
            m.set_block((ox, y_deck, z_arr + 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
            cur_z = z_arr + 2
            cur_dist = 0

        if z_turn >= cur_z:
            route_straight(
                m,
                (ox, y_deck, cur_z),
                Direction.SOUTH,
                z_turn - cur_z,
                support=d_supp,
                repeater_interval=10,
                dust_since_refresh=cur_dist,
                net=net,
            )

        if x_ret <= ox:
            raise ValueError(f"Return lane x_ret={x_ret} must be strictly East of pin ox={ox}")
        m.set_block((ox + 1, y_deck - 1, z_turn), d_supp, allow_shared_solid=True)
        m.set_block((ox + 1, y_deck, z_turn), Block.repeater(Direction.EAST, delay=1), net=net)
        if x_ret >= ox + 2:
            route_straight(
                m,
                (ox + 2, y_deck, z_turn),
                Direction.EAST,
                x_ret - (ox + 2),
                support=d_supp,
                repeater_interval=10,
                net=net,
            )

        m.set_block((x_ret, y_deck - 1, z_turn - 1), d_supp, allow_shared_solid=True)
        m.set_block((x_ret, y_deck, z_turn - 1), Block.repeater(Direction.NORTH, delay=1), net=net)
        if y_deck == 0:
            if z_turn - 2 >= z_bp + 1:
                route_straight(
                    m,
                    (x_ret, 0, z_turn - 2),
                    Direction.NORTH,
                    (z_turn - 2) - (z_bp + 1),
                    repeater_interval=10,
                    net=net,
                )
        else:
            for s in range(y_deck):
                sy = y_deck - s
                sz = z_turn - 2 - s
                m.set_block((x_ret, sy - 1, sz), Block.solid(), net=net, allow_shared_solid=True)
                m.set_block((x_ret, sy, sz), Block.dust(), net=net)
            z_zero = z_turn - 2 - y_deck
            m.set_block((x_ret, -1, z_zero), Block.solid(), allow_shared_solid=True)
            m.set_block((x_ret, 0, z_zero), Block.dust(), net=net)
            if z_zero - 1 >= z_bp + 1:
                m.set_block((x_ret, -1, z_zero - 1), Block.solid(), allow_shared_solid=True)
                m.set_block((x_ret, 0, z_zero - 1), Block.repeater(Direction.NORTH, delay=1), net=net)
                if z_zero - 2 >= z_bp + 1:
                    route_straight(
                        m,
                        (x_ret, 0, z_zero - 2),
                        Direction.NORTH,
                        (z_zero - 2) - (z_bp + 1),
                        repeater_interval=10,
                        net=net,
                    )
        result[bp_name] = x_ret

    return result


def route_stacked_north_return(
    m: Module,
    *,
    pins: list[tuple[Vec3, str, str]],
    z_turn_base: int,
    x_ret_start: int,
    bp: BackplaneRouter,
    z_bp: int,
    y_drop_start_z: int | None = None,
    pitch: int = 2,
    num_decks: int = 4,
    use_free_x: bool = True,
) -> tuple[dict[str, int], int]:
    """Route NORTH-facing module outputs across ``num_decks`` vertical GLASS decks back South to ``z_bp``.

    Returns ``(sources_dict, last_x_ret)``.
    """
    ordered = sorted(pins, key=lambda item: item[0].x, reverse=True)
    eff_decks = 1 if len(ordered) <= 2 else max(1, num_decks)

    eff_z_base = z_turn_base
    for idx, (pos, _, _) in enumerate(ordered):
        y_deck = 2 * (idx % eff_decks)
        if pos.y < y_deck:
            need = pos.z - 4 - (y_deck - pos.y) - 1
            eff_z_base = min(eff_z_base, need)
        elif pos.y > y_deck:
            z_d = y_drop_start_z if y_drop_start_z is not None else (pos.z - 2)
            need = z_d - (pos.y - y_deck) - 2
            eff_z_base = min(eff_z_base, need)

    result: dict[str, int] = {}
    next_x = x_ret_start
    last_x = x_ret_start

    for idx, (pos, bp_name, src_net) in enumerate(ordered):
        band = idx // eff_decks
        deck = idx % eff_decks
        y_deck = 2 * deck
        z_turn = eff_z_base - pitch * band
        x_ret = bp.alloc_x_east(next_x) if use_free_x else bp.reserve_x(next_x)
        next_x = x_ret + pitch
        last_x = x_ret

        net = f"bp_{bp_name}"
        allow_pin(m, net, pos, src_net)
        ox, oy, oz = pos.x, pos.y, pos.z
        d_supp = _support_for(y_deck)

        if oy == y_deck:
            m.set_block((ox, oy - 1, oz - 1), d_supp, allow_shared_solid=True)
            m.set_block((ox, oy, oz - 1), Block.repeater(Direction.NORTH, delay=1), net=net)
            cur_z = oz - 2
            cur_dist = 0
        elif oy < y_deck:
            dy = y_deck - oy
            o_supp = _support_for(oy)
            m.set_block((ox, oy - 1, oz - 1), o_supp, allow_shared_solid=True)
            m.set_block((ox, oy, oz - 1), Block.repeater(Direction.NORTH, delay=1), net=net)
            for dz_flat in (2, 3, 4):
                m.set_block((ox, oy - 1, oz - dz_flat), o_supp, allow_shared_solid=True)
                m.set_block((ox, oy, oz - dz_flat), Block.dust(), net=net)
            for s in range(1, dy + 1):
                m.set_block((ox, oy + s - 1, oz - 4 - s), Block.glass())
                m.set_block((ox, oy + s, oz - 4 - s), Block.dust(), net=net)
            cur_z = oz - 5 - dy
            cur_dist = dy + 3
        else:
            dy = oy - y_deck
            z_drop = y_drop_start_z if y_drop_start_z is not None else (oz - 2)
            o_supp = _support_for(oy)
            m.set_block((ox, oy - 1, oz - 1), o_supp, allow_shared_solid=True)
            m.set_block((ox, oy, oz - 1), Block.repeater(Direction.NORTH, delay=1), net=net)
            if oz - 2 >= z_drop + 2:
                route_straight(
                    m,
                    (ox, oy, oz - 2),
                    Direction.NORTH,
                    (oz - 2) - (z_drop + 2),
                    support=o_supp,
                    repeater_interval=10,
                    net=net,
                )
            if z_drop + 1 <= oz - 2:
                m.set_block((ox, oy - 1, z_drop + 1), o_supp, allow_shared_solid=True)
                m.set_block((ox, oy, z_drop + 1), Block.repeater(Direction.NORTH, delay=1), net=net)
            for s in range(dy):
                sy = oy - s
                sz = z_drop - s
                m.set_block((ox, sy - 1, sz), Block.solid(), net=net, allow_shared_solid=True)
                m.set_block((ox, sy, sz), Block.dust(), net=net)
            z_arr = z_drop - dy
            m.set_block((ox, y_deck - 1, z_arr), d_supp, allow_shared_solid=True)
            m.set_block((ox, y_deck, z_arr), Block.dust(), net=net)
            m.set_block((ox, y_deck - 1, z_arr - 1), d_supp, allow_shared_solid=True)
            m.set_block((ox, y_deck, z_arr - 1), Block.repeater(Direction.NORTH, delay=1), net=net)
            cur_z = z_arr - 2
            cur_dist = 0

        if cur_z >= z_turn:
            route_straight(
                m,
                (ox, y_deck, cur_z),
                Direction.NORTH,
                cur_z - z_turn,
                support=d_supp,
                repeater_interval=10,
                dust_since_refresh=cur_dist,
                net=net,
            )

        if x_ret <= ox:
            raise ValueError(f"North return x_ret={x_ret} must be strictly East of ox={ox}")
        m.set_block((ox + 1, y_deck - 1, z_turn), d_supp, allow_shared_solid=True)
        m.set_block((ox + 1, y_deck, z_turn), Block.repeater(Direction.EAST, delay=1), net=net)
        if x_ret >= ox + 2:
            route_straight(
                m,
                (ox + 2, y_deck, z_turn),
                Direction.EAST,
                x_ret - (ox + 2),
                support=d_supp,
                repeater_interval=10,
                net=net,
            )

        m.set_block((x_ret, y_deck - 1, z_turn + 1), d_supp, allow_shared_solid=True)
        m.set_block((x_ret, y_deck, z_turn + 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
        if y_deck == 0:
            if z_bp - 1 >= z_turn + 2:
                route_straight(
                    m,
                    (x_ret, 0, z_turn + 2),
                    Direction.SOUTH,
                    (z_bp - 1) - (z_turn + 2),
                    repeater_interval=10,
                    net=net,
                )
        else:
            for s in range(y_deck):
                sy = y_deck - s
                sz = z_turn + 2 + s
                m.set_block((x_ret, sy - 1, sz), Block.solid(), net=net, allow_shared_solid=True)
                m.set_block((x_ret, sy, sz), Block.dust(), net=net)
            z_zero = z_turn + 2 + y_deck
            m.set_block((x_ret, -1, z_zero), Block.solid(), allow_shared_solid=True)
            m.set_block((x_ret, 0, z_zero), Block.dust(), net=net)
            if z_bp - 1 >= z_zero + 1:
                m.set_block((x_ret, -1, z_zero + 1), Block.solid(), allow_shared_solid=True)
                m.set_block((x_ret, 0, z_zero + 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
                if z_bp - 1 >= z_zero + 2:
                    route_straight(
                        m,
                        (x_ret, 0, z_zero + 2),
                        Direction.SOUTH,
                        (z_bp - 1) - (z_zero + 2),
                        repeater_interval=10,
                        net=net,
                    )
        result[bp_name] = x_ret

    return result, last_x


__all__ = [
    "route_stacked_north_return",
    "route_stacked_return",
]
