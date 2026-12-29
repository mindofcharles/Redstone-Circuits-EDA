"""Compact vertical wired-OR merge shafts for 3D multi-deck memory arrays."""

from __future__ import annotations

from rsceda.hdl.module import Module
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def build_horizontal_switchback_shaft(
    m: Module,
    *,
    x_hi: int,
    num_decks: int,
    y_step: int,
    y_port_off: int,
    z_bus_end: int,
    z0: int,
    z_final_out: int,
    bus_prefix: str,
    out_net: str,
) -> Vec3:
    """Merge ``num_decks`` South-facing bitlines using a 4-deep horizontal-X switchback shaft.

    For each deck ``d`` from ``num_decks - 1`` down to ``1``, signal steps West along
    ``z = z0`` (dropping ``y_step // 2``), refreshes South at ``x_lo``, steps East along
    ``z = z0 + 2`` (dropping the remainder of ``y_step``), and feeds deck ``d - 1`` via
    a North repeater at ``(x_hi, y_lo, z0 + 1)`` (except ``d = 1 -> 0``, which merges
    directly into the South exit at ``z = z0 + 2``).
    """
    y_exit = y_port_off
    drop_w = y_step // 2
    drop_e = y_step - drop_w
    x_lo = x_hi - max(drop_w, drop_e)

    # 1. Route every deck d from z_bus_end + 1 straight South to its entry repeater.
    for d in range(num_decks):
        yd = d * y_step + y_port_off
        d_net = f"{bus_prefix}_d{d}"
        supp = Block.solid() if yd == 1 else Block.glass()
        m.allow_net_coupling(d_net, out_net)
        # Bottom deck (d = 0) merges at z0 + 2 (repeater at z0 + 1); upper decks at z0 (repeater at z0 - 1).
        z_rep = (z0 + 1) if d == 0 else (z0 - 1)
        if z_rep - 1 >= z_bus_end + 1:
            route_straight(
                m,
                (x_hi, yd, z_bus_end + 1),
                Direction.SOUTH,
                (z_rep - 1) - (z_bus_end + 1),
                support=supp,
                repeater_interval=10,
                dust_since_refresh=10,
                net=d_net,
            )
        m.set_block((x_hi, yd - 1, z_rep), supp, allow_shared_solid=True)
        m.set_block((x_hi, yd, z_rep), Block.repeater(Direction.SOUTH, delay=1), net=d_net)

    # 2. Build switchback drop periods for d = num_decks - 1 down to 1.
    for d in range(num_decks - 1, 0, -1):
        y_hi = d * y_step + y_port_off
        y_mid = y_hi - drop_w
        y_lo = y_hi - y_step

        # North row (z0): West-bound descent from (x_hi, y_hi) to (x_hi - drop_w, y_mid).
        for k in range(drop_w + 1):
            xk = x_hi - k
            yk = y_hi - k
            m.set_block((xk, yk - 1, z0), Block.solid(), net=out_net, allow_shared_solid=True)
            m.set_block((xk, yk, z0), Block.dust(), net=out_net)
        # Flat connector West to x_lo if drop_e > drop_w.
        for xk in range(x_hi - drop_w - 1, x_lo - 1, -1):
            m.set_block((xk, y_mid - 1, z0), Block.glass())
            m.set_block((xk, y_mid, z0), Block.dust(), net=out_net)

        # West turnaround repeater facing SOUTH at (x_lo, y_mid, z0 + 1).
        m.set_block((x_lo, y_mid - 1, z0 + 1), Block.glass())
        m.set_block((x_lo, y_mid, z0 + 1), Block.repeater(Direction.SOUTH, delay=1), net=out_net)

        # South row (z0 + 2): East-bound descent from (x_lo, y_mid) to (x_lo + drop_e, y_lo).
        for k in range(drop_e + 1):
            xk = x_lo + k
            yk = y_mid - k
            m.set_block((xk, yk - 1, z0 + 2), Block.solid(), net=out_net, allow_shared_solid=True)
            m.set_block((xk, yk, z0 + 2), Block.dust(), net=out_net)
        for xk in range(x_lo + drop_e + 1, x_hi + 1):
            m.set_block((xk, y_lo - 1, z0 + 2), Block.glass())
            m.set_block((xk, y_lo, z0 + 2), Block.dust(), net=out_net)

        # East turnaround repeater facing NORTH back into deck d - 1 at z0 (for d > 1).
        if d > 1:
            m.set_block((x_hi, y_lo - 1, z0 + 1), Block.glass())
            m.set_block((x_hi, y_lo, z0 + 1), Block.repeater(Direction.NORTH, delay=1), net=out_net)

    # 3. South exit from (x_hi, y_exit, z0 + 2) to z_final_out.
    exit_supp = Block.solid() if y_exit == 1 else Block.glass()
    m.set_block((x_hi, y_exit - 1, z0 + 3), exit_supp, allow_shared_solid=True)
    m.set_block((x_hi, y_exit, z0 + 3), Block.repeater(Direction.SOUTH, delay=1), net=out_net)
    if z_final_out >= z0 + 4:
        route_straight(
            m,
            (x_hi, y_exit, z0 + 4),
            Direction.SOUTH,
            z_final_out - (z0 + 4),
            support=exit_supp,
            repeater_interval=10,
            dust_since_refresh=0,
            net=out_net,
        )
    return Vec3(x_hi, y_exit, z_final_out)


def build_inline_staircase_merge(
    m: Module,
    *,
    x_col: int,
    num_decks: int,
    y_step: int,
    y_exit: int,
    z_bit_end: int,
    deck_net_fn,
    out_net: str,
) -> Vec3:
    """Merge ``num_decks`` South-facing bitlines down a 1-wide inline staircase to ``y_exit``."""
    y_top = (num_decks - 1) * y_step + y_exit
    landing_ys = set(range(y_exit + 10, y_top, 11))
    stair_z_by_y: dict[int, int] = {}
    cz = z_bit_end + 2
    for y in range(y_top, y_exit - 1, -1):
        stair_z_by_y[y] = cz
        cz += 3 if y in landing_ys else 1
    z_out = stair_z_by_y[y_exit] + 2

    for y in range(y_top, y_exit - 1, -1):
        sz = stair_z_by_y[y]
        if y in landing_ys:
            m.set_block((x_col, y - 1, sz), Block.solid(), net=out_net, allow_shared_solid=True)
            m.set_block((x_col, y, sz), Block.dust(), net=out_net)
            m.set_block((x_col, y - 1, sz + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x_col, y, sz + 1), Block.repeater(Direction.SOUTH, delay=1), net=out_net)
            m.set_block((x_col, y - 1, sz + 2), Block.solid(), net=out_net, allow_shared_solid=True)
            m.set_block((x_col, y, sz + 2), Block.dust(), net=out_net)
        else:
            m.set_block((x_col, y - 1, sz), Block.solid(), net=out_net, allow_shared_solid=True)
            m.set_block((x_col, y, sz), Block.dust(), net=out_net)

    for d in range(num_decks):
        yd = d * y_step + y_exit
        d_net = deck_net_fn(d)
        supp = Block.solid() if yd == y_exit else Block.glass()
        m.allow_net_coupling(d_net, out_net)
        z_rep = stair_z_by_y[yd] - 1 if d == num_decks - 1 else stair_z_by_y[yd + 1] - 1
        if z_rep - 1 >= z_bit_end + 1:
            route_straight(
                m,
                (x_col, yd, z_bit_end + 1),
                Direction.SOUTH,
                (z_rep - 1) - (z_bit_end + 1),
                support=supp,
                repeater_interval=10,
                dust_since_refresh=10,
                net=d_net,
            )
        m.set_block((x_col, yd - 1, z_rep), supp, allow_shared_solid=True)
        m.set_block((x_col, yd, z_rep), Block.repeater(Direction.SOUTH, delay=1), net=d_net)

    exit_supp = Block.solid() if y_exit <= 1 else Block.glass()
    m.set_block((x_col, y_exit - 1, z_out - 1), exit_supp, allow_shared_solid=True)
    m.set_block((x_col, y_exit, z_out - 1), Block.repeater(Direction.SOUTH, delay=1), net=out_net)
    m.set_block((x_col, y_exit - 1, z_out), exit_supp, allow_shared_solid=True)
    m.set_block((x_col, y_exit, z_out), Block.dust(), net=out_net)
    return Vec3(x_col, y_exit, z_out)
