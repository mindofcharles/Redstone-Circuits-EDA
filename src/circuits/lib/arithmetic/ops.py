"""Shared ALU opcodes and vertical Redstone torch-riser helpers."""

from __future__ import annotations

from enum import IntEnum

from rsceda.hdl.module import Module
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, BlockType, Direction, Vec3


class AluOp(IntEnum):
    """Four-bit ALU operation codes aligned with RISC-V RV32I {funct7[5], funct3}."""

    ADD = 0b0000
    SLL = 0b0001
    SLT = 0b0010
    SLTU = 0b0011
    XOR = 0b0100
    SRL = 0b0101
    OR = 0b0110
    AND = 0b0111
    SUB = 0b1000
    SRA = 0b1101


def _set_if_air(mod: Module, pos: Vec3 | tuple[int, int, int], block: Block) -> None:
    if mod.get_block(pos).kind is BlockType.AIR:
        mod.set_block(pos, block, allow_shared_solid=True)


def _build_torch_riser(
    mod: Module,
    *,
    x_in: int,
    y_start: int,
    z: int,
    target_ys: list[int],
    x_out: int,
    net: str,
    east_tap_ys: set[int] | None = None,
) -> dict[int, Vec3]:
    """Lift a signal vertically from ``(x_in, y_start, z)`` using a single-column torch tower.

    Every target y in ``target_ys`` must have ``(yt - y_start) % 4 == 0`` so all taps share
    the exact original (non-inverted) polarity.
    When ``east_tap_ys`` is provided, Eastward output leads are only built on those Y levels
    (avoiding unused dead-end stubs on West-only tap levels).
    """
    sorted_ys = sorted(set(target_ys))
    for yt in sorted_ys:
        if yt < y_start or (yt - y_start) % 4 != 0:
            raise ValueError(
                f"target y={yt} must be >= y_start={y_start} with (y - y_start) % 4 == 0"
            )
    if x_out < x_in + 5:
        raise ValueError("x_out must be at least x_in + 5")

    taps: dict[int, Vec3] = {}
    x_col = x_in + 2

    _set_if_air(mod, (x_in, y_start - 1, z), Block.solid())
    mod.set_block((x_in, y_start, z), Block.dust(), net=net)
    _set_if_air(mod, (x_in + 1, y_start - 1, z), Block.solid())
    mod.set_block(
        (x_in + 1, y_start, z),
        Block.repeater(Direction.EAST, delay=1),
        net=net,
    )
    mod.set_block((x_col, y_start, z), Block.solid(), net=net)

    max_y = sorted_ys[-1]
    for y_stage in range(y_start, max_y, 2):
        mod.set_block((x_col, y_stage + 1, z), Block.torch(Direction.DOWN), net=net)
        mod.set_block((x_col, y_stage + 2, z), Block.solid(), net=net)

    for yt in sorted_ys:
        if east_tap_ys is not None and yt not in east_tap_ys:
            taps[yt] = Vec3(x_col, yt, z)
            continue
        for x in range(x_col + 1, x_out + 1):
            _set_if_air(mod, (x, yt - 1, z), Block.glass())
            if x == x_col + 1:
                mod.set_block(
                    (x, yt, z),
                    Block.repeater(Direction.EAST, delay=1),
                    net=net,
                )
            else:
                mod.set_block((x, yt, z), Block.dust(), net=net)
        taps[yt] = Vec3(x_out, yt, z)

    return taps


def _lift_torch_single(
    mod: Module,
    *,
    src_pos: Vec3,
    src_net: str,
    tower_x: int,
    target_y: int,
    net: str,
) -> Vec3:
    """Route East from ``src_pos`` to ``tower_x`` and lift via a 4-multiple torch tower."""
    y0 = src_pos.y
    z = src_pos.z
    if (target_y - y0) % 4 != 0 or target_y < y0:
        raise ValueError(f"target_y={target_y} must satisfy (target_y - {y0}) % 4 == 0")
    if tower_x - 1 > src_pos.x + 1:
        mod.set_block((src_pos.x + 1, y0 - 1, z), Block.solid(), allow_shared_solid=True)
        mod.set_block((src_pos.x + 1, y0, z), Block.repeater(Direction.EAST, delay=1), net=net)
        if tower_x - 2 >= src_pos.x + 2:
            route_straight(
                mod,
                (src_pos.x + 2, y0, z),
                Direction.EAST,
                (tower_x - 2) - (src_pos.x + 2),
                repeater_interval=11,
                net=net,
            )
    mod.set_block((tower_x - 1, y0 - 1, z), Block.solid(), allow_shared_solid=True)
    mod.set_block((tower_x - 1, y0, z), Block.repeater(Direction.EAST, delay=1), net=net)
    mod.set_block((tower_x, y0, z), Block.solid(), net=net)
    mod.allow_net_coupling(src_net, net)
    for ys in range(y0, target_y, 2):
        mod.set_block((tower_x, ys + 1, z), Block.torch(Direction.DOWN), net=net)
        mod.set_block((tower_x, ys + 2, z), Block.solid(), net=net)
    return Vec3(tower_x, target_y, z)


def _build_vertical_torch_riser_clean(
    m: Module,
    *,
    x_in: int,
    y_start: int,
    z: int,
    target_ys: list[int],
    x_out: int,
    east_tap_ys: set[int] | None = None,
    net: str,
) -> None:
    """Build a 1x1 non-inverting vertical torch riser with zero dead-end East stubs.

    Raises ``net`` from ``(x_in, y_start, z)`` up the column ``x_tw = x_in + 2`` to
    ``max(target_ys)``, placing Eastward output leads only at heights in ``east_tap_ys``
    (defaults to all ``target_ys``).
    """
    if not target_ys:
        raise ValueError("target_ys must be non-empty")
    y_max = max(target_ys)
    for yt in target_ys:
        if yt < y_start or (yt - y_start) % 4 != 0:
            raise ValueError(f"target_y={yt} must be y_start + 4*k (y_start={y_start})")

    x_tw = x_in + 2
    m.set_block((x_in, y_start - 1, z), Block.solid(), allow_shared_solid=True)
    m.set_block((x_in, y_start, z), Block.dust(), net=net)
    m.set_block((x_in + 1, y_start - 1, z), Block.solid(), allow_shared_solid=True)
    m.set_block((x_in + 1, y_start, z), Block.repeater(Direction.EAST, delay=1), net=net)
    m.set_block((x_tw, y_start - 1, z), Block.solid(), allow_shared_solid=True)
    m.set_block((x_tw, y_start, z), Block.solid(), net=net)

    for ys in range(y_start, y_max, 2):
        m.set_block((x_tw, ys + 1, z), Block.torch(Direction.DOWN), net=net)
        m.set_block((x_tw, ys + 2, z), Block.solid(), net=net)

    east_set = set(target_ys) if east_tap_ys is None else east_tap_ys
    for yt in sorted(east_set):
        sup = Block.solid() if yt == 1 else Block.glass()
        m.set_block((x_tw + 1, yt - 1, z), sup, allow_shared_solid=True)
        m.set_block((x_tw + 1, yt, z), Block.repeater(Direction.EAST, delay=1), net=net)
        for x in range(x_tw + 2, x_out + 1):
            m.set_block((x, yt - 1, z), sup, allow_shared_solid=True)
            m.set_block((x, yt, z), Block.dust(), net=net)
