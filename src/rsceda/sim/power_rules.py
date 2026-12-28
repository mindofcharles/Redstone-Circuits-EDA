"""Voxel-level combinational power evaluation rules for the reference simulator."""

from __future__ import annotations

from dataclasses import dataclass

from rsceda.sim.types import (
    ALL_DIRECTIONS,
    HORIZONTAL_DIRECTIONS,
    Block,
    BlockType,
    ComparatorMode,
    Direction,
    Vec3,
    WireSide,
)
from rsceda.sim.world import World


@dataclass(frozen=True)
class CombinationalPowerField:
    """Instantaneous Redstone power fields recomputed after any component state change."""

    strong: dict[Vec3, int]
    dust: dict[Vec3, int]
    weak: dict[Vec3, int]
    total: dict[Vec3, int]


def compute_combinational_power(
    world: World,
    *,
    dust_connections: dict[Vec3, dict[Direction, WireSide]],
    dust_targets: dict[Vec3, list[Vec3]],
    torch_lit: dict[Vec3, bool],
    repeater_powered: dict[Vec3, bool],
    comparator_output: dict[Vec3, int],
    lever_powered: dict[Vec3, bool],
    button_powered: dict[Vec3, bool],
) -> CombinationalPowerField:
    """Evaluate strong power, dust BFS power, weak power, and total conductor power."""
    strong: dict[Vec3, int] = {}

    def add_strong(target: Vec3, power: int) -> None:
        if power <= 0:
            return
        if world.get_block(target).is_conductor:
            if power > strong.get(target, 0):
                strong[target] = power

    # Stage 1: strong power on conductors.
    for pos, block in world.iter_blocks():
        kind = block.kind
        if kind is BlockType.REPEATER:
            if repeater_powered[pos]:
                assert block.facing is not None
                add_strong(pos.offset(block.facing), 15)
        elif kind is BlockType.COMPARATOR:
            out = comparator_output[pos]
            if out > 0:
                assert block.facing is not None
                add_strong(pos.offset(block.facing), out)
        elif kind is BlockType.TORCH:
            if torch_lit[pos]:
                add_strong(pos.up(), 15)
        elif kind is BlockType.LEVER:
            if lever_powered[pos]:
                assert block.attached is not None
                add_strong(pos.offset(block.attached), 15)
        elif kind is BlockType.BUTTON:
            if button_powered[pos]:
                assert block.attached is not None
                add_strong(pos.offset(block.attached), 15)

    # Stage 2: dust power via multi-source bucketed BFS from direct injections.
    dust_power: dict[Vec3, int] = {pos: 0 for pos in dust_connections}
    buckets: list[list[Vec3]] = [[] for _ in range(16)]

    for pos in dust_connections:
        direct = 0
        for direction in ALL_DIRECTIONS:
            n_pos = pos.offset(direction)
            n_block = world.get_block(n_pos)
            sig = 0
            if n_block.is_conductor:
                sig = strong.get(n_pos, 0)
            elif n_block.kind is BlockType.REDSTONE_BLOCK:
                sig = 15
            elif n_block.kind is BlockType.TORCH:
                if torch_lit[n_pos] and n_block.attached is not direction.opposite:
                    sig = 15
            elif n_block.kind is BlockType.LEVER:
                if lever_powered[n_pos]:
                    sig = 15
            elif n_block.kind is BlockType.BUTTON:
                if button_powered[n_pos]:
                    sig = 15
            elif n_block.kind is BlockType.REPEATER:
                if repeater_powered[n_pos] and n_block.facing is direction.opposite:
                    sig = 15
            elif n_block.kind is BlockType.COMPARATOR:
                if n_block.facing is direction.opposite:
                    sig = comparator_output[n_pos]
            if sig > direct:
                direct = sig
        if direct > 0:
            dust_power[pos] = direct
            buckets[direct].append(pos)

    for level in range(15, 1, -1):
        next_level = level - 1
        for pos in buckets[level]:
            if dust_power[pos] != level:
                continue
            for target in dust_targets[pos]:
                if next_level > dust_power[target]:
                    dust_power[target] = next_level
                    buckets[next_level].append(target)

    # Stage 3: weak power and total power on conductors.
    weak: dict[Vec3, int] = {}

    def add_weak(target: Vec3, power: int) -> None:
        if power <= 0:
            return
        if world.get_block(target).is_conductor:
            if power > weak.get(target, 0):
                weak[target] = power

    for pos, power in dust_power.items():
        if power <= 0:
            continue
        add_weak(pos.down(), power)
        conns = dust_connections[pos]
        for direction in HORIZONTAL_DIRECTIONS:
            if conns[direction] is not WireSide.NONE:
                add_weak(pos.offset(direction), power)

    total: dict[Vec3, int] = dict(strong)
    for pos, power in weak.items():
        if power > total.get(pos, 0):
            total[pos] = power

    return CombinationalPowerField(strong=strong, dust=dust_power, weak=weak, total=total)


def direct_diode_rear_signal(
    world: World,
    pos: Vec3,
    facing: Direction,
    *,
    total_power: dict[Vec3, int],
    dust_power: dict[Vec3, int],
    torch_lit: dict[Vec3, bool],
    repeater_powered: dict[Vec3, bool],
    comparator_output: dict[Vec3, int],
    lever_powered: dict[Vec3, bool],
    button_powered: dict[Vec3, bool],
) -> int:
    """Return the signal strength entering the rear of a diode at ``pos``."""
    rear_pos = pos.offset(facing.opposite)
    rear_block = world.get_block(rear_pos)
    if rear_block.is_conductor:
        return total_power.get(rear_pos, 0)
    if rear_block.kind is BlockType.DUST:
        return dust_power.get(rear_pos, 0)
    if rear_block.kind is BlockType.REPEATER:
        return 15 if (rear_block.facing is facing and repeater_powered[rear_pos]) else 0
    if rear_block.kind is BlockType.COMPARATOR:
        return comparator_output[rear_pos] if rear_block.facing is facing else 0
    if rear_block.kind is BlockType.TORCH:
        return 15 if (torch_lit[rear_pos] and rear_block.attached is not facing) else 0
    if rear_block.kind is BlockType.LEVER:
        return 15 if lever_powered[rear_pos] else 0
    if rear_block.kind is BlockType.BUTTON:
        return 15 if button_powered[rear_pos] else 0
    if rear_block.kind is BlockType.REDSTONE_BLOCK:
        return 15
    return 0


def comparator_target_output(
    world: World,
    pos: Vec3,
    block: Block,
    *,
    total_power: dict[Vec3, int],
    dust_power: dict[Vec3, int],
    torch_lit: dict[Vec3, bool],
    repeater_powered: dict[Vec3, bool],
    comparator_output: dict[Vec3, int],
    lever_powered: dict[Vec3, bool],
    button_powered: dict[Vec3, bool],
) -> int:
    """Compute the target comparator output strength (0..15) for compare/subtract mode."""
    assert block.facing is not None
    rear_pos = pos.offset(block.facing.opposite)
    rear_block = world.get_block(rear_pos)

    if rear_block.kind is BlockType.SIGNAL_SOURCE:
        rear_sig = rear_block.level
    else:
        rear_sig = direct_diode_rear_signal(
            world,
            pos,
            block.facing,
            total_power=total_power,
            dust_power=dust_power,
            torch_lit=torch_lit,
            repeater_powered=repeater_powered,
            comparator_output=comparator_output,
            lever_powered=lever_powered,
            button_powered=button_powered,
        )
        if rear_sig < 15 and rear_block.is_conductor:
            behind_pos = rear_pos.offset(block.facing.opposite)
            behind_block = world.get_block(behind_pos)
            if behind_block.kind is BlockType.SIGNAL_SOURCE:
                rear_sig = behind_block.level

    side_sig = 0
    for side_dir in (block.facing.left, block.facing.right):
        s_pos = pos.offset(side_dir)
        s_block = world.get_block(s_pos)
        val = 0
        if s_block.kind is BlockType.DUST:
            val = dust_power.get(s_pos, 0)
        elif s_block.kind is BlockType.REDSTONE_BLOCK:
            val = 15
        elif s_block.kind is BlockType.REPEATER:
            if s_block.facing is side_dir.opposite and repeater_powered[s_pos]:
                val = 15
        elif s_block.kind is BlockType.COMPARATOR:
            if s_block.facing is side_dir.opposite:
                val = comparator_output[s_pos]
        if val > side_sig:
            side_sig = val

    if block.mode is ComparatorMode.SUBTRACT:
        return max(0, rear_sig - side_sig)
    return rear_sig if rear_sig >= side_sig else 0


def lamp_is_powered(
    world: World,
    pos: Vec3,
    *,
    total_power: dict[Vec3, int],
    torch_lit: dict[Vec3, bool],
    repeater_powered: dict[Vec3, bool],
    comparator_output: dict[Vec3, int],
    lever_powered: dict[Vec3, bool],
    button_powered: dict[Vec3, bool],
) -> bool:
    """Return True if a Redstone lamp at ``pos`` receives power directly or via any face."""
    if total_power.get(pos, 0) > 0:
        return True
    for direction in ALL_DIRECTIONS:
        n_pos = pos.offset(direction)
        n_block = world.get_block(n_pos)
        if n_block.is_conductor:
            if total_power.get(n_pos, 0) > 0:
                return True
        elif n_block.kind is BlockType.REDSTONE_BLOCK:
            return True
        elif n_block.kind is BlockType.TORCH:
            if torch_lit[n_pos] and n_block.attached is not direction.opposite:
                return True
        elif n_block.kind is BlockType.LEVER:
            if lever_powered[n_pos]:
                return True
        elif n_block.kind is BlockType.BUTTON:
            if button_powered[n_pos]:
                return True
        elif n_block.kind is BlockType.REPEATER:
            if repeater_powered[n_pos] and n_block.facing is direction.opposite:
                return True
        elif n_block.kind is BlockType.COMPARATOR:
            if n_block.facing is direction.opposite and comparator_output[n_pos] > 0:
                return True
    return False
