"""Direct three-dimensional voxel reference simulator for semantic equivalence testing."""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass

from rsceda.sim.power_rules import (
    comparator_target_output,
    compute_combinational_power,
    direct_diode_rear_signal,
    lamp_is_powered,
)
from rsceda.sim.types import (
    Block,
    BlockType,
    Direction,
    Vec3,
    WireSide,
    as_vec3,
)
from rsceda.sim.world import World


class SimulationError(RuntimeError):
    """Raised when a simulation detects instability or invalid runtime usage."""


@dataclass(frozen=True)
class BurnoutWarning:
    """Diagnostic record when a Redstone torch toggles too rapidly."""

    pos: Vec3
    game_tick: int
    toggles_in_window: int


class ReferenceSimulator:
    """Direct three-dimensional voxel-grid Redstone simulator without graph compression.

    Every combinational power query is evaluated directly from block positions
    according to the Java Edition minimal Redstone specification.
    This implementation serves as the ground-truth reference for verifying
    the compiled signal-graph simulator.
    """

    def __init__(
        self,
        world: World,
        *,
        validate: bool = True,
        raise_on_burnout: bool = False,
    ) -> None:
        if validate:
            world.validate()
        self.world = world.copy()
        self.raise_on_burnout = raise_on_burnout
        self.game_tick: int = 0

        self._dust_connections: dict[Vec3, dict[Direction, WireSide]] = (
            self.world.compute_all_dust_connections()
        )
        self._dust_neighbors: dict[Vec3, list[Vec3]] = {
            pos: self.world.dust_signal_neighbors(pos)
            for pos in self._dust_connections
        }
        self._dust_targets: dict[Vec3, list[Vec3]] = {
            pos: self.world.dust_signal_targets(pos)
            for pos in self._dust_connections
        }

        self._torch_lit: dict[Vec3, bool] = {}
        self._repeater_powered: dict[Vec3, bool] = {}
        self._repeater_locked: dict[Vec3, bool] = {}
        self._comparator_output: dict[Vec3, int] = {}
        self._lamp_lit: dict[Vec3, bool] = {}
        self._lever_powered: dict[Vec3, bool] = {}
        self._button_powered: dict[Vec3, bool] = {}

        self._queue: list[tuple[int, int, int, Vec3]] = []
        self._pending: set[Vec3] = set()
        self._seq: int = 0

        self._torch_toggles: dict[Vec3, deque[int]] = {}
        self.burnout_warnings: list[BurnoutWarning] = []

        self._strong_power: dict[Vec3, int] = {}
        self._dust_power: dict[Vec3, int] = {}
        self._weak_power: dict[Vec3, int] = {}
        self._total_power: dict[Vec3, int] = {}

        self._init_states()

    def _init_states(self) -> None:
        for pos, block in self.world.iter_blocks():
            if block.kind is BlockType.TORCH:
                self._torch_lit[pos] = True
                self._torch_toggles[pos] = deque()
            elif block.kind is BlockType.REPEATER:
                self._repeater_powered[pos] = False
                self._repeater_locked[pos] = False
            elif block.kind is BlockType.COMPARATOR:
                self._comparator_output[pos] = 0
            elif block.kind is BlockType.LAMP:
                self._lamp_lit[pos] = False
            elif block.kind is BlockType.LEVER:
                self._lever_powered[pos] = block.powered
            elif block.kind is BlockType.BUTTON:
                self._button_powered[pos] = False

        self._recompute_combinational()
        self._sync_immediate_and_schedule_all()

    def _schedule(self, pos: Vec3, delay_gt: int, priority: int) -> None:
        if pos in self._pending:
            return
        self._pending.add(pos)
        self._seq += 1
        heapq.heappush(self._queue, (self.game_tick + delay_gt, priority, self._seq, pos))

    def _recompute_combinational(self) -> None:
        field = compute_combinational_power(
            self.world,
            dust_connections=self._dust_connections,
            dust_targets=self._dust_targets,
            torch_lit=self._torch_lit,
            repeater_powered=self._repeater_powered,
            comparator_output=self._comparator_output,
            lever_powered=self._lever_powered,
            button_powered=self._button_powered,
        )
        self._strong_power = field.strong
        self._dust_power = field.dust
        self._weak_power = field.weak
        self._total_power = field.total

    def _torch_host_powered(self, pos: Vec3, block: Block) -> bool:
        assert block.attached is not None
        host_pos = pos.offset(block.attached)
        host_block = self.world.get_block(host_pos)
        if host_block.is_conductor:
            return self._total_power.get(host_pos, 0) > 0
        if host_block.kind is BlockType.REDSTONE_BLOCK:
            return True
        return False

    def _repeater_is_locked(self, pos: Vec3, block: Block) -> bool:
        assert block.facing is not None
        for side_dir in (block.facing.left, block.facing.right):
            s_pos = pos.offset(side_dir)
            s_block = self.world.get_block(s_pos)
            if s_block.kind is BlockType.REPEATER:
                if s_block.facing is side_dir.opposite and self._repeater_powered[s_pos]:
                    return True
            elif s_block.kind is BlockType.COMPARATOR:
                if s_block.facing is side_dir.opposite and self._comparator_output[s_pos] > 0:
                    return True
        return False

    def _repeater_should_turn_on(self, pos: Vec3, block: Block) -> bool:
        assert block.facing is not None
        return (
            direct_diode_rear_signal(
                self.world,
                pos,
                block.facing,
                total_power=self._total_power,
                dust_power=self._dust_power,
                torch_lit=self._torch_lit,
                repeater_powered=self._repeater_powered,
                comparator_output=self._comparator_output,
                lever_powered=self._lever_powered,
                button_powered=self._button_powered,
            )
            > 0
        )

    def _repeater_priority(self, pos: Vec3, block: Block) -> int:
        assert block.facing is not None
        front = self.world.get_block(pos.offset(block.facing))
        if front.is_diode and front.facing is not block.facing:
            return -3
        if self._repeater_powered[pos]:
            return -2
        return -1

    def _comparator_target_output(self, pos: Vec3, block: Block) -> int:
        return comparator_target_output(
            self.world,
            pos,
            block,
            total_power=self._total_power,
            dust_power=self._dust_power,
            torch_lit=self._torch_lit,
            repeater_powered=self._repeater_powered,
            comparator_output=self._comparator_output,
            lever_powered=self._lever_powered,
            button_powered=self._button_powered,
        )

    def _comparator_priority(self, pos: Vec3, block: Block) -> int:
        assert block.facing is not None
        front = self.world.get_block(pos.offset(block.facing))
        if front.is_diode and front.facing is not block.facing:
            return -2
        return -1

    def _lamp_is_powered(self, pos: Vec3) -> bool:
        return lamp_is_powered(
            self.world,
            pos,
            total_power=self._total_power,
            torch_lit=self._torch_lit,
            repeater_powered=self._repeater_powered,
            comparator_output=self._comparator_output,
            lever_powered=self._lever_powered,
            button_powered=self._button_powered,
        )

    def _sync_immediate_and_schedule_all(self) -> None:
        for pos, block in self.world.iter_blocks():
            kind = block.kind
            if kind is BlockType.TORCH:
                host_powered = self._torch_host_powered(pos, block)
                if self._torch_lit[pos] == host_powered:
                    self._schedule(pos, 2, 0)
            elif kind is BlockType.REPEATER:
                locked = self._repeater_is_locked(pos, block)
                self._repeater_locked[pos] = locked
                if not locked:
                    should_on = self._repeater_should_turn_on(pos, block)
                    if should_on != self._repeater_powered[pos]:
                        self._schedule(pos, 2 * block.delay, self._repeater_priority(pos, block))
            elif kind is BlockType.COMPARATOR:
                target = self._comparator_target_output(pos, block)
                if target != self._comparator_output[pos]:
                    self._schedule(pos, 2, self._comparator_priority(pos, block))
            elif kind is BlockType.LAMP:
                powered = self._lamp_is_powered(pos)
                if not self._lamp_lit[pos] and powered:
                    self._lamp_lit[pos] = True
                elif self._lamp_lit[pos] and not powered:
                    self._schedule(pos, 4, 0)

    def _record_torch_toggle(self, pos: Vec3) -> None:
        window = self._torch_toggles[pos]
        window.append(self.game_tick)
        cutoff = self.game_tick - 60
        while window and window[0] <= cutoff:
            window.popleft()
        if len(window) >= 8:
            warning = BurnoutWarning(
                pos=pos,
                game_tick=self.game_tick,
                toggles_in_window=len(window),
            )
            self.burnout_warnings.append(warning)
            if self.raise_on_burnout:
                raise SimulationError(
                    f"Redstone torch burnout detected at {pos} at gt={self.game_tick} "
                    f"({len(window)} toggles within 60 gt)"
                )

    def _execute_tick_for(self, pos: Vec3) -> None:
        block = self.world.get_block(pos)
        kind = block.kind
        changed = False

        if kind is BlockType.TORCH:
            host_powered = self._torch_host_powered(pos, block)
            if self._torch_lit[pos] and host_powered:
                self._torch_lit[pos] = False
                self._record_torch_toggle(pos)
                changed = True
            elif not self._torch_lit[pos] and not host_powered:
                self._torch_lit[pos] = True
                self._record_torch_toggle(pos)
                changed = True
        elif kind is BlockType.REPEATER:
            locked = self._repeater_is_locked(pos, block)
            self._repeater_locked[pos] = locked
            if not locked:
                should_on = self._repeater_should_turn_on(pos, block)
                if self._repeater_powered[pos]:
                    if not should_on:
                        self._repeater_powered[pos] = False
                        changed = True
                else:
                    self._repeater_powered[pos] = True
                    changed = True
                    if not should_on:
                        self._schedule(pos, 2 * block.delay, self._repeater_priority(pos, block))
        elif kind is BlockType.COMPARATOR:
            target = self._comparator_target_output(pos, block)
            if target != self._comparator_output[pos]:
                self._comparator_output[pos] = target
                changed = True
        elif kind is BlockType.LAMP:
            if self._lamp_lit[pos] and not self._lamp_is_powered(pos):
                self._lamp_lit[pos] = False
        elif kind is BlockType.BUTTON:
            if self._button_powered[pos]:
                self._button_powered[pos] = False
                changed = True

        if changed:
            self._recompute_combinational()
            self._sync_immediate_and_schedule_all()

    def set_lever(self, pos: Vec3 | tuple[int, int, int], powered: bool) -> None:
        """Set the binary state of a placed LEVER and update immediate responses."""
        v = as_vec3(pos)
        if v not in self._lever_powered:
            raise KeyError(f"No LEVER at {v}")
        if self._lever_powered[v] == powered:
            return
        self._lever_powered[v] = powered
        self._recompute_combinational()
        self._sync_immediate_and_schedule_all()

    def press_button(self, pos: Vec3 | tuple[int, int, int]) -> None:
        """Press a placed BUTTON, activating it for its configured pulse duration."""
        v = as_vec3(pos)
        if v not in self._button_powered:
            raise KeyError(f"No BUTTON at {v}")
        if self._button_powered[v]:
            return
        block = self.world.get_block(v)
        self._button_powered[v] = True
        self._schedule(v, block.pulse_gt, 0)
        self._recompute_combinational()
        self._sync_immediate_and_schedule_all()

    def step_gt(self, count: int = 1) -> None:
        """Advance the simulation by count game ticks."""
        if count < 0:
            raise ValueError("count must be non-negative")
        for _ in range(count):
            self.game_tick += 1
            while self._queue and self._queue[0][0] <= self.game_tick:
                _, _, _, pos = heapq.heappop(self._queue)
                self._pending.discard(pos)
                self._execute_tick_for(pos)

    def step_rt(self, count: int = 1) -> None:
        """Advance the simulation by count Redstone ticks (2 game ticks each)."""
        self.step_gt(count * 2)

    def has_pending_ticks(self) -> bool:
        """Return True if any scheduled block ticks remain in the queue."""
        return bool(self._queue)

    def run_until_stable(self, max_gt: int = 10_000) -> int:
        """Advance game ticks until no scheduled ticks remain, returning ticks elapsed."""
        elapsed = 0
        while self._queue:
            if elapsed >= max_gt:
                raise SimulationError(
                    f"Circuit failed to stabilize within {max_gt} game ticks "
                    f"(current gt={self.game_tick}, pending={len(self._queue)})"
                )
            self.step_gt(1)
            elapsed += 1
        return elapsed

    def get_dust_power(self, pos: Vec3 | tuple[int, int, int]) -> int:
        v = as_vec3(pos)
        if v not in self._dust_power:
            raise KeyError(f"No DUST at {v}")
        return self._dust_power[v]

    def get_torch_lit(self, pos: Vec3 | tuple[int, int, int]) -> bool:
        v = as_vec3(pos)
        if v not in self._torch_lit:
            raise KeyError(f"No TORCH at {v}")
        return self._torch_lit[v]

    def get_repeater_powered(self, pos: Vec3 | tuple[int, int, int]) -> bool:
        v = as_vec3(pos)
        if v not in self._repeater_powered:
            raise KeyError(f"No REPEATER at {v}")
        return self._repeater_powered[v]

    def get_repeater_locked(self, pos: Vec3 | tuple[int, int, int]) -> bool:
        v = as_vec3(pos)
        if v not in self._repeater_locked:
            raise KeyError(f"No REPEATER at {v}")
        return self._repeater_locked[v]

    def get_comparator_output(self, pos: Vec3 | tuple[int, int, int]) -> int:
        v = as_vec3(pos)
        if v not in self._comparator_output:
            raise KeyError(f"No COMPARATOR at {v}")
        return self._comparator_output[v]

    def get_lamp_lit(self, pos: Vec3 | tuple[int, int, int]) -> bool:
        v = as_vec3(pos)
        if v not in self._lamp_lit:
            raise KeyError(f"No LAMP at {v}")
        return self._lamp_lit[v]

    def get_lever_powered(self, pos: Vec3 | tuple[int, int, int]) -> bool:
        v = as_vec3(pos)
        if v not in self._lever_powered:
            raise KeyError(f"No LEVER at {v}")
        return self._lever_powered[v]

    def get_button_powered(self, pos: Vec3 | tuple[int, int, int]) -> bool:
        v = as_vec3(pos)
        if v not in self._button_powered:
            raise KeyError(f"No BUTTON at {v}")
        return self._button_powered[v]

    def get_signal_at(self, pos: Vec3 | tuple[int, int, int]) -> int:
        """Read the observable signal level (0..15) at any block coordinate."""
        v = as_vec3(pos)
        block = self.world.get_block(v)
        if block.kind is BlockType.DUST:
            return self._dust_power[v]
        if block.kind is BlockType.LAMP:
            return 15 if self._lamp_lit[v] else 0
        if block.kind is BlockType.TORCH:
            return 15 if self._torch_lit[v] else 0
        if block.kind is BlockType.REPEATER:
            return 15 if self._repeater_powered[v] else 0
        if block.kind is BlockType.COMPARATOR:
            return self._comparator_output[v]
        if block.kind is BlockType.LEVER:
            return 15 if self._lever_powered[v] else 0
        if block.kind is BlockType.BUTTON:
            return 15 if self._button_powered[v] else 0
        if block.kind is BlockType.REDSTONE_BLOCK:
            return 15
        if block.kind is BlockType.SIGNAL_SOURCE:
            return block.level
        if block.is_conductor:
            return self._total_power.get(v, 0)
        return 0
