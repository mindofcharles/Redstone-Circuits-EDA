"""Fast event-driven Redstone simulator operating on a compiled static signal graph."""

from __future__ import annotations

import heapq
from collections import deque
from typing import MutableSequence, Sequence

from rsceda.sim.compiler import CompiledCircuit, CompiledNode, compile_world
from rsceda.sim.native import (
    SIM_ERR_BURNOUT,
    SIM_ERR_OOM,
    SIM_ERR_TIMEOUT,
    NativeSimHandle,
    is_native_available,
)
from rsceda.sim.reference import BurnoutWarning, SimulationError
from rsceda.sim.types import BlockType, ComparatorMode, Vec3, as_vec3
from rsceda.sim.world import World


class Simulator:
    """Event-driven game-tick Redstone simulator backed by a CompiledCircuit.

    Only components whose inputs actually change are re-evaluated on each tick.
    Wire signal strengths and conductor power levels are reconstructed lazily
    on demand for inspection and debugging.

    By default (``backend="auto"``), the simulator uses the compiled native C17
    tick-loop accelerator when a host C compiler is available, transparently
    falling back to the identical pure-Python tick loop otherwise.
    """

    def __init__(
        self,
        source: World | CompiledCircuit,
        *,
        validate: bool = True,
        raise_on_burnout: bool = False,
        backend: str = "auto",
    ) -> None:
        if backend not in ("auto", "native", "python"):
            raise ValueError(
                f"backend must be 'auto', 'native', or 'python', got {backend!r}"
            )
        if isinstance(source, CompiledCircuit):
            self.circuit = source
        else:
            self.circuit = compile_world(source, validate=validate)

        self.world = self.circuit.world
        self.raise_on_burnout = raise_on_burnout
        self.game_tick: int = 0
        self.burnout_warnings: list[BurnoutWarning] = []

        use_native = backend == "native" or (backend == "auto" and is_native_available())
        self._native: NativeSimHandle | None = None

        if use_native:
            self._native = NativeSimHandle(
                self.circuit, raise_on_burnout=raise_on_burnout
            )
            self.backend: str = "native"
            # Live zero-copy ctypes views into C-owned dynamic state arrays.
            self._outputs: Sequence[int] = self._native.outputs
            self._lamp_lit: Sequence[int | bool] = self._native.lamp_lit
            self._locked: Sequence[int | bool] = self._native.locked
            self._queue: list[tuple[int, int, int, int]] = []
            self._pending: list[bool] = []
            self._seq: int = 0
            self._torch_toggles: dict[int, deque[int]] = {}
            self.game_tick = self._native.game_tick
        else:
            self.backend = "python"
            n = len(self.circuit.nodes)
            # Current output signal (0..15) of every compiled node.
            self._py_outputs: list[int] = [0] * n
            self._py_lamp_lit: list[bool] = [False] * n
            self._py_locked: list[bool] = [False] * n
            self._outputs = self._py_outputs
            self._lamp_lit = self._py_lamp_lit
            self._locked = self._py_locked

            # Scheduled tile-tick queue: (target_gt, priority, seq, node_id)
            self._queue = []
            self._pending = [False] * n
            self._seq = 0

            # Burnout tracking for torches.
            self._torch_toggles = {}
            self._init_states()

    def close(self) -> None:
        """Release any native C engine resources owned by this simulator."""
        native = getattr(self, "_native", None)
        if native is not None:
            self._outputs = ()
            self._lamp_lit = ()
            self._locked = ()
            self._native = None
            native.close()

    def __del__(self) -> None:
        self.close()

    def _sync_native_burnouts(self) -> BurnoutWarning | None:
        assert self._native is not None
        cnt = self._native.burnout_count()
        cur = len(self.burnout_warnings)
        latest: BurnoutWarning | None = None
        if cnt > cur:
            nodes = self.circuit.nodes
            for idx in range(cur, cnt):
                nid, gt, toggles = self._native.get_burnout(idx)
                latest = BurnoutWarning(
                    pos=nodes[nid].pos,
                    game_tick=gt,
                    toggles_in_window=toggles,
                )
                self.burnout_warnings.append(latest)
        elif cur > 0:
            latest = self.burnout_warnings[-1]
        return latest

    def _handle_native_status(self, status: int, *, max_gt: int | None = None) -> None:
        assert self._native is not None
        self.game_tick = self._native.game_tick
        latest = self._sync_native_burnouts()
        if status == SIM_ERR_BURNOUT:
            assert latest is not None
            raise SimulationError(
                f"Redstone torch burnout detected at {latest.pos} at gt={latest.game_tick} "
                f"({latest.toggles_in_window} toggles within 60 gt)"
            )
        if status == SIM_ERR_TIMEOUT:
            raise SimulationError(
                f"Circuit failed to stabilize within {max_gt} game ticks "
                f"(current gt={self.game_tick}, pending={self._native.pending_count})"
            )
        if status == SIM_ERR_OOM:
            raise MemoryError("Native Redstone tick engine ran out of memory")

    def _init_states(self) -> None:
        outputs: MutableSequence[int] = self._py_outputs
        for node in self.circuit.nodes:
            nid = node.node_id
            kind = node.block.kind
            if kind is BlockType.TORCH:
                outputs[nid] = 15
                self._torch_toggles[nid] = deque()
            elif kind is BlockType.LEVER:
                outputs[nid] = 15 if node.block.powered else 0
            elif kind is BlockType.REDSTONE_BLOCK:
                outputs[nid] = 15
            elif kind is BlockType.SIGNAL_SOURCE:
                outputs[nid] = node.block.level

        # Evaluate initial conditions for all stateful target nodes.
        for node in self.circuit.nodes:
            self._evaluate_node_inputs(node)

    def _max_input(self, edges: list[tuple[int, int]]) -> int:
        outputs = self._outputs
        best = 0
        for src, weight in edges:
            val = outputs[src] - weight
            if val > best:
                best = val
        return best

    def _any_input(self, edges: list[tuple[int, int]]) -> bool:
        outputs = self._outputs
        for src, weight in edges:
            if outputs[src] > weight:
                return True
        return False

    def _schedule(self, node_id: int, delay_gt: int, priority: int) -> None:
        if self._pending[node_id]:
            return
        self._pending[node_id] = True
        self._seq += 1
        heapq.heappush(
            self._queue, (self.game_tick + delay_gt, priority, self._seq, node_id)
        )

    def _repeater_priority(self, node: CompiledNode) -> int:
        if node.faces_diode:
            return -3
        if self._outputs[node.node_id] > 0:
            return -2
        return -1

    def _comparator_target(self, node: CompiledNode) -> int:
        if node.comparator_direct_level is not None:
            rear_sig = node.comparator_direct_level
        else:
            rear_sig = self._max_input(node.rear_inputs)
            if rear_sig < 15 and node.comparator_through_level is not None:
                rear_sig = node.comparator_through_level

        side_sig = self._max_input(node.side_inputs)
        if node.block.mode is ComparatorMode.SUBTRACT:
            diff = rear_sig - side_sig
            return diff if diff > 0 else 0
        return rear_sig if rear_sig >= side_sig else 0

    def _evaluate_node_inputs(self, node: CompiledNode) -> None:
        nid = node.node_id
        kind = node.block.kind

        if kind is BlockType.TORCH:
            host_powered = self._any_input(node.host_inputs)
            lit = self._py_outputs[nid] > 0
            if lit == host_powered:
                self._schedule(nid, 2, 0)
        elif kind is BlockType.REPEATER:
            locked = self._any_input(node.lock_inputs)
            self._py_locked[nid] = locked
            if not locked:
                should_on = self._any_input(node.rear_inputs)
                powered = self._py_outputs[nid] > 0
                if should_on != powered:
                    self._schedule(nid, 2 * node.block.delay, self._repeater_priority(node))
        elif kind is BlockType.COMPARATOR:
            target = self._comparator_target(node)
            if target != self._py_outputs[nid]:
                priority = -2 if node.faces_diode else -1
                self._schedule(nid, 2, priority)
        elif kind is BlockType.LAMP:
            powered = self._any_input(node.lamp_inputs)
            if not self._py_lamp_lit[nid] and powered:
                self._py_lamp_lit[nid] = True
            elif self._py_lamp_lit[nid] and not powered:
                self._schedule(nid, 4, 0)

    def _notify_dependents(self, node: CompiledNode) -> None:
        nodes = self.circuit.nodes
        for dep_id in node.dependents:
            self._evaluate_node_inputs(nodes[dep_id])

    def _record_torch_toggle(self, node: CompiledNode) -> None:
        window = self._torch_toggles[node.node_id]
        window.append(self.game_tick)
        cutoff = self.game_tick - 60
        while window and window[0] <= cutoff:
            window.popleft()
        if len(window) >= 8:
            warning = BurnoutWarning(
                pos=node.pos,
                game_tick=self.game_tick,
                toggles_in_window=len(window),
            )
            self.burnout_warnings.append(warning)
            if self.raise_on_burnout:
                raise SimulationError(
                    f"Redstone torch burnout detected at {node.pos} at gt={self.game_tick} "
                    f"({len(window)} toggles within 60 gt)"
                )

    def _execute_tick_for(self, node_id: int) -> None:
        node = self.circuit.nodes[node_id]
        kind = node.block.kind
        changed = False

        if kind is BlockType.TORCH:
            host_powered = self._any_input(node.host_inputs)
            lit = self._py_outputs[node_id] > 0
            if lit and host_powered:
                self._py_outputs[node_id] = 0
                self._record_torch_toggle(node)
                changed = True
            elif not lit and not host_powered:
                self._py_outputs[node_id] = 15
                self._record_torch_toggle(node)
                changed = True
        elif kind is BlockType.REPEATER:
            locked = self._any_input(node.lock_inputs)
            self._py_locked[node_id] = locked
            if not locked:
                should_on = self._any_input(node.rear_inputs)
                if self._py_outputs[node_id] > 0:
                    if not should_on:
                        self._py_outputs[node_id] = 0
                        changed = True
                else:
                    self._py_outputs[node_id] = 15
                    changed = True
                    if not should_on:
                        self._schedule(
                            node_id,
                            2 * node.block.delay,
                            self._repeater_priority(node),
                        )
        elif kind is BlockType.COMPARATOR:
            target = self._comparator_target(node)
            if target != self._py_outputs[node_id]:
                self._py_outputs[node_id] = target
                changed = True
        elif kind is BlockType.LAMP:
            if self._py_lamp_lit[node_id] and not self._any_input(node.lamp_inputs):
                self._py_lamp_lit[node_id] = False
        elif kind is BlockType.BUTTON:
            if self._py_outputs[node_id] > 0:
                self._py_outputs[node_id] = 0
                changed = True

        if changed:
            self._notify_dependents(node)

    def _require_node(self, pos: Vec3 | tuple[int, int, int], expected: BlockType) -> CompiledNode:
        v = as_vec3(pos)
        nid = self.circuit.pos_to_node.get(v)
        if nid is None or self.circuit.nodes[nid].block.kind is not expected:
            raise KeyError(f"No {expected.name} at {v}")
        return self.circuit.nodes[nid]

    def set_lever(self, pos: Vec3 | tuple[int, int, int], powered: bool) -> None:
        """Set the binary state of a placed LEVER and propagate immediate updates."""
        node = self._require_node(pos, BlockType.LEVER)
        if self._native is not None:
            self._native.set_lever(node.node_id, bool(powered))
            return
        new_val = 15 if powered else 0
        if self._py_outputs[node.node_id] == new_val:
            return
        self._py_outputs[node.node_id] = new_val
        self._notify_dependents(node)

    def press_button(self, pos: Vec3 | tuple[int, int, int]) -> None:
        """Press a placed BUTTON, activating it for its configured pulse duration."""
        node = self._require_node(pos, BlockType.BUTTON)
        if self._native is not None:
            self._native.press_button(node.node_id)
            return
        if self._py_outputs[node.node_id] > 0:
            return
        self._py_outputs[node.node_id] = 15
        self._schedule(node.node_id, node.block.pulse_gt, 0)
        self._notify_dependents(node)

    def step_gt(self, count: int = 1) -> None:
        """Advance the simulation by count game ticks."""
        if count < 0:
            raise ValueError("count must be non-negative")
        if self._native is not None:
            status = self._native.step_gt(count)
            self._handle_native_status(status)
            return
        queue = self._queue
        pending = self._pending
        for _ in range(count):
            self.game_tick += 1
            now = self.game_tick
            while queue and queue[0][0] <= now:
                _, _, _, node_id = heapq.heappop(queue)
                pending[node_id] = False
                self._execute_tick_for(node_id)

    def step_rt(self, count: int = 1) -> None:
        """Advance the simulation by count Redstone ticks (2 game ticks each)."""
        self.step_gt(count * 2)

    def has_pending_ticks(self) -> bool:
        """Return True if any scheduled block ticks remain in the queue."""
        if self._native is not None:
            return self._native.pending_count > 0
        return bool(self._queue)

    def run_until_stable(self, max_gt: int = 10_000) -> int:
        """Advance game ticks until no scheduled ticks remain, returning ticks elapsed."""
        if self._native is not None:
            status, elapsed = self._native.run_until_stable(max_gt)
            self._handle_native_status(status, max_gt=max_gt)
            return elapsed
        queue = self._queue
        if not queue:
            return 0
        pending = self._pending
        start_gt = self.game_tick
        limit_gt = start_gt + max_gt
        heappop = heapq.heappop
        exec_tick = self._execute_tick_for

        while queue:
            next_gt = queue[0][0]
            if next_gt > limit_gt:
                self.game_tick = limit_gt
                raise SimulationError(
                    f"Circuit failed to stabilize within {max_gt} game ticks "
                    f"(current gt={self.game_tick}, pending={len(queue)})"
                )
            self.game_tick = next_gt
            while queue and queue[0][0] <= next_gt:
                _, _, _, node_id = heappop(queue)
                pending[node_id] = False
                exec_tick(node_id)
        return self.game_tick - start_gt

    def get_dust_power(self, pos: Vec3 | tuple[int, int, int]) -> int:
        v = as_vec3(pos)
        feeders = self.circuit.dust_feeders.get(v)
        if feeders is None:
            raise KeyError(f"No DUST at {v}")
        return self._max_input(feeders)

    def get_torch_lit(self, pos: Vec3 | tuple[int, int, int]) -> bool:
        node = self._require_node(pos, BlockType.TORCH)
        return self._outputs[node.node_id] > 0

    def get_repeater_powered(self, pos: Vec3 | tuple[int, int, int]) -> bool:
        node = self._require_node(pos, BlockType.REPEATER)
        return self._outputs[node.node_id] > 0

    def get_repeater_locked(self, pos: Vec3 | tuple[int, int, int]) -> bool:
        node = self._require_node(pos, BlockType.REPEATER)
        return bool(self._locked[node.node_id])

    def get_comparator_output(self, pos: Vec3 | tuple[int, int, int]) -> int:
        node = self._require_node(pos, BlockType.COMPARATOR)
        return int(self._outputs[node.node_id])

    def get_lamp_lit(self, pos: Vec3 | tuple[int, int, int]) -> bool:
        node = self._require_node(pos, BlockType.LAMP)
        return bool(self._lamp_lit[node.node_id])

    def get_lever_powered(self, pos: Vec3 | tuple[int, int, int]) -> bool:
        node = self._require_node(pos, BlockType.LEVER)
        return self._outputs[node.node_id] > 0

    def get_button_powered(self, pos: Vec3 | tuple[int, int, int]) -> bool:
        node = self._require_node(pos, BlockType.BUTTON)
        return self._outputs[node.node_id] > 0

    def get_signal_at(self, pos: Vec3 | tuple[int, int, int]) -> int:
        """Read the observable signal level (0..15) at any block coordinate."""
        v = as_vec3(pos)
        block = self.world.get_block(v)
        if block.kind is BlockType.DUST:
            return self.get_dust_power(v)
        if block.kind is BlockType.LAMP:
            node = self._require_node(v, BlockType.LAMP)
            return 15 if self._lamp_lit[node.node_id] else 0
        nid = self.circuit.pos_to_node.get(v)
        if nid is not None:
            return int(self._outputs[nid])
        if block.is_conductor:
            feeders = self.circuit.conductor_total_feeders.get(v)
            return self._max_input(feeders) if feeders else 0
        return 0
