"""Equivalence tests verifying Reference, Python, and Native simulators match tick-for-tick."""

import random
import unittest

from rsceda.sim.compiler import compile_world
from rsceda.sim.native import is_native_available
from rsceda.sim.reference import ReferenceSimulator
from rsceda.sim.simulator import Simulator
from rsceda.sim.types import (
    HORIZONTAL_DIRECTIONS,
    Block,
    BlockType,
    ComparatorMode,
    Direction,
)
from rsceda.sim.world import World


class TestDualEngineEquivalence(unittest.TestCase):
    def _assert_states_equal(
        self, ref: ReferenceSimulator, fast: Simulator, world: World
    ) -> None:
        self.assertEqual(ref.game_tick, fast.game_tick)
        for pos, block in world.iter_blocks():
            kind = block.kind
            if kind is BlockType.DUST:
                self.assertEqual(
                    ref.get_dust_power(pos),
                    fast.get_dust_power(pos),
                    f"DUST mismatch at {pos} gt={ref.game_tick}",
                )
            elif kind is BlockType.TORCH:
                self.assertEqual(
                    ref.get_torch_lit(pos),
                    fast.get_torch_lit(pos),
                    f"TORCH mismatch at {pos} gt={ref.game_tick}",
                )
            elif kind is BlockType.REPEATER:
                self.assertEqual(
                    ref.get_repeater_powered(pos),
                    fast.get_repeater_powered(pos),
                    f"REPEATER powered mismatch at {pos} gt={ref.game_tick}",
                )
                self.assertEqual(
                    ref.get_repeater_locked(pos),
                    fast.get_repeater_locked(pos),
                    f"REPEATER locked mismatch at {pos} gt={ref.game_tick}",
                )
            elif kind is BlockType.COMPARATOR:
                self.assertEqual(
                    ref.get_comparator_output(pos),
                    fast.get_comparator_output(pos),
                    f"COMPARATOR mismatch at {pos} gt={ref.game_tick}",
                )
            elif kind is BlockType.LAMP:
                self.assertEqual(
                    ref.get_lamp_lit(pos),
                    fast.get_lamp_lit(pos),
                    f"LAMP mismatch at {pos} gt={ref.game_tick}",
                )
            elif kind is BlockType.LEVER:
                self.assertEqual(
                    ref.get_lever_powered(pos),
                    fast.get_lever_powered(pos),
                    f"LEVER mismatch at {pos} gt={ref.game_tick}",
                )
            elif kind is BlockType.BUTTON:
                self.assertEqual(
                    ref.get_button_powered(pos),
                    fast.get_button_powered(pos),
                    f"BUTTON mismatch at {pos} gt={ref.game_tick}",
                )
            elif block.is_conductor:
                self.assertEqual(
                    ref.get_signal_at(pos),
                    fast.get_signal_at(pos),
                    f"CONDUCTOR mismatch at {pos} gt={ref.game_tick}",
                )

    def test_complex_3d_mixed_circuit_equivalence(self) -> None:
        """Test a multi-layer circuit exercising every component type and edge case."""
        w = World()
        for x in range(0, 12):
            for z in range(0, 8):
                w.set_block((x, 0, z), Block.solid())

        # Branch 1 (z=1): Button -> dust -> solid -> wall torch -> glass staircase -> lamp.
        w.set_block((0, 1, 1), Block.button(Direction.DOWN, pulse_gt=6))
        w.set_block((1, 1, 1), Block.dust())
        w.set_block((2, 1, 1), Block.solid())
        w.set_block((3, 1, 1), Block.torch(Direction.WEST))
        w.set_block((4, 1, 1), Block.dust())
        w.set_block((5, 1, 1), Block.glass())
        w.set_block((5, 2, 1), Block.dust())
        w.set_block((6, 2, 1), Block.solid())
        w.set_block((6, 3, 1), Block.dust())
        w.set_block((7, 3, 1), Block.lamp())

        # Branch 2 (z=3..5): D-latch with repeater locking + comparator subtract + through-solid source.
        w.set_block((0, 1, 4), Block.lever(Direction.DOWN, powered=False))  # Data
        w.set_block((1, 1, 4), Block.dust())
        w.set_block((2, 1, 4), Block.repeater(Direction.EAST, delay=2))
        w.set_block((3, 1, 4), Block.dust())
        w.set_block((4, 1, 4), Block.target())
        w.set_block((4, 1, 5), Block.lamp())

        # Lock repeater from z=3 pointing South into (2, 1, 4).
        w.set_block((2, 1, 2), Block.lever(Direction.DOWN, powered=False))  # Lock control
        w.set_block((2, 1, 3), Block.repeater(Direction.SOUTH, delay=1))

        # Analog comparator subtract chain fed through solid block from SIGNAL_SOURCE.
        w.set_block((6, 1, 4), Block.signal_source(12))
        w.set_block((7, 1, 4), Block.solid())
        w.set_block((8, 1, 4), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT))
        w.set_block((9, 1, 4), Block.dust())
        w.set_block((10, 1, 4), Block.dust())
        w.set_block((11, 1, 4), Block.lamp())
        # Side subtraction input from (8, 1, 6) -> dust -> (8, 1, 5)
        w.set_block((8, 1, 7), Block.lever(Direction.DOWN, powered=False))
        w.set_block((8, 1, 6), Block.dust())
        w.set_block((8, 1, 5), Block.dust())
        # Solid block override lever on top of (7, 1, 4)
        w.set_block((7, 2, 4), Block.lever(Direction.DOWN, powered=False))

        # Redstone block feeding comparator side + repeater chain (z=6, x=0..4)
        w.set_block((0, 1, 6), Block.redstone_block())
        w.set_block((1, 1, 6), Block.dust())
        w.set_block((2, 1, 6), Block.repeater(Direction.EAST, delay=4))
        w.set_block((3, 1, 6), Block.solid())
        w.set_block((4, 1, 6), Block.dust())

        ref = ReferenceSimulator(w)
        circuit = compile_world(w, validate=True)
        sims = [Simulator(circuit, backend="python")]
        if is_native_available():
            sims.append(Simulator(circuit, backend="native"))
        for sim in sims:
            self._assert_states_equal(ref, sim, w)

        # Scripted stimulus timeline checking EVERY game tick.
        events: dict[int, list[tuple[str, tuple[int, int, int], bool]]] = {
            0: [("button", (0, 1, 1), True)],
            3: [("lever", (0, 1, 4), True)],
            5: [("lever", (2, 1, 2), True)],
            7: [("lever", (0, 1, 4), False), ("lever", (8, 1, 7), True)],
            12: [("lever", (7, 2, 4), True)],
            16: [("lever", (2, 1, 2), False)],
            20: [("lever", (7, 2, 4), False), ("lever", (8, 1, 7), False)],
            25: [("button", (0, 1, 1), True), ("lever", (0, 1, 4), True)],
            27: [("lever", (0, 1, 4), False)],  # Short pulse into delay=2 repeater
        }

        for t in range(45):
            for kind, pos, val in events.get(t, ()):
                if kind == "lever":
                    ref.set_lever(pos, val)
                    for sim in sims:
                        sim.set_lever(pos, val)
                else:
                    ref.press_button(pos)
                    for sim in sims:
                        sim.press_button(pos)
                for sim in sims:
                    self._assert_states_equal(ref, sim, w)

            ref.step_gt(1)
            for sim in sims:
                sim.step_gt(1)
                self._assert_states_equal(ref, sim, w)

    def test_repeater_ring_oscillator_equivalence(self) -> None:
        """Verify continuous oscillation timing matches across 60 game ticks."""
        w = World()
        for x in range(0, 5):
            for z in range(0, 5):
                w.set_block((x, 0, z), Block.solid())

        # Torch + 3 repeaters ring (delay = 1 + 2 + 2 + 1 = 6 rt half-period).
        w.set_block((1, 1, 1), Block.solid())
        w.set_block((2, 1, 1), Block.torch(Direction.WEST))
        w.set_block((3, 1, 1), Block.repeater(Direction.EAST, delay=2))
        w.set_block((4, 1, 1), Block.dust())
        w.set_block((4, 1, 2), Block.repeater(Direction.SOUTH, delay=2))
        w.set_block((4, 1, 3), Block.dust())
        w.set_block((3, 1, 3), Block.repeater(Direction.WEST, delay=1))
        w.set_block((2, 1, 3), Block.dust())
        w.set_block((1, 1, 3), Block.dust())
        w.set_block((1, 1, 2), Block.dust())

        ref = ReferenceSimulator(w)
        circuit = compile_world(w, validate=True)
        sims = [Simulator(circuit, backend="python")]
        if is_native_available():
            sims.append(Simulator(circuit, backend="native"))
        for sim in sims:
            self._assert_states_equal(ref, sim, w)

        torch_seen_states: set[bool] = set()
        for _ in range(60):
            ref.step_gt(1)
            for sim in sims:
                sim.step_gt(1)
                self._assert_states_equal(ref, sim, w)
            torch_seen_states.add(sims[-1].get_torch_lit((2, 1, 1)))

        self.assertEqual(torch_seen_states, {False, True})

    def test_randomized_3d_circuits_equivalence(self) -> None:
        """Fuzz-test 10 deterministic random 3D worlds for exact dual-engine equivalence."""
        for seed in range(10):
            rng = random.Random(1000 + seed)
            w = World()
            # Base solid floor at y=0
            for x in range(7):
                for z in range(7):
                    w.set_block((x, 0, z), Block.solid())

            levers: list[tuple[int, int, int]] = []
            buttons: list[tuple[int, int, int]] = []

            # Populate two active layers y=1 and y=2 with random valid blocks.
            for y in (1, 2):
                for x in range(7):
                    for z in range(7):
                        below = w.get_block((x, y - 1, z))
                        roll = rng.random()
                        if roll < 0.28:
                            continue  # leave air
                        if roll < 0.42:
                            w.set_block((x, y, z), Block.solid())
                        elif roll < 0.48:
                            w.set_block((x, y, z), Block.glass())
                        elif roll < 0.53:
                            w.set_block((x, y, z), Block.target())
                        elif roll < 0.58:
                            w.set_block((x, y, z), Block.lamp())
                        elif roll < 0.61:
                            w.set_block((x, y, z), Block.redstone_block())
                        elif roll < 0.65:
                            w.set_block((x, y, z), Block.signal_source(rng.randint(1, 15)))
                        elif below.supports_top_dust:
                            if roll < 0.80:
                                w.set_block((x, y, z), Block.dust(dot=rng.random() < 0.2))
                            elif roll < 0.87:
                                w.set_block(
                                    (x, y, z),
                                    Block.repeater(
                                        rng.choice(HORIZONTAL_DIRECTIONS),
                                        delay=rng.randint(1, 4),
                                    ),
                                )
                            elif roll < 0.93:
                                w.set_block(
                                    (x, y, z),
                                    Block.comparator(
                                        rng.choice(HORIZONTAL_DIRECTIONS),
                                        mode=rng.choice(
                                            (ComparatorMode.COMPARE, ComparatorMode.SUBTRACT)
                                        ),
                                    ),
                                )
                            elif roll < 0.96:
                                w.set_block((x, y, z), Block.torch(Direction.DOWN))
                            elif below.is_conductor and roll < 0.985:
                                w.set_block(
                                    (x, y, z),
                                    Block.lever(Direction.DOWN, powered=rng.random() < 0.5),
                                )
                                levers.append((x, y, z))
                            elif below.is_conductor:
                                w.set_block(
                                    (x, y, z),
                                    Block.button(Direction.DOWN, pulse_gt=rng.choice((4, 6, 10))),
                                )
                                buttons.append((x, y, z))

            # Add some valid wall torches on empty spaces adjacent to conductors.
            for x in range(7):
                for z in range(7):
                    if w.get_block((x, 1, z)).kind is not BlockType.AIR:
                        continue
                    for d in HORIZONTAL_DIRECTIONS:
                        if w.get_block((x + d.dx, 1, z + d.dz)).is_conductor:
                            if rng.random() < 0.15:
                                w.set_block((x, 1, z), Block.torch(d))
                            break

            ref = ReferenceSimulator(w, validate=True)
            circuit = compile_world(w, validate=True)
            sims = [Simulator(circuit, backend="python")]
            if is_native_available():
                sims.append(Simulator(circuit, backend="native"))
            for sim in sims:
                self._assert_states_equal(ref, sim, w)

            for _ in range(25):
                if levers and rng.random() < 0.4:
                    lp = rng.choice(levers)
                    val = rng.random() < 0.5
                    ref.set_lever(lp, val)
                    for sim in sims:
                        sim.set_lever(lp, val)
                        self._assert_states_equal(ref, sim, w)
                if buttons and rng.random() < 0.3:
                    bp = rng.choice(buttons)
                    ref.press_button(bp)
                    for sim in sims:
                        sim.press_button(bp)
                        self._assert_states_equal(ref, sim, w)
                ref.step_gt(1)
                for sim in sims:
                    sim.step_gt(1)
                    self._assert_states_equal(ref, sim, w)


if __name__ == "__main__":
    unittest.main()
