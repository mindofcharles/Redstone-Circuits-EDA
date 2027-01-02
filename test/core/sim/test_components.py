"""Unit tests for individual Redstone component timing and functional behavior."""

import unittest

from rsceda.sim.reference import SimulationError
from rsceda.sim.simulator import Simulator
from rsceda.sim.types import Block, ComparatorMode, Direction
from rsceda.sim.world import World


class TestComponents(unittest.TestCase):
    def _make_floor(self, world: World, x0: int, x1: int, z0: int, z1: int, y: int = 0) -> None:
        for x in range(x0, x1 + 1):
            for z in range(z0, z1 + 1):
                world.set_block((x, y, z), Block.solid())

    def test_torch_delay_strong_power_above_and_inversion(self) -> None:
        w = World()
        self._make_floor(w, 0, 4, 0, 0)
        w.set_block((0, 1, 0), Block.lever(Direction.DOWN, powered=False))
        w.set_block((1, 1, 0), Block.dust())
        w.set_block((2, 1, 0), Block.solid())
        w.set_block((3, 1, 0), Block.torch(Direction.WEST))  # Attached to (2, 1, 0)
        w.set_block((3, 2, 0), Block.solid())  # Strongly powered by torch below
        w.set_block((4, 2, 0), Block.solid())
        w.set_block((4, 3, 0), Block.dust())
        w.set_block((3, 3, 0), Block.dust())

        sim = Simulator(w)
        self.assertTrue(sim.get_torch_lit((3, 1, 0)))
        self.assertEqual(sim.get_dust_power((3, 3, 0)), 15)
        self.assertEqual(sim.get_dust_power((4, 3, 0)), 14)

        sim.set_lever((0, 1, 0), True)
        # Still lit after 1 gt; turns off at 2 gt (1 rt).
        sim.step_gt(1)
        self.assertTrue(sim.get_torch_lit((3, 1, 0)))
        sim.step_gt(1)
        self.assertFalse(sim.get_torch_lit((3, 1, 0)))
        self.assertEqual(sim.get_dust_power((3, 3, 0)), 0)

    def test_torch_burnout_detection(self) -> None:
        # Classic self-feeding 1-clock torch loop: torch strongly powers block above,
        # dust carries signal back into the torch's host block.
        w = World()
        self._make_floor(w, 0, 2, 0, 2)
        w.set_block((1, 1, 1), Block.solid())
        w.set_block((2, 1, 1), Block.torch(Direction.WEST))
        w.set_block((2, 2, 1), Block.solid())
        w.set_block((1, 2, 1), Block.dust())  # Sits on host block (1, 1, 1), fed by (2, 2, 1)!

        sim = Simulator(w, raise_on_burnout=True)
        with self.assertRaises(SimulationError):
            sim.step_gt(40)

    def test_repeater_delays_and_locking(self) -> None:
        w = World()
        self._make_floor(w, 0, 5, 0, 4)
        # Main path along z=2: lever(0,1,2) -> repeater(1,1,2, delay=3) -> dust(2,1,2)
        w.set_block((0, 1, 2), Block.lever(Direction.DOWN, powered=False))
        w.set_block((1, 1, 2), Block.repeater(Direction.EAST, delay=3))
        w.set_block((2, 1, 2), Block.dust())
        # Side lock from North: lever(1,1,0) -> repeater(1,1,1, facing=SOUTH, delay=1) -> locks (1,1,2)
        w.set_block((1, 1, 0), Block.lever(Direction.DOWN, powered=False))
        w.set_block((1, 1, 1), Block.repeater(Direction.SOUTH, delay=1))

        sim = Simulator(w)
        sim.set_lever((0, 1, 2), True)
        sim.step_gt(5)
        self.assertFalse(sim.get_repeater_powered((1, 1, 2)))
        sim.step_gt(1)  # 6 gt == 3 rt
        self.assertTrue(sim.get_repeater_powered((1, 1, 2)))

        # Engage side lock (takes 2 gt for side repeater to power on).
        sim.set_lever((1, 1, 0), True)
        sim.step_rt(1)
        self.assertTrue(sim.get_repeater_locked((1, 1, 2)))

        # Drop main input while locked: output must stay latched ON.
        sim.set_lever((0, 1, 2), False)
        sim.step_rt(10)
        self.assertTrue(sim.get_repeater_powered((1, 1, 2)))
        self.assertEqual(sim.get_dust_power((2, 1, 2)), 15)

        # Release side lock: after side repeater turns off (2 gt) + 6 gt delay, main turns off.
        sim.set_lever((1, 1, 0), False)
        sim.step_rt(1)
        self.assertFalse(sim.get_repeater_locked((1, 1, 2)))
        self.assertTrue(sim.get_repeater_powered((1, 1, 2)))
        sim.step_rt(3)
        self.assertFalse(sim.get_repeater_powered((1, 1, 2)))

    def test_repeater_pulse_lengthening(self) -> None:
        # A 1-rt (2 gt) ON-pulse entering a 4-rt (8 gt) repeater must stretch to 4 rt (8 gt).
        w = World()
        self._make_floor(w, 0, 3, 0, 0)
        w.set_block((0, 1, 0), Block.lever(Direction.DOWN, powered=False))
        w.set_block((1, 1, 0), Block.repeater(Direction.EAST, delay=4))
        w.set_block((2, 1, 0), Block.dust())

        sim = Simulator(w)
        sim.set_lever((0, 1, 0), True)
        sim.step_gt(2)
        sim.set_lever((0, 1, 0), False)

        # Output should turn ON at gt=8 and remain ON until gt=16.
        sim.step_gt(5)  # gt=7
        self.assertFalse(sim.get_repeater_powered((1, 1, 0)))
        sim.step_gt(1)  # gt=8
        self.assertTrue(sim.get_repeater_powered((1, 1, 0)))
        sim.step_gt(7)  # gt=15
        self.assertTrue(sim.get_repeater_powered((1, 1, 0)))
        sim.step_gt(1)  # gt=16
        self.assertFalse(sim.get_repeater_powered((1, 1, 0)))

    def test_comparator_compare_subtract_and_side_restrictions(self) -> None:
        # Compare mode: rear=10, side=10 -> outputs 10; side=11 -> outputs 0.
        w = World()
        self._make_floor(w, 0, 6, 0, 6)
        w.set_block((0, 1, 2), Block.signal_source(10))
        w.set_block((1, 1, 2), Block.comparator(Direction.EAST, ComparatorMode.COMPARE))
        w.set_block((2, 1, 2), Block.dust())
        # Side input from North via dust fed by signal source through another comparator.
        w.set_block((1, 1, 0), Block.signal_source(10))
        w.set_block((1, 1, 1), Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE))

        sim = Simulator(w)
        sim.run_until_stable()
        self.assertEqual(sim.get_comparator_output((1, 1, 2)), 10)

        # Raise side to 11 -> compare mode outputs 0.
        w.set_block((1, 1, 0), Block.signal_source(11))
        sim2 = Simulator(w)
        sim2.run_until_stable()
        self.assertEqual(sim2.get_comparator_output((1, 1, 2)), 0)

        # Subtract mode: rear=10, side=4 -> outputs 6; rear=10, side=12 -> outputs 0.
        w_sub = World()
        self._make_floor(w_sub, 0, 4, 0, 4)
        w_sub.set_block((0, 1, 2), Block.signal_source(10))
        w_sub.set_block((1, 1, 2), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT))
        w_sub.set_block((1, 1, 0), Block.signal_source(4))
        w_sub.set_block((1, 1, 1), Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE))

        sim_sub = Simulator(w_sub)
        sim_sub.run_until_stable()
        self.assertEqual(sim_sub.get_comparator_output((1, 1, 2)), 6)

        # Side restriction: a strongly powered SOLID block at the comparator's side must be ignored!
        w_side = World()
        self._make_floor(w_side, 0, 4, 0, 4)
        w_side.set_block((0, 1, 2), Block.signal_source(8))
        w_side.set_block((1, 1, 2), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT))
        w_side.set_block((1, 1, 1), Block.solid())
        w_side.set_block((1, 1, 0), Block.repeater(Direction.SOUTH, delay=1))
        w_side.set_block((1, 2, 1), Block.lever(Direction.DOWN, powered=True))

        sim_side = Simulator(w_side)
        sim_side.run_until_stable()
        self.assertEqual(sim_side.get_comparator_output((1, 1, 2)), 8)

    def test_comparator_reads_signal_source_through_solid_block(self) -> None:
        w = World()
        self._make_floor(w, 0, 5, 0, 3)
        w.set_block((0, 1, 1), Block.signal_source(7))
        w.set_block((1, 1, 1), Block.solid())
        w.set_block((2, 1, 1), Block.comparator(Direction.EAST, ComparatorMode.COMPARE))
        # Optional lever to strongly power the intervening solid block to 15.
        w.set_block((1, 2, 1), Block.lever(Direction.DOWN, powered=False))

        sim = Simulator(w)
        sim.run_until_stable()
        self.assertEqual(sim.get_comparator_output((2, 1, 1)), 7)

        # Powering the solid block to 15 overrides container signal to 15 (Java Edition rule).
        sim.set_lever((1, 2, 1), True)
        sim.run_until_stable()
        self.assertEqual(sim.get_comparator_output((2, 1, 1)), 15)

        sim.set_lever((1, 2, 1), False)
        sim.run_until_stable()
        self.assertEqual(sim.get_comparator_output((2, 1, 1)), 7)

    def test_lamp_timing_and_adjacent_bleed(self) -> None:
        w = World()
        self._make_floor(w, 0, 4, 0, 2)
        w.set_block((0, 1, 1), Block.lever(Direction.DOWN, powered=False))
        w.set_block((1, 1, 1), Block.repeater(Direction.EAST, delay=1))
        w.set_block((2, 1, 1), Block.lamp())
        w.set_block((3, 1, 1), Block.lamp())  # Touches strongly powered lamp at (2, 1, 1)

        sim = Simulator(w)
        self.assertFalse(sim.get_lamp_lit((2, 1, 1)))
        self.assertFalse(sim.get_lamp_lit((3, 1, 1)))

        sim.set_lever((0, 1, 1), True)
        sim.step_gt(2)  # Repeater turns on -> both lamps light IMMEDIATELY (0 gt).
        self.assertTrue(sim.get_lamp_lit((2, 1, 1)))
        self.assertTrue(sim.get_lamp_lit((3, 1, 1)))

        sim.set_lever((0, 1, 1), False)
        sim.step_gt(2)  # Repeater turns off at gt=4; lamps stay lit for 4 more gt.
        self.assertTrue(sim.get_lamp_lit((2, 1, 1)))
        sim.step_gt(3)  # gt=7 -> still lit
        self.assertTrue(sim.get_lamp_lit((2, 1, 1)))
        sim.step_gt(1)  # gt=8 -> turns off
        self.assertFalse(sim.get_lamp_lit((2, 1, 1)))
        self.assertFalse(sim.get_lamp_lit((3, 1, 1)))

    def test_button_pulse_duration(self) -> None:
        w = World()
        self._make_floor(w, 0, 3, 0, 0)
        w.set_block((0, 1, 0), Block.button(Direction.DOWN, pulse_gt=20))
        w.set_block((1, 1, 0), Block.dust())

        sim = Simulator(w)
        self.assertEqual(sim.get_dust_power((1, 1, 0)), 0)
        sim.press_button((0, 1, 0))
        self.assertEqual(sim.get_dust_power((1, 1, 0)), 15)
        sim.step_gt(19)
        self.assertEqual(sim.get_dust_power((1, 1, 0)), 15)
        sim.step_gt(1)
        self.assertEqual(sim.get_dust_power((1, 1, 0)), 0)


if __name__ == "__main__":
    unittest.main()
