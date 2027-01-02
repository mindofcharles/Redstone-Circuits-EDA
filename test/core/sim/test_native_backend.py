"""Unit tests for the native C17 tick-loop accelerator backend."""

from __future__ import annotations

import unittest

from rsceda.sim.compiler import compile_world
from rsceda.sim.native import is_native_available
from rsceda.sim.reference import ReferenceSimulator, SimulationError
from rsceda.sim.simulator import Simulator
from rsceda.sim.types import Block, Direction
from rsceda.sim.world import World


@unittest.skipUnless(is_native_available(), "Host C compiler not available")
class TestNativeBackend(unittest.TestCase):
    def test_backend_selection_and_validation(self) -> None:
        w = World()
        w.set_block((0, 0, 0), Block.solid())
        w.set_block((0, 1, 0), Block.lever(Direction.DOWN, powered=False))
        circuit = compile_world(w)

        sim_auto = Simulator(circuit, backend="auto")
        sim_nat = Simulator(circuit, backend="native")
        sim_py = Simulator(circuit, backend="python")
        self.assertEqual(sim_auto.backend, "native")
        self.assertEqual(sim_nat.backend, "native")
        self.assertEqual(sim_py.backend, "python")

        with self.assertRaises(ValueError):
            Simulator(circuit, backend="invalid")

        sim_auto.close()
        sim_nat.close()

    def test_empty_world_edge_case(self) -> None:
        w = World()
        w.set_block((0, 0, 0), Block.solid())
        sim = Simulator(w, backend="native")
        self.assertEqual(sim.backend, "native")
        self.assertFalse(sim.has_pending_ticks())
        self.assertEqual(sim.run_until_stable(max_gt=100), 0)
        sim.step_gt(10)
        self.assertEqual(sim.game_tick, 10)
        self.assertEqual(sim.get_signal_at((0, 0, 0)), 0)
        sim.close()

    def test_wheel_and_overflow_heap_tie_breaking_matches_reference(self) -> None:
        """Verify button (pulse_gt=20, overflow heap) + torch (delay=2, wheel) match exactly."""
        w = World()
        for x in range(8):
            for z in range(3):
                w.set_block((x, 0, z), Block.solid())

        # Long-pulse stone button (20 gt -> overflow heap) driving a shared dust bus.
        w.set_block((0, 1, 0), Block.button(Direction.DOWN, pulse_gt=20))
        w.set_block((1, 1, 0), Block.dust())
        w.set_block((2, 1, 0), Block.dust())
        w.set_block((3, 1, 0), Block.repeater(Direction.EAST, delay=1))
        w.set_block((4, 1, 0), Block.lamp())

        # Parallel lever -> solid -> torch (delay=2 -> timing wheel) landing on exact gt=20!
        w.set_block((0, 1, 2), Block.lever(Direction.DOWN, powered=False))
        w.set_block((1, 1, 2), Block.solid())
        w.set_block((2, 1, 2), Block.torch(Direction.WEST))
        w.set_block((2, 1, 1), Block.dust())

        circuit = compile_world(w)
        ref = ReferenceSimulator(w)
        py = Simulator(circuit, backend="python")
        nat = Simulator(circuit, backend="native")

        ref.press_button((0, 1, 0))
        py.press_button((0, 1, 0))
        nat.press_button((0, 1, 0))

        for t in range(30):
            if t == 18:
                # Torch schedules turn-off for gt = 20 (same gt and priority 0 as button!).
                ref.set_lever((0, 1, 2), True)
                py.set_lever((0, 1, 2), True)
                nat.set_lever((0, 1, 2), True)
            ref.step_gt(1)
            py.step_gt(1)
            nat.step_gt(1)
            self.assertEqual(nat.game_tick, ref.game_tick)
            self.assertEqual(py.game_tick, ref.game_tick)
            for pos in ((0, 1, 0), (2, 1, 2), (3, 1, 0), (4, 1, 0), (2, 1, 0), (2, 1, 1)):
                self.assertEqual(nat.get_signal_at(pos), ref.get_signal_at(pos))
                self.assertEqual(py.get_signal_at(pos), ref.get_signal_at(pos))

        nat.close()

    def test_burnout_warnings_and_exception_match_python(self) -> None:
        """Verify 1-torch burnout loop produces identical BurnoutWarning and SimulationError."""
        w = World()
        for x in range(3):
            for z in range(2):
                w.set_block((x, 0, z), Block.solid())
        # Classic self-inverting 1-torch burnout clock:
        # SOLID(1,1,0) -> wall TORCH(EAST, attached WEST) at (2,1,0) -> SOLID(2,2,0) above ->
        # DUST(1,2,0) directly above host SOLID(1,1,0)!
        w.set_block((1, 1, 0), Block.solid())
        w.set_block((2, 1, 0), Block.torch(Direction.WEST))
        w.set_block((2, 2, 0), Block.solid())
        w.set_block((1, 2, 0), Block.dust())
        w.set_block((2, 3, 0), Block.dust())

        circuit = compile_world(w)

        # Non-raising warning mode
        py_warn = Simulator(circuit, raise_on_burnout=False, backend="python")
        nat_warn = Simulator(circuit, raise_on_burnout=False, backend="native")
        py_warn.step_gt(40)
        nat_warn.step_gt(40)
        self.assertGreater(len(py_warn.burnout_warnings), 0)
        self.assertEqual(nat_warn.burnout_warnings, py_warn.burnout_warnings)
        self.assertEqual(
            nat_warn.get_torch_lit((2, 1, 0)),
            py_warn.get_torch_lit((2, 1, 0)),
        )
        nat_warn.close()

        # Raising mode via step_gt AND run_until_stable
        for use_stable in (False, True):
            py_err = Simulator(circuit, raise_on_burnout=True, backend="python")
            nat_err = Simulator(circuit, raise_on_burnout=True, backend="native")
            with self.assertRaises(SimulationError) as py_ctx:
                if use_stable:
                    py_err.run_until_stable(max_gt=100)
                else:
                    py_err.step_gt(40)
            with self.assertRaises(SimulationError) as nat_ctx:
                if use_stable:
                    nat_err.run_until_stable(max_gt=100)
                else:
                    nat_err.step_gt(40)
            self.assertEqual(str(nat_ctx.exception), str(py_ctx.exception))
            self.assertEqual(nat_err.game_tick, py_err.game_tick)
            self.assertEqual(nat_err.burnout_warnings, py_err.burnout_warnings)
            nat_err.close()

    def test_run_until_stable_timeout_matches_python(self) -> None:
        w = World()
        for x in range(5):
            for z in range(5):
                w.set_block((x, 0, z), Block.solid())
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

        circuit = compile_world(w)
        py = Simulator(circuit, backend="python")
        nat = Simulator(circuit, backend="native")

        with self.assertRaises(SimulationError) as py_ctx:
            py.run_until_stable(max_gt=50)
        with self.assertRaises(SimulationError) as nat_ctx:
            nat.run_until_stable(max_gt=50)

        self.assertEqual(str(nat_ctx.exception), str(py_ctx.exception))
        self.assertEqual(nat.game_tick, py.game_tick)
        self.assertEqual(nat.has_pending_ticks(), py.has_pending_ticks())
        nat.close()


if __name__ == "__main__":
    unittest.main()
