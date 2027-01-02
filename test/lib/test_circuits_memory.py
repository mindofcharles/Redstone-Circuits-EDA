"""Unit tests for the enable-controlled Redstone clock generator."""

import unittest

from circuits.lib.common import build_clock_generator
from rsceda.hdl.harness import CircuitHarness


class TestClockGeneratorCircuit(unittest.TestCase):
    def test_clock_generator_enable_and_period(self) -> None:
        for hp in (4, 6, 10, 400):
            with self.subTest(half_period_rt=hp):
                tb = CircuitHarness.for_module(
                    build_clock_generator(half_period_rt=hp),
                    verify_crosstalk=True,
                    raise_on_burnout=True,
                    settle=False,
                )
                # Watch the entire start of the delay loop with enable held low.
                for _ in range(hp * 4):
                    self.assertEqual(tb.read("clk"), 0)
                    tb.step_gt(1)

                # Enable oscillator and verify periodic toggling without torch burnout.
                tb.write("enable", 1)
                transitions: list[tuple[int, int]] = []
                prev = tb.read("clk")
                for _ in range(hp * 10):
                    tb.step_gt(1)
                    cur = tb.read("clk")
                    if cur != prev:
                        transitions.append((tb.game_tick, cur))
                        prev = cur

                # Must observe multiple complete cycles with half-period == 2 * hp game ticks.
                self.assertGreaterEqual(len(transitions), 4)
                deltas = [
                    transitions[i + 1][0] - transitions[i][0]
                    for i in range(1, len(transitions) - 1)
                ]
                for d in deltas:
                    self.assertEqual(d, hp * 2)

                # Disabling clock stops oscillation cleanly back to 0.
                tb.write("enable", 0)
                tb.run_until_stable(max_gt=hp * 8)
                self.assertEqual(tb.read("clk"), 0)
                tb.sim.close()


if __name__ == "__main__":
    unittest.main()
