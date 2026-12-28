"""Unit tests for sequential storage, memory arrays, ROM, and clock generator."""

import unittest

from circuits.lib.clock import build_clock_generator
from circuits.lib.memory import (
    build_d_flip_flop,
    build_d_latch,
    build_ram,
    build_register,
    build_register_file,
    build_rom,
)
from rsceda.hdl.harness import CircuitHarness


def _clock_pulse(tb: CircuitHarness, *, clk_name: str = "clk", max_gt: int = 2_000) -> None:
    """Drive one clean rising-edge and falling-edge clock cycle."""
    tb.write(clk_name, 0)
    tb.run_until_stable(max_gt=max_gt)
    tb.write(clk_name, 1)
    tb.run_until_stable(max_gt=max_gt)
    tb.write(clk_name, 0)
    tb.run_until_stable(max_gt=max_gt)


class TestMemoryAndClockCircuits(unittest.TestCase):
    def test_d_latch_transparent_and_locked(self) -> None:
        mod = build_d_latch()
        for use_ref in (False, True):
            tb = CircuitHarness.for_module(
                mod, verify_crosstalk=True, use_reference=use_ref
            )
            # Initially locked at 0 (we=0); changing d must not change q.
            tb.write("d", 1)
            tb.run_until_stable()
            self.assertEqual(tb.read("q"), 0)

            # Open latch (we=1): q tracks d.
            tb.write("we", 1)
            tb.run_until_stable()
            self.assertEqual(tb.read("q"), 1)

            # Lock latch (we=0): q holds 1 even when d drops to 0.
            tb.write("we", 0)
            tb.run_until_stable()
            tb.write("d", 0)
            tb.run_until_stable()
            self.assertEqual(tb.read("q"), 1)

            # Open again to capture 0, then lock.
            tb.write("we", 1)
            tb.run_until_stable()
            self.assertEqual(tb.read("q"), 0)
            tb.write("we", 0)
            tb.run_until_stable()
            tb.write("d", 1)
            tb.run_until_stable()
            self.assertEqual(tb.read("q"), 0)

    def test_d_flip_flop_rising_edge_master_slave(self) -> None:
        mod = build_d_flip_flop()
        for use_ref in (False, True):
            tb = CircuitHarness.for_module(
                mod, verify_crosstalk=True, use_reference=use_ref
            )
            # Initial state: clk=0, q=0. Changing d while clk=0 does NOT change q.
            tb.write("d", 1)
            tb.run_until_stable()
            self.assertEqual(tb.read("q"), 0)

            # Rising edge clk: 0 -> 1 captures d=1!
            tb.write("clk", 1)
            tb.run_until_stable()
            self.assertEqual(tb.read("q"), 1)

            # While clk=1, changing d to 0 must NOT change q (master is locked!).
            tb.write("d", 0)
            tb.run_until_stable()
            self.assertEqual(tb.read("q"), 1)

            # Falling edge clk: 1 -> 0 must NOT change q (slave locks before master propagates!).
            tb.write("clk", 0)
            tb.run_until_stable()
            self.assertEqual(tb.read("q"), 1)

            # Next rising edge captures d=0.
            tb.write("clk", 1)
            tb.run_until_stable()
            self.assertEqual(tb.read("q"), 0)

            # Falling edge with d=1 must keep q=0 until next rising edge.
            tb.write("d", 1)
            tb.run_until_stable()
            tb.write("clk", 0)
            tb.run_until_stable()
            self.assertEqual(tb.read("q"), 0)

    def test_register_8bit_we_and_sync_reset(self) -> None:
        tb = CircuitHarness.for_module(build_register(8), verify_crosstalk=True)
        self.assertEqual(tb.read("q"), 0)

        # Write 0xA5 with we=0 -> ignored.
        tb.write("d", 0xA5)
        tb.write("we", 0)
        tb.write("rst", 0)
        _clock_pulse(tb)
        self.assertEqual(tb.read("q"), 0x00)

        # Write 0xA5 with we=1 -> latched.
        tb.write("we", 1)
        _clock_pulse(tb)
        self.assertEqual(tb.read("q"), 0xA5)

        # Change d to 0x3C with we=0 -> holds 0xA5 across clock pulse.
        tb.write("d", 0x3C)
        tb.write("we", 0)
        _clock_pulse(tb)
        self.assertEqual(tb.read("q"), 0xA5)

        # Write 0x3C with we=1 -> updates to 0x3C.
        tb.write("we", 1)
        _clock_pulse(tb)
        self.assertEqual(tb.read("q"), 0x3C)

        # Synchronous reset (rst=1, we=1, d=0xFF) -> resets to 0x00 on clock edge!
        tb.write("d", 0xFF)
        tb.write("rst", 1)
        tb.run_until_stable()
        self.assertEqual(tb.read("q"), 0x3C)  # Still 0x3C before clock edge!
        _clock_pulse(tb)
        self.assertEqual(tb.read("q"), 0x00)

    def test_register_file_dual_read_and_zero_reg(self) -> None:
        tb = CircuitHarness.for_module(
            build_register_file(num_regs=4, width=8, zero_reg=True),
            verify_crosstalk=True,
        )
        # Attempt to write non-zero to x0 -> must stay 0!
        tb.write("waddr", 0)
        tb.write("wdata", 0xFF)
        tb.write("we", 1)
        _clock_pulse(tb)

        # Write distinct values to x1, x2, x3.
        expected = {0: 0x00, 1: 0x12, 2: 0xAB, 3: 0x5E}
        for reg in (1, 2, 3):
            tb.write("waddr", reg)
            tb.write("wdata", expected[reg])
            tb.write("we", 1)
            _clock_pulse(tb)

        # Disable writes and simultaneously verify both read ports on all pairs.
        tb.write("we", 0)
        vectors = [
            ({"raddr1": r1, "raddr2": r2}, {"rdata1": expected[r1], "rdata2": expected[r2]})
            for r1 in range(4)
            for r2 in range(4)
        ]
        tb.verify_vectors(vectors, max_gt=2_000)

    def test_ram_8x8_read_write(self) -> None:
        tb = CircuitHarness.for_module(
            build_ram(num_words=8, width=8), verify_crosstalk=True
        )
        data = [0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF]
        for addr, val in enumerate(data):
            tb.write("waddr", addr)
            tb.write("wdata", val)
            tb.write("we", 1)
            _clock_pulse(tb)

        # Overwrite address 3 and ensure others are untouched.
        data[3] = 0x99
        tb.write("waddr", 3)
        tb.write("wdata", 0x99)
        tb.write("we", 1)
        _clock_pulse(tb)

        tb.write("we", 0)
        tb.verify_vectors(
            [({"raddr": addr}, {"rdata": val}) for addr, val in enumerate(data)],
            max_gt=2_000,
        )

    def test_rom_8bit_and_32bit_rv32i_program(self) -> None:
        # 8-bit ROM
        words8 = [0x00, 0x55, 0xAA, 0xFF, 0x12, 0x34]
        tb8 = CircuitHarness.for_module(build_rom(words8, width=8), verify_crosstalk=True)
        padded8 = words8 + [0, 0]
        tb8.verify_vectors([({"addr": i}, {"data": v}) for i, v in enumerate(padded8)])

        # 32-bit RV32I machine-code ROM (4 real RV32I instructions!)
        rv32_prog = [
            0x00100093,  # addi x1, x0, 1
            0x00200113,  # addi x2, x0, 2
            0x002081B3,  # add  x3, x1, x2
            0xDEADBEEF,  # data word
        ]
        tb32 = CircuitHarness.for_module(
            build_rom(rv32_prog, width=32), verify_crosstalk=True
        )
        tb32.verify_vectors(
            [({"addr": i}, {"data": v}) for i, v in enumerate(rv32_prog)]
        )

    def test_clock_generator_enable_and_period(self) -> None:
        for hp in (4, 6, 10):
            with self.subTest(half_period_rt=hp):
                tb = CircuitHarness.for_module(
                    build_clock_generator(half_period_rt=hp),
                    verify_crosstalk=True,
                    raise_on_burnout=True,
                )
                # Disabled -> steady 0 with no pending ticks.
                self.assertEqual(tb.read("clk"), 0)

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

    def test_register_and_regfile_32bit_scale_and_reference(self) -> None:
        # 32-bit Register scale test (verifies zero decay & zero crosstalk across 32 slices).
        tb_reg32 = CircuitHarness.for_module(build_register(32), verify_crosstalk=True)
        tb_reg32.write("d", 0xCAFEBABE)
        tb_reg32.write("we", 1)
        tb_reg32.write("rst", 0)
        _clock_pulse(tb_reg32)
        self.assertEqual(tb_reg32.read("q"), 0xCAFEBABE)

        tb_reg32.write("we", 0)
        tb_reg32.write("d", 0x11223344)
        _clock_pulse(tb_reg32)
        self.assertEqual(tb_reg32.read("q"), 0xCAFEBABE)

        tb_reg32.write("rst", 1)
        _clock_pulse(tb_reg32)
        self.assertEqual(tb_reg32.read("q"), 0x00000000)

        # 8x32 RegisterFile with hardwired x0 (verifies wide spines & dual read buses).
        tb_rf32 = CircuitHarness.for_module(
            build_register_file(num_regs=8, width=32, zero_reg=True),
            verify_crosstalk=True,
        )
        tb_rf32.write("we", 1)
        for reg, val in ((0, 0xFFFFFFFF), (1, 0xDEADBEEF), (7, 0x12345678)):
            tb_rf32.write("waddr", reg)
            tb_rf32.write("wdata", val)
            _clock_pulse(tb_rf32)
        tb_rf32.write("we", 0)
        tb_rf32.verify_vectors(
            [
                ({"raddr1": 0, "raddr2": 7}, {"rdata1": 0x00000000, "rdata2": 0x12345678}),
                ({"raddr1": 1, "raddr2": 7}, {"rdata1": 0xDEADBEEF, "rdata2": 0x12345678}),
            ],
            max_gt=3_000,
        )

        # Dual-engine spot-check: 4-bit Register on ReferenceSimulator.
        tb_ref = CircuitHarness.for_module(
            build_register(4), use_reference=True, verify_crosstalk=False
        )
        tb_ref.write("d", 0xA)
        tb_ref.write("we", 1)
        tb_ref.write("rst", 0)
        _clock_pulse(tb_ref)
        self.assertEqual(tb_ref.read("q"), 0xA)
        tb_ref.write("rst", 1)
        _clock_pulse(tb_ref)
        self.assertEqual(tb_ref.read("q"), 0x0)


if __name__ == "__main__":
    unittest.main()
