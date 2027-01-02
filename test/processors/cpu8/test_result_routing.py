"""Indirect jumps and link writes through the compact result lanes."""

import unittest

from circuits.cpu8 import Cpu8Runner
from rsceda.sim.types import Direction


class TestCompactResultRouting(unittest.TestCase):
    def test_indirect_jump_preserves_high_pc_bits_and_link(self) -> None:
        program = """
            LDI R1, 0xA8
            LDI R2, 1
            BLTU R2, R1, invoke
            OUT R0
            HALT
        invoke:
            JALR R6, R1, 0
            OUT R5
            HALT
            OUT R6
            JALR R5, R6, 0
            HALT
        """
        runner = Cpu8Runner(program, rom_words=16, ram_words=16)
        try:
            npc = runner.module.instances["npc_mux4"]
            for output, jump in zip(runner.layout.alu_inst.bus_positions("result"), npc.bus_positions("d"), strict=True):
                self.assertEqual(output.x, jump.x)
                self.assertEqual(output.y, jump.y)
                self.assertGreater(output.z, jump.z)
            self.assertIs(npc.bus("d").signal_dir, Direction.NORTH)
            self.assertIs(runner.module.instances["pcbr_add"].bus("sum").signal_dir, Direction.WEST)
            result = runner.run_until_halt(max_cycles=24, verify_against_ref=True)
            self.assertTrue(result.halted)
            self.assertEqual(result.io_outputs, (6, 0xAA))
        finally:
            runner.harness.sim.close()
