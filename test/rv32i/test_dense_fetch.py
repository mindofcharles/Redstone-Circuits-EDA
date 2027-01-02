"""Unit tests for the dense 3D RV32I fetch and PC stage."""

from __future__ import annotations

import unittest

from circuits.rv32i.hw.dense_fetch import build_rv32i_dense_fetch
from rsceda.hdl.harness import CircuitHarness


class TestDenseFetch(unittest.TestCase):
    def test_fetch_pc_reset_branch_jalr_freeze_and_ir_latch(self) -> None:
        program = [(0x10000013 + i * 0x00101000) & 0xFFFFFFFF for i in range(64)]
        mod = build_rv32i_dense_fetch(program, rom_words=64)
        tb = CircuitHarness.for_module(mod, validate=True, verify_crosstalk=True)

        def settle() -> None:
            tb.run_until_stable(max_gt=3_000)

        def step_cycle(*, npc_sel: int = 0, imm: int = 0, jalr_addr: int = 0, pc_we: int = 1, rst: int = 0) -> None:
            tb.write("npc_sel", npc_sel)
            tb.write("imm", imm & 0xFFFFFFFF)
            tb.write("jalr_target", (jalr_addr >> 1) & 0x7FFFFFFF)
            tb.write("pc_we", pc_we)
            tb.write("rst", rst)
            settle()
            inst_before = tb.read("inst")
            tb.write("clk", 1)
            settle()
            self.assertEqual(tb.read("npc_locked"), 1)
            # Mutate inputs while locked to verify npc_mux + ir_latch hold.
            tb.write("npc_sel", (npc_sel + 1) & 3)
            tb.write("imm", (imm ^ 0x12345678) & 0xFFFFFFFF)
            tb.write("commit_clk", 1)
            settle()
            # IR_latch must keep the previous instruction frozen while clk=1.
            self.assertEqual(tb.read("inst"), inst_before)
            tb.write("clk", 0)
            tb.write("commit_clk", 0)
            settle()
            self.assertEqual(tb.read("npc_locked"), 0)

        try:
            tb.write("clk", 0)
            tb.write("commit_clk", 0)
            tb.write("rst", 0)
            tb.write("pc_we", 1)
            tb.write("npc_sel", 0)
            tb.write("imm", 0)
            tb.write("jalr_target", 0)
            settle()

            # 1. Power-on reset state is 0x80000000.
            self.assertEqual(tb.read("pc"), 0x80000000)
            self.assertEqual(tb.read("pc_plus4"), 0x80000004)
            self.assertEqual(tb.read("inst"), program[0])
            self.assertEqual(tb.read("npc_locked"), 0)

            # 2. Sequential PC+4 stepping.
            step_cycle(npc_sel=0)
            self.assertEqual(tb.read("pc"), 0x80000004)
            self.assertEqual(tb.read("pc_plus4"), 0x80000008)
            self.assertEqual(tb.read("inst"), program[1])

            # 3. Positive PC+imm branch (+12 -> 0x80000010, word 4).
            step_cycle(npc_sel=1, imm=12)
            self.assertEqual(tb.read("pc"), 0x80000010)
            self.assertEqual(tb.read("inst"), program[4])

            # 4. Negative PC+imm branch (-8 -> 0x80000008, word 2).
            step_cycle(npc_sel=1, imm=(-8) & 0xFFFFFFFF)
            self.assertEqual(tb.read("pc"), 0x80000008)
            self.assertEqual(tb.read("inst"), program[2])

            # 5. JALR target (odd address 0x80000045 -> clears LSB -> 0x80000044, word 17).
            step_cycle(npc_sel=2, jalr_addr=0x80000045)
            self.assertEqual(tb.read("pc"), 0x80000044)
            self.assertEqual(tb.read("pc_plus4"), 0x80000048)
            self.assertEqual(tb.read("inst"), program[17])

            # 6. Multi-bank upper ROM word via JALR (word 53 -> 0x800000D4).
            step_cycle(npc_sel=2, jalr_addr=0x800000D4)
            self.assertEqual(tb.read("pc"), 0x800000D4)
            self.assertEqual(tb.read("inst"), program[53])

            # 7. pc_we=0 freezes PC.
            step_cycle(npc_sel=0, pc_we=0)
            self.assertEqual(tb.read("pc"), 0x800000D4)
            self.assertEqual(tb.read("inst"), program[53])

            # 8. Synchronous reset restores 0x80000000 even when pc_we=0.
            step_cycle(npc_sel=0, pc_we=0, rst=1)
            self.assertEqual(tb.read("pc"), 0x80000000)
            self.assertEqual(tb.read("pc_plus4"), 0x80000004)
            self.assertEqual(tb.read("inst"), program[0])
        finally:
            tb.sim.close()


if __name__ == "__main__":
    unittest.main()
