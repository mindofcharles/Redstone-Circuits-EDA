"""Verify the dense RV32I register-to-ALU-to-register loop."""

import unittest

from circuits.lib.arithmetic import AluOp
from circuits.rv32i import build_rv32i_dense_execute
from rsceda.hdl.harness import CircuitHarness


class TestDenseExecute(unittest.TestCase):
    def test_writeback_and_operand_selection(self) -> None:
        tb = CircuitHarness.for_module(build_rv32i_dense_execute(), verify_crosstalk=True)

        def settle() -> None:
            tb.run_until_stable(max_gt=2400)

        def commit(rd: int, source: int) -> None:
            tb.write("rd", rd)
            tb.write("writeback_sel", source)
            tb.write("write_enable", 1)
            settle()
            tb.write("lock", 1)
            settle()
            tb.write("lock", 0)
            tb.write("write_enable", 0)
            settle()

        def read(rd: int) -> int:
            tb.write("rs1", rd)
            tb.write("alu_a_sel", 0)
            tb.write("alu_b_sel", 1)
            tb.write("alu_op", AluOp.ADD)
            tb.write("immediate", 0)
            settle()
            return tb.read("result")

        try:
            tb.write("load_data", 0x00FFFFFF)
            commit(1, 1)
            tb.write("link_data", 1)
            commit(31, 2)
            tb.write("load_data", 0x81ABCDEF)
            commit(17, 1)
            commit(0, 1)
            registers = {0: 0, 1: 0x00FFFFFF, 17: 0x81ABCDEF, 31: 1}
            self.assertEqual({address: read(address) for address in registers}, registers)

            for rs1, rs2, op, result in (
                (1, 31, AluOp.ADD, 0x01000000),
                (17, 31, AluOp.SUB, 0x81ABCDEE),
                (17, 31, AluOp.SRA, 0xC0D5E6F7),
                (31, 1, AluOp.SLTU, 1),
            ):
                tb.write("rs1", rs1)
                tb.write("rs2", rs2)
                tb.write("alu_b_sel", 0)
                tb.write("alu_op", op)
                settle()
                self.assertEqual(tb.read("result"), result)
                self.assertEqual(tb.read("store_data"), registers[rs2])
                commit(rs1, 0)
                registers[rs1] = result
                self.assertEqual(read(rs1), result)

            tb.write("alu_a_sel", 1)
            tb.write("pc", 0x80000000)
            tb.write("immediate", 0xFFFFFFF9)
            settle()
            self.assertEqual(tb.read("result"), 0x7FFFFFF9)
            tb.write("alu_a_sel", 2)
            settle()
            self.assertEqual(tb.read("result"), 0xFFFFFFF9)
            tb.write("immediate", 0)
            settle()
            self.assertEqual(tb.read("zero"), 1)
        finally:
            tb.sim.close()
