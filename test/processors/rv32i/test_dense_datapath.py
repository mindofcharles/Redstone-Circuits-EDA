"""Exercise memory addresses, payloads, and load writeback across both dense stages."""

import unittest

from circuits.lib.arithmetic.ops import AluOp
from circuits.rv32i import RAM_BASE, RODATA_BASE, build_rv32i_dense_datapath
from rsceda.hdl.abutment import measure_occupancy
from rsceda.hdl.harness import CircuitHarness


class TestDenseDatapath(unittest.TestCase):
    def test_store_load_and_register_writeback(self) -> None:
        rom = (0x80FEA55A, 0xAA556688, 0x99887766, 0xEEFF0123)
        module = build_rv32i_dense_datapath(32, rodata=rom)
        self.assertLessEqual(measure_occupancy(module).volume, 6_900_000)
        tb = CircuitHarness.for_module(module, verify_crosstalk=True)

        def settle() -> None:
            tb.run_until_stable(max_gt=3_000)

        def pulse(port: str) -> None:
            tb.write(port, 1)
            settle()
            tb.write(port, 0)
            settle()

        def commit(rd: int, selector: int) -> None:
            tb.write("rd", rd)
            tb.write("writeback_sel", selector)
            tb.write("write_enable", 1)
            settle()
            pulse("lock")
            tb.write("write_enable", 0)
            settle()

        try:
            tb.write("alu_op", int(AluOp.ADD))
            tb.write("alu_b_sel", 1)
            for register, value in ((1, RAM_BASE), (2, 0x81DEAD6F), (3, RODATA_BASE)):
                tb.write("link_data", value)
                commit(register, 2)

            tb.write("rs1", 1)
            tb.write("rs2", 2)
            tb.write("immediate", 4)
            tb.write("funct3", 2)
            tb.write("store_enable", 1)
            settle()
            pulse("mem_clk")
            tb.write("store_enable", 0)
            commit(4, 1)

            tb.write("immediate", 7)
            tb.write("funct3", 0)
            commit(5, 1)

            tb.write("rs1", 3)
            tb.write("immediate", 8)
            tb.write("funct3", 2)
            commit(6, 1)

            # Observe the register read through the ALU with a zero addend.
            tb.write("immediate", 0)
            result = module.instances["execute"].bus_positions("result")
            for register, expected in ((4, 0x81DEAD6F), (5, 0xFFFFFF81), (6, rom[2]), (0, 0)):
                tb.write("rs1", register)
                settle()
                value = sum(int(tb.sim.get_signal_at(pos) > 0) << bit for bit, pos in enumerate(result))
                self.assertEqual(value, expected)
        finally:
            tb.sim.close()
