"""Check address selection, byte masks and memory-mapped store strobes."""

import unittest

from circuits.rv32i import align_load_word, build_rv32i_dense_memory_map
from circuits.rv32i.sw.isa import MMIO_FINISHER_ADDR, MMIO_UART_ADDR, RAM_BASE, RODATA_BASE
from rsceda.hdl.harness import CircuitHarness


class TestDenseMemoryMap(unittest.TestCase):
    def test_ram_rodata_and_mmio(self) -> None:
        rom = (0x80FEA55A, 0xAA556688, 0x99887766, 0xEEFF0123)
        tb = CircuitHarness.for_module(build_rv32i_dense_memory_map(32, rodata=rom), verify_crosstalk=True)

        def settle() -> None:
            tb.run_until_stable(max_gt=1400)

        def select(address: int, funct3: int) -> None:
            hi = sum(((address >> bit) & 1) << i for i, bit in enumerate((31, 28, 20, 16, 15)))
            tb.write("addr_hi", hi)
            tb.write("addr", (address >> 2) & 31)
            tb.write("byte_offset", address & 3)
            tb.write("funct3", funct3)

        def store(address: int, funct3: int, value: int) -> tuple[int, int]:
            select(address, funct3)
            tb.write("store_data", value)
            tb.write("store_enable", 1)
            settle()
            strobes = tb.read("io_we"), tb.read("halt_set")
            tb.write("clk", 1)
            settle()
            tb.write("clk", 0)
            tb.write("store_enable", 0)
            settle()
            self.assertEqual((tb.read("io_we"), tb.read("halt_set")), (0, 0))
            return strobes

        try:
            address = RAM_BASE + 17 * 4
            for addr, funct3, value, strobes in (
                (address, 2, 0x01234567, (0, 0)),
                (address + 1, 0, 0x9A, (0, 0)),
                (address + 2, 1, 0xFEDC, (0, 0)),
                (RAM_BASE + 31 * 4, 2, 0x017ABCDE, (0, 0)),
                (RODATA_BASE + 4, 2, 0xC0DE, (0, 0)),
                (MMIO_UART_ADDR + 17 * 4, 0, 65, (1, 0)),
                (MMIO_FINISHER_ADDR + 17 * 4, 2, 0x5555, (0, 1)),
                (17 * 4, 2, 0xDEAD, (0, 0)),
            ):
                self.assertEqual(store(addr, funct3, value), strobes)

            reads = [
                (address, 0xFEDC9A67), (RAM_BASE + 31 * 4, 0x017ABCDE),
                (17 * 4, 0), (MMIO_UART_ADDR + 17 * 4, 0), (MMIO_FINISHER_ADDR + 17 * 4, 0),
            ]
            reads.extend((RODATA_BASE + i * 4, word) for i, word in enumerate(rom))
            for addr, word in reads:
                for funct3, offsets in ((0, range(4)), (1, (0, 2)), (2, (0,)), (4, range(4)), (5, (0, 2))):
                    for offset in offsets:
                        select(addr + offset, funct3)
                        settle()
                        self.assertEqual(tb.read("data"), align_load_word(word, offset, funct3))
        finally:
            tb.sim.close()
