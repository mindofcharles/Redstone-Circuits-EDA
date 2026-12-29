"""Unit tests for 2-wide (col_pitch=2) pure-binary bit-sliced datapath primitives."""

from __future__ import annotations

import unittest

from circuits.lib.arithmetic.ops import AluOp
from circuits.lib.sliced import (
    build_sliced_adder,
    build_sliced_alu,
    build_sliced_mux2,
    build_sliced_mux3,
    build_sliced_mux4,
    build_sliced_register,
    build_sliced_shifter,
)
from rsceda.hdl.harness import CircuitHarness


def _clock_pulse(tb: CircuitHarness, *, max_gt: int = 800) -> None:
    tb.write("clk", 0)
    tb.run_until_stable(max_gt=max_gt)
    tb.write("clk", 1)
    tb.run_until_stable(max_gt=max_gt)
    tb.write("clk", 0)
    tb.run_until_stable(max_gt=max_gt)


class TestSlicedPrimitives(unittest.TestCase):
    """Verify 2-wide pure-binary bit-sliced register, muxes, adder, shifter, and ALU."""

    def test_sliced_register_8_and_32(self) -> None:
        for width in (8, 32):
            m = build_sliced_register(width)
            tb = CircuitHarness.for_module(m, verify_crosstalk=True)
            mask = (1 << width) - 1

            tb.write("we", 1)
            for val in (0xA5A5A5A5 & mask, 0x5A5A5A5A & mask, 0, mask):
                tb.write("d", val)
                _clock_pulse(tb)
                self.assertEqual(tb.read("q"), val)

            # Hold when we=0, and ignore we rising while clk is already high
            tb.write("we", 0)
            tb.write("d", 0x12345678 & mask)
            _clock_pulse(tb)
            self.assertEqual(tb.read("q"), mask)

            tb.write("clk", 1)
            tb.run_until_stable(max_gt=400)
            tb.write("we", 1)
            tb.run_until_stable(max_gt=400)
            self.assertEqual(tb.read("q"), mask)
            tb.write("clk", 0)
            tb.run_until_stable(max_gt=400)

    def test_sliced_muxes_8_and_32(self) -> None:
        for width in (8, 32):
            mask = (1 << width) - 1
            a, b, c, d = 0x12345678 & mask, 0x9ABCDEF0 & mask, 0x55AA55AA & mask, 0xF00FF00F & mask

            tb2 = CircuitHarness.for_module(build_sliced_mux2(width), verify_crosstalk=True)
            tb2.write("a", a)
            tb2.write("b", b)
            for sel, exp in ((0, a), (1, b)):
                tb2.write("sel", sel)
                tb2.run_until_stable(max_gt=500)
                self.assertEqual(tb2.read("y"), exp)

            tb3 = CircuitHarness.for_module(build_sliced_mux3(width), verify_crosstalk=True)
            tb3.write("a", a)
            tb3.write("b", b)
            tb3.write("c", c)
            for s0, s1, exp in ((0, 0, a), (1, 0, b), (0, 1, c), (1, 1, c)):
                tb3.write("sel0", s0)
                tb3.write("sel1", s1)
                tb3.run_until_stable(max_gt=600)
                self.assertEqual(tb3.read("y"), exp)

            tb4 = CircuitHarness.for_module(build_sliced_mux4(width), verify_crosstalk=True)
            tb4.write("a", a)
            tb4.write("b", b)
            tb4.write("c", c)
            tb4.write("d", d)
            for s0, s1, exp in ((0, 0, a), (1, 0, b), (0, 1, c), (1, 1, d)):
                tb4.write("sel0", s0)
                tb4.write("sel1", s1)
                tb4.run_until_stable(max_gt=600)
                self.assertEqual(tb4.read("y"), exp)

    def test_sliced_adder_8_and_32(self) -> None:
        for width in (8, 32):
            mask = (1 << width) - 1
            tb = CircuitHarness.for_module(build_sliced_adder(width), verify_crosstalk=True)
            cases = [
                (0, 0, 0),
                (0, 0, 1),
                (mask, 1, 0),
                (mask, mask, 1),
                (0x12345678 & mask, 0x9ABCDEF0 & mask, 0),
                (0x7FFFFFFF & mask, 1, 0),
            ]
            for a, b, cin in cases:
                tb.write("a", a)
                tb.write("b", b)
                tb.write("cin", cin)
                tb.run_until_stable(max_gt=1000)
                tot = a + b + cin
                self.assertEqual(tb.read("sum"), tot & mask)
                self.assertEqual(tb.read("cout"), tot >> width)

    def test_sliced_shifter_8_and_32(self) -> None:
        for width in (8, 32):
            mask = (1 << width) - 1
            sbit = 1 << (width - 1)
            tb = CircuitHarness.for_module(build_sliced_shifter(width), verify_crosstalk=True)
            shamts = (0, 1, 2, 4, 7) if width == 8 else (0, 1, 5, 8, 16, 31)
            for val in (0xA5 & mask, 0x80000001 & mask, 0x12345678 & mask):
                for sh in shamts:
                    for is_r, is_a in ((0, 0), (1, 0), (1, 1)):
                        tb.write("a", val)
                        tb.write("shamt", sh)
                        tb.write("is_right", is_r)
                        tb.write("is_arith", is_a)
                        tb.run_until_stable(max_gt=1000)
                        if not is_r:
                            exp = (val << sh) & mask
                        elif not is_a:
                            exp = (val >> sh) & mask
                        else:
                            sval = val - (1 << width) if (val & sbit) else val
                            exp = (sval >> sh) & mask
                        self.assertEqual(tb.read("y"), exp)

    def test_sliced_alu_8_and_32_all_ops(self) -> None:
        for width in (8, 32):
            mask = (1 << width) - 1
            sbit = 1 << (width - 1)
            shmask = width - 1
            tb = CircuitHarness.for_module(build_sliced_alu(width), verify_crosstalk=True)
            pairs = [
                (0, 0),
                (5, 3),
                (3, 5),
                (sbit - 1, 1),
                (0x80000005 & mask, 3),
                (0x12345678 & mask, 0x87654321 & mask),
            ]
            for a, b in pairs:
                sa = a - (1 << width) if (a & sbit) else a
                sb = b - (1 << width) if (b & sbit) else b
                for op in AluOp:
                    tb.write("a", a)
                    tb.write("b", b)
                    tb.write("op", int(op))
                    tb.run_until_stable(max_gt=1500)
                    if op is AluOp.ADD:
                        exp = (a + b) & mask
                    elif op is AluOp.SUB:
                        exp = (a - b) & mask
                    elif op is AluOp.AND:
                        exp = a & b
                    elif op is AluOp.OR:
                        exp = a | b
                    elif op is AluOp.XOR:
                        exp = a ^ b
                    elif op is AluOp.SLT:
                        exp = 1 if sa < sb else 0
                    elif op is AluOp.SLTU:
                        exp = 1 if a < b else 0
                    elif op is AluOp.SLL:
                        exp = (a << (b & shmask)) & mask
                    elif op is AluOp.SRL:
                        exp = (a >> (b & shmask)) & mask
                    elif op is AluOp.SRA:
                        exp = (sa >> (b & shmask)) & mask
                    self.assertEqual(tb.read("result"), exp, f"W={width} {op.name} {a:#x},{b:#x}")
                    self.assertEqual(tb.read("zero"), 1 if exp == 0 else 0)
                    self.assertEqual(tb.read("negative"), (exp >> (width - 1)) & 1)
                    if op is AluOp.ADD:
                        self.assertEqual(tb.read("cout"), (a + b) >> width)
                        ov = 1 if ((a & sbit) == (b & sbit) and (exp & sbit) != (a & sbit)) else 0
                        self.assertEqual(tb.read("overflow"), ov)
                    elif op is AluOp.SUB:
                        ov = 1 if ((a & sbit) != (b & sbit) and (exp & sbit) != (a & sbit)) else 0
                        self.assertEqual(tb.read("overflow"), ov)

    def test_sliced_alu_no_shifter_option(self) -> None:
        tb = CircuitHarness.for_module(
            build_sliced_alu(8, include_shifter=False), verify_crosstalk=True
        )
        for op, a, b, exp in (
            (AluOp.ADD, 10, 20, 30),
            (AluOp.SUB, 10, 20, 246),
            (AluOp.AND, 0xF0, 0xAA, 0xA0),
            (AluOp.OR, 0xF0, 0x0A, 0xFA),
            (AluOp.XOR, 0xF0, 0xAA, 0x5A),
            (AluOp.SLT, 0xFF, 0x01, 1),
            (AluOp.SLTU, 0xFF, 0x01, 0),
        ):
            tb.write("a", a)
            tb.write("b", b)
            tb.write("op", int(op))
            tb.run_until_stable(max_gt=1000)
            self.assertEqual(tb.read("result"), exp)


if __name__ == "__main__":
    unittest.main()
