"""Unit tests for ultra-dense vertical-stack memory trio and datapath building blocks."""

from __future__ import annotations

import random
import unittest

from circuits.cpu8.sw.isa import eval_alu8
from circuits.lib.arithmetic import (
    AluOp,
    build_dense_adder,
    build_dense_alu,
    build_dense_alu_core,
    build_dense_barrel_shifter,
    build_dense_incrementer,
    build_folded_adder32,
    build_folded_incrementer,
)
from circuits.lib.mux import build_dense_mux
from circuits.lib.memory import (
    build_dense_binary_latch,
    build_dense_binary_ram_banked,
    build_dense_binary_regfile,
    build_dense_binary_register,
    build_dense_binary_rom,
    build_dense_word_ram,
)
from rsceda.hdl.abutment import measure_occupancy
from rsceda.hdl.harness import CircuitHarness


def _clock_pulse(tb: CircuitHarness, *, max_gt: int = 4_000) -> None:
    tb.write("clk", 0)
    tb.run_until_stable(max_gt=max_gt)
    tb.write("clk", 1)
    tb.run_until_stable(max_gt=max_gt)
    tb.write("clk", 0)
    tb.run_until_stable(max_gt=max_gt)


class TestDenseMemoryTrio(unittest.TestCase):
    def test_dense_word_ram_byte_masks_and_aligned_clock(self) -> None:
        ram = build_dense_word_ram(32)
        self.assertGreaterEqual(measure_occupancy(ram).occupancy, 0.4)
        clocks = [lane.port_pos("clk") for lane in ram.instances.values()]
        tb = CircuitHarness.for_module(ram, validate=True, verify_crosstalk=True)
        addresses = (0, 17, 31)
        words = dict.fromkeys(addresses, 0)
        try:
            for mask in range(15, -1, -1):
                address = addresses[mask % len(addresses)]
                value = (0xF0A0B0C0 ^ (mask * 0x1745739)) & 0xFFFFFFFF
                bits = sum(0xFF << (8 * lane) for lane in range(4) if mask & (1 << lane))
                tb.write("addr", address)
                tb.write("wdata", value)
                tb.write("byte_we", mask)
                tb.run_until_stable()
                self.assertEqual(tb.read("rdata"), words[address])
                tb.write("clk", 1)
                for _ in range(30):
                    tb.step_gt(1)
                    state = [tb.sim.get_signal_at(pin) > 0 for pin in clocks]
                    if any(state):
                        self.assertTrue(all(state), "All bytes must see the same write edge")
                        break
                else:
                    self.fail("The write clock did not reach the byte lanes")
                tb.run_until_stable()
                tb.write("clk", 0)
                tb.run_until_stable()
                words[address] = (words[address] & ~bits) | (value & bits)
                self.assertEqual(tb.read("rdata"), words[address])

            tb.verify_vectors(
                [({"addr": address, "byte_we": 0}, {"rdata": value}) for address, value in words.items()]
            )
        finally:
            tb.sim.close()

    def test_dense_binary_ram_banked_32x8_and_64x8(self) -> None:
        for nw, banks, addrs in (
            (32, 2, [0, 1, 15, 16, 17, 24, 31]),
            (64, 4, [0, 7, 15, 16, 31, 32, 47, 48, 63]),
        ):
            mod = build_dense_binary_ram_banked(nw, 8, banks=banks)
            rep = measure_occupancy(mod)
            self.assertGreaterEqual(rep.occupancy, 0.35)
            tb = CircuitHarness.for_module(mod, validate=True, verify_crosstalk=True)
            tb.write("clk", 0)
            tb.write("we", 0)
            tb.write("addr", 0)
            tb.write("wdata", 0)
            tb.run_until_stable(max_gt=4_000)

            for a in addrs:
                tb.write("addr", a)
                tb.run_until_stable(max_gt=4_000)
                self.assertEqual(tb.read("rdata"), 0)

            rng = random.Random(nw * 13 + banks)
            expected: dict[int, int] = {}
            for a in addrs:
                val = rng.randrange(256)
                tb.write("addr", a)
                tb.write("wdata", val)
                tb.write("we", 1)
                _clock_pulse(tb)
                tb.write("we", 0)
                tb.run_until_stable(max_gt=4_000)
                expected[a] = val

            for a in addrs:
                tb.write("addr", a)
                tb.run_until_stable(max_gt=4_000)
                self.assertEqual(tb.read("rdata"), expected[a])

    def test_dense_binary_regfile_dual_read_and_r0_hardwired(self) -> None:
        mod = build_dense_binary_regfile(8, 8, zero_reg=True)
        rep = measure_occupancy(mod)
        self.assertGreaterEqual(rep.occupancy, 0.32)
        self.assertLess(rep.volume, 18_000)

        tb = CircuitHarness.for_module(mod, validate=True, verify_crosstalk=True)
        tb.write("clk", 0)
        tb.write("we", 0)
        tb.write("waddr", 0)
        tb.write("wdata", 0)
        tb.write("raddr1", 0)
        tb.write("raddr2", 0)
        tb.run_until_stable(max_gt=4_000)

        vals = [0xFF, 0x11, 0x22, 0x44, 0x88, 0xA5, 0x5A, 0xF0]
        for reg, val in enumerate(vals):
            tb.write("waddr", reg)
            tb.write("wdata", val)
            tb.write("we", 1)
            _clock_pulse(tb)
            tb.write("we", 0)
            tb.run_until_stable(max_gt=4_000)

        exp = [0] + vals[1:]
        for r1, r2 in ((0, 1), (1, 7), (3, 5), (6, 2), (4, 0), (7, 7)):
            tb.write("raddr1", r1)
            tb.write("raddr2", r2)
            tb.run_until_stable(max_gt=4_000)
            self.assertEqual(tb.read("rdata1"), exp[r1])
            self.assertEqual(tb.read("rdata2"), exp[r2])

    def test_dense_register_file_32x32_read_ports_are_independent(self) -> None:
        regfile = build_dense_binary_regfile(32, 32, zero_reg=True)
        tb = CircuitHarness.for_module(regfile, validate=True, verify_crosstalk=True)
        try:
            words = [(0xA5A5A5A5 ^ (i * 0x9E3779B1)) & 0xFFFFFFFF for i in range(32)]
            tb.write("we", 1)
            for index, value in enumerate(words):
                tb.write("waddr", index)
                tb.write("wdata", value)
                _clock_pulse(tb)
            tb.write("we", 0)
            words[0] = 0
            tb.verify_vectors(
                (
                    ({"raddr1": a, "raddr2": b}, {"rdata1": words[a], "rdata2": words[b]})
                    for a in range(32)
                    for b in range(32)
                ),
                max_gt=1_000,
            )
        finally:
            tb.sim.close()

    def test_dense_binary_rom_single_and_multi_bank(self) -> None:
        rng = random.Random(101)
        for nw, banks in ((16, 1), (32, 2), (64, 4)):
            words = [rng.randrange(1 << 16) for _ in range(nw)]
            mod = build_dense_binary_rom(words, 16, banks=banks)
            tb = CircuitHarness.for_module(mod, validate=True, verify_crosstalk=True)
            sample = list(range(nw)) if nw <= 16 else [0, 1, 7, 15, 16, 23, nw - 2, nw - 1]
            tb.verify_vectors([({"addr": a}, {"data": words[a]}) for a in sample], max_gt=600)


class TestDenseDatapathBuildingBlocks(unittest.TestCase):
    def test_dense_32_bit_core_result_and_carry(self) -> None:
        core = build_dense_alu_core(32, decoded_lsb=True)
        tb = CircuitHarness.for_module(core, validate=True, verify_crosstalk=True)
        mask = (1 << 32) - 1
        rng = random.Random(32)
        pairs = [
            (0, 0), (mask, 1), (0, 1), (0x7FFFFFFF, 1), (0x80000000, 1),
            (0x55555555, 0xAAAAAAAA), (mask, mask),
        ]
        pairs.extend((rng.getrandbits(32), rng.getrandbits(32)) for _ in range(24))
        try:
            for a, b in pairs:
                for sub, sum_off, xor_off, and_off, result in (
                    (0, 0, 1, 1, a + b),
                    (1, 0, 1, 1, a - b),
                    (0, 1, 0, 1, a ^ b),
                    (0, 1, 0, 0, a | b),
                    (0, 1, 1, 0, a & b),
                ):
                    carry = int(a >= b if sub else a + b > mask)
                    tb.verify_vectors([(
                        {"a": a, "b": b, "is_sub": sub, "nen_sum": sum_off, "nen_p": xor_off, "nen_g": and_off},
                        {"y": result & mask, "cout": carry},
                    )], max_gt=1000)
        finally:
            tb.sim.close()

    def test_folded_barrel_shifter_all_distances_at_8_and_32_bits(self) -> None:
        for width in (8, 32):
            with self.subTest(width=width):
                mask = (1 << width) - 1
                stages = width.bit_length() - 1
                data = range(256) if width == 8 else (
                    0, 1, 0x7FFFFFFF, 0x80000001, 0x55555555, 0xAAAAAAAA, mask,
                    *(1 << i for i in range(width)),
                )
                tb = CircuitHarness.for_module(
                    build_dense_barrel_shifter(width), validate=True, verify_crosstalk=True,
                )
                try:
                    for value in data:
                        signed = value - (mask + 1) if value >> (width - 1) else value
                        tb.write("data", value)
                        for shift in range(width):
                            right_select = sum(((shift >> i) & 1) << (2 * i) for i in range(stages))
                            for select, fill, expected in (
                                (right_select << 1, 0, (value << shift) & mask),
                                (right_select, 0, value >> shift),
                                (right_select, (1 << stages) - 1 if signed < 0 else 0, (signed >> shift) & mask),
                            ):
                                tb.write("sel", select)
                                tb.write("fill", fill)
                                tb.run_until_stable(max_gt=400)
                                self.assertEqual(tb.read("y"), expected, (width, value, shift, select, fill))
                finally:
                    tb.sim.close()

    def test_dense_binary_latch_and_reset_register(self) -> None:
        lat = build_dense_binary_latch(16)
        self.assertGreaterEqual(measure_occupancy(lat).occupancy, 0.48)
        tb = CircuitHarness.for_module(lat, validate=True, verify_crosstalk=True)
        tb.write("lock", 0)
        for val in (0x0000, 0xFFFF, 0xA55A, 0x1234):
            tb.write("d", val)
            tb.run_until_stable(max_gt=200)
            self.assertEqual(tb.read("q"), val)
            tb.write("lock", 1)
            tb.run_until_stable(max_gt=200)
            tb.write("d", val ^ 0xFFFF)
            tb.run_until_stable(max_gt=200)
            self.assertEqual(tb.read("q"), val)
            tb.write("lock", 0)
            tb.run_until_stable(max_gt=200)

        reg = build_dense_binary_register(8, has_reset=True)
        self.assertLess(measure_occupancy(reg).volume, 1_000)
        rtb = CircuitHarness.for_module(reg, validate=True, verify_crosstalk=True)
        rtb.write("clk", 0)
        rtb.write("we", 0)
        rtb.write("rst", 0)
        rtb.write("d", 0xAB)
        rtb.run_until_stable(max_gt=200)
        self.assertEqual(rtb.read("q"), 0)

        rtb.write("we", 1)
        rtb.write("d", 0xAB)
        rtb.run_until_stable(max_gt=200)
        rtb.write("clk", 1)
        rtb.step_rt(3)
        rtb.write("d", 0x55)
        rtb.run_until_stable(max_gt=200)
        self.assertEqual(rtb.read("q"), 0xAB)
        rtb.write("clk", 0)
        rtb.run_until_stable(max_gt=200)
        self.assertEqual(rtb.read("q"), 0xAB)

        rtb.write("we", 0)
        rtb.write("rst", 1)
        rtb.run_until_stable(max_gt=200)
        _clock_pulse(rtb, max_gt=300)
        rtb.write("rst", 0)
        rtb.run_until_stable(max_gt=200)
        self.assertEqual(rtb.read("q"), 0)

    def test_dense_32bit_latch_register_adder_and_incrementer(self) -> None:
        lat = build_dense_binary_latch(32)
        ltb = CircuitHarness.for_module(lat, validate=True, verify_crosstalk=True)
        try:
            ltb.write("lock", 0)
            ltb.write("d", 0xCAFEBABE)
            ltb.run_until_stable(max_gt=250)
            self.assertEqual(ltb.read("q"), 0xCAFEBABE)
            ltb.write("lock", 1)
            ltb.run_until_stable(max_gt=250)
            ltb.write("d", 0x12345678)
            ltb.run_until_stable(max_gt=250)
            self.assertEqual(ltb.read("q"), 0xCAFEBABE)
        finally:
            ltb.sim.close()

        reg = build_dense_binary_register(32, has_reset=True)
        rtb = CircuitHarness.for_module(reg, validate=True, verify_crosstalk=True)
        try:
            rtb.write("we", 1)
            rtb.write("rst", 0)
            rtb.write("d", 0x89ABCDEF)
            _clock_pulse(rtb, max_gt=400)
            self.assertEqual(rtb.read("q"), 0x89ABCDEF)
            rtb.write("we", 0)
            rtb.write("d", 0x01234567)
            _clock_pulse(rtb, max_gt=400)
            self.assertEqual(rtb.read("q"), 0x89ABCDEF)
            rtb.write("rst", 1)
            _clock_pulse(rtb, max_gt=400)
            rtb.write("rst", 0)
            rtb.run_until_stable(max_gt=250)
            self.assertEqual(rtb.read("q"), 0)
        finally:
            rtb.sim.close()

        add = build_folded_adder32()
        atb = CircuitHarness.for_module(add, validate=True, verify_crosstalk=True)
        try:
            atb.verify_vectors(
                [
                    ({"a": a, "b": b, "cin": c}, {"sum": (a + b + c) & 0xFFFFFFFF, "cout": int(a + b + c >= (1 << 32))})
                    for a, b, c in (
                        (0, 0, 0),
                        (0xFFFFFFFF, 1, 0),
                        (0x12345678, 0x87654321, 1),
                        (0x80000000, 0x7FFFFFFF, 1),
                    )
                ],
                max_gt=800,
            )
        finally:
            atb.sim.close()

        inc = build_folded_incrementer(30)
        itb = CircuitHarness.for_module(inc, validate=True, verify_crosstalk=True)
        try:
            itb.verify_vectors(
                [({"a": v}, {"sum": (v + 1) & 0x3FFFFFFF}) for v in (0, 1, 0x7FFF, 0x8000, 0x3FFFFFFF, 0x20007FFF)],
                max_gt=600,
            )
        finally:
            itb.sim.close()

    def test_dense_mux_2_3_4_8(self) -> None:
        for n in (2, 3, 4, 8):
            mod = build_dense_mux(n, 8)
            tb = CircuitHarness.for_module(mod, validate=True, verify_crosstalk=True)
            vals = [0x11, 0x22, 0x44, 0x88, 0xA5, 0x5A, 0xF0, 0x0F][:n]
            names = ("a", "b", "c", "d")[:n] if n <= 4 else tuple(f"in_{i}" for i in range(n))
            vecs = []
            for s in range(4 if n == 3 else n):
                inp = {names[i]: vals[i] for i in range(n)}
                inp["sel"] = s
                vecs.append((inp, {"y": vals[2] if (n == 3 and s == 3) else vals[s]}))
            tb.verify_vectors(vecs, max_gt=250)

    def test_dense_incrementer_all_eight_bit_values(self) -> None:
        mod = build_dense_incrementer(8)
        self.assertLess(measure_occupancy(mod).volume, 1_000)
        tb = CircuitHarness.for_module(mod, validate=True, verify_crosstalk=True)
        try:
            tb.verify_vectors(
                [({"a": value}, {"sum": (value + 1) & 0xFF}) for value in range(256)],
                max_gt=150,
            )
        finally:
            tb.sim.close()

    def test_dense_adder_alu_core_and_full_10op_alu8(self) -> None:
        add = build_dense_adder(8)
        self.assertLess(measure_occupancy(add).volume, 3_000)
        atb = CircuitHarness.for_module(add, validate=True, verify_crosstalk=True)
        atb.verify_vectors(
            [
                ({"a": a, "b": b, "cin": c}, {"sum": (a + b + c) & 0xFF, "cout": int(a + b + c >= 256)})
                for a, b, c in ((0, 0, 0), (255, 0, 1), (0xAA, 0x55, 1), (0x7F, 0x01, 0), (123, 45, 1))
            ],
            max_gt=300,
        )

        core = build_dense_alu_core(8)
        ctb = CircuitHarness.for_module(core, validate=True, verify_crosstalk=True)
        ctb.verify_vectors(
            [
                ({"a": 0xF0, "b": 0x3C, "is_sub": 0, "nen_sum": 0, "nen_p": 1, "nen_g": 1}, {"y": 0x2C, "cout": 1}),
                ({"a": 0xF0, "b": 0x3C, "is_sub": 1, "nen_sum": 0, "nen_p": 1, "nen_g": 1}, {"y": 0xB4, "cout": 1}),
                ({"a": 0xF0, "b": 0x3C, "is_sub": 0, "nen_sum": 1, "nen_p": 0, "nen_g": 1}, {"y": 0xCC}),
                ({"a": 0xF0, "b": 0x3C, "is_sub": 0, "nen_sum": 1, "nen_p": 0, "nen_g": 0}, {"y": 0xFC}),
                ({"a": 0xF0, "b": 0x3C, "is_sub": 0, "nen_sum": 1, "nen_p": 1, "nen_g": 0}, {"y": 0x30}),
            ],
            max_gt=300,
        )

        alu = build_dense_alu(8)
        self.assertLess(measure_occupancy(alu).volume, 60_000)
        utb = CircuitHarness.for_module(alu, validate=True, verify_crosstalk=True)
        ops = (
            AluOp.ADD,
            AluOp.SUB,
            AluOp.AND,
            AluOp.OR,
            AluOp.XOR,
            AluOp.SLL,
            AluOp.SRL,
            AluOp.SRA,
            AluOp.SLT,
            AluOp.SLTU,
        )
        pairs = ((0, 0), (0xF0, 3), (0x7F, 1), (0x80, 1), (0x55, 0xAA), (0xFF, 5), (9, 9))
        utb.verify_vectors(
            [
                (
                    {"a": a, "b": b, "op": int(op)},
                    {"result": eval_alu8(a, b, int(op))[0], "zero": int(eval_alu8(a, b, int(op))[1])},
                )
                for op in ops
                for a, b in pairs
            ],
            max_gt=400,
        )


if __name__ == "__main__":
    unittest.main()
