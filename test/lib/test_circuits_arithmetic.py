"""Unit tests for crossbar interconnect, adders, barrel shifter, and parameterized ALU."""

import random
import unittest

from circuits.lib.arithmetic import AluOp
from circuits.lib.common import build_crossbar
from circuits.lib.legacy.arithmetic import (
    build_alu,
    build_barrel_shifter,
    build_full_adder,
    build_half_adder,
    build_ripple_carry_adder,
)
from rsceda.hdl.backplane import BackplaneRouter
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Direction, Vec3


def _to_signed(val: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    return val - (1 << width) if (val & sign_bit) else val


def _alu_reference(a: int, b: int, op: AluOp, width: int) -> tuple[int, int]:
    """Compute (result, zero) matching RV32I ALU semantics for any power-of-2 width."""
    mask = (1 << width) - 1
    shamt_mask = width - 1
    shamt = b & shamt_mask
    if op is AluOp.ADD:
        res = (a + b) & mask
    elif op is AluOp.SUB:
        res = (a - b) & mask
    elif op is AluOp.AND:
        res = a & b
    elif op is AluOp.OR:
        res = a | b
    elif op is AluOp.XOR:
        res = a ^ b
    elif op is AluOp.SLL:
        res = (a << shamt) & mask
    elif op is AluOp.SRL:
        res = (a & mask) >> shamt
    elif op is AluOp.SRA:
        res = (_to_signed(a, width) >> shamt) & mask
    elif op is AluOp.SLT:
        res = 1 if _to_signed(a, width) < _to_signed(b, width) else 0
    elif op is AluOp.SLTU:
        res = 1 if (a & mask) < (b & mask) else 0
    else:
        raise ValueError(f"Unsupported op: {op}")
    return res, int(res == 0)


class TestArithmeticCircuits(unittest.TestCase):
    def test_crossbar_permutation_and_fanout(self) -> None:
        m = Module("cb_test")
        # 4 inputs at z=0,2,4,6 -> reverse + fanout bit 0 to two outputs!
        routes = [
            (0, 6, "n0"),
            (0, 8, "n0"),
            (2, 4, "n1"),
            (4, 2, "n2"),
            (6, 0, "n3"),
        ]
        cb = build_crossbar(m, x_in=0, y_base=1, routes=routes)
        m.add_bus(
            "in",
            [Vec3(0, 1, z) for z in (0, 2, 4, 6)],
            PortDirection.INPUT,
            signal_dir=Direction.EAST,
        )
        m.add_bus(
            "out",
            [cb.dst_positions[z] for z in (0, 2, 4, 6, 8)],
            PortDirection.OUTPUT,
            signal_dir=Direction.EAST,
        )
        tb = CircuitHarness.for_module(m, verify_crosstalk=True)
        for v in range(16):
            b0 = (v >> 0) & 1
            b1 = (v >> 1) & 1
            b2 = (v >> 2) & 1
            b3 = (v >> 3) & 1
            expected = b3 | (b2 << 1) | (b1 << 2) | (b0 << 3) | (b0 << 4)
            tb.verify_vectors([({"in": v}, {"out": expected})])

    def test_half_adder_and_full_adder(self) -> None:
        ha = build_half_adder()
        for use_ref in (False, True):
            tb = CircuitHarness.for_module(ha, verify_crosstalk=True, use_reference=use_ref)
            tb.verify_vectors(
                [
                    ({"a": a, "b": b}, {"sum": a ^ b, "cout": a & b})
                    for a in (0, 1)
                    for b in (0, 1)
                ]
            )

        fa = build_full_adder()
        for use_ref in (False, True):
            tb = CircuitHarness.for_module(fa, verify_crosstalk=True, use_reference=use_ref)
            tb.verify_vectors(
                [
                    (
                        {"a": a, "b": b, "cin": c},
                        {"sum": (a + b + c) & 1, "cout": (a + b + c) >> 1},
                    )
                    for a in (0, 1)
                    for b in (0, 1)
                    for c in (0, 1)
                ]
            )

    def test_ripple_carry_adder_4bit_and_8bit_with_flags(self) -> None:
        tb4 = CircuitHarness.for_module(build_ripple_carry_adder(4), verify_crosstalk=True)
        cases4 = [
            (0, 0, 0),
            (5, 3, 0),
            (7, 1, 0),   # signed overflow: +7 + +1 = -8
            (8, 8, 0),   # signed overflow: -8 + -8 = 0, cout=1, zero=1
            (15, 0, 1),  # 15 + 0 + 1 = 0, cout=1, zero=1
            (6, 9, 1),   # 6 + (~6) + 1 = 0 (6 - 6)
            (12, 13, 0),
        ]
        for a, b, cin in cases4:
            total = a + b + cin
            s = total & 0xF
            cout = (total >> 4) & 1
            zero = int(s == 0)
            neg = (s >> 3) & 1
            # Two's complement overflow: inputs same sign, output opposite sign.
            ovf = int(((a ^ s) & (b ^ s) & 0x8) != 0)
            tb4.verify_vectors(
                [
                    (
                        {"a": a, "b": b, "cin": cin},
                        {
                            "sum": s,
                            "cout": cout,
                            "zero": zero,
                            "negative": neg,
                            "overflow": ovf,
                        },
                    )
                ]
            )

        # 8-bit randomized + edge cases
        tb8 = CircuitHarness.for_module(build_ripple_carry_adder(8), verify_crosstalk=True)
        rng = random.Random(42)
        pairs8 = [(0, 0, 0), (255, 1, 0), (127, 1, 0), (128, 128, 0), (200, 100, 1)]
        pairs8.extend(
            (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 1))
            for _ in range(15)
        )
        for a, b, cin in pairs8:
            total = a + b + cin
            s = total & 0xFF
            cout = (total >> 8) & 1
            ovf = int(((a ^ s) & (b ^ s) & 0x80) != 0)
            tb8.verify_vectors(
                [
                    (
                        {"a": a, "b": b, "cin": cin},
                        {
                            "sum": s,
                            "cout": cout,
                            "zero": int(s == 0),
                            "negative": (s >> 7) & 1,
                            "overflow": ovf,
                        },
                    )
                ]
            )

    def test_barrel_shifter_4bit_and_8bit(self) -> None:
        tb4 = CircuitHarness.for_module(build_barrel_shifter(4), verify_crosstalk=True)
        vectors4 = []
        for a in (0b0000, 0b0101, 0b1011, 0b1000, 0b1111):
            for shamt in range(4):
                vectors4.append(
                    ({"a": a, "shamt": shamt, "dir_right": 0, "arith": 0}, {"out": (a << shamt) & 0xF})
                )
                vectors4.append(
                    ({"a": a, "shamt": shamt, "dir_right": 1, "arith": 0}, {"out": a >> shamt})
                )
                vectors4.append(
                    (
                        {"a": a, "shamt": shamt, "dir_right": 1, "arith": 1},
                        {"out": (_to_signed(a, 4) >> shamt) & 0xF},
                    )
                )
        tb4.verify_vectors(vectors4)

        tb8 = CircuitHarness.for_module(build_barrel_shifter(8), verify_crosstalk=True)
        vectors8 = [
            ({"a": 0x81, "shamt": 3, "dir_right": 0, "arith": 0}, {"out": (0x81 << 3) & 0xFF}),
            ({"a": 0x81, "shamt": 3, "dir_right": 1, "arith": 0}, {"out": 0x81 >> 3}),
            ({"a": 0x81, "shamt": 3, "dir_right": 1, "arith": 1}, {"out": (_to_signed(0x81, 8) >> 3) & 0xFF}),
            ({"a": 0x7E, "shamt": 4, "dir_right": 1, "arith": 1}, {"out": 0x7E >> 4}),
            ({"a": 0xA5, "shamt": 7, "dir_right": 1, "arith": 1}, {"out": 0xFF}),
        ]
        tb8.verify_vectors(vectors8)

    def test_alu_8bit_all_ten_operations(self) -> None:
        alu8 = build_alu(8)
        tb = CircuitHarness.for_module(alu8, verify_crosstalk=True)
        test_pairs = [
            (0x00, 0x00),
            (0x05, 0x03),
            (0x03, 0x05),
            (0x7F, 0x01),  # +127, +1 (signed overflow on ADD)
            (0x80, 0x01),  # -128, +1 (signed < unsigned >, SRA negative!)
            (0xFF, 0x02),  # -1, 2
            (0xA5, 0x3C),
            (0x81, 0x04),
        ]
        vectors = []
        for op in AluOp:
            for a, b in test_pairs:
                res, z = _alu_reference(a, b, op, 8)
                vectors.append(
                    (
                        {"a": a, "b": b, "op": int(op)},
                        {"result": res, "zero": z, "negative": (res >> 7) & 1},
                    )
                )
        tb.verify_vectors(vectors, max_gt=2_000)

    def test_alu_32bit_rv32i_operations(self) -> None:
        """Verify a full 32-bit RV32I ALU builds cleanly and executes all 10 ops."""
        alu32 = build_alu(32)
        tb = CircuitHarness.for_module(alu32, verify_crosstalk=True)
        cases = [
            (AluOp.ADD, 0x12345678, 0x00000001),
            (AluOp.ADD, 0xFFFFFFFF, 0x00000001),  # wraps to 0, zero=1
            (AluOp.SUB, 0x00000010, 0x00000020),  # negative result
            (AluOp.AND, 0xF0F0AA55, 0x0FF0F00F),
            (AluOp.OR, 0xF0F00000, 0x0000AA55),
            (AluOp.XOR, 0xDEADBEEF, 0xCAFEBABE),
            (AluOp.SLL, 0x00000001, 31),
            (AluOp.SRL, 0x80000000, 31),
            (AluOp.SRA, 0x80000000, 31),          # sign-extends to 0xFFFFFFFF
            (AluOp.SRA, 0x40000000, 4),           # positive stays 0-filled
            (AluOp.SLT, 0xFFFFFFFF, 0x00000001),  # -1 < +1 -> 1
            (AluOp.SLTU, 0xFFFFFFFF, 0x00000001), # 0xFFFFFFFF < 1 -> 0
        ]
        vectors = []
        for op, a, b in cases:
            res, z = _alu_reference(a, b, op, 32)
            vectors.append(
                (
                    {"a": a, "b": b, "op": int(op)},
                    {"result": res, "zero": z, "negative": (res >> 31) & 1},
                )
            )
        tb.verify_vectors(vectors, max_gt=5_000)

    def test_backplane_router_bidirectional_fanout(self) -> None:
        m = Module("bp_unit_test")
        bp = BackplaneRouter(m, z_south_edge=0)
        in_pos = []
        out_pos = []
        for i in range(6):
            sx = bp.alloc_x_near(i * 15)
            d1 = bp.alloc_x_near(90 - i * 11)
            d2 = bp.alloc_x_near(i * 15 + 3)
            d3 = bp.alloc_x_near(i * 15 - 3)
            net = bp.add_net(f"n{i}", src_x=sx, dst_xs=[d1, d2, d3])
            in_pos.append(net.src_entry)
            out_pos.extend(net.dst_exits)
        m.add_bus("inp", in_pos, PortDirection.INPUT, signal_dir=Direction.NORTH)
        m.add_bus("out", out_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)

        tb = CircuitHarness.for_module(m, verify_crosstalk=True)
        vectors = []
        for val in (0x00, 0x3F, 0x15, 0x2A, 0x01, 0x20):
            exp = 0
            for i in range(6):
                if (val >> i) & 1:
                    exp |= 0b111 << (3 * i)
            vectors.append(({"inp": val}, {"out": exp}))
        tb.verify_vectors(vectors, max_gt=500)

    def test_backplane_router_multifloor_packed_col_clearance_2(self) -> None:
        m = Module("bp_multifloor_test")
        bp = BackplaneRouter(
            m,
            z_south_edge=0,
            z_north_edge=-30,
            col_clearance=2,
            track_floors=4,
            pack_tracks=True,
        )
        specs = []
        for i in range(10):
            sx = bp.reserve_x(i * 4)
            d1 = bp.reserve_x(42 + i * 4)
            d2 = bp.reserve_x(2 + i * 4)
            specs.append(
                (
                    f"n{i}",
                    sx,
                    [d1, d2],
                    "south" if i % 2 == 0 else "north",
                    ["south", "north"],
                    i == 0,
                )
            )
        nets = bp.route_packed(specs)
        self.assertEqual(bp.y_dst, 20)
        self.assertLessEqual(bp.num_groups, 3)

        for i in range(10):
            net = nets[f"n{i}"]
            m.add_port(
                f"in_{i}",
                net.src_entry,
                PortDirection.INPUT,
                signal_dir=Direction.NORTH if i % 2 == 0 else Direction.SOUTH,
            )
            m.add_port(
                f"out_s_{i}",
                net.dst_exits[0],
                PortDirection.OUTPUT,
                signal_dir=Direction.SOUTH,
            )
            m.add_port(
                f"out_n_{i}",
                net.dst_exits[1],
                PortDirection.OUTPUT,
                signal_dir=Direction.NORTH,
            )

        tb = CircuitHarness.for_module(m, verify_crosstalk=True)
        for pattern in (0x000, 0x3FF, 0x2AA, 0x155, 0x1E3):
            for i in range(10):
                tb.write(f"in_{i}", (pattern >> i) & 1)
            tb.run_until_stable(800)
            for i in range(10):
                exp = (pattern >> i) & 1
                self.assertEqual(tb.read(f"out_s_{i}"), exp)
                self.assertEqual(tb.read(f"out_n_{i}"), exp)


if __name__ == "__main__":
    unittest.main()
