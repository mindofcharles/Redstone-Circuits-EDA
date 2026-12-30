"""Unit tests for true-3D vertical-slice arithmetic modules and dead-end wire audits."""

from __future__ import annotations

import random
import unittest

from circuits.lib.arithmetic import AluOp
from circuits.lib.legacy.arithmetic import (
    build_alu,
    build_alu_control_pla,
    build_compact_3d_alu,
    build_compact_shifter_3d,
    build_lateral_adder,
    build_unified_alu_core,
)
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.module import Module
from rsceda.sim.types import BlockType, Direction, Vec3


def _find_dead_end_wires(mod: Module) -> tuple[list[Vec3], list[Vec3], list[Vec3]]:
    """Return ``(dead_front_diodes, dead_rear_diodes, dead_dust_tips)`` outside module ports."""
    port_pos: set[Vec3] = set()
    for port in mod.ports.values():
        port_pos.add(port.pos)
    for bus in mod.buses.values():
        port_pos.update(bus.positions)

    dead_front: list[Vec3] = []
    dead_rear: list[Vec3] = []
    dead_dust: list[Vec3] = []

    for pos, blk in mod._blocks.items():
        if blk.kind in (BlockType.REPEATER, BlockType.COMPARATOR):
            front = pos.offset(blk.facing)
            rear = pos.offset(blk.facing.opposite)
            if mod.get_block(front).kind is BlockType.AIR and pos not in port_pos:
                dead_front.append(pos)
            if mod.get_block(rear).kind is BlockType.AIR and pos not in port_pos:
                dead_rear.append(pos)
        elif blk.kind is BlockType.DUST and pos not in port_pos:
            conns = 0
            for d in (Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST):
                nb = pos.offset(d)
                if mod.get_block(nb).kind in (
                    BlockType.DUST,
                    BlockType.SOLID,
                    BlockType.TORCH,
                    BlockType.REPEATER,
                    BlockType.COMPARATOR,
                    BlockType.REDSTONE_BLOCK,
                    BlockType.TARGET,
                ):
                    conns += 1
                if mod.get_block(Vec3(nb.x, nb.y + 1, nb.z)).kind is BlockType.DUST:
                    conns += 1
                if mod.get_block(Vec3(nb.x, nb.y - 1, nb.z)).kind is BlockType.DUST:
                    conns += 1
            below = Vec3(pos.x, pos.y - 1, pos.z)
            if mod.get_block(below).kind is BlockType.SOLID:
                for d in (
                    Direction.NORTH,
                    Direction.SOUTH,
                    Direction.EAST,
                    Direction.WEST,
                    Direction.UP,
                    Direction.DOWN,
                ):
                    if mod.get_block(below.offset(d)).kind in (
                        BlockType.TORCH,
                        BlockType.REPEATER,
                        BlockType.COMPARATOR,
                    ):
                        conns += 1
            if conns <= 1:
                dead_dust.append(pos)

    return dead_front, dead_rear, dead_dust


class TestVerticalAluModules(unittest.TestCase):
    def test_lateral_adder_1b_4b_8b_with_flags_and_crosstalk(self) -> None:
        for width in (1, 4, 8):
            mod = build_lateral_adder(width, slice_pitch=4, include_zero=True)
            tb = CircuitHarness.for_module(mod, verify_crosstalk=True)
            mask = (1 << width) - 1
            half = 1 << (width - 1)
            vectors = []
            cases = [
                (0, 0, 0),
                (0, 0, 1),
                (mask, 0, 1),
                (half - 1, 1, 0),
                (half, half, 0),
                (mask, mask, 1),
            ]
            for a, b, cin in cases:
                a_m = a & mask
                b_m = b & mask
                total = a_m + b_m + cin
                s = total & mask
                cout = (total >> width) & 1
                neg = (s >> (width - 1)) & 1
                sa = (a_m >> (width - 1)) & 1
                sb = (b_m >> (width - 1)) & 1
                ovf = 1 if (sa == sb and neg != sa) else 0
                vectors.append(
                    (
                        {"a": a_m, "b": b_m, "cin": cin},
                        {
                            "sum": s,
                            "cout": cout,
                            "zero": 1 if s == 0 else 0,
                            "negative": neg,
                            "overflow": ovf,
                        },
                    )
                )
            with self.subTest(width=width):
                tb.verify_vectors(vectors, max_gt=800)

    def test_alu_control_pla_exhaustive_all_16_opcodes(self) -> None:
        mod = build_alu_control_pla()
        tb = CircuitHarness.for_module(mod, verify_crosstalk=True)
        vectors = []
        for op in range(16):
            b0 = (op >> 0) & 1
            b1 = (op >> 1) & 1
            b2 = (op >> 2) & 1
            b3 = (op >> 3) & 1
            is_cmp = (1 - b2) & b1
            vectors.append(
                (
                    {"op": op},
                    {
                        "arith": b3,
                        "is_sub": b3 | is_cmp,
                        "n_en_cin": b2,
                        "n_en_s": b0 | is_cmp,
                        "n_en_g": 1 - (b2 & b1),
                        "n_en_sltu": 1 - ((1 - b2) & b1 & b0),
                        "n_en_slt": 1 - ((1 - b2) & b1 & (1 - b0)),
                        "n_en_sll": 1 - ((1 - b2) & (1 - b1) & b0),
                        "n_en_sr": 1 - (b2 & (1 - b1) & b0),
                    },
                )
            )
        tb.verify_vectors(vectors, max_gt=500)

    def test_unified_alu_core_all_modes_and_off(self) -> None:
        modes = {
            "ADD": (0, 0, 0, 1, 1, 1),
            "SUB": (1, 0, 0, 1, 1, 1),
            "XOR": (0, 1, 0, 1, 1, 1),
            "AND": (0, 1, 1, 0, 1, 1),
            "OR": (0, 1, 0, 0, 1, 1),
            "SLT": (1, 0, 1, 1, 0, 1),
            "SLTU": (1, 0, 1, 1, 1, 0),
            "OFF": (0, 1, 1, 1, 1, 1),
        }
        mod = build_unified_alu_core(8, slice_pitch=4)
        tb = CircuitHarness.for_module(mod, verify_crosstalk=True)
        pairs = [(0x00, 0x00), (0x7F, 0x01), (0x80, 0x01), (0xA5, 0x3C), (0xFF, 0x01)]
        vectors = []
        for name, (is_sub, n_en_cin, n_en_s, n_en_g, n_en_slt, n_en_sltu) in modes.items():
            for a, b in pairs:
                sa = a - 256 if a >= 128 else a
                sb = b - 256 if b >= 128 else b
                if name == "ADD":
                    exp = (a + b) & 0xFF
                elif name == "SUB":
                    exp = (a - b) & 0xFF
                elif name == "XOR":
                    exp = a ^ b
                elif name == "AND":
                    exp = a & b
                elif name == "OR":
                    exp = a | b
                elif name == "SLT":
                    exp = 1 if sa < sb else 0
                elif name == "SLTU":
                    exp = 1 if a < b else 0
                else:
                    exp = 0
                vectors.append(
                    (
                        {
                            "a": a,
                            "b": b,
                            "is_sub": is_sub,
                            "n_en_cin": n_en_cin,
                            "n_en_s": n_en_s,
                            "n_en_g": n_en_g,
                            "n_en_slt": n_en_slt,
                            "n_en_sltu": n_en_sltu,
                        },
                        {"out": exp},
                    )
                )
        tb.verify_vectors(vectors, max_gt=1_000)

    def test_compact_shifter_3d_folded_and_unfolded(self) -> None:
        rng = random.Random(99)
        for width in (4, 8):
            mask = (1 << width) - 1
            half = 1 << (width - 1)
            for left in (True, False):
                mod = build_compact_shifter_3d(width, left=left, folded=True)
                tb = CircuitHarness.for_module(mod, verify_crosstalk=True)
                vals = [0, 1, half, mask, rng.randint(0, mask)]
                vectors = []
                for a in vals:
                    for sh in range(width):
                        if left:
                            vectors.append(({"a": a, "shamt": sh}, {"out": (a << sh) & mask}))
                        else:
                            sa = a - (1 << width) if a >= half else a
                            vectors.append(({"a": a, "shamt": sh, "arith": 0}, {"out": a >> sh}))
                            vectors.append(
                                ({"a": a, "shamt": sh, "arith": 1}, {"out": (sa >> sh) & mask})
                            )
                with self.subTest(width=width, left=left):
                    tb.verify_vectors(vectors, max_gt=800)

    def test_compact_3d_alu_zero_dead_end_wires(self) -> None:
        for width in (4, 8, 32):
            mod = build_compact_3d_alu(width)
            dead_front, dead_rear, dead_dust = _find_dead_end_wires(mod)
            with self.subTest(width=width):
                self.assertEqual(dead_front, [], f"ALU({width}) has dead-front diodes: {dead_front}")
                self.assertEqual(dead_rear, [], f"ALU({width}) has dead-rear diodes: {dead_rear}")
                self.assertEqual(dead_dust, [], f"ALU({width}) has dangling dust tips: {dead_dust}")

    def test_spacious_alu8_has_no_riser_stubs_or_unused_adder_zero(self) -> None:
        mod = build_alu(8, layout="spacious")
        for pos, net in mod._nets.items():
            # Classic ALU passes include_zero=False to its internal adder.
            self.assertNotEqual(net, "adder.flag_zero")
            # Upper shamt levels of b[0..2] risers must not extend East stubs to x=3..7.
            if net in ("alu_b_0", "alu_b_1", "alu_b_2") and pos.y > 16:
                self.assertNotIn(pos.x, (4, 5, 6, 7), f"Unused East riser stub at {pos} ({net})")


if __name__ == "__main__":
    unittest.main()
