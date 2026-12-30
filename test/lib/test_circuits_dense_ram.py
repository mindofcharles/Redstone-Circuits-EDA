"""Unit tests for ultra-dense 3D Binary Locking-Repeater RAM and 2-Comparator Hex RAM."""

from __future__ import annotations

import random
import unittest

from circuits.lib.memory import (
    build_dense_binary_ram,
    build_dense_hex_ram,
    build_hex_ram,
)
from rsceda.export import wrap_module_for_minecraft
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.module import Module
from rsceda.sim.types import BlockType, Direction


def _clock_pulse(tb: CircuitHarness, *, max_gt: int = 4_000) -> None:
    tb.write("clk", 0)
    tb.run_until_stable(max_gt=max_gt)
    tb.write("clk", 1)
    tb.run_until_stable(max_gt=max_gt)
    tb.write("clk", 0)
    tb.run_until_stable(max_gt=max_gt)


def _volume(mod: Module) -> int:
    lo, hi = mod.bounds()
    assert lo is not None and hi is not None
    return (hi.x - lo.x + 1) * (hi.y - lo.y + 1) * (hi.z - lo.z + 1)


def _assert_barrels_unpowered(mod: Module) -> None:
    w = mod.to_world(validate=True)
    for pos, blk in w.iter_blocks():
        if blk.kind is BlockType.SIGNAL_SOURCE:
            for d in (
                Direction.NORTH,
                Direction.SOUTH,
                Direction.EAST,
                Direction.WEST,
                Direction.UP,
                Direction.DOWN,
            ):
                nb = w.get_block(pos.offset(d))
                if nb.kind is BlockType.DUST:
                    raise AssertionError(f"Dust touching barrel at {pos} via {d}")
                if nb.kind is BlockType.REPEATER and nb.facing is d.opposite:
                    raise AssertionError(f"Repeater pointing into barrel at {pos}")
                if nb.kind is BlockType.COMPARATOR and nb.facing is d.opposite:
                    raise AssertionError(f"Comparator pointing into barrel at {pos}")


def _verify_ram_functional(
    tc: unittest.TestCase,
    mod: Module,
    *,
    num_words: int,
    width: int,
    sample_addrs: list[int],
    seed: int,
) -> None:
    tb = CircuitHarness.for_module(mod, validate=True, verify_crosstalk=True)
    tb.write("clk", 0)
    tb.write("we", 0)
    tb.write("addr", 0)
    tb.write("wdata", 0)
    tb.run_until_stable(max_gt=4_000)

    # 1. Power-on glitch-free zero initialization check.
    for a in sample_addrs:
        tb.write("addr", a)
        tb.run_until_stable(max_gt=4_000)
        tc.assertEqual(tb.read("rdata"), 0, f"{mod.name} initial word {a} must be 0")

    # 2. Write diverse corner & random patterns across words and read back.
    rng = random.Random(seed)
    mask = (1 << width) - 1
    corners = [mask, 0, 0xA5A5 & mask, 0x5A5A & mask, 0x0F0F & mask, 0xF0F0 & mask, 1, 1 << (width - 1)]
    expected: dict[int, int] = {}
    for idx, a in enumerate(sample_addrs):
        val = corners[idx] if idx < len(corners) else rng.randrange(1 << width)
        tb.write("addr", a)
        tb.write("wdata", val)
        tb.write("we", 1)
        _clock_pulse(tb)
        tb.write("we", 0)
        tb.run_until_stable(max_gt=4_000)
        expected[a] = val

    for a in sample_addrs:
        tb.write("addr", a)
        tb.run_until_stable(max_gt=4_000)
        tc.assertEqual(tb.read("rdata"), expected[a], f"{mod.name} readback mismatch at word {a}")

    # 3. Verify we=0 write protection and in-place overwrite.
    target = sample_addrs[min(2, len(sample_addrs) - 1)]
    tb.write("addr", target)
    tb.write("wdata", expected[target] ^ mask)
    tb.write("we", 0)
    _clock_pulse(tb)
    tc.assertEqual(tb.read("rdata"), expected[target], f"{mod.name} we=0 corrupted word {target}")

    new_val = expected[target] ^ mask
    tb.write("we", 1)
    _clock_pulse(tb)
    tb.write("we", 0)
    tb.run_until_stable(max_gt=4_000)
    tc.assertEqual(tb.read("rdata"), new_val, f"{mod.name} overwrite failed at word {target}")


class TestDenseRamCircuits(unittest.TestCase):
    def test_dense_binary_ram_16x8_full_and_density(self) -> None:
        mod = build_dense_binary_ram(16, 8)
        vol = _volume(mod)
        occ = len(mod) / vol
        lo, hi = mod.bounds()
        assert lo is not None and hi is not None
        core_blk = sum(1 for p in mod._blocks if p.x >= 0 and 3 <= p.y <= hi.y - 2)
        core_vol = (hi.x + 1) * ((hi.y - 2) - 3 + 1) * (hi.z - lo.z + 1)
        core_occ = core_blk / core_vol

        self.assertLess(vol, 10_000)
        self.assertGreaterEqual(occ, 0.58)
        self.assertGreaterEqual(core_occ, 0.68)
        self.assertLess(vol, _volume(build_hex_ram(16, 8)) * 0.25)

        _verify_ram_functional(
            self, mod, num_words=16, width=8, sample_addrs=list(range(16)), seed=11
        )
        wrap_module_for_minecraft(mod).to_world(validate=True)

    def test_dense_binary_ram_multi_sizes_and_refresh_slices(self) -> None:
        for nw, w, addrs in (
            (8, 8, list(range(8))),
            (32, 8, [0, 1, 6, 7, 8, 12, 13, 17, 18, 25, 31]),
            (16, 16, [0, 3, 7, 8, 12, 15]),
        ):
            mod = build_dense_binary_ram(nw, w)
            _verify_ram_functional(self, mod, num_words=nw, width=w, sample_addrs=addrs, seed=nw + w)

    def test_dense_hex_ram_16x8_full_and_density(self) -> None:
        mod = build_dense_hex_ram(16, 8)
        _assert_barrels_unpowered(mod)
        vol = _volume(mod)
        core_blk = sum(1 for p in mod._blocks if 0 <= p.x < 16 and 4 <= p.y < 20 and 0 <= p.z < 20)
        core_occ = core_blk / (16 * 16 * 20)

        self.assertGreaterEqual(core_occ, 0.45)
        self.assertLess(vol, _volume(build_hex_ram(16, 8)) * 0.65)

        _verify_ram_functional(
            self, mod, num_words=16, width=8, sample_addrs=list(range(16)), seed=23
        )
        wrap_module_for_minecraft(mod).to_world(validate=True)

    def test_dense_hex_ram_multi_sizes(self) -> None:
        for nw, w, addrs in (
            (8, 8, list(range(8))),
            (32, 8, [0, 1, 3, 4, 7, 15, 16, 24, 31]),
            (16, 16, [0, 3, 4, 11, 12, 15]),
        ):
            mod = build_dense_hex_ram(nw, w)
            _assert_barrels_unpowered(mod)
            _verify_ram_functional(self, mod, num_words=nw, width=w, sample_addrs=addrs, seed=nw * 7 + w)


if __name__ == "__main__":
    unittest.main()
