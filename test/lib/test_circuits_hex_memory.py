"""Unit tests for 4-bit Hex (Signal Strength 0..15) codecs and analog down-shafts."""

from __future__ import annotations

import unittest

from circuits.lib.memory import (
    build_hex_adc4,
    build_hex_dac4,
    place_analog_down_step_4,
)
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, BlockType, ComparatorMode, Direction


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


class TestHexCodecCircuits(unittest.TestCase):
    def test_hex_dac4_adc4_tiled_and_down_shaft_exhaustive(self) -> None:
        dac = build_hex_dac4()
        adc = build_hex_adc4()
        _assert_barrels_unpowered(dac)
        _assert_barrels_unpowered(adc)

        # Two tiled 8-wide DAC->ADC channels side-by-side verifying 0..15 exact roundtrip.
        tiled = Module("hex_codec_tiled")
        for idx, x0 in enumerate((0, 8)):
            di = tiled.place(dac, at=(x0, 0, 0), name=f"dac{idx}")
            ai = tiled.place(adc, at=(x0, 0, 13), name=f"adc{idx}")
            tiled.set_block((x0 + 6, 0, 11), Block.solid(), net=f"link{idx}")
            tiled.allow_net_coupling(f"dac{idx}.out", f"link{idx}")
            tiled.set_block((x0 + 5, -1, 11), Block.solid(), allow_shared_solid=True)
            tiled.set_block(
                (x0 + 5, 0, 11),
                Block.comparator(Direction.WEST, ComparatorMode.COMPARE),
                net=f"link{idx}",
            )
            tiled.set_block((x0 + 4, -1, 11), Block.solid(), allow_shared_solid=True)
            tiled.set_block(
                (x0 + 4, 0, 11),
                Block.comparator(Direction.WEST, ComparatorMode.COMPARE),
                net=f"link{idx}",
            )
            tiled.set_block((x0 + 3, 0, 11), Block.solid(), net=f"link{idx}")
            tiled.set_block((x0 + 3, -1, 12), Block.solid(), allow_shared_solid=True)
            tiled.set_block(
                (x0 + 3, 0, 12),
                Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
                net=f"link{idx}",
            )
            tiled.allow_net_coupling(f"link{idx}", f"adc{idx}.s3")
            tiled.add_bus(
                f"d{idx}", di.bus("d").positions, PortDirection.INPUT, signal_dir=Direction.SOUTH
            )
            tiled.add_bus(
                f"q{idx}", ai.bus("q").positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH
            )

        tb = CircuitHarness.for_module(tiled, verify_crosstalk=True)
        for v0 in range(16):
            v1 = (15 - v0) ^ 0x5
            tb.write("d0", v0)
            tb.write("d1", v1)
            tb.run_until_stable()
            self.assertEqual(tb.read("q0"), v0)
            self.assertEqual(tb.read("q1"), v1)

        # Lossless Y=8 -> Y=4 -> Y=0 analog down-shaft roundtrip for all 16 values.
        shaft = Module("hex_down_shaft")
        di = shaft.place(dac, at=(0, 8, 0), name="dac")
        shaft.set_block((6, 8, 11), Block.solid(), net="s")
        shaft.allow_net_coupling("dac.out", "s")
        for x in (5, 4):
            shaft.set_block((x, 7, 11), Block.glass())
            shaft.set_block(
                (x, 8, 11), Block.comparator(Direction.WEST, ComparatorMode.COMPARE), net="s"
            )
        shaft.set_block((3, 8, 11), Block.solid(), net="s")
        place_analog_down_step_4(shaft, x0=3, y_top=8, z0=12, net="s")
        shaft.set_block((5, 4, 11), Block.solid(), net="s")
        shaft.set_block((4, 3, 11), Block.glass())
        shaft.set_block(
            (4, 4, 11), Block.comparator(Direction.WEST, ComparatorMode.COMPARE), net="s"
        )
        shaft.set_block((3, 4, 11), Block.solid(), net="s")
        place_analog_down_step_4(shaft, x0=3, y_top=4, z0=12, net="s")
        shaft.set_block((5, 0, 11), Block.solid(), net="s")
        shaft.set_block((4, -1, 11), Block.solid(), allow_shared_solid=True)
        shaft.set_block(
            (4, 0, 11), Block.comparator(Direction.WEST, ComparatorMode.COMPARE), net="s"
        )
        shaft.set_block((3, 0, 11), Block.solid(), net="s")
        ai = shaft.place(adc, at=(0, 0, 17), name="adc")
        for zz in range(12, 17):
            shaft.set_block((3, -1, zz), Block.solid(), allow_shared_solid=True)
            shaft.set_block(
                (3, 0, zz), Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE), net="s"
            )
        shaft.allow_net_coupling("s", "adc.s3")
        shaft.add_bus("d", di.bus("d").positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
        shaft.add_bus("q", ai.bus("q").positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)

        tbs = CircuitHarness.for_module(shaft, verify_crosstalk=True)
        for v in range(16):
            tbs.write("d", v)
            tbs.run_until_stable()
            self.assertEqual(tbs.read("q"), v)


if __name__ == "__main__":
    unittest.main()
