"""Unit tests for generic 3D abutment, blade tiling, density metrics, and 3D macro routing."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from circuits.lib.memory.dense_binary_ram import build_dense_binary_ram
from circuits.lib.memory.dense_binary_rom import build_dense_binary_rom
from circuits.stdcells.netlists import synthesize_adder_3d
from rsceda.eda.macro_router import MacroNet, MacroPin, route_macros_3d
from rsceda.hdl.abutment import (
    connect_abutted_bus_z,
    measure_occupancy,
    place_face_abutted,
)
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, BlockType, Direction, Vec3


def _build_dummy_bus_module(
    name: str,
    xs: list[int],
    *,
    y_in: int = 1,
    y_out: int = 1,
) -> Module:
    """Create a simple South-flowing pass-through bus module at arbitrary X bit positions."""
    m = Module(name)
    in_pos: list[Vec3] = []
    out_pos: list[Vec3] = []
    for i, x in enumerate(xs):
        net = f"b_{i}"
        m.set_block((x, y_in - 1, 0), Block.solid() if y_in <= 1 else Block.glass(), allow_shared_solid=True)
        m.set_block((x, y_in, 0), Block.repeater(Direction.SOUTH, delay=1), net=net)
        m.set_block((x, y_out - 1, 1), Block.solid() if y_out <= 1 else Block.glass(), allow_shared_solid=True)
        m.set_block((x, y_out, 1), Block.repeater(Direction.SOUTH, delay=1), net=net)
        in_pos.append(Vec3(x, y_in, 0))
        out_pos.append(Vec3(x, y_out, 1))
    m.add_bus("d", in_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("q", out_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


class TestGenericAbutmentAndMacroRouter(unittest.TestCase):
    def test_torch_free_clock_routes_across_a_height_change(self) -> None:
        for backend in ("native", "python"):
            with self.subTest(backend=backend):
                top = Module("torch_free_clock")
                src = Vec3(0, 1, 0)
                dst = Vec3(0, 9, 3)
                for pos, name in ((src, "source"), (dst, "destination")):
                    top.set_block(pos.down(), Block.glass())
                    top.set_block(pos, Block.repeater(Direction.SOUTH), net=name)
                nets = [MacroNet(
                    "clk", MacroPin(src, Direction.SOUTH, "source"),
                    [MacroPin(dst, Direction.SOUTH, "destination")], allow_torch_vias=False,
                )]
                if backend == "python":
                    with patch("rsceda.eda.router.pathfinder.load_native_router", return_value=None):
                        res = route_macros_3d(top, nets)
                else:
                    res = route_macros_3d(top, nets)
                self.assertTrue(res.success, res)
                world = top.to_world(validate=True, verify_crosstalk=True)
                self.assertFalse(any(block.kind is BlockType.TORCH for _, block in world.iter_blocks()))

    def test_measure_occupancy_and_place_face_abutted(self) -> None:
        a = _build_dummy_bus_module("blk_a", [0, 2, 4, 6])
        rep = measure_occupancy(a)
        self.assertEqual(rep.size, Vec3(7, 2, 2))
        self.assertEqual(rep.volume, 28)
        self.assertEqual(rep.block_count, 16)
        self.assertAlmostEqual(rep.occupancy, 16 / 28, places=6)

        parent = Module("abut_test")
        i0 = parent.place(a, at=(0, 0, 0), name="a0")
        lo, hi = i0.bounds()
        i_south = place_face_abutted(parent, a, anchor_lo=lo, anchor_hi=hi, face=Direction.SOUTH, gap=2, name="a_s")
        i_east = place_face_abutted(parent, a, anchor_lo=lo, anchor_hi=hi, face=Direction.EAST, gap=3, name="a_e")
        i_up = place_face_abutted(parent, a, anchor_lo=lo, anchor_hi=hi, face=Direction.UP, gap=1, name="a_u")

        self.assertEqual(i_south.bounds()[0].z, hi.z + 3)
        self.assertEqual(i_east.bounds()[0].x, hi.x + 4)
        self.assertEqual(i_up.bounds()[0].y, hi.y + 2)

    def test_connect_abutted_bus_z_pitch_adapt_and_crosstalk(self) -> None:
        # Source has mirrored-pair blade pitch (0, 4, 6, 10); dest has col_pitch=2 (0, 2, 4, 6).
        src_mod = _build_dummy_bus_module("src_blade", [0, 4, 6, 10], y_in=1, y_out=1)
        dst_mod = _build_dummy_bus_module("dst_slice", [0, 2, 4, 6], y_in=1, y_out=1)

        top = Module("seam_pitch_adapt")
        i_src = top.place(src_mod, at=(0, 0, 0), name="s")
        lo, hi = i_src.bounds()
        i_dst = place_face_abutted(
            top, dst_mod, anchor_lo=lo, anchor_hi=hi, face=Direction.SOUTH, gap=18, name="d"
        )
        src_p = i_src.bus_positions("q")
        dst_p = i_dst.bus_positions("d")
        connect_abutted_bus_z(
            top,
            src_p,
            dst_p,
            net_prefix="seam",
            src_nets=[top._nets.get(p) for p in src_p],
            dst_nets=[top._nets.get(p) for p in dst_p],
        )
        top.add_bus("d", i_src.bus_positions("d"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
        top.add_bus("q", i_dst.bus_positions("q"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)

        tb = CircuitHarness.for_module(top, validate=True, verify_crosstalk=True)
        tb.verify_vectors([({"d": v}, {"q": v}) for v in range(16)], max_gt=200)

    def test_route_macros_3d_rom_plus_adder_end_to_end(self) -> None:
        # Place a dense binary ROM (8x4) and a 3D-synthesized 4-bit adder face-abutted,
        # then automatically route ROM.data -> adder.a with route_macros_3d!
        rom_words = [3, 5, 9, 12, 0, 15, 6, 10]
        rom_mod = build_dense_binary_rom(rom_words, 4)
        add_mod = synthesize_adder_3d(4, verify=False, tighten=False).module

        top = Module("macro_rom_add")
        rom_i = top.place(rom_mod, at=(0, 0, 0), name="rom")
        r_lo, r_hi = rom_i.bounds()
        add_i = place_face_abutted(
            top,
            add_mod,
            anchor_lo=r_lo,
            anchor_hi=r_hi,
            face=Direction.SOUTH,
            gap=5,
            align_y=r_lo.y + 4,
            name="add",
        )

        rom_data = MacroPin.from_bus(rom_i, "data", top)
        add_a = MacroPin.from_bus(add_i, "a", top)
        nets = [
            MacroNet(f"rom_to_a_{b}", rom_data[b], [add_a[b]])
            for b in range(4)
        ]

        res = route_macros_3d(top, nets, margin_x=3, margin_y=3, margin_z=3)
        self.assertTrue(res.success, f"route_macros_3d failed: {res}")
        self.assertEqual(res.crosstalk_issues, 0)

        top.add_bus("addr", rom_i.bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
        add_b_bus = add_i.bus("b")
        top.add_bus(
            "b",
            add_b_bus.positions,
            PortDirection.INPUT,
            signal_dir=add_b_bus.signal_dir,
            signal_dirs=add_b_bus.signal_dirs,
        )
        add_cin = add_i.port("cin")
        top.add_port("cin", add_cin.pos, PortDirection.INPUT, signal_dir=add_cin.signal_dir)
        add_sum = add_i.bus("sum")
        top.add_bus(
            "sum",
            add_sum.positions,
            PortDirection.OUTPUT,
            signal_dir=add_sum.signal_dir,
            signal_dirs=add_sum.signal_dirs,
        )

        tb = CircuitHarness.for_module(top, validate=True, verify_crosstalk=True)
        vectors = [
            ({"addr": a, "b": b, "cin": c}, {"sum": (rom_words[a] + b + c) & 0xF})
            for a, b, c in ((0, 4, 0), (1, 7, 1), (2, 6, 0), (5, 3, 1), (7, 5, 0))
        ]
        tb.verify_vectors(vectors, max_gt=400)

    def test_route_macros_3d_x_pitch_1_ram_addr_fanout(self) -> None:
        # Verify route_macros_3d handles x_pitch=1 parallel inputs (dense_binary_ram addr!)
        ram_mod = build_dense_binary_ram(4, 4)
        rom_mod = build_dense_binary_rom([1, 2, 3, 0], 2)

        top = Module("macro_rom_to_ram_addr")
        rom_i = top.place(rom_mod, at=(0, 0, 0), name="rom")
        r_lo, r_hi = rom_i.bounds()
        ram_i = place_face_abutted(
            top,
            ram_mod,
            anchor_lo=r_lo,
            anchor_hi=r_hi,
            face=Direction.SOUTH,
            gap=5,
            name="ram",
        )

        rom_d = MacroPin.from_bus(rom_i, "data", top)
        ram_a = MacroPin.from_bus(ram_i, "addr", top)
        res = route_macros_3d(
            top,
            [MacroNet(f"a_{b}", rom_d[b], [ram_a[b]]) for b in range(2)],
            margin_x=3,
            margin_y=3,
            margin_z=3,
        )
        self.assertTrue(res.success, f"x_pitch=1 route_macros_3d failed: {res}")
        top.add_bus("rom_addr", rom_i.bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
        top.add_bus("wdata", ram_i.bus_positions("wdata"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
        top.add_port("clk", ram_i.port_pos("clk"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
        top.add_port("we", ram_i.port_pos("we"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
        top.add_bus("rdata", ram_i.bus_positions("rdata"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)

        tb = CircuitHarness.for_module(top, validate=True, verify_crosstalk=True)
        tb.write("clk", 0)
        tb.write("we", 0)
        tb.run_until_stable(max_gt=300)
        for rom_a, val in ((0, 0xA), (1, 0x5), (2, 0xF), (3, 0x3)):
            tb.write("rom_addr", rom_a)
            tb.write("wdata", val)
            tb.write("we", 1)
            tb.run_until_stable(max_gt=300)
            tb.write("clk", 1)
            tb.run_until_stable(max_gt=300)
            tb.write("clk", 0)
            tb.write("we", 0)
            tb.run_until_stable(max_gt=300)
        for rom_a, val in ((0, 0xA), (1, 0x5), (2, 0xF), (3, 0x3)):
            tb.write("rom_addr", rom_a)
            tb.run_until_stable(max_gt=300)
            self.assertEqual(tb.read("rdata"), val)


if __name__ == "__main__":
    unittest.main()
