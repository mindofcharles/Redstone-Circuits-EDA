"""Unit and integration tests for the automated 3D Redstone EDA synthesis flow."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from circuits.stdcells import (
    build_adder_netlist,
    build_alu_netlist,
    build_decoder_netlist,
    build_default_stdcell_library,
    build_full_adder_netlist,
    synthesize_adder_3d,
    synthesize_alu_3d,
    synthesize_decoder_3d,
    synthesize_full_adder_3d,
)
from rsceda.eda import (
    RouteNetSpec,
    TerminalPin,
    compile_netlist_3d,
    optimize_glass_supports,
    route_3d_pathfinder,
)
from rsceda.eda.native import load_native_router
from cli.export import main as export_main
from rsceda.export.breakout import wrap_module_for_demo
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import BlockType, Direction, Vec3


class TestStdCellLibrary3D(unittest.TestCase):
    """Verify all 11 compact GLASS-shielded 3D standard cells."""

    def test_verify_all_cells_exhaustive(self) -> None:
        lib = build_default_stdcell_library()
        self.assertEqual(len(lib.names()), 11)
        lib.verify_all()

    def test_zero_gap_vertical_stacking(self) -> None:
        """Stack two copies of each cell vertically with zero air gap and check crosstalk."""
        lib = build_default_stdcell_library()
        for name in lib.names():
            cell = lib.get(name)
            m = Module(f"stack_{name}")
            m.place(cell.module, at=(0, 0, 0), name="bot")
            m.place(cell.module, at=(0, cell.size.y, 0), name="top")
            m.to_world(validate=True, verify_crosstalk=True)

    def test_orientations_preserve_legality(self) -> None:
        lib = build_default_stdcell_library()
        for name in ("NOT", "OR2", "AND2", "MUX2", "HA"):
            cell = lib.get(name)
            for rot, mz in cell.orientations():
                oc = cell.oriented(rot, mz)
                self.assertGreater(oc.size.x, 0)
                self.assertGreater(oc.size.y, 0)
                self.assertGreater(oc.size.z, 0)
                self.assertEqual(set(oc.pins.keys()), set(cell.pins.keys()))

    def test_compact_dff_rising_edge_capture(self) -> None:
        """Verify the compact 5x2x3 master-slave DFF captures on rising clock edges."""
        lib = build_default_stdcell_library()
        dff = lib.get("DFF")
        self.assertEqual(dff.size, Vec3(5, 2, 3))
        tb = CircuitHarness.for_module(dff.module, verify_crosstalk=True)
        tb.write("clk", 0)
        tb.write("d", 1)
        tb.run_until_stable()
        tb.write("clk", 1)
        tb.run_until_stable()
        self.assertEqual(tb.read("q"), 1)
        tb.write("d", 0)
        tb.run_until_stable()
        self.assertEqual(tb.read("q"), 1)
        tb.write("clk", 0)
        tb.run_until_stable()
        self.assertEqual(tb.read("q"), 1)
        tb.write("clk", 1)
        tb.run_until_stable()
        self.assertEqual(tb.read("q"), 0)


class TestRouter3DPathFinder(unittest.TestCase):
    """Verify the native C17 3D A* + PathFinder router on dense 3D crossings."""

    def test_native_c17_router_loads(self) -> None:
        native_lib = load_native_router()
        self.assertIsNotNone(native_lib)
        assert native_lib is not None
        self.assertGreaterEqual(native_lib.eda_router_abi_version(), 3)
        # Verify explicit bounds and 32-bit overflow guards in eda_astar_create.
        self.assertFalse(native_lib.eda_astar_create(0, 4, 4))
        self.assertFalse(native_lib.eda_astar_create(40_000, 4, 4))
        self.assertFalse(native_lib.eda_astar_create(1_000, 1_000, 1_000))

    def test_native_c17_router_handles_coordinates_above_255(self) -> None:
        """Verify int16_t native coordinates route wires longer than 255 blocks cleanly."""
        spec = RouteNetSpec(
            name="long_bus",
            driver=TerminalPin(Vec3(0, 1, 1), Vec3(0, 1, 1), Direction.EAST, None, True, 15, 1, True),
            sinks=[TerminalPin(Vec3(264, 1, 1), Vec3(264, 1, 1), Direction.EAST, None, False, 1, 1, True)],
        )
        res = route_3d_pathfinder(
            width=265,
            height=4,
            depth=3,
            fixed_blocks={},
            fixed_nets={},
            fixed_couplings=set(),
            net_specs=[spec],
            max_iters=10,
            max_expansions=20_000,
        )
        self.assertTrue(res.success)
        self.assertEqual(res.crosstalk_issues, 0)

    def test_dense_4bit_reversal_cube(self) -> None:
        """Route a 4-bit full bit-reversal crossing inside a tiny 9x6x7 cube."""
        W, H, D = 9, 6, 7
        specs: list[RouteNetSpec] = []
        for i in range(4):
            src = Vec3(0, 1, i * 2)
            dst = Vec3(W - 1, 1, (3 - i) * 2)
            specs.append(
                RouteNetSpec(
                    name=f"b{i}",
                    driver=TerminalPin(src, src, Direction.EAST, None, True, 15, 1, True),
                    sinks=[TerminalPin(dst, dst, Direction.EAST, None, False, 1, 1, True)],
                )
            )

        res = route_3d_pathfinder(
            width=W,
            height=H,
            depth=D,
            fixed_blocks={},
            fixed_nets={},
            fixed_couplings=set(),
            net_specs=specs,
            max_iters=35,
            max_expansions=30_000,
        )
        self.assertTrue(res.success, f"Routing failed: {res.failed_nets}, xtalk={res.crosstalk_issues}")
        self.assertEqual(res.crosstalk_issues, 0)

        m = Module("rev4_cube")
        for name, rn in res.routed_nets.items():
            for pos, blk in rn.blocks.items():
                m.set_block(pos, blk, net=f"r_{name}" if pos in rn.tagged else None)
        m.add_bus("in", [Vec3(0, 1, i * 2) for i in range(4)], PortDirection.INPUT, signal_dir=Direction.EAST)
        m.add_bus("out", [Vec3(W - 1, 1, i * 2) for i in range(4)], PortDirection.OUTPUT, signal_dir=Direction.EAST)

        gstats = optimize_glass_supports(m)
        self.assertGreater(gstats.converted_to_solid, 0)
        self.assertLess(gstats.remaining_glass, gstats.initial_glass)

        tb = CircuitHarness.for_module(m, verify_crosstalk=True)
        vecs = []
        for v in range(16):
            rev = ((v & 1) << 3) | ((v & 2) << 1) | ((v & 4) >> 1) | ((v & 8) >> 3)
            vecs.append(({"in": v}, {"out": rev}))
        tb.verify_vectors(vecs, max_gt=300)


class TestAutomated3DSynthesis(unittest.TestCase):
    """End-to-end automated 3D synthesis, glass optimization, and demo breakout tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = build_default_stdcell_library()

    def test_synthesize_full_adder_dense(self) -> None:
        res = synthesize_full_adder_3d(self.lib, verify=True, tighten=True)
        st = res.stats
        self.assertEqual(st.dead_end_wires, 0)
        self.assertLessEqual(st.volume, 260)
        self.assertLess(st.glass_blocks / st.total_blocks, 0.05)

    def test_synthesize_decoder_2to4_dense(self) -> None:
        res = synthesize_decoder_3d(2, self.lib, verify=True, tighten=True)
        st = res.stats
        self.assertEqual(st.dead_end_wires, 0)
        self.assertLessEqual(st.volume, 400)
        self.assertLess(st.glass_blocks / st.total_blocks, 0.06)

    def test_synthesize_decoder_3to8_dense(self) -> None:
        res = synthesize_decoder_3d(3, self.lib, verify=True, tighten=True)
        st = res.stats
        self.assertEqual(st.dead_end_wires, 0)
        self.assertLessEqual(st.volume, 1300)
        self.assertGreaterEqual(st.occupancy, 0.40)
        self.assertLess(st.glass_blocks / st.total_blocks, 0.06)

    def test_synthesize_adder4_dense(self) -> None:
        res = synthesize_adder_3d(4, self.lib, verify=True, tighten=True)
        st = res.stats
        self.assertEqual(st.dead_end_wires, 0)
        self.assertLessEqual(st.volume, 1600)
        self.assertGreaterEqual(st.occupancy, 0.35)
        self.assertLess(st.glass_blocks / st.total_blocks, 0.06)

    def test_synthesize_adder8_dense(self) -> None:
        res = synthesize_adder_3d(8, self.lib, verify=True, tighten=False)
        st = res.stats
        self.assertEqual(st.dead_end_wires, 0)
        self.assertLessEqual(st.volume, 4000)
        self.assertLess(st.glass_blocks / st.total_blocks, 0.06)

    def test_synthesize_alu4_dense(self) -> None:
        nl = build_alu_netlist(4)
        vecs = [
            {"a": a, "b": b, "op": op}
            for op in range(4)
            for a, b in [(0, 0), (5, 3), (15, 1), (10, 10), (7, 12), (9, 6), (15, 15)]
        ]
        res = compile_netlist_3d(nl, self.lib, tighten=False, verify_vectors=vecs)
        st = res.stats
        self.assertEqual(st.dead_end_wires, 0)
        self.assertLessEqual(st.volume, 6800)
        self.assertLess(st.glass_blocks / st.total_blocks, 0.06)

    def test_external_demo_breakout_end_to_end(self) -> None:
        """Verify 6-face core wrapped in external demo breakout panels simulates identically."""
        nl = build_decoder_netlist(3)
        core_res = compile_netlist_3d(nl, self.lib, tighten=True, tighten_rounds=2)
        demo = wrap_module_for_demo(
            core_res.module, attach_input_levers=True, attach_output_lamps=True
        )
        # Ensure glass ratio remains low even after adding external demo extension wires
        tot = len(demo.module._blocks)
        glass = sum(1 for b in demo.module._blocks.values() if b.kind is BlockType.GLASS)
        self.assertLess(glass / tot, 0.06)

        tb = CircuitHarness(demo.module, verify_crosstalk=True)
        vecs = [({"addr": v}, nl.evaluate({"addr": v}, self.lib)) for v in range(8)]
        tb.verify_vectors(vecs, max_gt=1200)

    def test_export_eda_preset_anvil_demo_and_raw(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            demo_dir = Path(td) / "eda_fa_demo"
            raw_dir = Path(td) / "eda_fa_raw"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_demo = export_main(["synth", "--target", "fa", "--out", str(demo_dir)])
                rc_raw = export_main(
                    ["synth", "--target", "fa", "--raw-io", "--out", str(raw_dir)]
                )
            self.assertEqual(rc_demo, 0)
            self.assertEqual(rc_raw, 0)
            self.assertTrue((demo_dir / "level.dat").is_file())
            self.assertTrue(any((demo_dir / "region").glob("*.mca")))
            self.assertTrue((raw_dir / "level.dat").is_file())
            self.assertTrue(any((raw_dir / "region").glob("*.mca")))


if __name__ == "__main__":
    unittest.main()
