"""End-to-end tests for 3D macro auto-placement and the mixed HDL ``Design`` compiler."""

from __future__ import annotations

import unittest

from circuits.lib.tech import DEFAULT_TECH, DenseTech
from circuits.stdcells import build_default_stdcell_library
from rsceda.eda import (
    CellFlowConfig,
    DensityAuditPass,
    Design,
    MacroConnection,
    MacroFlowConfig,
    MacroPlacementConstraint,
    MacroSpec,
    PlaceConfig,
    place_macros_3d,
)
from rsceda.export import wrap_module_for_minecraft
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction, Vec3


def _box_module(name: str, w: int, h: int, d: int) -> Module:
    m = Module(name)
    m.fill((0, 0, 0), (w - 1, h - 1, d - 1), Block.solid(), net="body")
    m.add_port("in0", (0, 0, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out0", (w - 1, 0, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


class TestMacroPlacer3D(unittest.TestCase):
    """Verify deterministic 3D macro packing, abutment, and constraint checks."""

    def test_auto_3d_pack_enforces_gaps_and_is_deterministic(self) -> None:
        specs = [
            MacroSpec("big", _box_module("big", 10, 12, 8)),
            MacroSpec("med", _box_module("med", 6, 8, 6)),
            MacroSpec("small", _box_module("small", 4, 4, 4)),
        ]
        conns = [
            MacroConnection("big", "med", weight=4.0),
            MacroConnection("med", "small", weight=2.0),
        ]
        gap = (4, 3, 4)
        p1 = place_macros_3d("pack_a", specs, conns, mode="auto_3d_pack", gap=gap)
        p2 = place_macros_3d("pack_b", specs, conns, mode="auto_3d_pack", gap=gap)

        self.assertEqual(p1.origins, p2.origins)
        self.assertIsNotNone(p1.bounds)
        assert p1.bounds is not None
        self.assertEqual(p1.bounds[0], Vec3(0, 1, 0))

        # Every pair of placed boxes must respect the configured clearance along >= 1 axis.
        names = list(p1.instances)
        for i in range(len(names)):
            lo_a, hi_a = p1.instances[names[i]].bounds()
            for j in range(i + 1, len(names)):
                lo_b, hi_b = p1.instances[names[j]].bounds()
                separated = (
                    hi_a.x + gap[0] < lo_b.x
                    or hi_b.x + gap[0] < lo_a.x
                    or hi_a.y + gap[1] < lo_b.y
                    or hi_b.y + gap[1] < lo_a.y
                    or hi_a.z + gap[2] < lo_b.z
                    or hi_b.z + gap[2] < lo_a.z
                )
                self.assertTrue(separated, f"{names[i]} and {names[j]} violate gap {gap}")

    def test_hybrid_pinned_abutted_and_auto_constraints(self) -> None:
        specs = [
            MacroSpec("a", _box_module("a", 6, 4, 4), MacroPlacementConstraint(at=(0, 1, 0))),
            MacroSpec(
                "b",
                _box_module("b", 4, 4, 4),
                MacroPlacementConstraint(abut_to="a", abut_face=Direction.SOUTH, abut_gap=3),
            ),
            MacroSpec("c", _box_module("c", 4, 4, 4)),
        ]
        res = place_macros_3d("hybrid", specs, mode="auto_3d_pack", gap=(4, 3, 4))
        a_lo, a_hi = res.instances["a"].bounds()
        b_lo, _ = res.instances["b"].bounds()
        self.assertEqual(a_lo, Vec3(0, 1, 0))
        self.assertEqual(b_lo.z, a_hi.z + 1 + 3)

        with self.assertRaises(ValueError):
            place_macros_3d("manual_fail", [MacroSpec("u", _box_module("u", 2, 2, 2))], mode="manual")

        cyclic = [
            MacroSpec("x", _box_module("x", 2, 2, 2), MacroPlacementConstraint(abut_to="y", abut_face=Direction.EAST)),
            MacroSpec("y", _box_module("y", 2, 2, 2), MacroPlacementConstraint(abut_to="x", abut_face=Direction.EAST)),
        ]
        with self.assertRaises(ValueError):
            place_macros_3d("cycle", cyclic, mode="auto_3d_pack")


class TestMixedHDLDesign(unittest.TestCase):
    """Verify coordinate-free mixed HDL designs combining custom gates and library macros."""

    def test_mixed_ram_adder_custom_gates_simulates_and_exports(self) -> None:
        lib = build_default_stdcell_library()
        tech = DEFAULT_TECH

        d = Design("ram_adder_acc", stdcell_lib=lib)
        addr = d.add_input("addr", 2)
        din = d.add_input("din", 4)
        we_en = d.add_input("we_en")
        write_guard = d.add_input("write_guard")
        add_one = d.add_input("add_one")
        clk = d.add_input("clk")

        ram = d.add_macro("ram", tech.ram(4, 4))
        adder = d.add_macro("adder", tech.adder(4))

        # Custom combinational write-enable gate + macro-output parity tap.
        we_eff = d.gate("AND2", a=we_en, b=write_guard, name="we_and")
        odd = d.gate("AND2", a=adder.bus("sum")[0], b=d.const(1), name="odd_flag")

        d.connect(addr, ram.bus("addr"))
        d.connect(din, ram.bus("wdata"))
        d.connect(we_eff, ram.port("we"))
        d.connect(clk, ram.port("clk"))
        d.connect(ram.bus("rdata"), adder.bus("a"))
        d.connect(din, adder.bus("b"))
        d.connect(add_one, adder.port("cin"))

        d.add_output("mem", ram.bus("rdata"))
        d.add_output("sum", adder.bus("sum"))
        d.add_output("odd", odd)

        res = d.compile(
            flow=MacroFlowConfig.auto_dense(post_passes=(DensityAuditPass(),)),
        )
        self.assertTrue(res.flow.success)
        self.assertEqual(len(res.synthesized_cells), 2)
        self.assertGreater(res.density.occupancy, 0.0)

        # Verify Minecraft demo wrapper attaches levers and lamps with zero collisions.
        mc_mod = wrap_module_for_minecraft(
            res.module, attach_input_levers=True, attach_output_lamps=True
        )
        mc_mod.to_world(validate=True)

        tb = CircuitHarness.for_module(res.module, verify_crosstalk=True)
        tb.write("clk", 0)
        tb.write("we_en", 0)
        tb.write("write_guard", 0)
        tb.write("add_one", 0)
        tb.write("addr", 0)
        tb.write("din", 0)
        tb.run_until_stable(max_gt=600)

        def write_word(a: int, val: int, *, guard: int) -> None:
            tb.write("addr", a)
            tb.write("din", val)
            tb.write("we_en", 1)
            tb.write("write_guard", guard)
            tb.run_until_stable(max_gt=600)
            tb.write("clk", 1)
            tb.run_until_stable(max_gt=600)
            tb.write("clk", 0)
            tb.write("we_en", 0)
            tb.run_until_stable(max_gt=600)

        # Guard=0 must block write via synthesized AND2 gate.
        write_word(1, 0x7, guard=0)
        tb.write("addr", 1)
        tb.write("din", 0x2)
        tb.write("add_one", 0)
        tb.run_until_stable(max_gt=600)
        self.assertEqual(tb.read("mem"), 0)

        # Guard=1 writes distinct values to addresses 0..3.
        expected_mem = {0: 0x3, 1: 0x9, 2: 0x5, 3: 0xA}
        for a, val in expected_mem.items():
            write_word(a, val, guard=1)

        for a, mem_val in expected_mem.items():
            for din_v, cin_v in ((0x2, 0), (0x6, 1)):
                tb.write("addr", a)
                tb.write("din", din_v)
                tb.write("add_one", cin_v)
                tb.run_until_stable(max_gt=600)
                exp_sum = (mem_val + din_v + cin_v) & 0xF
                self.assertEqual(tb.read("mem"), mem_val)
                self.assertEqual(tb.read("sum"), exp_sum)
                self.assertEqual(tb.read("odd"), exp_sum & 1)

    def test_mixed_ram_alu_8bit_and_flow_tech_switching(self) -> None:
        lib = build_default_stdcell_library()

        def build_ram_alu_design(tech: DenseTech, flow: MacroFlowConfig) -> Module:
            d = Design("ram_alu_8bit", stdcell_lib=lib)
            addr = d.add_input("addr", 4)
            x = d.add_input("x", 8)
            we = d.add_input("we")
            lock = d.add_input("lock")
            sub_mode = d.add_input("sub_mode")
            clk = d.add_input("clk")

            ram = d.add_macro("ram", tech.ram(16, 8))
            alu = d.add_macro("alu", tech.alu(8))

            # Custom control block: we_eff = we AND (NOT lock)
            we_eff = d.gate("SUB", a=we, b=lock, name="we_gate", group="ctrl")

            d.connect(addr, ram.bus("addr"))
            d.connect(x, ram.bus("wdata"))
            d.connect(we_eff, ram.port("we"))
            d.connect(clk, ram.port("clk"))

            d.connect(ram.bus("rdata"), alu.bus("a"))
            d.connect(x, alu.bus("b"))
            # op[3] = sub_mode selects ADD (0b0000) vs SUB (0b1000).
            d.connect(d.const(0, 3), alu.bus("op")[0:3])
            d.connect(sub_mode, alu.bus("op")[3])

            d.add_output("y", alu.bus("result"))
            d.add_output("zero", alu.port("zero"))

            res = d.compile(
                flow=flow,
                cell_flow=CellFlowConfig(
                    place=PlaceConfig(io_layout="free_4face", sa_steps=300),
                    optimize_glass=False,
                ),
            )
            self.assertIn("grp_ctrl", res.synthesized_cells)
            return res.module

        mod = build_ram_alu_design(DEFAULT_TECH, MacroFlowConfig.auto_dense())
        tb = CircuitHarness.for_module(mod, verify_crosstalk=True)
        tb.write("clk", 0)
        tb.write("we", 0)
        tb.write("lock", 0)
        tb.write("sub_mode", 0)
        tb.run_until_stable(max_gt=1000)

        # Write 0x25 into RAM[3], then attempt locked write 0xFF (must be ignored).
        tb.write("addr", 3)
        tb.write("x", 0x25)
        tb.write("we", 1)
        tb.write("lock", 0)
        tb.run_until_stable(max_gt=1000)
        tb.write("clk", 1)
        tb.run_until_stable(max_gt=1000)
        tb.write("clk", 0)
        tb.write("we", 0)
        tb.run_until_stable(max_gt=1000)

        tb.write("x", 0xFF)
        tb.write("we", 1)
        tb.write("lock", 1)
        tb.run_until_stable(max_gt=1000)
        tb.write("clk", 1)
        tb.run_until_stable(max_gt=1000)
        tb.write("clk", 0)
        tb.write("we", 0)
        tb.write("lock", 0)
        tb.run_until_stable(max_gt=1000)

        # Verify ADD: 0x25 + 0x10 = 0x35, zero=0
        tb.write("x", 0x10)
        tb.write("sub_mode", 0)
        tb.run_until_stable(max_gt=1000)
        self.assertEqual(tb.read("y"), 0x35)
        self.assertEqual(tb.read("zero"), 0)

        # Verify SUB: 0x25 - 0x25 = 0x00, zero=1
        tb.write("x", 0x25)
        tb.write("sub_mode", 1)
        tb.run_until_stable(max_gt=1000)
        self.assertEqual(tb.read("y"), 0x00)
        self.assertEqual(tb.read("zero"), 1)

    def test_algorithm_and_tech_switching_on_same_design(self) -> None:
        lib = build_default_stdcell_library()

        def compile_with(tech: DenseTech, flow: MacroFlowConfig) -> Module:
            d = Design("tech_flow_switch", stdcell_lib=lib)
            addr = d.add_input("addr", 3)
            din = d.add_input("din", 4)
            we = d.add_input("we")
            clk = d.add_input("clk")
            inv_out = d.add_input("inv_out")

            ram = d.add_macro("ram", tech.ram(8, 4))
            d.connect(addr, ram.bus("addr"))
            d.connect(din, ram.bus("wdata"))
            d.connect(we, ram.port("we"))
            d.connect(clk, ram.port("clk"))
            bit0 = d.gate("XOR2", a=ram.bus("rdata")[0], b=inv_out, name="x0")
            d.add_output("q", [bit0, *ram.bus("rdata")[1:4]])
            return d.compile(flow=flow).module

        # Run the identical logical Design under two different Tech + Flow configurations.
        m_dense = compile_with(DenseTech(ram_bank_words=8), MacroFlowConfig.auto_dense())
        m_banked_fast = compile_with(DenseTech(ram_bank_words=4), MacroFlowConfig.auto_fast())

        for mod in (m_dense, m_banked_fast):
            tb = CircuitHarness.for_module(mod, verify_crosstalk=True)
            tb.write("clk", 0)
            tb.write("inv_out", 0)
            tb.write("addr", 5)
            tb.write("din", 0xA)
            tb.write("we", 1)
            tb.run_until_stable(max_gt=600)
            tb.write("clk", 1)
            tb.run_until_stable(max_gt=600)
            tb.write("clk", 0)
            tb.write("we", 0)
            tb.run_until_stable(max_gt=600)
            self.assertEqual(tb.read("q"), 0xA)
            tb.write("inv_out", 1)
            tb.run_until_stable(max_gt=600)
            self.assertEqual(tb.read("q"), 0xB)

    def test_design_validation_errors(self) -> None:
        tech = DEFAULT_TECH
        d = Design("bad_design")
        x = d.add_input("x", 4)
        ram = d.add_macro("ram", tech.ram(4, 4))

        with self.assertRaises(ValueError):
            d.connect(x, ram.bus("addr"))  # width 4 vs 2
        with self.assertRaises(ValueError):
            d.connect(x, ram.bus("rdata"))  # driving OUTPUT bus
        with self.assertRaises(ValueError):
            d.add_output("bad", ram.bus("addr"))  # reading INPUT bus
        d.connect(x, ram.bus("wdata"))
        with self.assertRaises(ValueError):
            d.connect(d.const(0, 4), ram.bus("wdata"))  # duplicate driver
        with self.assertRaises(ValueError):
            d.compile(flow=MacroFlowConfig.dense())  # manual placer on unconstrained macro

        d2 = Design("missing_lib")
        a = d2.add_input("a")
        y = d2.gate("NOT", a=a)
        d2.add_output("y", y)
        with self.assertRaises(ValueError):
            d2.compile()


if __name__ == "__main__":
    unittest.main()
