"""Unit tests for configurable LayoutConfig presets across modules, CPUs, and export CLI."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from circuits.cpu8 import Cpu8Runner, assemble
from circuits.lib.arithmetic import (
    AluOp,
    build_alu,
    build_barrel_shifter,
    build_ripple_carry_adder,
)
from circuits.lib.layout import DEFAULT_LAYOUT, LayoutConfig, resolve_layout
from circuits.lib.memory import build_ram, build_register, build_register_file
from circuits.lib.mux import build_bus_mux2
from cli.export import main as export_main
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.module import Module


def _bounding_volume(mod: Module) -> int:
    bounds = mod.bounds()
    assert bounds is not None
    lo, hi = bounds
    return (hi.x - lo.x + 1) * (hi.y - lo.y + 1) * (hi.z - lo.z + 1)


class TestLayoutProfiles(unittest.TestCase):
    def test_resolve_layout_presets_and_validation(self) -> None:
        self.assertEqual(resolve_layout(None), DEFAULT_LAYOUT)
        self.assertEqual(resolve_layout("compact"), LayoutConfig.compact())
        self.assertEqual(resolve_layout("SPACIOUS"), LayoutConfig.spacious())
        custom = LayoutConfig(alu_slice_pitch=8, alu_folded_shifter=False)
        self.assertIs(resolve_layout(custom), custom)
        with self.assertRaises(ValueError):
            resolve_layout("invalid")
        with self.assertRaises(TypeError):
            resolve_layout(123)  # type: ignore[arg-type]

    def test_library_modules_compact_vs_spacious_crosstalk_and_volume(self) -> None:
        builders = [
            ("bus_mux2", lambda mode: build_bus_mux2(8, layout=mode)),
            ("adder", lambda mode: build_ripple_carry_adder(8, layout=mode)),
            ("register", lambda mode: build_register(8, layout=mode)),
            ("ram", lambda mode: build_ram(4, 4, layout=mode)),
            ("regfile", lambda mode: build_register_file(4, 4, zero_reg=True, layout=mode)),
            ("shifter", lambda mode: build_barrel_shifter(4, layout=mode)),
            ("alu", lambda mode: build_alu(8, layout=mode)),
        ]
        for label, fn in builders:
            mod_c = fn("compact")
            mod_s = fn("spacious")
            with self.subTest(module=label):
                self.assertLess(
                    _bounding_volume(mod_c),
                    _bounding_volume(mod_s),
                    f"{label}: compact volume should be strictly smaller than spacious volume",
                )
                mod_c.to_world(validate=True, verify_crosstalk=True)
                mod_s.to_world(validate=True, verify_crosstalk=True)

    def test_alu8_spacious_and_custom_layout_functional_equivalence(self) -> None:
        vectors = [
            ({"a": 0x81, "b": 0x03, "op": int(AluOp.SRA)}, {"result": 0xF0, "zero": 0}),
            ({"a": 0x81, "b": 0x03, "op": int(AluOp.SLL)}, {"result": 0x08, "zero": 0}),
            ({"a": 0x80, "b": 0x01, "op": int(AluOp.SLT)}, {"result": 1, "zero": 0}),
            ({"a": 0x80, "b": 0x01, "op": int(AluOp.SLTU)}, {"result": 0, "zero": 1}),
            ({"a": 0x55, "b": 0x55, "op": int(AluOp.SUB)}, {"result": 0x00, "zero": 1}),
            ({"a": 0xA5, "b": 0x3C, "op": int(AluOp.XOR)}, {"result": 0x99, "zero": 0}),
        ]
        custom = LayoutConfig(
            alu_slice_pitch=8,
            alu_folded_shifter=True,
            alu_compact_collector=False,
        )
        for cfg in (LayoutConfig.spacious(), custom):
            tb = CircuitHarness.for_module(build_alu(8, layout=cfg), verify_crosstalk=True)
            tb.verify_vectors(vectors, max_gt=2_000)

    def test_cpu8_compact_and_spacious_execute_identically(self) -> None:
        prog = assemble("LDI R1, 9\nLDI R2, 4\nSUB R3, R1, R2\nOUT R3\nHALT")
        r_compact = Cpu8Runner(prog, ram_words=4, layout="compact", verify_crosstalk=True)
        r_dual = Cpu8Runner(
            prog,
            ram_words=4,
            layout=LayoutConfig(dual_sided_floorplan=True),
            verify_crosstalk=True,
        )
        r_spacious = Cpu8Runner(prog, ram_words=4, layout="spacious", verify_crosstalk=True)

        self.assertLess(_bounding_volume(r_compact.module), _bounding_volume(r_spacious.module))
        self.assertLess(_bounding_volume(r_dual.module), _bounding_volume(r_spacious.module))
        for runner in (r_compact, r_dual, r_spacious):
            res = runner.run_until_halt(max_cycles=12)
            self.assertTrue(res.halted)
            self.assertEqual(res.io_outputs, (5,))

    def test_export_cli_accepts_layout_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "ALU4_Spacious"
            rc = export_main(
                ["alu4", "--layout", "spacious", "--no-settle", "--out", str(out_dir)]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "level.dat").is_file())


if __name__ == "__main__":
    unittest.main()
