"""Automated tests for the unified ``rsceda`` CLI (list, info, run, export)."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from cli.commands import main as cli_main
from cli.export import main as export_main


def _run_cli(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli_main(argv)
    return rc, buf.getvalue()


class TestRscedaCli(unittest.TestCase):
    """Cover list, info, run, export, and module compatibility entry points."""

    def test_list_displays_all_targets(self) -> None:
        rc, out = _run_cli(["list"])
        self.assertEqual(rc, 0)
        for target in ("cpu8", "rv32i", "ram", "rom", "regfile", "alu", "adder", "mux", "synth"):
            self.assertIn(target, out)
        # Ensure legacy versioned presets are gone.
        self.assertNotIn("cpu8_v2", out)
        self.assertNotIn("cpu8_v3", out)
        self.assertNotIn("dense_ram_bin", out)

    def test_info_reports_geometry_and_ports_for_macros_and_synth(self) -> None:
        cases = [
            (["info", "ram", "--kind", "binary", "--words", "8", "--width", "8"], "dense_bin_ram"),
            (["info", "ram", "--kind", "hex", "--words", "8", "--width", "8"], "dense_hex_ram"),
            (["info", "ram", "--kind", "banked", "--words", "16", "--width", "8"], "banked"),
            (["info", "rom", "--words", "16", "--width", "16"], "dense_bin_rom"),
            (["info", "regfile", "--words", "8", "--width", "8"], "dense_bin_rf"),
            (["info", "adder", "--width", "4"], "dense_adder_4"),
            (["info", "mux", "--inputs", "3", "--width", "4"], "dense_mux3_4"),
            (["info", "synth", "--target", "fa"], "Synthesized core"),
        ]
        for argv, marker in cases:
            with self.subTest(argv=argv):
                rc, out = _run_cli(argv)
                self.assertEqual(rc, 0)
                self.assertIn("Dimensions", out)
                self.assertIn("Occupancy", out)
                self.assertIn(marker, out)

    def test_run_cpu8_with_custom_asm_dense_spacious_and_banked_ram(self) -> None:
        asm = """
            LDI R1, 17
            LDI R2, 25
            ST  [R0 + 1], R1
            LD  R3, [R0 + 1]
            ADD R4, R3, R2
            OUT R4
            HALT
        """
        with tempfile.TemporaryDirectory() as td:
            asm_path = Path(td) / "prog.asm"
            asm_path.write_text(asm, encoding="utf-8")

            rc_d, out_d = _run_cli(
                ["run", "cpu8", "--density", "dense", "--words", "8", "--asm", str(asm_path)]
            )
            self.assertEqual(rc_d, 0)
            self.assertIn("Halted      : True", out_d)
            self.assertIn("Outputs     : [42]", out_d)

            rc_s, out_s = _run_cli(
                ["run", "cpu8", "--density", "spacious", "--words", "8", "--asm", str(asm_path)]
            )
            self.assertEqual(rc_s, 0)
            self.assertIn("Halted      : True", out_s)
            self.assertIn("Outputs     : [42]", out_s)

            rc_b, out_b = _run_cli(
                [
                    "run",
                    "cpu8",
                    "--ram-kind",
                    "banked",
                    "--words",
                    "16",
                    "--asm",
                    str(asm_path),
                ]
            )
            self.assertEqual(rc_b, 0)
            self.assertIn("Halted      : True", out_b)
            self.assertIn("Outputs     : [42]", out_b)

    def test_export_subcommand_and_export_shortcut(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_ram = Path(td) / "RAM_Hex"
            rc, out = _run_cli(
                [
                    "export",
                    "ram",
                    "--kind",
                    "hex",
                    "--words",
                    "8",
                    "--width",
                    "8",
                    "--no-settle",
                    "--out",
                    str(out_ram),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertIn("MC version   : 1.21.1", out)
            self.assertTrue((out_ram / "level.dat").is_file())

            out_fa = Path(td) / "Synth_FA_Raw"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc2 = export_main(
                    ["synth", "--target", "fa", "--raw-io", "--out", str(out_fa)]
                )
            self.assertEqual(rc2, 0)
            self.assertTrue((out_fa / "level.dat").is_file())


if __name__ == "__main__":
    unittest.main()
