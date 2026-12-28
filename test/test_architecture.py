"""Automated architecture guard tests enforcing layering, hygiene, and size bounds."""

from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT / "src"

# CJK Unified Ideographs, Extension A, Compatibility Ideographs, CJK punctuation, Fullwidth forms.
_CJK_RE = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")

# Maximum line count for source files under src/rsceda/, src/circuits/, and src/cli/.
MAX_SOURCE_LINES = 525


def _iter_python_files(rel_dir: str) -> list[Path]:
    base = SRC_ROOT / rel_dir
    return sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts)


def _extract_imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            mods.add(node.module)
    return mods


def _matches_prefix(mod: str, forbidden_prefixes: tuple[str, ...]) -> bool:
    for pref in forbidden_prefixes:
        if mod == pref or mod.startswith(pref + "."):
            return True
    return False


class TestProjectArchitecture(unittest.TestCase):
    """Verify strict one-way package layering, zero CJK, clean native build dir, and file sizes."""

    def _assert_no_forbidden_imports(
        self, rel_dir: str, forbidden: tuple[str, ...]
    ) -> None:
        violations: list[str] = []
        for path in _iter_python_files(rel_dir):
            for mod in sorted(_extract_imported_modules(path)):
                if _matches_prefix(mod, forbidden):
                    violations.append(f"{path.relative_to(ROOT)} imports {mod}")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_rsceda_has_no_reverse_imports(self) -> None:
        """Core simulator/HDL/EDA/export library must never import circuits or cli."""
        self._assert_no_forbidden_imports("rsceda", ("circuits", "cli"))

    def test_circuits_lib_and_stdcells_do_not_depend_on_cpus_or_cli(self) -> None:
        """Reusable circuit blocks and standard cells must stay independent of processors and CLI."""
        self._assert_no_forbidden_imports(
            "circuits/lib", ("circuits.cpu8", "circuits.rv32i", "cli")
        )
        self._assert_no_forbidden_imports(
            "circuits/stdcells", ("circuits.cpu8", "circuits.rv32i", "cli")
        )

    def test_cpus_have_zero_cross_isa_coupling(self) -> None:
        """RedCore-8 and RV32I must never import each other or cli."""
        self._assert_no_forbidden_imports("circuits/cpu8", ("circuits.rv32i", "cli"))
        self._assert_no_forbidden_imports("circuits/rv32i", ("circuits.cpu8", "cli"))

    def test_processor_sw_layers_do_not_import_hw_layers(self) -> None:
        """Pure software ISA/assembler/ELF/toolchain layers must remain acyclic from hw/."""
        self._assert_no_forbidden_imports("circuits/cpu8/sw", ("circuits.cpu8.hw",))
        self._assert_no_forbidden_imports("circuits/rv32i/sw", ("circuits.rv32i.hw",))

    def test_no_compiled_native_binaries_in_source_trees(self) -> None:
        """Compiled C17 shared libraries must reside under build/native/, never in src/."""
        from rsceda.native_build import native_build_dir

        self.assertEqual(native_build_dir().resolve(), (ROOT / "build" / "native").resolve())
        leftovers: list[str] = []
        for ext in ("*.dylib", "*.so", "*.dll"):
            for path in SRC_ROOT.rglob(ext):
                leftovers.append(str(path.relative_to(ROOT)))
        self.assertEqual(leftovers, [], f"Found compiled binaries in source tree: {leftovers}")

    def test_source_file_line_counts_within_budget(self) -> None:
        """Keep implementation modules compact and cohesive (<= MAX_SOURCE_LINES)."""
        oversized: list[str] = []
        for top in ("rsceda", "circuits", "cli"):
            for ext in ("*.py", "*.c", "*.h"):
                for path in sorted((SRC_ROOT / top).rglob(ext)):
                    if "__pycache__" in path.parts:
                        continue
                    lines = len(path.read_text(encoding="utf-8").splitlines())
                    if lines > MAX_SOURCE_LINES:
                        oversized.append(
                            f"{path.relative_to(ROOT)}: {lines} lines (limit {MAX_SOURCE_LINES})"
                        )
        self.assertEqual(oversized, [], "\n".join(oversized))

    def test_zero_cjk_characters_in_code_and_docs(self) -> None:
        """Enforce English-only identifiers, comments, tests, and documentation."""
        hits: list[str] = []
        scan_paths: list[Path] = []
        for top in ("src", "test", "docs"):
            for ext in ("*.py", "*.c", "*.h", "*.md"):
                for path in sorted((ROOT / top).rglob(ext)):
                    if "__pycache__" not in path.parts:
                        scan_paths.append(path)
        for root_file in ("pyproject.toml", "README.md"):
            p = ROOT / root_file
            if p.exists():
                scan_paths.append(p)

        for path in scan_paths:
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if _CJK_RE.search(line):
                    hits.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
        self.assertEqual(hits, [], "\n".join(hits))


if __name__ == "__main__":
    unittest.main()
