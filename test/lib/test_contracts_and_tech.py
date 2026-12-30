"""Unit and end-to-end tests for standard circuit contracts, DenseTech, and overrides."""

from __future__ import annotations

import unittest

from circuits.cpu8 import Cpu8Runner
from circuits.lib.contracts import (
    AdderSpec,
    AluSpec,
    BusExpectation,
    ContractError,
    LatchSpec,
    ModuleContract,
    MuxSpec,
    PortExpectation,
    RamSpec,
    RegFileSpec,
    RegisterSpec,
    RomSpec,
    assert_matches_contract,
)
from circuits.lib.memory.dense_binary_ram_banked import build_dense_binary_ram_banked
from circuits.lib.memory.dense_hex_ram import build_dense_hex_ram
from circuits.lib.tech import DEFAULT_TECH, DenseTech
from rsceda.eda import DensityAuditPass, MacroFlowConfig
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction


class TestModuleContracts(unittest.TestCase):
    """Verify standard contracts match dense library components and reject bad modules."""

    def test_all_dense_tech_components_satisfy_contracts(self) -> None:
        tech = DEFAULT_TECH
        assert_matches_contract(tech.latch(8), LatchSpec(8))
        assert_matches_contract(tech.register(8, has_reset=True), RegisterSpec(8, has_reset=True))
        assert_matches_contract(tech.register(8, has_reset=False), RegisterSpec(8, has_reset=False))
        assert_matches_contract(tech.regfile(8, 8), RegFileSpec(8, 8, read_ports=2))
        assert_matches_contract(tech.ram(16, 8), RamSpec(16, 8))
        assert_matches_contract(tech.ram(16, 8, has_enable=True), RamSpec(16, 8, has_enable=True))
        assert_matches_contract(tech.ram(32, 8), RamSpec(32, 8))
        assert_matches_contract(tech.rom([0] * 16, 16), RomSpec(16, 16))
        assert_matches_contract(tech.rom([0] * 32, 16), RomSpec(32, 16))
        assert_matches_contract(tech.adder(8), AdderSpec(8))
        assert_matches_contract(tech.alu(8), AluSpec(8))
        assert_matches_contract(tech.mux(2, 8), MuxSpec(2, 8))
        assert_matches_contract(tech.mux(3, 8), MuxSpec(3, 8))
        assert_matches_contract(tech.mux(4, 8), MuxSpec(4, 8))
        assert_matches_contract(tech.mux(8, 8), MuxSpec(8, 8))
        # Multi-level dense Hex RAM also obeys the canonical RAM port contract.
        assert_matches_contract(build_dense_hex_ram(8, 8), RamSpec(8, 8))

    def test_contract_validation_reports_missing_and_mismatched_terminals(self) -> None:
        bad = Module("bad_ram")
        bad.set_block((0, 0, 0), Block.solid())
        bad.add_port("clk", (0, 0, 0), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
        bad.add_bus("addr", [(0, 0, 0), (1, 0, 0)], PortDirection.INPUT, signal_dir=None)

        spec = ModuleContract(
            kind="ToySpec",
            ports=(
                PortExpectation("clk", PortDirection.INPUT, required_dir=Direction.SOUTH),
                PortExpectation("we", PortDirection.INPUT),
            ),
            buses=(
                BusExpectation("addr", 4, PortDirection.INPUT, required_dir=Direction.SOUTH),
                BusExpectation("rdata", 8, PortDirection.OUTPUT),
            ),
        )
        violations = spec.check(bad)
        self.assertTrue(any("clk" in v and "direction" in v for v in violations))
        self.assertTrue(any("missing scalar port 'we'" in v for v in violations))
        self.assertTrue(any("addr" in v and "width=2" in v for v in violations))
        self.assertTrue(any("addr" in v and "missing signal_dir" in v for v in violations))
        self.assertTrue(any("missing bus 'rdata'" in v for v in violations))
        with self.assertRaises(ContractError):
            assert_matches_contract(bad, spec)


class TestDenseTechAndOverrides(unittest.TestCase):
    """Verify DenseTech auto-banking, override immutability, and CPU8 v3 drop-in swaps."""

    def test_dense_tech_auto_banking_and_override_guards(self) -> None:
        t16 = DenseTech(ram_bank_words=16)
        t8 = DenseTech(ram_bank_words=8)

        single = t16.ram(16, 8)
        banked = t8.ram(16, 8)
        s_lo, s_hi = single.bounds()  # type: ignore[misc]
        b_lo, b_hi = banked.bounds()  # type: ignore[misc]
        self.assertIn("banked", banked.name)
        self.assertGreater(b_hi.z - b_lo.z, s_hi.z - s_lo.z)

        # Pre-built Module override returns an isolated clone.
        prebuilt = t16.latch(8)
        t_mod = t16.with_overrides(latch=prebuilt)
        got = t_mod.latch(8)
        self.assertIsNot(got, prebuilt)
        self.assertEqual(len(got), len(prebuilt))
        # Original DenseTech stays unmodified.
        self.assertIsNone(t16._get_override("latch"))

        # Unknown component key raises ValueError.
        with self.assertRaises(ValueError):
            t16.with_overrides(nonexistent=prebuilt)

        # Contract-violating override fails fast with ContractError.
        empty = Module("empty_bad")
        t_bad = t16.with_overrides(ram=empty)
        with self.assertRaises(ContractError):
            t_bad.ram(16, 8)

    def test_cpu8_v3_with_banked_ram_override_runs_memory_program(self) -> None:
        # Swap RedCore-8 v3's 16x8 single-bank RAM (29x40x7) for a 2-bank Z-tiled
        # RAM (29x28x22) purely through DenseTech.with_overrides() + relative bounds.
        ram_calls: list[tuple[int, int]] = []

        def custom_banked_ram(*, num_words: int, width: int, **_: object) -> Module:
            ram_calls.append((num_words, width))
            return build_dense_binary_ram_banked(num_words, width, banks=2)

        tech = DenseTech().with_overrides(ram=custom_banked_ram)
        flow = MacroFlowConfig.fast(
            margin_schedule=((2, 1, 1, 2), (3, 2, 2, 2)),
            max_iters=90,
            max_expansions=160_000,
            post_passes=(DensityAuditPass(),),
        )
        program = """
            LDI  r1, 0x2A
            LDI  r2, 0x55
            LDI  r3, 2
            LDI  r4, 11
            ST   0(r3), r1
            ST   0(r4), r2
            LD   r5, 0(r3)
            LD   r6, 0(r4)
            ADD  r7, r5, r6
            OUT  r7
            HALT
        """
        runner = Cpu8Runner(
            program,
            ram_words=16,
            rom_words=16,
            version="v3",
            tech=tech,
            flow=flow,
            verify_crosstalk=True,
        )
        self.assertEqual(ram_calls, [(16, 8)])
        self.assertIn("banked", runner.layout.ram_inst.module_name)

        res = runner.run_until_halt(max_cycles=20, verify_against_ref=True)
        self.assertTrue(res.halted)
        self.assertEqual(res.io_outputs, ((0x2A + 0x55) & 0xFF,))


if __name__ == "__main__":
    unittest.main()
