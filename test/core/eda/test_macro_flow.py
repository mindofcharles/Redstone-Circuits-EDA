"""Unit tests for Module.clone, keepout helpers, MacroFlow, CellFlowConfig, and determinism."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from dataclasses import dataclass, replace
from pathlib import Path

from circuits.lib.arithmetic.dense_adder import build_dense_adder
from circuits.lib.memory.dense_binary_rom import build_dense_binary_rom
from circuits.stdcells import build_default_stdcell_library, build_full_adder_netlist
from rsceda.eda import (
    CellFlowConfig,
    DensityAuditPass,
    GlassOptPass,
    MacroFlowConfig,
    MacroNet,
    MacroPin,
    PostOptContext,
    RouteConfig,
    compile_netlist_3d,
    run_macro_flow,
)
from rsceda.eda.glass_opt import GlassOptStats
from rsceda.hdl.abutment import DensityReport, measure_occupancy
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.keepout import horizontal_lever_keepout, io_keepout, output_lamp_keepout
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction, Vec3

_REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())


@dataclass
class _RecordingPass:
    name: str = "recorder"
    calls: list[tuple[str, int]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.calls is None:
            self.calls = []

    def __call__(self, module: Module, ctx: PostOptContext) -> None:
        self.calls.append((module.name, len(module)))
        ctx.metrics[self.name] = len(module)


class TestModuleCloneAndKeepout(unittest.TestCase):
    """Verify deep-isolated Module.clone() and unified peripheral keepout helpers."""

    def test_module_clone_isolates_all_mutable_state(self) -> None:
        child = Module("child")
        child.set_block((0, 0, 0), Block.solid(), net="a")
        child.set_block((0, 1, 0), Block.dust(), net="a")
        child.add_port("p", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
        child.add_bus("b", [(0, 1, 0)], PortDirection.OUTPUT, signal_dir=Direction.SOUTH)

        base = Module("base")
        base.place(child, at=(2, 0, 3), name="u0")
        base.set_block((10, 0, 10), Block.glass())
        base.allow_net_coupling("u0.a", "ext_a")
        base.add_port("in0", (2, 1, 3), PortDirection.INPUT, signal_dir=Direction.EAST)
        base.add_bus("out0", [(2, 1, 3)], PortDirection.OUTPUT, signal_dir=Direction.SOUTH)

        cloned = base.clone("base_copy")
        self.assertEqual(cloned.name, "base_copy")
        self.assertEqual(cloned._blocks, base._blocks)
        self.assertEqual(cloned._owners, base._owners)
        self.assertEqual(cloned._nets, base._nets)
        self.assertEqual(cloned._allowed_net_pairs, base._allowed_net_pairs)
        self.assertEqual(cloned.ports, base.ports)
        self.assertEqual(cloned.buses, base.buses)
        self.assertEqual(set(cloned.instances), {"u0"})

        # Mutate clone across blocks, ports, buses, couplings, and instance port maps.
        cloned.set_block((15, 0, 15), Block.solid(), net="new_net")
        cloned.allow_net_coupling("new_net", "ext_a")
        cloned.add_port("extra", (15, 0, 15), PortDirection.OUTPUT, signal_dir=Direction.NORTH)
        cloned.instances["u0"].ports.clear()

        self.assertNotIn(Vec3(15, 0, 15), base._blocks)
        self.assertNotIn("extra", base.ports)
        self.assertEqual(len(base._allowed_net_pairs), 1)
        self.assertIn("p", base.instances["u0"].ports)

    def test_keepout_helpers_compose_cleanly(self) -> None:
        in_pin = (Vec3(5, 2, 4), Direction.EAST)
        out_pin = (Vec3(10, 2, 8), Direction.SOUTH)

        lever_zone = horizontal_lever_keepout(*in_pin)
        self.assertIn(Vec3(4, 2, 4), lever_zone)
        self.assertIn(Vec3(4, 1, 4), lever_zone)
        self.assertIn(Vec3(3, 2, 4), lever_zone)

        lamp_zone = output_lamp_keepout(*out_pin, depth=2)
        self.assertEqual(
            lamp_zone,
            {Vec3(10, 2, 9), Vec3(10, 1, 9), Vec3(10, 2, 10), Vec3(10, 1, 10)},
        )

        combined = io_keepout(input_pins=[in_pin], output_pins=[out_pin], lamp_depth=2)
        self.assertEqual(combined, lever_zone | lamp_zone)


class TestMacroAndCellFlows(unittest.TestCase):
    """Verify MacroFlow orchestration, rollback isolation, passes, and CellFlowConfig."""

    def test_macro_flow_routes_preserves_base_and_runs_passes(self) -> None:
        rom = build_dense_binary_rom([0x3, 0xA, 0x5, 0xC], 4)
        add = build_dense_adder(4)

        top = Module("rom_plus_adder_flow")
        r_inst = top.place(rom, at=(0, 0, 0), name="rom")
        r_lo, r_hi = r_inst.bounds()
        a_lo, _ = add.bounds()  # type: ignore[misc]
        a_inst = top.place(add, at=(r_hi.x + 5 - a_lo.x, 1 - a_lo.y, r_lo.z - a_lo.z), name="add")

        rom_data = MacroPin.from_bus(r_inst, "data", top)
        add_a = MacroPin.from_bus(a_inst, "a", top)
        nets = [MacroNet(f"d{i}", rom_data[i], [add_a[i]]) for i in range(4)]

        add_b_bus = a_inst.bus("b")
        add_cin = a_inst.port("cin")
        add_sum_bus = a_inst.bus("sum")
        assert add_b_bus.signal_dir is not None and add_cin.signal_dir is not None
        keepout = io_keepout(
            input_pins=[
                *[(p, Direction.SOUTH) for p in r_inst.bus_positions("addr")],
                *[(p, add_b_bus.signal_dir) for p in add_b_bus.positions],
                (add_cin.pos, add_cin.signal_dir),
            ],
            output_pins=[
                (p, add_sum_bus.bit_signal_dir(i))
                for i, p in enumerate(add_sum_bus.positions)
                if add_sum_bus.bit_signal_dir(i) is not None
            ],
        )

        orig_blocks = dict(top._blocks)
        orig_nets = dict(top._nets)
        orig_pairs = set(top._allowed_net_pairs)

        recorder = _RecordingPass()
        cfg = MacroFlowConfig.fixed_margin(
            3,
            3,
            3,
            max_iters=45,
            max_expansions=80_000,
            post_passes=(DensityAuditPass(), recorder),
        )
        res = run_macro_flow(top, nets, config=cfg, keepout=keepout)

        self.assertTrue(res.success, f"run_macro_flow failed: {res}")
        self.assertEqual(res.margin, (3, 3, 3, 2))
        self.assertIsInstance(res.metrics.get("glass_opt"), GlassOptStats)
        self.assertIsInstance(res.metrics.get("density_audit"), DensityReport)
        self.assertEqual(res.density, measure_occupancy(res.module))
        self.assertEqual(len(recorder.calls), 1)
        # Base module must remain untouched.
        self.assertEqual(top._blocks, orig_blocks)
        self.assertEqual(top._nets, orig_nets)
        self.assertEqual(top._allowed_net_pairs, orig_pairs)

        routed_mod = res.module
        routed_mod.add_bus("addr", r_inst.bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
        routed_mod.add_bus(
            "b",
            add_b_bus.positions,
            PortDirection.INPUT,
            signal_dir=add_b_bus.signal_dir,
            signal_dirs=add_b_bus.signal_dirs,
        )
        routed_mod.add_port("cin", add_cin.pos, PortDirection.INPUT, signal_dir=add_cin.signal_dir)
        routed_mod.add_bus(
            "sum",
            add_sum_bus.positions,
            PortDirection.OUTPUT,
            signal_dir=add_sum_bus.signal_dir,
            signal_dirs=add_sum_bus.signal_dirs,
        )

        tb = CircuitHarness.for_module(routed_mod, verify_crosstalk=True)
        for addr, rom_val in enumerate((0x3, 0xA, 0x5, 0xC)):
            tb.write("addr", addr)
            tb.write("b", 0x2)
            tb.write("cin", 1)
            tb.run_until_stable(max_gt=400)
            self.assertEqual(tb.read("sum"), (rom_val + 0x2 + 1) & 0xF)

    def test_macro_flow_retries_from_clean_clone_on_margin_failure(self) -> None:
        # Place a wall at x=3, z=0 separating src (x=0) and dst (x=7) with 1-block
        # air clearance on both sides of the wall. With margin=(0,0,0,1), the box has
        # depth=1 (z=0 only) so routing fails after inserting an isolator repeater at
        # (6,1,0); margin=(2,2,2,2) must retry cleanly from an unmutated clone and
        # detour around the wall.
        base = Module("retry_box")
        base.set_block((0, 0, 0), Block.solid())
        base.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="src")
        base.set_block((7, 0, 0), Block.solid())
        base.set_block((7, 1, 0), Block.dust(), net="dst")
        for y in range(0, 4):
            base.set_block((3, y, 0), Block.solid(), net="wall")

        orig_blocks = dict(base._blocks)
        nets = [
            MacroNet(
                "sig",
                MacroPin(Vec3(0, 1, 0), Direction.EAST, "src"),
                [MacroPin(Vec3(7, 1, 0), Direction.EAST, "dst")],
            )
        ]
        cfg = MacroFlowConfig.dense(
            margin_schedule=((0, 0, 0, 1), (2, 2, 2, 2)),
            max_iters=15,
            max_expansions=10_000,
        )
        res = run_macro_flow(base, nets, config=cfg)
        self.assertTrue(res.success, f"Expected fallback margin to succeed: {res}")
        self.assertEqual(res.margin, (2, 2, 2, 2))
        self.assertEqual(base._blocks, orig_blocks)

    def test_macro_flow_validation_and_empty_nets(self) -> None:
        m = Module("empty_flow")
        m.set_block((0, 0, 0), Block.solid(), net="x")
        res = run_macro_flow(m, (), config=MacroFlowConfig.fast(post_passes=(DensityAuditPass(),)))
        self.assertTrue(res.success)
        self.assertIsNone(res.margin)
        self.assertEqual(res.density.block_count, 1)

        with self.assertRaises(ValueError):
            run_macro_flow(m, (), config=replace(MacroFlowConfig.fast(), placer="unknown"))
        with self.assertRaises(ValueError):
            run_macro_flow(
                m,
                (),
                config=replace(
                    MacroFlowConfig.fast(),
                    route=RouteConfig(strategy="unsupported"),
                ),
            )
        with self.assertRaises(ValueError):
            run_macro_flow(m, (), config=replace(MacroFlowConfig.fast(), margin_schedule=()))

    def test_cell_flow_config_and_custom_post_passes(self) -> None:
        lib = build_default_stdcell_library()
        nl = build_full_adder_netlist()
        recorder = _RecordingPass()
        cfg = replace(
            CellFlowConfig.fast(),
            post_passes=(GlassOptPass(), DensityAuditPass(), recorder),
        )
        res = compile_netlist_3d(nl, lib, config=cfg)
        self.assertIsInstance(res.metrics.get("glass_opt"), GlassOptStats)
        self.assertIsInstance(res.metrics.get("density_audit"), DensityReport)
        self.assertEqual(len(recorder.calls), 1)

        tb = CircuitHarness.for_module(res.module, verify_crosstalk=True)
        vectors = [
            ({"a": a, "b": b, "cin": c}, nl.evaluate({"a": a, "b": b, "cin": c}, lib))
            for a in (0, 1)
            for b in (0, 1)
            for c in (0, 1)
        ]
        tb.verify_vectors(vectors, max_gt=400)


class TestHashSeedDeterminism(unittest.TestCase):
    """Verify synthesis and hotspot tie-breaking stay identical across PYTHONHASHSEED values."""

    def test_cell_synthesis_and_hotspot_ordering_independent_of_hash_seed(self) -> None:
        probe = """
import hashlib
from circuits.stdcells import build_default_stdcell_library, build_full_adder_netlist
from rsceda.eda import CellFlowConfig, RouteNetSpec, TerminalPin, compile_netlist_3d, route_3d_pathfinder
from rsceda.sim.types import Direction, Vec3

lib = build_default_stdcell_library()
res = compile_netlist_3d(
    build_full_adder_netlist(),
    lib,
    config=CellFlowConfig.dense(tighten=True, tighten_rounds=2),
)
items = tuple((p.x, p.y, p.z, str(b)) for p, b in sorted(res.module._blocks.items()))
h = hashlib.sha256(repr(items).encode()).hexdigest()[:16]

# Force a routing failure with tied hotspot scores to exercise hotspot sorting determinism.
specs = [
    RouteNetSpec(
        name=f"n{i}",
        driver=TerminalPin(Vec3(0, 1, i), Vec3(0, 1, i), Direction.EAST, None, True, 15, 1, True),
        sinks=[TerminalPin(Vec3(5, 1, 3 - i), Vec3(5, 1, 3 - i), Direction.EAST, None, False, 1, 1, True)],
    )
    for i in range(4)
]
fail_res = route_3d_pathfinder(
    width=6,
    height=3,
    depth=4,
    fixed_blocks={},
    fixed_nets={},
    fixed_couplings=set(),
    net_specs=specs,
    max_iters=3,
    max_expansions=500,
)
hs = [(p.x, p.y, p.z) for p in fail_res.hotspots]
print(f"{res.stats.size.x}x{res.stats.size.y}x{res.stats.size.z}:{res.stats.total_blocks}:{h}:{hs}")
"""
        outputs: list[str] = []
        for seed in ("0", "1", "42", "999"):
            env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(_REPO_ROOT / "src"))
            out = subprocess.check_output(
                [sys.executable, "-c", probe],
                env=env,
                text=True,
                cwd=str(_REPO_ROOT),
            ).strip()
            outputs.append(out)
        self.assertEqual(len(set(outputs)), 1, f"Divergent outputs across hash seeds: {outputs}")


if __name__ == "__main__":
    unittest.main()
