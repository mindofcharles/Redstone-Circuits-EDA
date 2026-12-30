"""Unified command-line interface for Redstone Circuits EDA (``rsceda``)."""

from __future__ import annotations

import argparse
import sys

from circuits.cpu8 import Cpu8Runner
from circuits.rv32i import Rv32iRunner
from cli.targets import (
    SYNTH_TARGETS,
    TARGET_NAMES,
    TARGET_SPECS,
    build_cpu8_tech,
    build_target,
    load_cpu8_program,
    load_rv32i_image,
    rv32i_layout_for_density,
)
from rsceda.export.anvil import export_world_to_anvil
from rsceda.hdl.abutment import measure_occupancy
from rsceda.sim.simulator import Simulator


def _add_shared_target_options(
    parser: argparse.ArgumentParser,
    *,
    include_export_only: bool = False,
) -> None:
    parser.add_argument(
        "--density",
        choices=("dense", "spacious"),
        default="dense",
        help="Layout density profile for processors (default: dense).",
    )
    parser.add_argument(
        "--kind",
        choices=("binary", "banked", "hex"),
        default="binary",
        help="RAM architecture for the 'ram' target (default: binary).",
    )
    parser.add_argument(
        "--ram-kind",
        choices=("binary", "banked", "hex"),
        default="binary",
        help="RAM technology override for 'cpu8' (default: binary).",
    )
    parser.add_argument(
        "--words",
        "--ram-words",
        dest="words",
        type=int,
        default=None,
        help="Word capacity for RAM/ROM/RegFile or processor data RAM (power of two >= 2).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Bit width for memory, ALU, adder, or multiplexer targets.",
    )
    parser.add_argument(
        "--inputs",
        type=int,
        default=4,
        help="Number of input buses for the 'mux' target (default: 4).",
    )
    parser.add_argument(
        "--target",
        dest="synth_target",
        choices=SYNTH_TARGETS,
        default="alu4",
        help="Built-in combinational core for 'synth' (default: alu4).",
    )
    parser.add_argument(
        "--asm",
        default=None,
        help="RedCore-8 assembly file for 'cpu8' or 'rom' (defaults to built-in Fibonacci).",
    )
    parser.add_argument(
        "--c-file",
        default=None,
        help="Bare-metal C source file to compile for 'rv32i'.",
    )
    parser.add_argument(
        "--elf",
        default=None,
        help="Precompiled ELF32 binary to load for 'rv32i'.",
    )
    if include_export_only:
        parser.add_argument(
            "--raw-io",
            action="store_true",
            help="For 'synth', export the bare 6-face core without external breakout panels.",
        )


def _cmd_list(_args: argparse.Namespace) -> int:
    by_category: dict[str, list] = {}
    for spec in TARGET_SPECS:
        by_category.setdefault(spec.category, []).append(spec)
    print("Available Redstone Circuits EDA targets:")
    for category, specs in by_category.items():
        print()
        print(f"  {category}:")
        for spec in specs:
            run_tag = " [run]" if spec.supports_run else ""
            print(f"    {spec.name:<10s} {spec.summary}{run_tag}")
            print(f"               options: {spec.options_hint}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    built = build_target(args.target, args, wrap_for_mc=False)
    mod = built.module
    occ = measure_occupancy(mod)
    sx, sy, sz = occ.size
    print(f"Target      : {args.target}")
    print(f"Title       : {built.title}")
    print(f"Module      : {mod.name}")
    print(f"Dimensions  : {sx} x {sy} x {sz} (W x H x D)")
    print(f"Volume      : {occ.volume:,d} voxels")
    print(f"Blocks      : {occ.block_count:,d}")
    print(f"Occupancy   : {occ.occupancy:.2%}")
    if built.notes:
        for note in built.notes:
            print(f"Note        : {note}")
    if mod.ports:
        print(f"Ports ({len(mod.ports)}):")
        for name, port in mod.ports.items():
            sdir = port.signal_dir.name if port.signal_dir is not None else "NONE"
            print(
                f"  - {name:<12s} {port.direction.name:<6s} "
                f"pos=({port.pos.x},{port.pos.y},{port.pos.z}) dir={sdir}"
            )
    if mod.buses:
        print(f"Buses ({len(mod.buses)}):")
        for name, bus in mod.buses.items():
            sdir = bus.signal_dir.name if bus.signal_dir is not None else "MIXED"
            print(
                f"  - {name:<12s} {bus.direction.name:<6s} "
                f"width={bus.width:<2d} dir={sdir}"
            )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    verify = not args.no_verify
    if args.target == "cpu8":
        ram_words = args.words if args.words is not None else 16
        prog = load_cpu8_program(args.asm)
        tech = build_cpu8_tech(args.ram_kind)
        runner = Cpu8Runner(
            prog,
            ram_words=ram_words,
            density=args.density,
            tech=tech,
            validate=False,
            verify_crosstalk=False,
        )
        max_cycles = args.max_cycles if args.max_cycles is not None else 200
        res = runner.run_until_halt(max_cycles=max_cycles, verify_against_ref=verify)
        runner.harness.sim.close()
        occ = measure_occupancy(runner.module)
        sx, sy, sz = occ.size
        print(f"Target      : cpu8 ({args.density}, {args.ram_kind} RAM {ram_words}x8)")
        print(f"Geometry    : {sx}x{sy}x{sz} ({occ.block_count:,d} blocks, {occ.occupancy:.2%} occ)")
        print(f"Cycles      : {res.cycles} ({res.total_game_ticks:,d} game ticks)")
        print(f"Halted      : {res.halted} (final PC={res.final_pc}, io_out={res.final_io_out})")
        print(f"Verified    : {verify}")
        print(f"Outputs     : {list(res.io_outputs)}")
        return 0

    if args.target == "rv32i":
        ram_words = args.words if args.words is not None else 32
        layout = rv32i_layout_for_density(args.density)
        img = load_rv32i_image(args.c_file, args.elf, ram_words)
        runner = Rv32iRunner(
            img,
            ram_words=ram_words,
            layout=layout,
            validate=False,
            verify_crosstalk=False,
        )
        max_cycles = args.max_cycles if args.max_cycles is not None else 600
        res = runner.run_until_halt(max_cycles=max_cycles, verify_against_ref=verify)
        runner.harness.sim.close()
        occ = measure_occupancy(runner.module)
        sx, sy, sz = occ.size
        uart_text = res.uart_bytes.decode("ascii", errors="replace")
        print(f"Target      : rv32i ({args.density}, RAM {ram_words}x32)")
        print(f"Geometry    : {sx}x{sy}x{sz} ({occ.block_count:,d} blocks, {occ.occupancy:.2%} occ)")
        print(f"Cycles      : {res.cycles} ({res.total_game_ticks:,d} game ticks)")
        print(f"Halted      : {res.halted} (final PC=0x{res.final_pc:08X})")
        print(f"Verified    : {verify}")
        print(f"IO words    : {[f'0x{w:08X}' for w in res.io_words]}")
        print(f"UART output : {uart_text!r}")
        return 0

    raise ValueError(f"Target {args.target!r} does not support simulation; use 'cpu8' or 'rv32i'")


def _cmd_export(args: argparse.Namespace) -> int:
    print(f"[1/3] Building 3D Redstone target '{args.target}'...")
    built = build_target(args.target, args, wrap_for_mc=True)
    for note in built.notes:
        print(f"      {note}")
    level_name = args.name or built.title

    do_settle = args.settle or (built.default_settle and not args.no_settle)
    sim: Simulator | None = None
    if do_settle:
        print("[2/3] Settling initial Redstone states in native C17 simulator...")
        world = built.module.to_world(validate=False, verify_crosstalk=False)
        sim = Simulator(world, validate=False)
        elapsed_gt = sim.run_until_stable(max_gt=30_000)
        print(f"      Settled cleanly in {elapsed_gt} game ticks (backend={sim.backend}).")
    else:
        print("[2/3] Skipping live settle (fast static block-state export).")

    print(f"[3/3] Writing Minecraft Java 1.21.1 Anvil world to '{args.out}'...")
    stats = export_world_to_anvil(
        built.module,
        args.out,
        level_name=level_name,
        y_offset=args.y_offset,
        simulator=sim,
        color_by_module=not args.no_color,
        full_bright=not args.realistic_lighting,
        spawn_pos=built.spawn,
        add_viewing_platform=True,
        overwrite=True,
    )
    if sim is not None:
        sim.close()

    print()
    print(f"Done in {stats.elapsed_seconds:.2f}s!")
    print(f"  World folder : {stats.output_dir.resolve()}")
    print(f"  MC version   : 1.21.1 (DataVersion {stats.data_version})")
    print(f"  Blocks       : {stats.blocks_exported:,d}")
    print(f"  Chunks       : {stats.chunks_written:,d} across {stats.regions_written} region (.mca) files")
    print(f"  BlockEntities: {stats.block_entities_written:,d}")
    print(f"  Spawn point  : /tp @s {stats.spawn_pos.x} {stats.spawn_pos.y} {stats.spawn_pos.z}")
    if built.landmarks:
        print("  Landmarks    :")
        for label, pos in built.landmarks:
            print(f"    - {label:28s}: /tp @s {pos.x} {pos.y} {pos.z}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level ``rsceda`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="rsceda",
        description="Redstone Circuits EDA command-line toolkit (list, info, run, export).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_list = subparsers.add_parser("list", help="List available circuit targets and options.")
    p_list.set_defaults(func=_cmd_list)

    p_info = subparsers.add_parser(
        "info", help="Build a target and inspect dimensions, occupancy, and I/O ports."
    )
    p_info.add_argument("target", choices=TARGET_NAMES, help="Circuit target to inspect.")
    _add_shared_target_options(p_info)
    p_info.set_defaults(func=_cmd_info)

    p_run = subparsers.add_parser(
        "run", help="Simulate a processor target ('cpu8' or 'rv32i') to HALT."
    )
    p_run.add_argument("target", choices=("cpu8", "rv32i"), help="Processor target to run.")
    _add_shared_target_options(p_run)
    p_run.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Maximum clock cycles before stopping.",
    )
    p_run.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip cycle-by-cycle comparison against the software golden model.",
    )
    p_run.set_defaults(func=_cmd_run)

    p_export = subparsers.add_parser(
        "export", help="Generate a Minecraft Java Edition 1.21.1 Anvil world save."
    )
    p_export.add_argument("target", choices=TARGET_NAMES, help="Circuit target to export.")
    p_export.add_argument(
        "--out",
        required=True,
        help="Output world save directory (copy directly into .minecraft/saves/).",
    )
    p_export.add_argument(
        "--name",
        default=None,
        help="World display name inside Minecraft (defaults to target title).",
    )
    p_export.add_argument(
        "--y-offset",
        type=int,
        default=64,
        help="Vertical Y shift in Minecraft coordinates (default: 64).",
    )
    _add_shared_target_options(p_export, include_export_only=True)
    p_export.add_argument(
        "--no-color",
        action="store_true",
        help="Use uniform white concrete instead of per-module color coding.",
    )
    p_export.add_argument(
        "--realistic-lighting",
        action="store_true",
        help="Let Minecraft compute realistic shadows instead of full-bright skylight.",
    )
    settle_grp = p_export.add_mutually_exclusive_group()
    settle_grp.add_argument(
        "--settle",
        action="store_true",
        help="Run the Redstone simulator before exporting to bake exact live signal states.",
    )
    settle_grp.add_argument(
        "--no-settle",
        action="store_true",
        help="Skip initial Redstone settling for faster export on large circuits.",
    )
    p_export.set_defaults(func=_cmd_export)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``rsceda`` and ``python -m cli``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
