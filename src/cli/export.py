"""Command-line generator for Minecraft Java Edition 1.21.1 Anvil world saves.

Usage examples:
    ./venv/bin/python -m cli.export alu4 --out ./exports/RSCEDA_ALU4
    ./venv/bin/python -m cli.export alu8 --out ./exports/RSCEDA_ALU8
    ./venv/bin/python -m cli.export eda_adder8 --out ./exports/RSCEDA_EDA_Adder8
    ./venv/bin/python -m cli.export eda_alu4 --out ./exports/RSCEDA_EDA_ALU4
    ./venv/bin/python -m cli.export dense_ram_bin --ram-words 16 --out ./exports/RSCEDA_DenseRAM_Bin
    ./venv/bin/python -m cli.export dense_ram_hex --ram-words 16 --out ./exports/RSCEDA_DenseRAM_Hex
    ./venv/bin/python -m cli.export cpu8 --out ./exports/RSCEDA_RedCore8
    ./venv/bin/python -m cli.export cpu8_v2 --out ./exports/RSCEDA_RedCore8_V2
    ./venv/bin/python -m cli.export rv32i --out ./exports/RSCEDA_RV32I
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from circuits.cpu8 import assemble, build_cpu8, build_cpu8_v2, build_cpu8_v3
from circuits.lib.arithmetic import build_alu, build_dense_alu
from circuits.lib.memory import (
    build_dense_binary_ram,
    build_dense_binary_ram_banked,
    build_dense_binary_regfile,
    build_dense_binary_rom,
    build_dense_hex_ram,
)
from circuits.rv32i import build_rv32i_cpu, compile_c_to_elf, load_elf32
from circuits.stdcells import (
    synthesize_adder_3d,
    synthesize_alu_3d,
    synthesize_decoder_3d,
    synthesize_full_adder_3d,
)
from rsceda.export.anvil import export_world_to_anvil, wrap_module_for_minecraft
from rsceda.export.breakout import wrap_module_for_demo
from rsceda.hdl.abutment import measure_occupancy
from rsceda.hdl.module import Module
from rsceda.sim.simulator import Simulator
from rsceda.sim.types import Direction, Vec3

_DENSE_PRESETS = (
    "dense_ram_bin", "dense_ram_hex", "dense_ram_banked", "dense_rf", "dense_rom", "dense_alu8",
)

_DEFAULT_CPU8_FIB_ASM = """
    LDI R1, 0
    LDI R2, 1
    LDI R3, 12
loop:
    OUT R1
    ADD R4, R1, R2
    MOV R1, R2
    MOV R2, R4
    ADDI R3, R3, -1
    BNE R3, R0, loop
    HALT
"""

_DEFAULT_RV32I_FIB_C = """
#include "redstone_rv32i.h"
static int fib(int n) {
    int a = 0, b = 1;
    for (int i = 0; i < n; i++) {
        int t = a + b;
        a = b;
        b = t;
    }
    return a;
}
int main(void) {
    volatile int n = 10;
    uart_puthex32((uint32_t)fib(n));
    return 0;
}
"""


def _build_dense_preset(
    args: argparse.Namespace,
) -> tuple[Module, str, Vec3, list[tuple[str, Vec3]], bool]:
    preset = args.preset
    defaults = {"dense_ram_banked": 64, "dense_rf": 8}
    words = args.ram_words if args.ram_words is not None else defaults.get(preset, 16)
    width = args.ram_width if args.ram_width is not None else (16 if preset == "dense_rom" else 8)
    if preset == "dense_alu8":
        raw = build_dense_alu(8)
        title, input_name, output_name = "8-bit Dense Arithmetic Logic Unit", "a", "result"
    elif preset == "dense_rom":
        if words < 2 or words & (words - 1):
            raise ValueError("ROM depth must be a power of two >= 2")
        program = assemble(_DEFAULT_CPU8_FIB_ASM)[:words]
        raw = build_dense_binary_rom(program + [0] * (words - len(program)), width)
        title, input_name, output_name = f"Dense Binary ROM ({words}x{width})", "addr", "data"
    else:
        builders = {
            "dense_ram_bin": (build_dense_binary_ram, "3D Binary Locking-Repeater RAM", "rdata"),
            "dense_ram_hex": (build_dense_hex_ram, "3D 2-Comparator Hex RAM", "rdata"),
            "dense_ram_banked": (build_dense_binary_ram_banked, "3D Banked Binary RAM", "rdata"),
            "dense_rf": (build_dense_binary_regfile, "Dense Dual-Read Register File", "rdata1"),
        }
        build, label, output_name = builders[preset]
        raw = build(words, width)
        title, input_name = f"{label} ({words}x{width})", "clk"

    density = measure_occupancy(raw)
    sx, sy, sz = density.size
    print(
        f"      Built {title}: {sx}x{sy}x{sz} "
        f"(vol={density.volume:,d}, blocks={density.block_count:,d}, occ={density.occupancy:.1%})"
    )
    mod = wrap_module_for_minecraft(raw, attach_input_levers=True, attach_output_lamps=True)
    lo, hi = mod.bounds()
    y_off = args.y_offset
    x_mid, z_mid = (lo.x + hi.x) // 2, (lo.z + hi.z) // 2
    spawn = Vec3(x_mid, hi.y + y_off + 12, lo.z - 8)
    if input_name == "clk":
        input_pos = mod.ports[input_name].pos
        input_label = "Control levers (clk/we)"
    else:
        input_pos = mod.buses[input_name].positions[0]
        input_label = f"Input levers ({input_name})"
    output_names = (output_name, "rdata2") if preset == "dense_rf" else (output_name,)
    landmarks = [(input_label, input_pos.up(y_off + 2))]
    for name in output_names:
        output_bus = mod.buses[name]
        output_pos = output_bus.positions[0].offset(output_bus.bit_signal_dir(0), 4)
        landmarks.append((f"Output lamps ({name})", output_pos.up(y_off + 2)))
    landmarks.append(("Top overview", Vec3(x_mid, hi.y + y_off + 18, z_mid)))
    return mod, f"RSCEDA {title}", spawn, landmarks, True


def _build_preset(
    args: argparse.Namespace,
) -> tuple[Module, str, Vec3, list[tuple[str, Vec3]], bool]:
    y_off: int = args.y_offset
    layout_name: str = args.layout
    landmarks: list[tuple[str, Vec3]] = []

    if args.preset in ("alu4", "alu8"):
        width = 4 if args.preset == "alu4" else 8
        raw = build_alu(width, layout=layout_name)
        mod = wrap_module_for_minecraft(
            raw, attach_input_levers=True, attach_output_lamps=True
        )
        lo, hi = mod.bounds()  # type: ignore[misc]
        a0 = mod.buses["a"].positions[0]
        op0 = mod.buses["op"].positions[0]
        r0 = mod.buses["result"].positions[0]
        spawn = Vec3(a0.x - 5, a0.y + y_off + 2, (a0.z + mod.buses["b"].positions[-1].z) // 2)
        landmarks.extend(
            [
                ("West a/b input levers", Vec3(a0.x - 3, a0.y + y_off + 1, a0.z)),
                ("North op[0..3] levers", Vec3(op0.x, op0.y + y_off + 2, op0.z - 4)),
                ("East result lamps", Vec3(r0.x + 5, r0.y + y_off + 2, r0.z)),
                ("Top overview", Vec3((lo.x + hi.x) // 2, hi.y + y_off + 18, (lo.z + hi.z) // 2)),
            ]
        )
        default_settle = True
        title = f"RSCEDA ALU-{width} ({layout_name})"
        return mod, title, spawn, landmarks, default_settle

    if args.preset in _DENSE_PRESETS:
        return _build_dense_preset(args)

    if args.preset in ("cpu8", "cpu8_v2", "cpu8_v3"):
        default_words = 16 if args.preset == "cpu8_v3" else 8
        ram_w = args.ram_words if args.ram_words is not None else default_words
        prog = assemble(_DEFAULT_CPU8_FIB_ASM)
        if args.preset == "cpu8_v3":
            cpu, info = build_cpu8_v3(prog, ram_words=ram_w)
            title = "RSCEDA RedCore-8 v3 (Dense 3D)"
        elif args.preset == "cpu8_v2":
            cpu, info = build_cpu8_v2(prog, ram_words=ram_w)
            title = "RSCEDA RedCore-8 v2 (3D Bit-Sliced)"
        else:
            cpu, info = build_cpu8(prog, ram_words=ram_w, layout=layout_name)
            title = f"RSCEDA RedCore-8 ({layout_name})"
        mod = wrap_module_for_minecraft(
            cpu, attach_input_levers=True, attach_output_lamps=True
        )
        clk_p = mod.ports["clk"].pos
        view_side = -1 if args.preset == "cpu8" else 1
        spawn = Vec3(clk_p.x - 2, clk_p.y + y_off + 32, clk_p.z + 12 * view_side)
        control_view = Vec3(clk_p.x, clk_p.y + y_off + 2, clk_p.z + 3 * view_side)
        if args.preset == "cpu8_v3":
            spawn = clk_p.offset(Direction.EAST, 8).up(y_off + 5)
            control_view = clk_p.offset(Direction.EAST, 3).up(y_off + 2)
        for label, inst in (
            ("Control levers (clk/rst)", None),
            ("PC Register", info.pc_inst),
            ("Instruction ROM", info.rom_inst),
            ("Control Unit", info.ctrl_inst),
            ("Register File (8x8)", info.rf_inst),
            ("ALU (8-bit)", info.alu_inst),
            ("Data RAM", info.ram_inst),
            ("IO Output Register", info.out_inst),
        ):
            if inst is None:
                landmarks.append((label, control_view))
            else:
                b0 = inst.bus_positions(next(iter(inst.buses)))[0] if inst.buses else next(iter(inst.ports.values())).pos
                landmarks.append((label, Vec3(b0.x, b0.y + y_off + 25, b0.z)))
        default_settle = True
        return mod, title, spawn, landmarks, default_settle

    if args.preset == "rv32i":
        ram_w = args.ram_words if args.ram_words is not None else 32
        if args.elf:
            img = load_elf32(args.elf)
        elif args.c_file:
            src = Path(args.c_file).read_text(encoding="utf-8")
            with tempfile.TemporaryDirectory() as td:
                _, img = compile_c_to_elf(src, td, ram_bytes=ram_w * 4)
        else:
            with tempfile.TemporaryDirectory() as td:
                _, img = compile_c_to_elf(_DEFAULT_RV32I_FIB_C, td, ram_bytes=ram_w * 4)

        cpu, info = build_rv32i_cpu(
            list(img.text_words),
            rodata_words=list(img.rodata_words),
            ram_words=ram_w,
            layout=layout_name,
        )
        mod = wrap_module_for_minecraft(
            cpu, attach_input_levers=True, attach_output_lamps=True
        )
        clk_p = mod.ports["clk"].pos
        spawn = Vec3(clk_p.x - 4, clk_p.y + y_off + 42, clk_p.z - 16)
        for label, inst in (
            ("Control levers (clk/rst)", None),
            ("HALT & IO_OUT", info.out_inst),
            ("Control Unit (4-ROM PLA)", info.ctrl_inst),
            ("Register File (32x32)", info.rf_inst),
            ("Instruction ROM + IR_latch", info.irom_inst),
            ("ALU (32-bit)", info.alu_inst),
            ("PC Register (0x80000000)", info.pc_inst),
        ):
            if inst is None:
                landmarks.append((label, Vec3(clk_p.x, clk_p.y + y_off + 2, clk_p.z - 3)))
            else:
                b0 = inst.bus_positions(next(iter(inst.buses)))[0] if inst.buses else next(iter(inst.ports.values())).pos
                landmarks.append((label, Vec3(b0.x, b0.y + y_off + 65, b0.z)))
        # Default to fast static export for multi-million-block RV32I unless --settle is explicitly passed.
        default_settle = False
        title = f"RSCEDA RV32I ({layout_name})"
        return mod, title, spawn, landmarks, default_settle

    if args.preset in ("eda_fa", "eda_dec24", "eda_dec38", "eda_adder4", "eda_adder8", "eda_alu4"):
        builders = {
            "eda_fa": ("EDA 3D FullAdder-1", lambda: synthesize_full_adder_3d(verify=True, tighten=True)),
            "eda_dec24": ("EDA 3D Decoder 2->4", lambda: synthesize_decoder_3d(2, verify=True, tighten=True)),
            "eda_dec38": ("EDA 3D Decoder 3->8", lambda: synthesize_decoder_3d(3, verify=True, tighten=True)),
            "eda_adder4": ("EDA 3D Adder-4", lambda: synthesize_adder_3d(4, verify=True, tighten=True)),
            "eda_adder8": ("EDA 3D Adder-8", lambda: synthesize_adder_3d(8, verify=True, tighten=True)),
            "eda_alu4": ("EDA 3D ALU-4", lambda: synthesize_alu_3d(4, verify=True, tighten=True)),
        }
        label, fn = builders[args.preset]
        res = fn()
        st = res.stats
        glass_pct = 100.0 * st.glass_blocks / max(1, st.total_blocks)
        print(
            f"      Synthesized core {st.size.x}x{st.size.y}x{st.size.z} "
            f"(vol={st.volume:,d}, blocks={st.total_blocks:,d}, occ={100.0 * st.occupancy:.1f}%, "
            f"glass={st.glass_blocks} ({glass_pct:.1f}%), direct_io={st.direct_io_nets}, "
            f"dead_ends={st.dead_end_wires})"
        )
        if args.raw_io:
            mod = wrap_module_for_minecraft(
                res.module, attach_input_levers=True, attach_output_lamps=True
            )
            lo, hi = mod.bounds()  # type: ignore[misc]
            mid_y = (lo.y + hi.y) // 2 + y_off
            mid_z = (lo.z + hi.z) // 2
            spawn = Vec3(lo.x - 5, mid_y + 2, mid_z)
            landmarks.extend(
                [
                    ("Core origin (raw 6-face I/O)", Vec3(lo.x - 3, lo.y + y_off + 2, mid_z)),
                    ("Top overview", Vec3((lo.x + hi.x) // 2, hi.y + y_off + 12, mid_z)),
                ]
            )
            title = f"RSCEDA {label} Raw Core ({100.0 * st.occupancy:.1f}% occ)"
        else:
            print("      Routing external demo breakout panels around core...")
            demo = wrap_module_for_demo(
                res.module, attach_input_levers=True, attach_output_lamps=True
            )
            mod = demo.module
            lo, hi = mod.bounds()  # type: ignore[misc]
            ip = demo.input_panel_origin
            op = demo.output_panel_origin
            spawn = Vec3(ip.x - 4, ip.y + y_off + 2, ip.z + 2)
            landmarks.extend(
                [
                    ("West input lever panel", Vec3(ip.x - 3, ip.y + y_off + 1, ip.z)),
                    ("East output lamp panel", Vec3(op.x + 3, op.y + y_off + 1, op.z)),
                    (
                        "Compact 3D core center",
                        Vec3(
                            (demo.core_lo.x + demo.core_hi.x) // 2,
                            demo.core_hi.y + y_off + 4,
                            (demo.core_lo.z + demo.core_hi.z) // 2,
                        ),
                    ),
                    ("Top overview", Vec3((lo.x + hi.x) // 2, hi.y + y_off + 14, (lo.z + hi.z) // 2)),
                ]
            )
            title = f"RSCEDA {label} ({st.size.x}x{st.size.y}x{st.size.z}, {100.0 * st.occupancy:.1f}% occ)"
        return mod, title, spawn, landmarks, True

    raise ValueError(f"Unknown preset: {args.preset}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cli.export",
        description="Generate a Minecraft Java Edition 1.21.1 Anvil world save from Redstone Circuits EDA presets.",
    )
    parser.add_argument(
        "preset",
        choices=(
            "alu4",
            "alu8",
            *_DENSE_PRESETS,
            "cpu8",
            "cpu8_v2",
            "cpu8_v3",
            "rv32i",
            "eda_fa",
            "eda_dec24",
            "eda_dec38",
            "eda_adder4",
            "eda_adder8",
            "eda_alu4",
        ),
        help="Built-in circuit preset to export.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output world save directory (copy directly into .minecraft/saves/).",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="World display name inside Minecraft (defaults to preset title).",
    )
    parser.add_argument(
        "--y-offset",
        type=int,
        default=64,
        help="Vertical Y shift in Minecraft coordinates (default: 64).",
    )
    parser.add_argument(
        "--ram-words",
        type=int,
        default=None,
        help="Memory depth in words or register count for dense_rf (power of two >= 2).",
    )
    parser.add_argument(
        "--ram-width",
        type=int,
        default=None,
        help="Word width for dense memory presets (default: 16 for dense_rom, 8 otherwise).",
    )
    parser.add_argument(
        "--layout",
        choices=("compact", "spacious"),
        default="compact",
        help="Circuit density profile: 'compact' (default, smallest 3D volume) or 'spacious' (wide inspection view).",
    )
    parser.add_argument(
        "--c-file",
        default=None,
        help="Optional bare-metal C source file to compile into the RV32I preset.",
    )
    parser.add_argument(
        "--elf",
        default=None,
        help="Optional precompiled RV32I ELF32 binary to load into the RV32I preset.",
    )
    parser.add_argument(
        "--raw-io",
        action="store_true",
        help="For eda_* presets, export the bare 6-face compact core without external demo breakout panels.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Use uniform white concrete instead of per-module color coding.",
    )
    parser.add_argument(
        "--realistic-lighting",
        action="store_true",
        help="Let Minecraft compute realistic shadows instead of full-bright skylight.",
    )
    settle_grp = parser.add_mutually_exclusive_group()
    settle_grp.add_argument(
        "--settle",
        action="store_true",
        help="Run the Redstone simulator before exporting to bake exact settled live signal states.",
    )
    settle_grp.add_argument(
        "--no-settle",
        action="store_true",
        help="Skip initial Redstone settling for faster export on huge circuits.",
    )
    args = parser.parse_args(argv)

    print(f"[1/3] Building 3D Redstone preset '{args.preset}'...")
    mod, default_title, spawn, landmarks, default_settle = _build_preset(args)
    level_name = args.name or default_title

    do_settle = args.settle or (default_settle and not args.no_settle)
    sim: Simulator | None = None
    if do_settle:
        print("[2/3] Settling initial Redstone states in native C17 simulator...")
        world = mod.to_world(validate=False, verify_crosstalk=False)
        sim = Simulator(world, validate=False)
        elapsed_gt = sim.run_until_stable(max_gt=30_000)
        print(f"      Settled cleanly in {elapsed_gt} game ticks (backend={sim.backend}).")
    else:
        print("[2/3] Skipping live settle (fast static block-state export).")

    print(f"[3/3] Writing Minecraft Java 1.21.1 Anvil world to '{args.out}'...")
    stats = export_world_to_anvil(
        mod,
        args.out,
        level_name=level_name,
        y_offset=args.y_offset,
        simulator=sim,
        color_by_module=not args.no_color,
        full_bright=not args.realistic_lighting,
        spawn_pos=spawn,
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
    if landmarks:
        print("  Landmarks    :")
        for label, pos in landmarks:
            print(f"    - {label:28s}: /tp @s {pos.x} {pos.y} {pos.z}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
