"""Target catalog and 3D circuit builders shared across CLI subcommands."""

from __future__ import annotations

import argparse
import tempfile
from dataclasses import dataclass
from pathlib import Path

from circuits.cpu8 import assemble, build_cpu8
from circuits.lib.arithmetic import build_dense_adder, build_dense_alu
from circuits.lib.memory import (
    build_dense_binary_ram,
    build_dense_binary_ram_banked,
    build_dense_binary_regfile,
    build_dense_binary_rom,
    build_dense_hex_ram,
)
from circuits.lib.mux import build_dense_mux
from circuits.lib.tech import CircuitTech, DenseTech
from circuits.rv32i import ElfImage, build_rv32i_cpu, compile_c_to_elf, load_elf32
from circuits.stdcells import (
    synthesize_adder_3d,
    synthesize_alu_3d,
    synthesize_decoder_3d,
    synthesize_full_adder_3d,
)
from rsceda.export.anvil import wrap_module_for_minecraft
from rsceda.export.breakout import wrap_module_for_demo
from rsceda.hdl.module import Module
from rsceda.sim.types import Direction, Vec3

DEFAULT_CPU8_FIB_ASM = """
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

DEFAULT_RV32I_FIB_C = """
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

SYNTH_TARGETS = ("fa", "dec24", "dec38", "adder4", "adder8", "alu4")


@dataclass(frozen=True)
class TargetSpec:
    """Metadata describing a CLI-addressable circuit target."""

    name: str
    category: str
    summary: str
    supports_run: bool
    options_hint: str


@dataclass(frozen=True)
class BuiltTarget:
    """Constructed circuit module plus Minecraft export metadata."""

    module: Module
    title: str
    spawn: Vec3
    landmarks: tuple[tuple[str, Vec3], ...]
    default_settle: bool
    notes: tuple[str, ...] = ()


TARGET_SPECS: tuple[TargetSpec, ...] = (
    TargetSpec(
        name="cpu8",
        category="Processors",
        summary="RedCore-8 8-bit processor (DenseTech + MacroFlow)",
        supports_run=True,
        options_hint="--density dense|spacious --words 16 --ram-kind binary|banked|hex --asm FILE",
    ),
    TargetSpec(
        name="rv32i",
        category="Processors",
        summary="32-bit RISC-V RV32I processor (LLVM bare-metal C / ELF32)",
        supports_run=True,
        options_hint="--density dense|spacious --words 32 --c-file FILE | --elf FILE",
    ),
    TargetSpec(
        name="ram",
        category="Memory Macros",
        summary="3D dense RAM (binary locking-repeater, banked, or 2-comparator hex)",
        supports_run=False,
        options_hint="--kind binary|banked|hex --words 16 --width 8",
    ),
    TargetSpec(
        name="rom",
        category="Memory Macros",
        summary="3D dense vertical-stack binary ROM",
        supports_run=False,
        options_hint="--words 16 --width 16 --asm FILE",
    ),
    TargetSpec(
        name="regfile",
        category="Memory Macros",
        summary="3D dense dual-read register file",
        supports_run=False,
        options_hint="--words 8 --width 8",
    ),
    TargetSpec(
        name="alu",
        category="Arithmetic & Routing",
        summary="3D dense 10-operation ALU (vertical stack + barrel shifter)",
        supports_run=False,
        options_hint="--width 8",
    ),
    TargetSpec(
        name="adder",
        category="Arithmetic & Routing",
        summary="3D dense vertical-stack ripple-carry adder",
        supports_run=False,
        options_hint="--width 8",
    ),
    TargetSpec(
        name="mux",
        category="Arithmetic & Routing",
        summary="3D dense vertical-stack N:1 bus multiplexer",
        supports_run=False,
        options_hint="--inputs 4 --width 8",
    ),
    TargetSpec(
        name="synth",
        category="3D Standard-Cell Synthesis",
        summary="Automatically synthesized 3D combinational core from netlist",
        supports_run=False,
        options_hint="--target fa|dec24|dec38|adder4|adder8|alu4 --raw-io",
    ),
)

TARGET_NAMES: tuple[str, ...] = tuple(spec.name for spec in TARGET_SPECS)
TARGET_MAP: dict[str, TargetSpec] = {spec.name: spec for spec in TARGET_SPECS}


def rv32i_layout_for_density(density: str) -> str:
    """Map unified CLI ``--density`` names to RV32I legacy layout profile names."""
    key = density.strip().lower()
    if key == "dense":
        return "compact"
    if key == "spacious":
        return "spacious"
    raise ValueError(f"Unknown density {density!r}; expected 'dense' or 'spacious'")


def build_cpu8_tech(ram_kind: str) -> CircuitTech | None:
    """Build an optional ``DenseTech`` override selecting a CPU8 RAM macro implementation."""
    key = ram_kind.strip().lower()
    if key == "binary":
        return None
    if key == "banked":

        def _banked_ram(*, num_words: int, width: int, **_: object) -> Module:
            banks = 2 if 4 <= num_words <= 32 else None
            return build_dense_binary_ram_banked(num_words, width, banks=banks)

        return DenseTech().with_overrides(ram=_banked_ram)
    if key == "hex":

        def _hex_ram(*, num_words: int, width: int, **_: object) -> Module:
            return build_dense_hex_ram(num_words, width)

        return DenseTech().with_overrides(ram=_hex_ram)
    raise ValueError(f"Unknown ram-kind {ram_kind!r}; expected 'binary', 'banked', or 'hex'")


def load_cpu8_program(asm_path: str | None) -> list[int]:
    """Assemble either a user-provided RedCore-8 ``.asm`` file or the built-in Fibonacci demo."""
    src = Path(asm_path).read_text(encoding="utf-8") if asm_path else DEFAULT_CPU8_FIB_ASM
    return assemble(src)


def load_rv32i_image(c_file: str | None, elf: str | None, ram_words: int) -> ElfImage:
    """Load an RV32I ELF32 image directly or compile a bare-metal C program via Clang/LLD."""
    if elf:
        return load_elf32(elf)
    src = Path(c_file).read_text(encoding="utf-8") if c_file else DEFAULT_RV32I_FIB_C
    with tempfile.TemporaryDirectory() as td:
        _, img = compile_c_to_elf(src, td, ram_bytes=ram_words * 4)
    return img


def _macro_landmarks(
    mod: Module,
    *,
    y_off: int,
    input_name: str,
    output_names: tuple[str, ...],
) -> tuple[Vec3, tuple[tuple[str, Vec3], ...]]:
    lo, hi = mod.bounds()  # type: ignore[misc]
    x_mid, z_mid = (lo.x + hi.x) // 2, (lo.z + hi.z) // 2
    spawn = Vec3(x_mid, hi.y + y_off + 12, lo.z - 8)
    if input_name in mod.ports:
        input_pos = mod.ports[input_name].pos
        input_label = f"Control levers ({input_name})"
    else:
        input_pos = mod.buses[input_name].positions[0]
        input_label = f"Input levers ({input_name})"
    landmarks: list[tuple[str, Vec3]] = [(input_label, input_pos.up(y_off + 2))]
    for name in output_names:
        bus = mod.buses[name]
        out_pos = bus.positions[0].offset(bus.bit_signal_dir(0), 4)
        landmarks.append((f"Output lamps ({name})", out_pos.up(y_off + 2)))
    landmarks.append(("Top overview", Vec3(x_mid, hi.y + y_off + 18, z_mid)))
    return spawn, tuple(landmarks)


def _inst_landmark(inst: object, y_off: int, height: int) -> Vec3:
    buses = getattr(inst, "buses")
    if buses:
        b0 = getattr(inst, "bus_positions")(next(iter(buses)))[0]
    else:
        b0 = next(iter(getattr(inst, "ports").values())).pos
    return Vec3(b0.x, b0.y + y_off + height, b0.z)


def _build_cpu8_target(args: argparse.Namespace, *, wrap_for_mc: bool) -> BuiltTarget:
    ram_words = args.words if args.words is not None else 16
    prog = load_cpu8_program(args.asm)
    tech = build_cpu8_tech(args.ram_kind)
    cpu, info = build_cpu8(prog, ram_words=ram_words, density=args.density, tech=tech)
    title = f"RSCEDA RedCore-8 ({args.density}, {args.ram_kind} RAM {ram_words}x8)"
    if not wrap_for_mc:
        return BuiltTarget(cpu, title, Vec3(0, 0, 0), (), True)

    y_off: int = args.y_offset
    mod = wrap_module_for_minecraft(cpu, attach_input_levers=True, attach_output_lamps=True)
    clk_p = mod.ports["clk"].pos
    spawn = clk_p.offset(Direction.EAST, 8).up(y_off + 5)
    landmarks = (
        ("Control levers (clk/rst)", clk_p.offset(Direction.EAST, 3).up(y_off + 2)),
        ("PC Register", _inst_landmark(info.pc_inst, y_off, 25)),
        ("Instruction ROM", _inst_landmark(info.rom_inst, y_off, 25)),
        ("Control Unit", _inst_landmark(info.ctrl_inst, y_off, 25)),
        ("Register File (8x8)", _inst_landmark(info.rf_inst, y_off, 25)),
        ("ALU (8-bit)", _inst_landmark(info.alu_inst, y_off, 25)),
        ("Data RAM", _inst_landmark(info.ram_inst, y_off, 25)),
        ("IO Output Register", _inst_landmark(info.out_inst, y_off, 25)),
    )
    return BuiltTarget(mod, title, spawn, landmarks, True)


def _build_rv32i_target(args: argparse.Namespace, *, wrap_for_mc: bool) -> BuiltTarget:
    ram_words = args.words if args.words is not None else 32
    layout = rv32i_layout_for_density(args.density)
    img = load_rv32i_image(args.c_file, args.elf, ram_words)
    cpu, info = build_rv32i_cpu(
        list(img.text_words),
        rodata_words=list(img.rodata_words),
        ram_words=ram_words,
        layout=layout,
    )
    title = f"RSCEDA RV32I ({args.density})"
    if not wrap_for_mc:
        return BuiltTarget(cpu, title, Vec3(0, 0, 0), (), False)

    y_off: int = args.y_offset
    mod = wrap_module_for_minecraft(cpu, attach_input_levers=True, attach_output_lamps=True)
    clk_p = mod.ports["clk"].pos
    spawn = Vec3(clk_p.x - 4, clk_p.y + y_off + 42, clk_p.z - 16)
    landmarks = (
        ("Control levers (clk/rst)", Vec3(clk_p.x, clk_p.y + y_off + 2, clk_p.z - 3)),
        ("HALT & IO_OUT", _inst_landmark(info.out_inst, y_off, 65)),
        ("Control Unit (4-ROM PLA)", _inst_landmark(info.ctrl_inst, y_off, 65)),
        ("Register File (32x32)", _inst_landmark(info.rf_inst, y_off, 65)),
        ("Instruction ROM + IR_latch", _inst_landmark(info.irom_inst, y_off, 65)),
        ("ALU (32-bit)", _inst_landmark(info.alu_inst, y_off, 65)),
        ("PC Register (0x80000000)", _inst_landmark(info.pc_inst, y_off, 65)),
    )
    return BuiltTarget(mod, title, spawn, landmarks, False)


def _build_macro_target(
    target: str, args: argparse.Namespace, *, wrap_for_mc: bool
) -> BuiltTarget:
    if target == "ram":
        kind = args.kind
        words = args.words if args.words is not None else (64 if kind == "banked" else 16)
        width = args.width if args.width is not None else 8
        if kind == "binary":
            raw = build_dense_binary_ram(words, width)
            label = "3D Binary Locking-Repeater RAM"
        elif kind == "banked":
            banks = 2 if 4 <= words <= 32 else None
            raw = build_dense_binary_ram_banked(words, width, banks=banks)
            label = "3D Banked Binary RAM"
        elif kind == "hex":
            raw = build_dense_hex_ram(words, width)
            label = "3D 2-Comparator Hex RAM"
        else:
            raise ValueError(f"Unknown RAM kind {kind!r}; expected 'binary', 'banked', or 'hex'")
        title, in_name, out_names = f"RSCEDA {label} ({words}x{width})", "clk", ("rdata",)
    elif target == "rom":
        words = args.words if args.words is not None else 16
        width = args.width if args.width is not None else 16
        if words < 2 or (words & (words - 1)) != 0:
            raise ValueError("ROM depth (--words) must be a power of two >= 2")
        program = load_cpu8_program(args.asm)[:words]
        raw = build_dense_binary_rom(program + [0] * (words - len(program)), width)
        title, in_name, out_names = f"RSCEDA Dense Binary ROM ({words}x{width})", "addr", ("data",)
    elif target == "regfile":
        words = args.words if args.words is not None else 8
        width = args.width if args.width is not None else 8
        raw = build_dense_binary_regfile(words, width)
        title = f"RSCEDA Dense Dual-Read Register File ({words}x{width})"
        in_name, out_names = "clk", ("rdata1", "rdata2")
    elif target == "alu":
        width = args.width if args.width is not None else 8
        raw = build_dense_alu(width)
        title, in_name, out_names = f"RSCEDA {width}-bit Dense ALU", "a", ("result",)
    elif target == "adder":
        width = args.width if args.width is not None else 8
        raw = build_dense_adder(width)
        title, in_name, out_names = f"RSCEDA {width}-bit Dense Adder", "a", ("sum",)
    elif target == "mux":
        inputs = args.inputs
        width = args.width if args.width is not None else 8
        raw = build_dense_mux(inputs, width)
        title = f"RSCEDA Dense {inputs}:1 Multiplexer ({width}-bit)"
        in_name, out_names = "sel", ("out",)
    else:
        raise ValueError(f"Unknown macro target: {target!r}")

    if not wrap_for_mc:
        return BuiltTarget(raw, title, Vec3(0, 0, 0), (), True)

    mod = wrap_module_for_minecraft(raw, attach_input_levers=True, attach_output_lamps=True)
    spawn, landmarks = _macro_landmarks(
        mod, y_off=args.y_offset, input_name=in_name, output_names=out_names
    )
    return BuiltTarget(mod, title, spawn, landmarks, True)


def _build_synth_target(args: argparse.Namespace, *, wrap_for_mc: bool) -> BuiltTarget:
    builders = {
        "fa": ("EDA 3D FullAdder-1", lambda: synthesize_full_adder_3d(verify=True, tighten=True)),
        "dec24": ("EDA 3D Decoder 2->4", lambda: synthesize_decoder_3d(2, verify=True, tighten=True)),
        "dec38": ("EDA 3D Decoder 3->8", lambda: synthesize_decoder_3d(3, verify=True, tighten=True)),
        "adder4": ("EDA 3D Adder-4", lambda: synthesize_adder_3d(4, verify=True, tighten=True)),
        "adder8": ("EDA 3D Adder-8", lambda: synthesize_adder_3d(8, verify=True, tighten=True)),
        "alu4": ("EDA 3D ALU-4", lambda: synthesize_alu_3d(4, verify=True, tighten=True)),
    }
    label, fn = builders[args.synth_target]
    res = fn()
    st = res.stats
    glass_pct = 100.0 * st.glass_blocks / max(1, st.total_blocks)
    note = (
        f"Synthesized core {st.size.x}x{st.size.y}x{st.size.z} "
        f"(vol={st.volume:,d}, blocks={st.total_blocks:,d}, occ={100.0 * st.occupancy:.1f}%, "
        f"glass={st.glass_blocks} ({glass_pct:.1f}%), direct_io={st.direct_io_nets}, "
        f"dead_ends={st.dead_end_wires})"
    )
    if not wrap_for_mc:
        title = f"RSCEDA {label}"
        return BuiltTarget(res.module, title, Vec3(0, 0, 0), (), True, notes=(note,))

    y_off: int = args.y_offset
    if args.raw_io:
        mod = wrap_module_for_minecraft(res.module, attach_input_levers=True, attach_output_lamps=True)
        lo, hi = mod.bounds()  # type: ignore[misc]
        mid_z = (lo.z + hi.z) // 2
        spawn = Vec3(lo.x - 5, (lo.y + hi.y) // 2 + y_off + 2, mid_z)
        landmarks = (
            ("Core origin (raw 6-face I/O)", Vec3(lo.x - 3, lo.y + y_off + 2, mid_z)),
            ("Top overview", Vec3((lo.x + hi.x) // 2, hi.y + y_off + 12, mid_z)),
        )
        title = f"RSCEDA {label} Raw Core ({100.0 * st.occupancy:.1f}% occ)"
    else:
        demo = wrap_module_for_demo(res.module, attach_input_levers=True, attach_output_lamps=True)
        mod = demo.module
        lo, hi = mod.bounds()  # type: ignore[misc]
        ip, op = demo.input_panel_origin, demo.output_panel_origin
        spawn = Vec3(ip.x - 4, ip.y + y_off + 2, ip.z + 2)
        landmarks = (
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
        )
        title = f"RSCEDA {label} ({st.size.x}x{st.size.y}x{st.size.z}, {100.0 * st.occupancy:.1f}% occ)"
    return BuiltTarget(mod, title, spawn, landmarks, True, notes=(note,))


def build_target(target: str, args: argparse.Namespace, *, wrap_for_mc: bool) -> BuiltTarget:
    """Build any CLI target by name with unified parameter handling."""
    if target == "cpu8":
        return _build_cpu8_target(args, wrap_for_mc=wrap_for_mc)
    if target == "rv32i":
        return _build_rv32i_target(args, wrap_for_mc=wrap_for_mc)
    if target == "synth":
        return _build_synth_target(args, wrap_for_mc=wrap_for_mc)
    return _build_macro_target(target, args, wrap_for_mc=wrap_for_mc)
