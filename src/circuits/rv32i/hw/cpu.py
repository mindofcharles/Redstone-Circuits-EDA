"""Unified 3D dense 32-bit RISC-V (RV32I) processor built on DenseTech and MacroFlow."""

from __future__ import annotations

from collections.abc import Sequence

from circuits.lib.tech import DEFAULT_TECH, CircuitTech
from circuits.rv32i.hw.context import Rv32iLayoutInfo
from circuits.rv32i.hw.dense_datapath import build_rv32i_dense_datapath
from circuits.rv32i.hw.dense_front_end import build_rv32i_dense_front_end
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import Module, PlacedInstance, PortDirection
from rsceda.sim.types import Block, Direction, Vec3


def _place_norm(
    parent: Module,
    sub: Module,
    lo_target: tuple[int, int, int],
    name: str,
) -> PlacedInstance:
    b = sub.bounds()
    assert b is not None
    lo, _ = b
    return parent.place(
        sub,
        at=(lo_target[0] - lo.x, lo_target[1] - lo.y, lo_target[2] - lo.z),
        name=name,
    )


def build_rv32i_cpu(
    text_words: Sequence[int],
    *,
    rodata_words: Sequence[int] = (),
    ram_words: int = 32,
    rom_words: int | None = None,
    density: str = "dense",
    tech: CircuitTech | None = None,
    flow: MacroFlowConfig | None = None,
) -> tuple[Module, Rv32iLayoutInfo]:
    """Build the complete 32-bit 3D Minecraft Redstone RV32I processor.

    Memory map (compatible with ``qemu-system-riscv32 -machine virt``):
    - ``0x80000000``: Instruction ROM (``.text``)
    - ``0x80008000``: Optional Read-Only Data ROM (``.rodata``)
    - ``0x80010000``: Byte-addressable Data RAM (``build_dense_word_ram``)
    - ``0x10000000``: MMIO output register (``io_out``, combinational ``io_we``)
    - ``0x00100000``: MMIO finisher halt register (latches ``halted = 1``)

    Clocking uses a torch-free two-stage latch-then-commit chain:
    ``clk`` locks ``ir_latch`` -> ``npc_mux`` -> ``wb_mux`` before ``commit``
    clocks ``rf``, ``word_ram``, ``io_out``, ``pc``, and ``halt_reg``.

    External inputs:
    - ``clk`` (1-bit, ``signal_dir=NORTH``)
    - ``rst`` (1-bit, ``signal_dir=NORTH``)

    External outputs:
    - ``pc`` (32-bit bus, ``signal_dir=SOUTH``): current PC (resets to ``0x80000000``)
    - ``io_out`` (32-bit bus, ``signal_dir=SOUTH``): latched MMIO output word
    - ``io_we`` (1-bit, ``signal_dir=SOUTH``): asserted during a cycle that writes ``0x10000000``
    - ``halted`` (1-bit, ``signal_dir=SOUTH``): latched halt status
    """
    if not text_words:
        raise ValueError("text_words must contain at least one 32-bit instruction")
    if ram_words < 2 or (ram_words & (ram_words - 1)) != 0:
        raise ValueError("ram_words must be a power of two >= 2")
    if density not in ("dense", "spacious"):
        raise ValueError(f"Unsupported density {density!r} (expected 'dense' or 'spacious')")

    eff_rom_words = 2
    while eff_rom_words < len(text_words):
        eff_rom_words <<= 1
    if rom_words is not None:
        if rom_words < len(text_words) or (rom_words & (rom_words - 1)) != 0:
            raise ValueError("rom_words must be a power of two >= len(text_words)")
        eff_rom_words = rom_words

    has_rodata = bool(rodata_words)
    eff_drom_words = 0
    padded_rodata: tuple[int, ...] = ()
    if has_rodata:
        eff_drom_words = 2
        while eff_drom_words < len(rodata_words):
            eff_drom_words <<= 1
        padded_rodata = tuple(
            [w & 0xFFFFFFFF for w in rodata_words] + [0] * (eff_drom_words - len(rodata_words))
        )

    padded_text = tuple(
        [w & 0xFFFFFFFF for w in text_words] + [0] * (eff_rom_words - len(text_words))
    )
    active_tech = DEFAULT_TECH if tech is None else tech
    spacious = density == "spacious"
    gap_z = 30 if spacious else 16

    front_end_u = build_rv32i_dense_front_end(
        padded_text, rom_words=eff_rom_words, density=density, tech=active_tech
    )
    datapath_u = build_rv32i_dense_datapath(
        ram_words,
        rodata=padded_rodata,
        include_io_out=True,
        expose_result=True,
        tech=active_tech,
    )

    fe_b = front_end_u.bounds()
    assert fe_b is not None

    m = Module(f"rv32i_{density}_rom{eff_rom_words}_ram{ram_words}")
    # Place front_end directly North of datapath (unmirrored) so every South-facing
    # datapath input (pc, link_data, immediate, rs1, rs2, rd, funct3, control) is fed
    # straight South over the open ALU roof corridor, while result exits straight North.
    fe = _place_norm(m, front_end_u, (0, 0, 0), "front_end")
    _, fe_hi = fe.bounds()
    dp = _place_norm(m, datapath_u, (0, 0, fe_hi.z + gap_z), "datapath")
    _, dp_hi = dp.bounds()

    # External West-face panels for clk, rst, and pc[0..31] right at the open front_end/datapath
    # seam so neither clk nor pc_ext crosses jalr_target (North) or the datapath interior (South).
    x_west = -6
    clk_pos = Vec3(x_west, 1, max(10, fe_hi.z - 20))
    rst_pos = Vec3(x_west, 1, max(14, fe_hi.z - 16))
    for pos, net in ((clk_pos, "cpu_clk_in"), (rst_pos, "cpu_rst_in")):
        m.set_block(pos.down(), Block.glass())
        m.set_block(pos, Block.repeater(Direction.EAST, delay=1), net=net)
    clk_pin = MacroPin(clk_pos, Direction.EAST, "cpu_clk_in")
    rst_pin = MacroPin(rst_pos, Direction.EAST, "cpu_rst_in")

    pc_ext: list[MacroPin] = []
    z_pc0 = max(20, fe_hi.z - 8)
    for bit in range(32):
        pos = Vec3(x_west, 1, z_pc0 + 2 * bit)
        pnet = f"cpu_pc_out_{bit}"
        m.set_block(pos.down(), Block.glass())
        m.set_block(pos, Block.repeater(Direction.WEST, delay=1), net=pnet)
        pc_ext.append(MacroPin(pos, Direction.WEST, pnet))

    def bus(inst: PlacedInstance, name: str) -> list[MacroPin]:
        return MacroPin.from_bus(inst, name, m)

    def port(inst: PlacedInstance, name: str) -> MacroPin:
        return MacroPin.from_port(inst, name, m)

    fe_pc = bus(fe, "pc")
    dp_pc = bus(dp, "pc")
    dp_res = bus(dp, "result")
    fe_jalr = bus(fe, "jalr_target")

    nets: list[MacroNet] = [
        MacroNet(f"pc_{b}", fe_pc[b], [dp_pc[b], pc_ext[b]]) for b in range(32)
    ]
    nets.extend(
        MacroNet(f"link_{b}", src, [snk])
        for b, (src, snk) in enumerate(zip(bus(fe, "pc_plus4"), bus(dp, "link_data"), strict=True))
    )
    nets.extend(
        MacroNet(f"imm_{b}", src, [snk])
        for b, (src, snk) in enumerate(zip(bus(fe, "imm"), bus(dp, "immediate"), strict=True))
    )
    nets.append(MacroNet("alu_res0", dp_res[0], [port(fe, "alu_res0")]))
    nets.extend(MacroNet(f"jalr_{b}", dp_res[b + 1], [fe_jalr[b]]) for b in range(31))

    for fe_name, dp_name in (
        ("rd", "rd"),
        ("funct3", "funct3"),
        ("rs1", "rs1"),
        ("rs2", "rs2"),
        ("alu_op", "alu_op"),
        ("alu_a_sel", "alu_a_sel"),
        ("wb_sel", "writeback_sel"),
    ):
        nets.extend(
            MacroNet(f"{fe_name}_{i}", src, [snk])
            for i, (src, snk) in enumerate(zip(bus(fe, fe_name), bus(dp, dp_name), strict=True))
        )

    nets.extend(
        [
            MacroNet("rf_we", port(fe, "rf_we"), [port(dp, "write_enable")]),
            MacroNet("store_enable", port(fe, "store_enable"), [port(dp, "store_enable")]),
            MacroNet("alu_b_sel", port(fe, "alu_b_sel"), [port(dp, "alu_b_sel")]),
            MacroNet("alu_zero", port(dp, "zero"), [port(fe, "alu_zero")]),
            MacroNet("mem_halt_set", port(dp, "halt_set"), [port(fe, "mem_halt_set")]),
            MacroNet("rst_dist", rst_pin, [port(fe, "rst"), port(dp, "io_rst")]),
            # Torch-free clock / lock daisy chain: clk -> ir_latch -> npc_mux -> wb_mux -> commit.
            MacroNet("clk_entry", clk_pin, [port(fe, "clk")], allow_torch_vias=False),
            MacroNet("lock_chain", port(fe, "npc_locked"), [port(dp, "lock")], allow_torch_vias=False),
            MacroNet("commit_chain", port(dp, "commit"), [port(fe, "commit_clk")], allow_torch_vias=False),
        ]
    )

    io_out_pins = bus(dp, "io_out")
    io_we_pin = port(dp, "io_we")
    halted_pin = port(fe, "halted")
    keepout = io_keepout(
        input_pins=[(clk_pin.pos, clk_pin.signal_dir), (rst_pin.pos, rst_pin.signal_dir)],
        output_pins=[
            *((p.pos, p.signal_dir) for p in pc_ext),
            *((p.pos, p.signal_dir) for p in io_out_pins),
            (io_we_pin.pos, io_we_pin.signal_dir),
            (halted_pin.pos, halted_pin.signal_dir),
        ],
    )

    if flow is None:
        margins = (
            ((8, 6, 8, 4), (10, 8, 10, 4), (12, 10, 12, 4))
            if spacious
            else ((6, 6, 6, 3), (8, 8, 8, 4), (10, 8, 10, 4))
        )
        flow_cfg = MacroFlowConfig.fast(
            margin_schedule=margins, max_iters=55, max_expansions=320_000
        )
    else:
        flow_cfg = flow

    result = run_macro_flow(m, nets, keepout=keepout, config=flow_cfg)
    if not result.success:
        raise RuntimeError(f"RV32I unified dense CPU routing failed: {result}")

    routed = result.module
    routed.add_port("clk", clk_pin.pos, PortDirection.INPUT, signal_dir=clk_pin.signal_dir)
    routed.add_port("rst", rst_pin.pos, PortDirection.INPUT, signal_dir=rst_pin.signal_dir)
    routed.add_bus("pc", [p.pos for p in pc_ext], PortDirection.OUTPUT, signal_dirs=[p.signal_dir for p in pc_ext])
    routed.add_bus(
        "io_out", [p.pos for p in io_out_pins], PortDirection.OUTPUT, signal_dirs=[p.signal_dir for p in io_out_pins]
    )
    routed.add_port("io_we", io_we_pin.pos, PortDirection.OUTPUT, signal_dir=io_we_pin.signal_dir)
    routed.add_port("halted", halted_pin.pos, PortDirection.OUTPUT, signal_dir=halted_pin.signal_dir)

    info = Rv32iLayoutInfo(
        rom_words=eff_rom_words,
        drom_words=eff_drom_words,
        ram_words=ram_words,
        has_rodata=has_rodata,
        density=density,
        front_end_inst=routed.instances["front_end"],
        datapath_inst=routed.instances["datapath"],
    )
    return routed, info


__all__ = ["Rv32iLayoutInfo", "build_rv32i_cpu"]
