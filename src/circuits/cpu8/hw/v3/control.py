"""Ultra-dense 3D vertical-stack binary RedCore-8 v3 control unit.

Replaces the 108,072-voxel Hex-ROM ``control_v2`` with a razor-thin 16x19
``dense_binary_rom`` (zero DAC/ADC latency) coupled to two tiny 3D-synthesized
combinational gating blocks (``ctrl_we_op`` and ``ctrl_br``) via ``route_macros_3d``.
"""

from __future__ import annotations

from functools import lru_cache

from circuits.cpu8.sw.isa import Opcode
from circuits.lib.memory.dense_binary_rom import build_dense_binary_rom
from circuits.stdcells.library import build_default_stdcell_library
from rsceda.eda.compiler import compile_netlist_3d
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.eda.netlist import Netlist
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction, Vec3

# 19-bit deduplicated micro-ROM bit layout (collapses 3 identical is_alu bits into 1).
_B_RAW_RF = 0
_B_RAW_RAM = 1
_B_RAW_OUT = 2
_B_PC_WE = 3
_B_HALTED = 4
_B_ALUB_SEL0 = 5
_B_ALUB_SEL1 = 6
_B_WB_SEL0 = 7
_B_WB_SEL1 = 8
_B_ALU_OP3 = 9
_B_NPC_SEL1 = 10
_B_IS_ALU = 11
_B_OP0_FORCE = 12
_B_OP1_FORCE = 13
_B_IS_BEQ = 14
_B_IS_BNE = 15
_B_IS_BLT_U = 16
_B_IS_BGE = 17
_B_IS_JALR = 18

_CTRL_ROM_V3_WIDTH = 19


def _build_ctrl_rom_v3_words() -> tuple[int, ...]:
    words: list[int] = []
    for raw_op in range(16):
        op = Opcode(raw_op)
        bits = 0

        def sb(idx: int, cond: bool) -> None:
            nonlocal bits
            if cond:
                bits |= 1 << idx

        is_alu = op in (Opcode.ALU0, Opcode.ALU1)
        sb(_B_RAW_RF, op in (Opcode.ALU0, Opcode.ALU1, Opcode.LDI, Opcode.ADDI, Opcode.LD, Opcode.JAL, Opcode.JALR))
        sb(_B_RAW_RAM, op is Opcode.ST)
        sb(_B_RAW_OUT, op is Opcode.OUT)
        sb(_B_PC_WE, op is not Opcode.HALT)
        sb(_B_HALTED, op is Opcode.HALT)
        sb(_B_ALUB_SEL0, op in (Opcode.ADDI, Opcode.LD, Opcode.JALR))
        sb(_B_ALUB_SEL1, op is Opcode.ST)
        sb(_B_WB_SEL0, op in (Opcode.LD, Opcode.JAL, Opcode.JALR))
        sb(_B_WB_SEL1, op in (Opcode.LDI, Opcode.JAL, Opcode.JALR))
        sb(_B_ALU_OP3, op in (Opcode.ALU1, Opcode.BEQ, Opcode.BNE))
        sb(_B_NPC_SEL1, op in (Opcode.JAL, Opcode.JALR))
        sb(_B_IS_ALU, is_alu)
        sb(_B_OP0_FORCE, op is Opcode.BLTU)
        sb(_B_OP1_FORCE, op in (Opcode.BLT, Opcode.BLTU, Opcode.BGE))
        sb(_B_IS_BEQ, op is Opcode.BEQ)
        sb(_B_IS_BNE, op is Opcode.BNE)
        sb(_B_IS_BLT_U, op in (Opcode.BLT, Opcode.BLTU))
        sb(_B_IS_BGE, op is Opcode.BGE)
        sb(_B_IS_JALR, op is Opcode.JALR)
        words.append(bits)
    return tuple(words)


CTRL_ROM_V3_WORDS: tuple[int, ...] = _build_ctrl_rom_v3_words()


@lru_cache(maxsize=1)
def _build_ctrl_gate_macros() -> tuple[Module, Module]:
    """Synthesize and cache the two tiny 3D gating blocks for ``control_v3``."""
    lib = build_default_stdcell_library()

    # 1. ctrl_we_op: rst gating on write enables + alu_op[0..2] muxing (8 cells)
    nl_we = Netlist("ctrl_we_op")
    [r_rf] = nl_we.add_input("raw_rf", 1)
    [r_ram] = nl_we.add_input("raw_ram", 1)
    [r_out] = nl_we.add_input("raw_out", 1)
    [rst] = nl_we.add_input("rst", 1)
    [is_alu] = nl_we.add_input("is_alu", 1)
    fn = nl_we.add_input("func", 3)
    [op0f] = nl_we.add_input("op0f", 1)
    [op1f] = nl_we.add_input("op1f", 1)
    nl_we.add_output("rf_we", nl_we.gate("SUB", a=r_rf, b=rst, name="g_rf"))
    nl_we.add_output("ram_we", nl_we.gate("SUB", a=r_ram, b=rst, name="g_ram"))
    nl_we.add_output("out_we", nl_we.gate("SUB", a=r_out, b=rst, name="g_out"))
    a0 = nl_we.gate("AND2", a=is_alu, b=fn[0], name="a0")
    a1 = nl_we.gate("AND2", a=is_alu, b=fn[1], name="a1")
    a2 = nl_we.gate("AND2", a=is_alu, b=fn[2], name="a2")
    nl_we.add_output("alu_op0", nl_we.gate("OR2", a=a0, b=op0f, name="o0"))
    nl_we.add_output("alu_op1", nl_we.gate("OR2", a=a1, b=op1f, name="o1"))
    nl_we.add_output("alu_op2", a2)

    # 2. ctrl_br: branch evaluation + JALR OR -> next_pc_sel[0] (8 cells)
    nl_br = Netlist("ctrl_br")
    [beq] = nl_br.add_input("beq", 1)
    [bne] = nl_br.add_input("bne", 1)
    [bltu] = nl_br.add_input("bltu", 1)
    [bge] = nl_br.add_input("bge", 1)
    [jalr] = nl_br.add_input("jalr", 1)
    [az] = nl_br.add_input("az", 1)
    [ar0] = nl_br.add_input("ar0", 1)
    t_eq = nl_br.gate("AND2", a=beq, b=az, name="teq")
    t_ne = nl_br.gate("SUB", a=bne, b=az, name="tne")
    t_lt = nl_br.gate("AND2", a=bltu, b=ar0, name="tlt")
    t_ge = nl_br.gate("SUB", a=bge, b=ar0, name="tge")
    b01 = nl_br.gate("OR2", a=t_eq, b=t_ne, name="b01")
    b23 = nl_br.gate("OR2", a=t_lt, b=t_ge, name="b23")
    bt = nl_br.gate("OR2", a=b01, b=b23, name="bt")
    nl_br.add_output("npc0", nl_br.gate("OR2", a=bt, b=jalr, name="npc0"))

    m_we = compile_netlist_3d(
        nl_we, lib, box=(8, 9, 10), io_layout="free_4face", tighten=False, optimize_glass=False
    ).module
    m_br = compile_netlist_3d(
        nl_br, lib, box=(12, 10, 12), io_layout="free_4face", tighten=False, optimize_glass=False, seed=7
    ).module
    return m_we, m_br


def _place_norm(parent: Module, sub: Module, lo_target: tuple[int, int, int], name: str) -> object:
    b = sub.bounds()
    assert b is not None
    lo, _ = b
    return parent.place(
        sub,
        at=(lo_target[0] - lo.x, lo_target[1] - lo.y, lo_target[2] - lo.z),
        name=name,
    )


def _io_rep(m: Module, pos: Vec3, direction: Direction, net: str) -> MacroPin:
    m.set_block(pos.down(), Block.solid() if pos.y <= 1 else Block.glass(), allow_shared_solid=True)
    m.set_block(pos, Block.repeater(direction, delay=1), net=net)
    return MacroPin(pos=pos, signal_dir=direction, cell_net=net, is_primary_io=False)


@lru_cache(maxsize=1)
def build_cpu8_control_v3() -> Module:
    """Build the ultra-dense 3D vertical-stack binary control unit for RedCore-8 v3.

    Exposes the exact same port names and semantics as ``build_cpu8_control_v2``:
    - Inputs: ``opcode`` (4-bit), ``func`` (3-bit), ``alu_zero``, ``alu_res0``, ``rst``
    - Outputs: ``rf_we``, ``ram_we``, ``out_we``, ``pc_we``, ``halted``,
      ``alu_b_sel`` (2-bit), ``wb_sel`` (2-bit), ``alu_op`` (4-bit), ``next_pc_sel`` (2-bit)
    """
    m_we, m_br = _build_ctrl_gate_macros()
    rom_mod = build_dense_binary_rom(CTRL_ROM_V3_WORDS, _CTRL_ROM_V3_WIDTH)

    m = Module("cpu8_ctrl_v3")
    rom = _place_norm(m, rom_mod, (0, 0, 0), "ctrl_rom")
    r_lo, r_hi = rom.bounds()  # 43 W x 43 H x 7 D -> x=0..42, y=0..42, z=0..6

    # Place the two tiny gating cubes directly on TOP of ctrl_rom (y = 46..55, z = 0..11)
    # right above ctrl_rom.data (which exits at y = 42, z = 5) — eliminating the deep Z overhang!
    we_u = _place_norm(m, m_we, (4, r_hi.y + 4, 1), "we_op")
    br_u = _place_norm(m, m_br, (28, r_hi.y + 4, 0), "br_u")

    rom_d = MacroPin.from_bus(rom, "data", m)
    nets: list[MacroNet] = [
        MacroNet("raw_rf", rom_d[_B_RAW_RF], [MacroPin.from_port(we_u, "raw_rf", m)]),
        MacroNet("raw_ram", rom_d[_B_RAW_RAM], [MacroPin.from_port(we_u, "raw_ram", m)]),
        MacroNet("raw_out", rom_d[_B_RAW_OUT], [MacroPin.from_port(we_u, "raw_out", m)]),
        MacroNet("is_alu", rom_d[_B_IS_ALU], [MacroPin.from_port(we_u, "is_alu", m)]),
        MacroNet("op0f", rom_d[_B_OP0_FORCE], [MacroPin.from_port(we_u, "op0f", m)]),
        MacroNet("op1f", rom_d[_B_OP1_FORCE], [MacroPin.from_port(we_u, "op1f", m)]),
        MacroNet("beq", rom_d[_B_IS_BEQ], [MacroPin.from_port(br_u, "beq", m)]),
        MacroNet("bne", rom_d[_B_IS_BNE], [MacroPin.from_port(br_u, "bne", m)]),
        MacroNet("bltu", rom_d[_B_IS_BLT_U], [MacroPin.from_port(br_u, "bltu", m)]),
        MacroNet("bge", rom_d[_B_IS_BGE], [MacroPin.from_port(br_u, "bge", m)]),
        MacroNet("jalr", rom_d[_B_IS_JALR], [MacroPin.from_port(br_u, "jalr", m)]),
    ]

    # Reserve external input & output throats so internal wires never block external ports
    reserved: set[Vec3] = set()
    for p, d in [
        *[(pos, Direction.SOUTH) for pos in rom.bus_positions("addr")],
        *[(pos, we_u.bus("func").bit_signal_dir(i)) for i, pos in enumerate(we_u.bus_positions("func"))],
        (br_u.port("az").pos, br_u.port("az").signal_dir),
        (br_u.port("ar0").pos, br_u.port("ar0").signal_dir),
        (we_u.port("rst").pos, we_u.port("rst").signal_dir),
    ]:
        assert d is not None
        lp = p.offset(d.opposite)
        lp2 = p.offset(d.opposite, 2)
        for anchor in (lp, lp2):
            reserved.add(anchor)
            reserved.add(anchor.down())
            reserved.add(anchor.up())
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                reserved.add(Vec3(anchor.x + dx, anchor.y, anchor.z + dz))
    for p, d in [
        (we_u.port("rf_we").pos, we_u.port("rf_we").signal_dir),
        (we_u.port("ram_we").pos, we_u.port("ram_we").signal_dir),
        (we_u.port("out_we").pos, we_u.port("out_we").signal_dir),
        (we_u.port("alu_op0").pos, we_u.port("alu_op0").signal_dir),
        (we_u.port("alu_op1").pos, we_u.port("alu_op1").signal_dir),
        (we_u.port("alu_op2").pos, we_u.port("alu_op2").signal_dir),
        (br_u.port("npc0").pos, br_u.port("npc0").signal_dir),
    ]:
        assert d is not None
        reserved.add(p.offset(d))

    flow_res = run_macro_flow(
        m,
        nets,
        config=MacroFlowConfig.fixed_margin(
            2,
            3,
            2,
            margin_y_bottom=2,
            max_iters=45,
            max_expansions=60_000,
        ),
        keepout=reserved,
    )
    if not flow_res.success:
        raise RuntimeError(f"build_cpu8_control_v3 routing failed: {flow_res}")
    m = flow_res.module

    # Expose inputs
    m.add_bus("opcode", rom.bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    fn_bus = we_u.bus("func")
    m.add_bus(
        "func",
        fn_bus.positions,
        PortDirection.INPUT,
        signal_dir=fn_bus.signal_dir,
        signal_dirs=fn_bus.signal_dirs,
    )
    az_p = br_u.port("az")
    ar0_p = br_u.port("ar0")
    rst_p = we_u.port("rst")
    m.add_port("alu_zero", az_p.pos, PortDirection.INPUT, signal_dir=az_p.signal_dir)
    m.add_port("alu_res0", ar0_p.pos, PortDirection.INPUT, signal_dir=ar0_p.signal_dir)
    m.add_port("rst", rst_p.pos, PortDirection.INPUT, signal_dir=rst_p.signal_dir)

    # Expose outputs (directly from we_u, br_u, and ungated ctrl_rom bits)
    rf_p = we_u.port("rf_we")
    ram_p = we_u.port("ram_we")
    out_p = we_u.port("out_we")
    op0_p = we_u.port("alu_op0")
    op1_p = we_u.port("alu_op1")
    op2_p = we_u.port("alu_op2")
    npc0_p = br_u.port("npc0")

    m.add_port("rf_we", rf_p.pos, PortDirection.OUTPUT, signal_dir=rf_p.signal_dir)
    m.add_port("ram_we", ram_p.pos, PortDirection.OUTPUT, signal_dir=ram_p.signal_dir)
    m.add_port("out_we", out_p.pos, PortDirection.OUTPUT, signal_dir=out_p.signal_dir)
    m.add_port("pc_we", rom_d[_B_PC_WE].pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("halted", rom_d[_B_HALTED].pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus(
        "alu_b_sel",
        [rom_d[_B_ALUB_SEL0].pos, rom_d[_B_ALUB_SEL1].pos],
        PortDirection.OUTPUT,
        signal_dir=Direction.SOUTH,
    )
    m.add_bus(
        "wb_sel",
        [rom_d[_B_WB_SEL0].pos, rom_d[_B_WB_SEL1].pos],
        PortDirection.OUTPUT,
        signal_dir=Direction.SOUTH,
    )
    m.add_bus(
        "alu_op",
        [op0_p.pos, op1_p.pos, op2_p.pos, rom_d[_B_ALU_OP3].pos],
        PortDirection.OUTPUT,
        signal_dirs=[op0_p.signal_dir, op1_p.signal_dir, op2_p.signal_dir, Direction.SOUTH],
    )
    m.add_bus(
        "next_pc_sel",
        [npc0_p.pos, rom_d[_B_NPC_SEL1].pos],
        PortDirection.OUTPUT,
        signal_dirs=[npc0_p.signal_dir, Direction.SOUTH],
    )
    return m


__all__ = ["CTRL_ROM_V3_WORDS", "build_cpu8_control_v3"]
