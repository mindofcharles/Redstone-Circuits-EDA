"""Ultra-dense 3D RV32I instruction decoder, branch evaluator, and write/halt control unit."""

from __future__ import annotations

from functools import lru_cache

from circuits.lib.memory.dense_binary_rom import build_dense_binary_rom
from circuits.rv32i.hw.immgen import IMM_FMT_B, IMM_FMT_I, IMM_FMT_J, IMM_FMT_S, IMM_FMT_U
from circuits.stdcells.library import build_default_stdcell_library
from rsceda.eda.compiler import compile_netlist_3d
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.eda.netlist import Netlist
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import Module, PlacedInstance, PortDirection
from rsceda.sim.types import Block, BlockType, Direction, Vec3

_OP5_LOAD = 0b00000
_OP5_OP_IMM = 0b00100
_OP5_AUIPC = 0b00101
_OP5_STORE = 0b01000
_OP5_OP = 0b01100
_OP5_LUI = 0b01101
_OP5_BRANCH = 0b11000
_OP5_JALR = 0b11001
_OP5_JAL = 0b11011
_OP5_SYSTEM = 0b11100

# Positive-logic op_rom column indices (32 x 17).
_O_RAW_RF = 0
_O_ALUA0 = 1
_O_ALUA1 = 2
_O_ALUB = 3
_O_WB0 = 4
_O_WB1 = 5
_O_FMT0 = 6
_O_FMT1 = 7
_O_FMT2 = 8
_O_NPC1 = 9
_O_IS_JAL = 10
_O_IS_OP_ALU = 11
_O_IS_BR = 12
_O_IS_OP_REG = 13
_O_IS_OP_IMM = 14
_O_IS_SYS = 15
_O_IS_STORE = 16

# Positive-logic f3_rom column indices (8 x 11).
_F_F0 = 0
_F_F1 = 1
_F_F2 = 2
_F_BR0 = 3
_F_BR1 = 4
_F_BR3 = 5
_F_IS_SR = 6
_F_IS_BEQ = 7
_F_IS_BNE = 8
_F_IS_LT = 9
_F_IS_GE = 10


def _build_dense_op_rom_words() -> tuple[int, ...]:
    words: list[int] = []
    for op5 in range(32):
        bits = 0

        def sb(idx: int, cond: bool) -> None:
            nonlocal bits
            if cond:
                bits |= 1 << idx

        is_load = op5 == _OP5_LOAD
        is_opi = op5 == _OP5_OP_IMM
        is_auipc = op5 == _OP5_AUIPC
        is_store = op5 == _OP5_STORE
        is_op = op5 == _OP5_OP
        is_lui = op5 == _OP5_LUI
        is_br = op5 == _OP5_BRANCH
        is_jalr = op5 == _OP5_JALR
        is_jal = op5 == _OP5_JAL
        is_sys = op5 == _OP5_SYSTEM

        if is_store:
            fmt = IMM_FMT_S
        elif is_br:
            fmt = IMM_FMT_B
        elif is_lui or is_auipc:
            fmt = IMM_FMT_U
        elif is_jal:
            fmt = IMM_FMT_J
        else:
            fmt = IMM_FMT_I

        sb(_O_RAW_RF, is_load or is_opi or is_auipc or is_op or is_lui or is_jalr or is_jal)
        sb(_O_ALUA0, is_auipc)
        sb(_O_ALUA1, is_lui)
        sb(_O_ALUB, is_load or is_opi or is_auipc or is_store or is_lui or is_jalr)
        sb(_O_WB0, is_load)
        sb(_O_WB1, is_jal or is_jalr)
        sb(_O_FMT0, bool(fmt & 1))
        sb(_O_FMT1, bool(fmt & 2))
        sb(_O_FMT2, bool(fmt & 4))
        sb(_O_NPC1, is_jalr)
        sb(_O_IS_JAL, is_jal)
        sb(_O_IS_OP_ALU, is_op or is_opi)
        sb(_O_IS_BR, is_br)
        sb(_O_IS_OP_REG, is_op)
        sb(_O_IS_OP_IMM, is_opi)
        sb(_O_IS_SYS, is_sys)
        sb(_O_IS_STORE, is_store)
        words.append(bits)
    return tuple(words)


def _build_dense_f3_rom_words() -> tuple[int, ...]:
    words: list[int] = []
    for f3 in range(8):
        bits = 0

        def sb(idx: int, cond: bool) -> None:
            nonlocal bits
            if cond:
                bits |= 1 << idx

        sb(_F_F0, bool(f3 & 1))
        sb(_F_F1, bool(f3 & 2))
        sb(_F_F2, bool(f3 & 4))
        sb(_F_BR0, f3 in (6, 7))
        sb(_F_BR1, f3 in (4, 5, 6, 7))
        sb(_F_BR3, f3 in (0, 1))
        sb(_F_IS_SR, f3 == 5)
        sb(_F_IS_BEQ, f3 == 0)
        sb(_F_IS_BNE, f3 == 1)
        sb(_F_IS_LT, f3 in (4, 6))
        sb(_F_IS_GE, f3 in (5, 7))
        words.append(bits)
    return tuple(words)


@lru_cache(maxsize=1)
def _build_ctrl_gate_macros() -> tuple[Module, Module, Module]:
    """Synthesize and cache the three compact 3D control gating blocks."""
    lib = build_default_stdcell_library()

    # 1. ALU operation combiner (12 cells).
    nl_op = Netlist("rv32_ctrl_aluop")
    [is_op_alu] = nl_op.add_input("is_op_alu", 1)
    [is_br] = nl_op.add_input("is_br", 1)
    [is_op_reg] = nl_op.add_input("is_op_reg", 1)
    [is_op_imm] = nl_op.add_input("is_op_imm", 1)
    [inst30] = nl_op.add_input("inst30", 1)
    [is_sr] = nl_op.add_input("is_sr", 1)
    [f0] = nl_op.add_input("f0", 1)
    [f1] = nl_op.add_input("f1", 1)
    [f2] = nl_op.add_input("f2", 1)
    [br0] = nl_op.add_input("br0", 1)
    [br1] = nl_op.add_input("br1", 1)
    [br3] = nl_op.add_input("br3", 1)

    op0 = nl_op.gate("OR2", a=nl_op.gate("AND2", a=is_op_alu, b=f0), b=nl_op.gate("AND2", a=is_br, b=br0))
    op1 = nl_op.gate("OR2", a=nl_op.gate("AND2", a=is_op_alu, b=f1), b=nl_op.gate("AND2", a=is_br, b=br1))
    op2 = nl_op.gate("AND2", a=is_op_alu, b=f2)
    sr_imm = nl_op.gate("AND2", a=is_op_imm, b=is_sr)
    want_i30 = nl_op.gate("OR2", a=is_op_reg, b=sr_imm)
    op3 = nl_op.gate("OR2", a=nl_op.gate("AND2", a=want_i30, b=inst30), b=nl_op.gate("AND2", a=is_br, b=br3))
    nl_op.add_output("alu_op0", op0)
    nl_op.add_output("alu_op1", op1)
    nl_op.add_output("alu_op2", op2)
    nl_op.add_output("alu_op3", op3)

    # 2. Branch evaluator -> next_pc_sel[0] (9 cells).
    nl_br = Netlist("rv32_ctrl_branch")
    [b_is_br] = nl_br.add_input("is_br", 1)
    [b_is_jal] = nl_br.add_input("is_jal", 1)
    [b_beq] = nl_br.add_input("is_beq", 1)
    [b_bne] = nl_br.add_input("is_bne", 1)
    [b_lt] = nl_br.add_input("is_lt", 1)
    [b_ge] = nl_br.add_input("is_ge", 1)
    [az] = nl_br.add_input("az", 1)
    [ar0] = nl_br.add_input("ar0", 1)

    c01 = nl_br.gate("OR2", a=nl_br.gate("AND2", a=b_beq, b=az), b=nl_br.gate("SUB", a=b_bne, b=az))
    c23 = nl_br.gate("OR2", a=nl_br.gate("AND2", a=b_lt, b=ar0), b=nl_br.gate("SUB", a=b_ge, b=ar0))
    br_ok = nl_br.gate("AND2", a=b_is_br, b=nl_br.gate("OR2", a=c01, b=c23))
    nl_br.add_output("npc0", nl_br.gate("OR2", a=b_is_jal, b=br_ok))

    # 3. Write-enable, reset, and halt gating (6 cells).
    nl_wh = Netlist("rv32_ctrl_we_halt")
    [raw_rf] = nl_wh.add_input("raw_rf", 1)
    [is_st] = nl_wh.add_input("is_store", 1)
    [is_sys] = nl_wh.add_input("is_sys", 1)
    [mem_h] = nl_wh.add_input("mem_halt", 1)
    [rst] = nl_wh.add_input("rst", 1)
    [hin] = nl_wh.add_input("halted_in", 1)

    stop_wr = nl_wh.gate("OR2", a=rst, b=hin)
    raw_h = nl_wh.gate("OR2", a=is_sys, b=mem_h)
    halt_set = nl_wh.gate("SUB", a=raw_h, b=rst)
    nl_wh.add_output("rf_we", nl_wh.gate("SUB", a=raw_rf, b=stop_wr))
    nl_wh.add_output("store_enable", nl_wh.gate("SUB", a=is_st, b=stop_wr))
    nl_wh.add_output("halt_set", halt_set)
    nl_wh.add_output("pc_we", nl_wh.gate("NOR2", a=hin, b=halt_set))

    m_op = compile_netlist_3d(
        nl_op, lib, box=(13, 9, 10), io_layout="free_4face", tighten=False, optimize_glass=False
    ).module
    m_br = compile_netlist_3d(
        nl_br, lib, box=(12, 9, 9), io_layout="free_4face", tighten=False, optimize_glass=False
    ).module
    m_wh = compile_netlist_3d(
        nl_wh, lib, box=(11, 8, 9), io_layout="free_4face", tighten=False, optimize_glass=False
    ).module
    return m_op, m_br, m_wh


def _place_norm(parent: Module, sub: Module, lo_target: tuple[int, int, int], name: str) -> PlacedInstance:
    b = sub.bounds()
    assert b is not None
    lo, _ = b
    return parent.place(sub, at=(lo_target[0] - lo.x, lo_target[1] - lo.y, lo_target[2] - lo.z), name=name)


@lru_cache(maxsize=1)
def build_rv32i_dense_control() -> Module:
    """Build the compact 3D RV32I control unit using dense binary ROMs and stdcell cubes.

    Memory region decoding and byte write-mask generation live in ``build_rv32i_dense_memory_map``.

    Inputs:
    - ``opcode5`` (5-bit), ``funct3`` (3-bit)
    - ``inst30``, ``alu_zero``, ``alu_res0``, ``rst``, ``halted_in``, ``mem_halt_set``

    Outputs:
    - ``rf_we``, ``store_enable``, ``pc_we``, ``halt_set``, ``alu_b_sel``
    - ``alu_a_sel`` (2-bit), ``wb_sel`` (2-bit), ``imm_fmt`` (3-bit),
      ``alu_op`` (4-bit), ``next_pc_sel`` (2-bit)
    """
    m_op, m_br, m_wh = _build_ctrl_gate_macros()
    op_rom_u = build_dense_binary_rom(_build_dense_op_rom_words(), 17, banks=2)
    f3_rom_u = build_dense_binary_rom(_build_dense_f3_rom_words(), 11, banks=1)

    m = Module("rv32i_dense_control")
    op_rom = _place_norm(m, op_rom_u, (0, 0, 0), "op_rom")
    _, op_hi = op_rom.bounds()
    f3_b = f3_rom_u.bounds()
    assert f3_b is not None
    f3_d = f3_b[1].z - f3_b[0].z + 1
    f3_rom = _place_norm(m, f3_rom_u, (op_hi.x + 6, 0, max(0, op_hi.z + 1 - f3_d)), "f3_rom")
    _, f3_hi = f3_rom.bounds()

    # Place the three tiny gating cubes above f3_rom / op_rom with clear corridors.
    y_cubes = max(f3_hi.y + 4, 24)
    wh_u = _place_norm(m, m_wh, (2, op_hi.y + 4, 6), "we_halt")
    br_u = _place_norm(m, m_br, (op_hi.x + 5, y_cubes, 2), "br_eval")
    _, br_hi = br_u.bounds()
    op_u = _place_norm(m, m_op, (op_hi.x + 5, br_hi.y + 4, 2), "alu_op_u")

    op_d = MacroPin.from_bus(op_rom, "data", m)
    f3_d_pins = MacroPin.from_bus(f3_rom, "data", m)
    raw_op_addr = MacroPin.from_bus(op_rom, "addr", m)
    raw_f3_addr = MacroPin.from_bus(f3_rom, "addr", m)

    # Pitch-2 North input panels so outer stages never face pitch-1 ROM address pinches.
    op_lo, _ = op_rom.bounds()
    f3_lo, _ = f3_rom.bounds()
    op_panel: list[MacroPin] = []
    f3_panel: list[MacroPin] = []
    panel_nets: list[MacroNet] = []
    for i, sink in enumerate(raw_op_addr):
        pos = Vec3(op_lo.x + 2 * i, 1, op_lo.z - 5)
        pnet = f"op_in_{i}"
        m.set_block(pos.down(), Block.glass())
        m.set_block(pos, Block.repeater(Direction.SOUTH, delay=1), net=pnet)
        src = MacroPin(pos, Direction.SOUTH, pnet)
        op_panel.append(src)
        panel_nets.append(MacroNet(pnet, src, [sink]))
    for i, sink in enumerate(raw_f3_addr):
        pos = Vec3(f3_lo.x + 2 * i, 1, f3_lo.z - 5)
        pnet = f"f3_in_{i}"
        m.set_block(pos.down(), Block.glass())
        m.set_block(pos, Block.repeater(Direction.SOUTH, delay=1), net=pnet)
        src = MacroPin(pos, Direction.SOUTH, pnet)
        f3_panel.append(src)
        panel_nets.append(MacroNet(pnet, src, [sink]))

    def p(inst: PlacedInstance, name: str) -> MacroPin:
        return MacroPin.from_port(inst, name, m)

    nets = panel_nets + [
        # op_rom -> alu_op_u, br_eval, we_halt
        MacroNet("raw_rf", op_d[_O_RAW_RF], [p(wh_u, "raw_rf")]),
        MacroNet("is_store", op_d[_O_IS_STORE], [p(wh_u, "is_store")]),
        MacroNet("is_sys", op_d[_O_IS_SYS], [p(wh_u, "is_sys")]),
        MacroNet("is_jal", op_d[_O_IS_JAL], [p(br_u, "is_jal")]),
        MacroNet("is_op_alu", op_d[_O_IS_OP_ALU], [p(op_u, "is_op_alu")]),
        MacroNet("is_br", op_d[_O_IS_BR], [p(op_u, "is_br"), p(br_u, "is_br")]),
        MacroNet("is_op_reg", op_d[_O_IS_OP_REG], [p(op_u, "is_op_reg")]),
        MacroNet("is_op_imm", op_d[_O_IS_OP_IMM], [p(op_u, "is_op_imm")]),
        # f3_rom -> alu_op_u, br_eval
        MacroNet("f0", f3_d_pins[_F_F0], [p(op_u, "f0")]),
        MacroNet("f1", f3_d_pins[_F_F1], [p(op_u, "f1")]),
        MacroNet("f2", f3_d_pins[_F_F2], [p(op_u, "f2")]),
        MacroNet("br0", f3_d_pins[_F_BR0], [p(op_u, "br0")]),
        MacroNet("br1", f3_d_pins[_F_BR1], [p(op_u, "br1")]),
        MacroNet("br3", f3_d_pins[_F_BR3], [p(op_u, "br3")]),
        MacroNet("is_sr", f3_d_pins[_F_IS_SR], [p(op_u, "is_sr")]),
        MacroNet("is_beq", f3_d_pins[_F_IS_BEQ], [p(br_u, "is_beq")]),
        MacroNet("is_bne", f3_d_pins[_F_IS_BNE], [p(br_u, "is_bne")]),
        MacroNet("is_lt", f3_d_pins[_F_IS_LT], [p(br_u, "is_lt")]),
        MacroNet("is_ge", f3_d_pins[_F_IS_GE], [p(br_u, "is_ge")]),
    ]

    ext_in_ports = (
        ("inst30", p(op_u, "inst30")),
        ("alu_zero", p(br_u, "az")),
        ("alu_res0", p(br_u, "ar0")),
        ("rst", p(wh_u, "rst")),
        ("halted_in", p(wh_u, "halted_in")),
        ("mem_halt_set", p(wh_u, "mem_halt")),
    )
    def _buf_out(pin: MacroPin, tag: str) -> MacroPin:
        """Buffer any raw stdcell DUST output with a unidirectional REPEATER to prevent self-latching."""
        if m.get_block(pin.pos).kind is not BlockType.DUST or not pin.signal_dir.is_horizontal:
            return pin
        bpos = pin.pos.offset(pin.signal_dir)
        bnet = f"out_buf_{tag}"
        m.set_block(bpos.down(), Block.glass())
        m.set_block(bpos, Block.repeater(pin.signal_dir, delay=1), net=bnet)
        if pin.cell_net is not None:
            m.allow_net_coupling(pin.cell_net, bnet)
        return MacroPin(bpos, pin.signal_dir, bnet)

    ext_out_ports = tuple(
        (name, _buf_out(pin, name))
        for name, pin in (
            ("rf_we", p(wh_u, "rf_we")),
            ("store_enable", p(wh_u, "store_enable")),
            ("pc_we", p(wh_u, "pc_we")),
            ("halt_set", p(wh_u, "halt_set")),
            ("alu_b_sel", op_d[_O_ALUB]),
        )
    )
    ext_in_buses = (
        ("opcode5", op_panel),
        ("funct3", f3_panel),
    )
    ext_out_buses = tuple(
        (name, [_buf_out(pin, f"{name}_{i}") for i, pin in enumerate(pins)])
        for name, pins in (
            ("alu_a_sel", [op_d[_O_ALUA0], op_d[_O_ALUA1]]),
            ("wb_sel", [op_d[_O_WB0], op_d[_O_WB1]]),
            ("imm_fmt", [op_d[_O_FMT0], op_d[_O_FMT1], op_d[_O_FMT2]]),
            ("alu_op", [p(op_u, "alu_op0"), p(op_u, "alu_op1"), p(op_u, "alu_op2"), p(op_u, "alu_op3")]),
            ("next_pc_sel", [p(br_u, "npc0"), op_d[_O_NPC1]]),
        )
    )

    in_pins = [pin for _, pin in ext_in_ports] + [pin for _, pins in ext_in_buses for pin in pins]
    out_pins = [pin for _, pin in ext_out_ports] + [pin for _, pins in ext_out_buses for pin in pins]
    keepout = io_keepout(
        input_pins=[(pin.pos, pin.signal_dir) for pin in in_pins],
        output_pins=[(pin.pos, pin.signal_dir) for pin in out_pins],
    )

    flow = run_macro_flow(
        m,
        nets,
        keepout=keepout,
        config=MacroFlowConfig.fast(
            margin_schedule=((2, 2, 2, 2), (4, 3, 4, 2)),
            max_iters=60,
            max_expansions=120_000,
        ),
    )
    if not flow.success:
        raise RuntimeError(f"build_rv32i_dense_control routing failed: {flow}")
    m = flow.module

    for name, pin in ext_in_ports:
        m.add_port(name, pin.pos, PortDirection.INPUT, signal_dir=pin.signal_dir)
    for name, pin in ext_out_ports:
        m.add_port(name, pin.pos, PortDirection.OUTPUT, signal_dir=pin.signal_dir)
    for name, pins in ext_in_buses:
        m.add_bus(name, [pin.pos for pin in pins], PortDirection.INPUT, signal_dirs=[pin.signal_dir for pin in pins])
    for name, pins in ext_out_buses:
        m.add_bus(name, [pin.pos for pin in pins], PortDirection.OUTPUT, signal_dirs=[pin.signal_dir for pin in pins])
    return m


__all__ = ["build_rv32i_dense_control"]
